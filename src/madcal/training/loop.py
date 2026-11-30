"""The training loop of the calibration repo's `postHOC.trainloop` and `VALM.trainloop`.

Each step runs the frozen LLM on one training batch, passes the last hidden state at the
labelled positions through the head and takes one AdamW step, on a cosine schedule with 10%
warmup. Every `val_spacing` steps (and at the last one) `val_batches` validation batches are
scored, and the head's parameters are kept whenever the stop metric improves; the first
validation, after one step, always sets the first best. Early stopping is off, as in the
calibration repo's defaults, so every run takes all `steps`. At the end the best parameters
are loaded back.

VIPER minimises the ELBO of `VALM.trainstep`, beta_t * KL + (1 - beta_t) * loss, with beta_t
rising from 0 to beta in each of 20 cycles (`VALM.beta_ann`). Other heads minimise the loss.
"""

import os
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import cycle, pairwise
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn
from transformers import get_cosine_schedule_with_warmup

from madcal.training.data import IGNORE
from madcal.training.heads import CalibrationHead, ViperHead
from madcal.training.objectives import LOSSES, TOKEN, Scored, answer_log_probs, log1mexp

SELECTION_BINS = 11
BETA_CYCLES = 20
TEMPERATURE_LR = 1e-4
LOWER_IS_BETTER = {"ece": True, "nll": True, "brier": True, "log_loss": True, "acc": False}


@dataclass(frozen=True)
class TrainSettings:
    learning_rate: float
    steps: int = 2000
    val_spacing: int = 20
    val_batches: int = 4
    stop_metric: str = "ece"
    warmup: float = 0.1
    beta: float = 0.0
    train_temperature: bool = False

    def __post_init__(self) -> None:
        if self.stop_metric not in LOWER_IS_BETTER:
            raise ValueError(f"stop_metric must be one of {sorted(LOWER_IS_BETTER)}")
        if self.val_spacing < self.val_batches:
            raise ValueError("val_batches must not exceed val_spacing")


@dataclass
class FitResult:
    best_step: int = -1
    best: dict[str, float] = field(default_factory=dict)
    train_loss: list[float] = field(default_factory=list)
    validation: list[dict[str, float]] = field(default_factory=list)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """`miscellaneousFunctions.set_seed`: seed Python, NumPy and torch; deterministic kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def selection_ece(
    confidence: torch.Tensor, correct: torch.Tensor, n_bins: int = SELECTION_BINS
) -> float:
    """`calibre4ECE`, the calibration repo's checkpoint-selection ECE, reproduced exactly.

    `n_bins` equal-width edges from the lowest to the highest confidence; each bin with at least
    two items contributes |bin centre - bin accuracy|, and the result is the unweighted mean
    over those bins. It is not the evaluation ECE (15 equal-mass bins, weighted by count).
    """
    confidence, correct = confidence.float().flatten(), correct.float().flatten()
    edges = torch.linspace(confidence.min().item(), confidence.max().item(), n_bins)
    edges[-1] += 1e-6
    gaps = []
    for low, high in pairwise(edges):
        inside = (confidence >= low) & (confidence < high)
        if inside.sum() > 1:
            gaps.append(abs(0.5 * (low + high).item() - correct[inside].mean().item()))
    return float(np.mean(gaps)) if gaps else float("nan")


def head_inputs(
    model: Any, batch: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Last hidden state at every labelled position, its next-token target and its row."""
    with torch.no_grad():
        hidden = model.base_model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            use_cache=False,
        ).last_hidden_state
    # The state at position i predicts token i + 1.
    labels = batch["labels"].to(device)[:, 1:]
    rows, cols = torch.where(labels != IGNORE)
    return hidden[:, :-1][rows, cols].float(), labels[rows, cols], rows


class Pass(NamedTuple):
    """One batch through a head: its scores, KL term, log-probabilities and targets."""

    scored: Scored
    kl: torch.Tensor
    log_probs: torch.Tensor
    targets: torch.Tensor


def score(
    model: Any, head: CalibrationHead, batch: dict[str, torch.Tensor], device: torch.device
) -> Pass:
    hidden, targets, rows = head_inputs(model, batch, device)
    log_probs, kl = head(hidden)
    token = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    answers = correct = None
    if "correct" in batch:
        correct = batch["correct"].to(device).float()
        answers = answer_log_probs(token, rows, len(correct))
    return Pass(Scored(token, answers, correct), kl, log_probs, targets)


def fit(
    model: Any,
    head: CalibrationHead,
    objective: str,
    train: Any,
    valid: Any,
    settings: TrainSettings,
    device: torch.device,
) -> FitResult:
    """Train `head` on `objective` and load its best parameters; return the training record."""
    loss_of = LOSSES[objective]
    model.eval()
    head.to(device)
    is_viper = isinstance(head, ViperHead)
    # VIPER's own temperature has its own learning rate and is trained only on request.
    trained = [p for n, p in head.named_parameters() if not (is_viper and n == "log_T")]
    groups: list[dict[str, Any]] = [{"params": trained, "lr": settings.learning_rate}]
    if is_viper:
        head.log_T.requires_grad_(settings.train_temperature)
        if settings.train_temperature:
            groups.append({"params": [head.log_T], "lr": TEMPERATURE_LR})
    optimizer = torch.optim.AdamW(groups)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(settings.warmup * settings.steps), settings.steps
    )
    result = FitResult()
    best_state = _state(head)
    sign = 1.0 if LOWER_IS_BETTER[settings.stop_metric] else -1.0
    trains: Iterator[Any] = cycle(train)
    valids: Iterator[Any] = cycle(valid)
    for step in range(settings.steps):
        head.train()
        out = score(model, head, next(trains), device)
        loss = loss_of(out.scored)
        if is_viper:
            beta = _annealed_beta(settings.beta, step, settings.steps)
            loss = beta * out.kl + (1 - beta) * loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        result.train_loss.append(loss.item())
        if step % settings.val_spacing == 0 or step == settings.steps - 1:
            metrics = validate(model, head, objective, valids, settings.val_batches, device)
            metrics["step"] = step
            result.validation.append(metrics)
            value = metrics[settings.stop_metric]
            if step == 0 or sign * value < sign * result.best[settings.stop_metric] - 1e-6:
                result.best_step, result.best = step, dict(metrics)
                best_state = _state(head)
    head.load_state_dict(best_state)
    return result


def validate(
    model: Any,
    head: CalibrationHead,
    objective: str,
    batches: Iterator[Any],
    n_batches: int,
    device: torch.device,
) -> dict[str, float]:
    """Selection metrics on `n_batches` validation batches.

    Token objective: top-1 confidence against next-token correctness, as `postHOC.validstep`.
    Answer objectives: the answer's probability against its correctness.
    """
    head.eval()
    confidence, correct, token_log_probs = [], [], []
    answers, labels = [], []
    with torch.no_grad():
        for _ in range(n_batches):
            out = score(model, head, next(batches), device)
            scored = out.scored
            top, top_index = out.log_probs.max(dim=1)
            confidence.append(top.exp())
            correct.append((top_index == out.targets).float())
            token_log_probs.append(scored.token_log_probs)
            if scored.answer_log_probs is not None and scored.correct is not None:
                answers.append(scored.answer_log_probs)
                labels.append(scored.correct)
    token = torch.cat(token_log_probs)
    metrics = {"nll": -token.mean().item()}
    if objective == TOKEN:
        top_conf, top_correct = torch.cat(confidence), torch.cat(correct)
        metrics["acc"] = top_correct.mean().item()
        metrics["ece"] = selection_ece(top_conf, top_correct)
        return metrics
    answer, label = torch.cat(answers), torch.cat(labels)
    metrics["acc"] = label.mean().item()
    metrics["ece"] = selection_ece(answer.exp(), label)
    metrics["brier"] = ((answer.exp() - label) ** 2).mean().item()
    metrics["log_loss"] = -(label * answer + (1 - label) * log1mexp(answer)).mean().item()
    metrics["mean_confidence"] = answer.exp().mean().item()
    return metrics


def _annealed_beta(beta: float, step: int, steps: int) -> float:
    if steps < BETA_CYCLES:
        return beta
    period = steps // BETA_CYCLES
    return beta * (step % period) / period


def _state(head: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
