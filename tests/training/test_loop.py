"""End to end on a tiny random Qwen2: the loop trains, selects and loads back the best head."""

import json

import pytest
import torch
import yaml
from transformers import Qwen2Config, Qwen2ForCausalLM

from madcal.config import RunConfig
from madcal.training import seeds
from madcal.training.data import IGNORE, AnswerCollator, group_texts
from madcal.training.heads import ATSHead, TemperatureHead, ViperHead
from madcal.training.loop import TrainSettings, _annealed_beta, fit

VOCAB = 32
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def model() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    model = Qwen2ForCausalLM(config).eval()
    with torch.no_grad():
        # Sharpen the head so the model is overconfident and a temperature has work to do.
        model.lm_head.weight.mul_(40.0)
    return model


def greedy(model: Qwen2ForCausalLM, prompt: list[int], n_tokens: int) -> list[int]:
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(n_tokens):
            ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[len(prompt) :]


def answer_batches(model, n: int, seed: int) -> list[dict[str, torch.Tensor]]:
    """The model's own greedy answers, right 10% of the time: an overconfident model."""
    generator = torch.Generator().manual_seed(seed)
    collate = AnswerCollator(0)
    batches = []
    for _ in range(n):
        rows = []
        for _ in range(8):
            prompt = torch.randint(1, VOCAB, (5,), generator=generator).tolist()
            answer = greedy(model, prompt, 2)
            correct = float(torch.rand(1, generator=generator).item() < 0.1)
            rows.append(
                {"input_ids": prompt + answer, "labels": [IGNORE] * 5 + answer, "correct": correct}
            )
        batches.append(collate(rows))
    return batches


def passage_batches(n: int, seed: int) -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(n):
        ids = torch.randint(0, VOCAB, (2, 12), generator=generator)
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids})
    return batches


def settings(**overrides) -> TrainSettings:
    values = {"learning_rate": 0.05, "steps": 60, "val_spacing": 5, "val_batches": 2}
    return TrainSettings(**{**values, **overrides})


def lm_head(model):
    return model.lm_head.weight, None


def test_a_temperature_trained_on_brier_softens_an_overconfident_model(model):
    head = TemperatureHead(*lm_head(model))
    result = fit(
        model,
        head,
        "brier",
        answer_batches(model, 4, 0),
        answer_batches(model, 2, 1),
        settings(),
        CPU,
    )
    assert head.temperature() > 1.0
    assert result.validation[0]["step"] == 0
    assert [v["step"] for v in result.validation][-1] == 59
    assert (
        result.best
        == result.validation[[v["step"] for v in result.validation].index(result.best_step)]
    )


def test_the_best_validation_step_is_the_one_loaded_back(model):
    head = TemperatureHead(*lm_head(model))
    result = fit(
        model,
        head,
        "brier",
        answer_batches(model, 4, 0),
        answer_batches(model, 2, 1),
        settings(stop_metric="brier"),
        CPU,
    )
    briers = [v["brier"] for v in result.validation]
    assert result.best["brier"] == pytest.approx(min(briers))


@pytest.mark.parametrize("objective", ["token", "brier", "log_loss", "answer_nll"])
@pytest.mark.parametrize("method", ["ats", "viper"])
def test_every_head_trains_on_every_objective(model, method, objective):
    weight, bias = lm_head(model)
    head = ATSHead(weight, bias) if method == "ats" else ViperHead(weight, bias, latent_dim=4)
    if objective == "token":
        train, valid = passage_batches(3, 0), passage_batches(2, 1)
    else:
        train, valid = answer_batches(model, 3, 0), answer_batches(model, 2, 1)
    result = fit(model, head, objective, train, valid, settings(steps=12, beta=1e-3), CPU)
    assert len(result.train_loss) == 12
    assert all(torch.isfinite(torch.tensor(result.train_loss)))
    assert {"ece", "nll", "acc"} <= set(result.best)


def test_viper_trains_its_temperature_only_when_asked(model):
    for train_temperature in (False, True):
        head = ViperHead(*lm_head(model), latent_dim=4)
        fit(
            model,
            head,
            "brier",
            answer_batches(model, 3, 0),
            answer_batches(model, 2, 1),
            settings(steps=10, train_temperature=train_temperature, stop_metric="brier"),
            CPU,
        )
        assert (head.temperature() != 1.0) is train_temperature


def test_beta_rises_from_zero_in_twenty_cycles():
    betas = [_annealed_beta(1.0, step, 2000) for step in range(2000)]
    assert betas[0] == 0.0 and betas[100] == 0.0
    assert betas[99] == pytest.approx(0.99)
    assert _annealed_beta(0.5, 3, 10) == 0.5


def test_answer_batches_label_only_the_answer():
    batch = AnswerCollator(0)(
        [
            {"input_ids": [5, 6, 7, 8], "labels": [IGNORE, IGNORE, 7, 8], "correct": 1.0},
            {"input_ids": [5, 9], "labels": [IGNORE, 9], "correct": 0.0},
        ]
    )
    assert batch["labels"].tolist() == [[IGNORE, IGNORE, 7, 8], [IGNORE, 9, IGNORE, IGNORE]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    assert batch["correct"].tolist() == [1.0, 0.0]


def test_passages_are_cut_into_whole_blocks():
    rows = {"input_ids": [list(range(300)), list(range(300))], "attention_mask": [[1] * 300] * 2}
    blocks = group_texts(rows)
    assert [len(block) for block in blocks["input_ids"]] == [256, 256]
    assert blocks["labels"] == blocks["input_ids"]


def test_a_saved_fit_writes_a_valid_semantic_config(model, tmp_path):
    weight = lm_head(model)[0]
    for method, head in (
        ("temp", TemperatureHead(weight, None, t_init=1.3)),
        ("ats", ATSHead(weight, None)),
        ("viper", ViperHead(weight, None, latent_dim=4)),
    ):
        destination = tmp_path / method
        seeds.save(
            destination,
            head,
            method,
            75,
            "Qwen/Qwen2.5-7B-Instruct",
            settings(),
            fit_record(),
            {"mc_samples": 5},
            "abc",
        )
        config = RunConfig.model_validate(
            yaml.safe_load((destination / "semantic.yaml").read_text())
        )
        assert config.seed == 75 and config.model.noise_seed == 75
        assert config.model.variant == {"temp": "base", "ats": "ats", "viper": "vae"}[method]
        record = json.loads((destination / "fit.json").read_text())
        assert record["temperature"] == pytest.approx(head.temperature() or 1.0)
        assert (destination / "checkpoint.pt").exists() is (method != "temp")


def fit_record():
    from madcal.training.loop import FitResult

    return FitResult(best_step=0, best={"ece": 0.1}, train_loss=[1.0], validation=[])
