"""Training objectives: the calibration repo's token NLL and three answer-level losses.

All four read the head's log-probability of each labelled token. `token` is the original
objective (next-token NLL on passages). The answer-level ones read batches whose labels mark
the answer tokens only, with one 0/1 `correct` per answer:

- `brier`: (c - y)^2, with c the probability of the whole answer and y its correctness.
- `log_loss`: -[y log c + (1 - y) log(1 - c)].
- `answer_nll`: mean NLL of the answer tokens. Which answer is the target (the model's own when
  correct, the gold one when not) is decided by the data, not here.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import torch

TOKEN = "token"
SEMANTIC = ("brier", "log_loss", "answer_nll")
OBJECTIVES = (TOKEN, *SEMANTIC)
LN2 = math.log(2.0)


class Scored(NamedTuple):
    """Log-probabilities of the labelled tokens and, per answer, of the whole answer."""

    token_log_probs: torch.Tensor
    answer_log_probs: torch.Tensor | None
    correct: torch.Tensor | None


def answer_log_probs(
    token_log_probs: torch.Tensor, rows: torch.Tensor, n_rows: int
) -> torch.Tensor:
    """Sum the token log-probabilities of each row into the log-probability of its answer."""
    total = token_log_probs.new_zeros(n_rows)
    return total.index_add(0, rows, token_log_probs)


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, accurate at both ends."""
    x = torch.clamp(x, max=-1e-7)
    return torch.where(x > -LN2, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def token_nll(scored: Scored) -> torch.Tensor:
    return -scored.token_log_probs.mean()


def brier(scored: Scored) -> torch.Tensor:
    answer, correct = _answers(scored)
    return ((answer.exp() - correct) ** 2).mean()


def log_loss(scored: Scored) -> torch.Tensor:
    answer, correct = _answers(scored)
    return -(correct * answer + (1 - correct) * log1mexp(answer)).mean()


def _answers(scored: Scored) -> tuple[torch.Tensor, torch.Tensor]:
    if scored.answer_log_probs is None or scored.correct is None:
        raise ValueError("an answer-level objective needs batches with a `correct` per answer")
    return scored.answer_log_probs, scored.correct


LOSSES: dict[str, Callable[[Scored], torch.Tensor]] = {
    TOKEN: token_nll,
    "brier": brier,
    "log_loss": log_loss,
    "answer_nll": token_nll,
}
