import math

import pytest
import torch

from madcal.training.loop import selection_ece
from madcal.training.objectives import (
    Scored,
    answer_log_probs,
    brier,
    log1mexp,
    log_loss,
    token_nll,
)


def scored_answers() -> Scored:
    # Answer 0 has tokens 0.5 and 0.8 (p = 0.4), answer 1 has one token of 0.9.
    token = torch.log(torch.tensor([0.5, 0.8, 0.9]))
    answers = answer_log_probs(token, torch.tensor([0, 0, 1]), 2)
    return Scored(token, answers, torch.tensor([1.0, 0.0]))


def test_an_answer_is_the_product_of_its_token_probabilities():
    assert scored_answers().answer_log_probs.exp().tolist() == pytest.approx([0.4, 0.9])


def test_brier_scores_the_answer_against_its_correctness():
    assert brier(scored_answers()).item() == pytest.approx(((0.4 - 1) ** 2 + 0.9**2) / 2)


def test_log_loss_scores_the_answer_against_its_correctness():
    expected = -(math.log(0.4) + math.log(0.1)) / 2
    assert log_loss(scored_answers()).item() == pytest.approx(expected, rel=1e-5)


def test_token_nll_is_the_mean_over_labelled_tokens():
    expected = -(math.log(0.5) + math.log(0.8) + math.log(0.9)) / 3
    assert token_nll(scored_answers()).item() == pytest.approx(expected)


def test_log1mexp_is_accurate_near_both_ends():
    x = torch.tensor([-1e-5, -0.5, -30.0], dtype=torch.float64)
    expected = [math.log(-math.expm1(v)) for v in x.tolist()]
    assert log1mexp(x).tolist() == pytest.approx(expected, rel=1e-6)


def test_an_answer_objective_without_correctness_is_refused():
    with pytest.raises(ValueError, match="correct"):
        brier(Scored(torch.zeros(2), None, None))


def calibre4ece(conf_acc: torch.Tensor, n_bins: int) -> float:
    """`calibrationFunctions.calibre4ECE` as written in the calibration repo."""
    conf_acc = conf_acc.float()
    lms = torch.linspace(torch.min(conf_acc[0, :]), torch.max(conf_acc[0, :]), n_bins)
    lms[-1] += 1e-6
    cf_ac_bn = torch.nan * torch.ones((2, len(lms) - 1))
    for ii in range(len(lms) - 1):
        idx = (conf_acc[0, :] >= lms[ii]) & (conf_acc[0, :] < lms[ii + 1])
        cf_ac_bn[0, ii] = 0.5 * (lms[ii] + lms[ii + 1])
        if idx.sum() > 1:
            cf_ac_bn[1, ii] = conf_acc[1, idx].mean()
    return torch.nanmean(torch.abs(torch.diff(cf_ac_bn, axis=0))).item()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_selection_ece_reproduces_the_calibration_repo(seed):
    generator = torch.Generator().manual_seed(seed)
    confidence = torch.rand(300, generator=generator) ** 0.3
    correct = (torch.rand(300, generator=generator) < confidence * 0.8).int()
    expected = calibre4ece(torch.vstack((confidence, correct)), n_bins=11)
    assert selection_ece(confidence, correct) == pytest.approx(expected, rel=1e-5)
