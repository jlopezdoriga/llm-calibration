"""Each trained head, saved and reloaded for generation, gives the probabilities it trained with."""

import math

import pytest
import torch

from madcal.models.vae_head import CalibratedHead, load_ats, load_vae
from madcal.training.heads import ATSHead, TemperatureHead, ViperHead

VOCAB, HIDDEN = 7, 6


@pytest.fixture
def lm_head() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(VOCAB, HIDDEN, generator=generator), torch.randn(VOCAB, generator=generator)


def hidden_states() -> torch.Tensor:
    return torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(1))


def base(weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(hidden_states() @ weight.T + bias, dim=-1)


def test_every_head_starts_at_the_base_model(lm_head):
    expected = base(*lm_head)
    viper = ViperHead(*lm_head, latent_dim=3, depth=2, mc_samples=4)
    for head in (TemperatureHead(*lm_head), ATSHead(*lm_head), viper):
        log_probs, _ = head(hidden_states())
        assert torch.allclose(log_probs, expected, atol=1e-6)


def test_the_temperature_head_matches_the_generation_head(lm_head):
    head = TemperatureHead(*lm_head, t_init=1.7)
    generation = CalibratedHead(*lm_head, head.temperature(), None, 1, 0)
    assert torch.allclose(head(hidden_states())[0], generation(hidden_states()), atol=1e-6)


def test_a_saved_ats_head_reloads_into_the_generation_head(lm_head, tmp_path):
    head = ATSHead(*lm_head)
    torch.nn.init.normal_(head.mlp[-1].weight)
    path = tmp_path / "checkpoint.pt"
    torch.save(head.state_dict(), path)
    generation = CalibratedHead(*lm_head, 1.0, None, 1, 0, load_ats(path, HIDDEN))
    expected = head(hidden_states())[0]
    assert not torch.allclose(expected, base(*lm_head), atol=1e-3)
    assert torch.allclose(generation(hidden_states()), expected, atol=1e-6)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_a_saved_viper_head_reloads_into_the_generation_head(lm_head, tmp_path, depth):
    head = ViperHead(*lm_head, latent_dim=3, depth=depth, mc_samples=3)
    with torch.no_grad():
        for module in (head.enc, head.dec):
            for param in module.parameters():
                param.normal_()
        # Noiseless, so both sides draw the same perturbation whatever their noise streams.
        head.enc[-1][0].bias[head.latent_dim :] = -200.0
        head.enc[-1][0].weight[head.latent_dim :] = 0.0
        head.log_T.fill_(math.log(1.3))
    path = tmp_path / "checkpoint.pt"
    torch.save(head.state_dict(), path)
    vae = load_vae(path, lm_head[0])
    generation = CalibratedHead(*lm_head, head.temperature(), vae, 3, 0)
    expected = head(hidden_states())[0]
    assert not torch.allclose(expected, base(*lm_head), atol=1e-3)
    assert torch.allclose(generation(hidden_states()), expected, atol=1e-5)


def test_viper_averages_its_draws_in_probability_space(lm_head):
    head = ViperHead(*lm_head, latent_dim=2, depth=1, mc_samples=2)
    with torch.no_grad():
        head.dec[0][0].weight.normal_()
    torch.manual_seed(5)
    log_probs, kl = head(hidden_states())
    torch.manual_seed(5)
    noise = torch.randn(5, 2, 2)
    shifted = hidden_states().unsqueeze(1) + head.dec(noise)
    per_draw = torch.softmax(shifted @ lm_head[0].T + lm_head[1], dim=-1)
    assert torch.allclose(log_probs.exp(), per_draw.mean(dim=1), atol=1e-6)
    assert kl.item() == pytest.approx(0.0)


def test_only_the_trained_parameters_are_saved(lm_head):
    assert set(TemperatureHead(*lm_head).state_dict()) == {"log_T"}
    assert set(ATSHead(*lm_head).state_dict()) == {
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.2.weight",
        "mlp.2.bias",
    }
    viper = set(ViperHead(*lm_head, latent_dim=3).state_dict())
    assert viper == {"enc.0.0.weight", "enc.0.0.bias", "dec.0.0.weight", "dec.0.0.bias", "log_T"}


def test_a_head_with_both_a_vae_and_an_ats_is_refused(lm_head, tmp_path):
    head = ATSHead(*lm_head)
    torch.save(head.state_dict(), tmp_path / "ats.pt")
    torch.save(ViperHead(*lm_head, latent_dim=3).state_dict(), tmp_path / "vae.pt")
    with pytest.raises(ValueError, match="not both"):
        CalibratedHead(
            *lm_head,
            1.0,
            load_vae(tmp_path / "vae.pt", lm_head[0]),
            1,
            0,
            load_ats(tmp_path / "ats.pt", HIDDEN),
        )
