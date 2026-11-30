"""Output head applying a temperature and an optional residual VAE or ATS before the vocabulary."""

import math
from pathlib import Path

import torch
from torch import nn

HEAD_KEY = "model.lm_head.weight"
TEMPERATURE_KEY = "log_T"
ATS_KEYS = ("mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias")


class ResidualVAE(nn.Module):
    """Encoder and decoder of a calibration-repo VAE acting on the final hidden state."""

    def __init__(self, enc: nn.Sequential, dec: nn.Sequential) -> None:
        super().__init__()
        self.enc = enc
        self.dec = dec
        self.latent_dim = _linears(dec)[0].in_features
        self.hidden_dim = _linears(enc)[0].in_features
        if _linears(enc)[-1].out_features != 2 * self.latent_dim:
            raise ValueError("the encoder must output a mean and a log-variance per latent unit")
        if _linears(dec)[-1].out_features != self.hidden_dim:
            raise ValueError("the decoder must map back to the hidden size the encoder reads")

    def moments(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior mean and standard deviation of the latent for each position."""
        stats = self.enc(hidden)
        mean, log_var = stats[..., : self.latent_dim], stats[..., self.latent_dim :]
        return mean, torch.exp(0.5 * log_var)


class CalibratedHead(nn.Module):
    """Replacement for `lm_head` returning log-probabilities averaged over VAE draws."""

    weight: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        temperature: float,
        vae: ResidualVAE | None,
        mc_samples: int,
        noise_seed: int,
        ats: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if vae is not None and ats is not None:
            raise ValueError("a head applies a VAE or an ATS, not both")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if mc_samples < 1:
            raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")
        weight = weight.detach().float()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", None if bias is None else bias.detach().float())
        if vae is not None and vae.hidden_dim != weight.shape[1]:
            raise ValueError(
                f"the VAE reads hidden size {vae.hidden_dim}, but the head reads {weight.shape[1]}"
            )
        self.temperature = temperature
        self.vae = None if vae is None else vae.float().to(weight.device).eval()
        self.ats = None if ats is None else ats.float().to(weight.device).eval()
        self.mc_samples = mc_samples
        self.generator = torch.Generator(device=weight.device)
        self.generator.manual_seed(noise_seed)

    def reseed(self, seed: int) -> None:
        """Restart the VAE noise stream at `seed`."""
        self.generator.manual_seed(seed)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.float()
        if self.vae is None:
            return self._log_probs(hidden)
        mean, scale = self.vae.moments(hidden)
        total: torch.Tensor | None = None
        for _ in range(self.mc_samples):
            noise = torch.randn(
                mean.shape, generator=self.generator, device=mean.device, dtype=mean.dtype
            )
            log_probs = self._log_probs(hidden + self.vae.dec(mean + scale * noise))
            total = log_probs if total is None else torch.logaddexp(total, log_probs)
        assert total is not None
        return total - math.log(self.mc_samples)

    def _log_probs(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = nn.functional.linear(hidden, self.weight, self.bias) / self.temperature
        if self.ats is not None:
            # Adaptive temperature: T(hidden) = exp(MLP(hidden)), one per position.
            logits = logits * torch.exp(-self.ats(hidden))
        return torch.log_softmax(logits, dim=-1)


def load_vae(path: Path, head_weight: torch.Tensor) -> ResidualVAE:
    """Rebuild a calibration-repo VAE from its saved state dict, refusing a trained head."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    unknown = sorted(
        key
        for key in state
        if not key.startswith(("enc.", "dec.")) and key not in (HEAD_KEY, TEMPERATURE_KEY)
    )
    if unknown:
        raise ValueError(f"VAE checkpoint {path} holds keys this adapter does not know: {unknown}")
    if HEAD_KEY in state and not torch.allclose(
        state[HEAD_KEY].float(), head_weight.detach().float().cpu(), rtol=1e-2, atol=1e-3
    ):
        raise ValueError(
            f"VAE checkpoint {path} carries an lm_head that differs from the model's; "
            f"a VAE trained together with its head is not supported"
        )
    vae = ResidualVAE(_blocks(state, "enc"), _blocks(state, "dec"))
    vae.load_state_dict(
        {key: value for key, value in state.items() if key.startswith(("enc.", "dec."))},
        strict=True,
    )
    return vae.float().eval()


def load_ats(path: Path, hidden_dim: int) -> nn.Sequential:
    """Rebuild the MLP of a trained ATS head: Linear, ReLU, Linear to one log-temperature."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if sorted(state) != sorted(ATS_KEYS):
        raise ValueError(f"ATS checkpoint {path} holds {sorted(state)}, expected {list(ATS_KEYS)}")
    first, last = state["mlp.0.weight"], state["mlp.2.weight"]
    if first.shape[1] != hidden_dim or last.shape[0] != 1:
        raise ValueError(
            f"ATS checkpoint {path} maps {first.shape[1]} -> {last.shape[0]}, "
            f"but the head reads hidden size {hidden_dim} into one temperature"
        )
    mlp = nn.Sequential(
        nn.Linear(first.shape[1], first.shape[0]), nn.ReLU(), nn.Linear(*last.shape[::-1])
    )
    mlp.load_state_dict({key.removeprefix("mlp."): value for key, value in state.items()})
    return mlp.float().eval()


def _blocks(state: dict[str, torch.Tensor], prefix: str) -> nn.Sequential:
    blocks = []
    index = 0
    while f"{prefix}.{index}.0.weight" in state:
        weight = state[f"{prefix}.{index}.0.weight"]
        layers: list[nn.Module] = [
            nn.Linear(weight.shape[1], weight.shape[0], bias=f"{prefix}.{index}.0.bias" in state)
        ]
        if f"{prefix}.{index}.1.weight" in state:
            layers += [nn.LayerNorm(weight.shape[0]), nn.LeakyReLU()]
        blocks.append(nn.Sequential(*layers))
        index += 1
    if not blocks:
        raise ValueError(f"VAE checkpoint has no {prefix!r} layers")
    return nn.Sequential(*blocks)


def _linears(module: nn.Module) -> list[nn.Linear]:
    return [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
