"""Trainable calibration heads between the frozen transformer and its frozen `lm_head`.

Ports of the calibration repo's `TemperatureHead` and `ATSHead` (posthoc.py) and of the
VIPER block of `VALM` with sampling at z (vae4llm.py, `sampleC=False`). Each head reads the
last hidden state at any set of positions and returns log-probabilities over the vocabulary,
averaged over noise draws for VIPER, together with its KL term (zero except for VIPER).

The saved state of each head is what `madcal.models.vae_head` loads for generation: VIPER's
`enc.*`/`dec.*` blocks and ATS's `mlp.*` layers keep the calibration repo's layout.
"""

import math

import torch
from torch import nn


class CalibrationHead(nn.Module):
    """A frozen `lm_head` plus trainable parameters; `forward` gives (log-probs, KL)."""

    weight: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        # Not persistent: a checkpoint holds the trained parameters only.
        self.register_buffer("weight", weight.detach().float(), persistent=False)
        self.register_buffer(
            "bias", None if bias is None else bias.detach().float(), persistent=False
        )

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(hidden, self.weight, self.bias)

    def temperature(self) -> float | None:
        """The global temperature this head applies, if it has one."""
        return None


class TemperatureHead(CalibrationHead):
    """Global temperature scaling: logits / T."""

    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, t_init: float = 1.0
    ) -> None:
        super().__init__(weight, bias)
        self.log_T = nn.Parameter(torch.log(torch.tensor([float(t_init)])))

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs = torch.log_softmax(self.logits(hidden) * torch.exp(-self.log_T), dim=-1)
        return log_probs, hidden.new_zeros(())

    def temperature(self) -> float:
        return self.log_T.exp().item()


class ATSHead(CalibrationHead):
    """Adaptive temperature scaling: a per-position T = exp(MLP(hidden)), starting at T = 1."""

    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, hidden_dim: int | None = None
    ) -> None:
        super().__init__(weight, bias)
        emb_dim = self.weight.shape[1]
        hidden_dim = emb_dim if hidden_dim is None else hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs = torch.log_softmax(self.logits(hidden) * torch.exp(-self.mlp(hidden)), dim=-1)
        return log_probs, hidden.new_zeros(())


class ViperHead(CalibrationHead):
    """VIPER: hidden + dec(z), z ~ N(mu(hidden), sigma(hidden)), averaged in probability space.

    `depth` follows `VALM._stochastic_module`: 1 and 3 are one linear layer each way (3 doubles
    the latent), 2 and 4 add a hidden layer with LayerNorm and LeakyReLU. Every linear layer is
    drawn from N(0, init_scale) and the last one of each side is zeroed, so training starts at
    the base model. `log_T` is the jointly trained temperature (`trainT` in the calibration
    repo); it stays at T = 1 unless the trainer optimises it.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        latent_dim: int,
        depth: int = 1,
        mc_samples: int = 5,
        init_scale: float = 1e-4,
    ) -> None:
        super().__init__(weight, bias)
        if mc_samples < 1:
            raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")
        emb_dim = self.weight.shape[1]
        if depth in (3, 4):
            latent_dim *= 2
        sizes = {
            1: [emb_dim, latent_dim],
            2: [emb_dim, emb_dim, latent_dim],
            3: [emb_dim, latent_dim],
            4: [emb_dim, 2 * emb_dim, latent_dim],
        }.get(depth)
        if sizes is None:
            raise ValueError(f"VIPER depth must be 1-4, got {depth}")
        self.latent_dim = latent_dim
        self.mc_samples = mc_samples
        enc, dec = [], []
        for index in range(len(sizes) - 1):
            last = index == len(sizes) - 2
            enc_out = 2 * sizes[index + 1] if last else sizes[index + 1]
            dec_out = emb_dim if last else sizes[-index - 2]
            enc.append(_block(sizes[index], enc_out, None if last else sizes[index + 1]))
            dec.append(_block(sizes[-index - 1], dec_out, None if last else sizes[-index - 2]))
        self.enc = nn.Sequential(*enc)
        self.dec = nn.Sequential(*dec)
        for module in (self.enc, self.dec):
            linears = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
            for layer in linears:
                nn.init.normal_(layer.weight, mean=0.0, std=init_scale)
            nn.init.zeros_(linears[-1].weight)
            nn.init.zeros_(linears[-1].bias)
        self.log_T = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self.enc(hidden)
        mean, log_var = stats[..., : self.latent_dim], stats[..., self.latent_dim :]
        noise = torch.randn(
            (*mean.shape[:-1], self.mc_samples, self.latent_dim),
            device=mean.device,
            dtype=mean.dtype,
        )
        z = mean.unsqueeze(-2) + torch.exp(0.5 * log_var).unsqueeze(-2) * noise
        shifted = hidden.unsqueeze(-2) + self.dec(z)
        log_probs = torch.log_softmax(self.logits(shifted) * torch.exp(-self.log_T), dim=-1)
        log_probs = torch.logsumexp(log_probs, dim=-2) - math.log(self.mc_samples)
        return log_probs, kl_to_standard_normal(mean, log_var)

    def temperature(self) -> float:
        return self.log_T.exp().item()


def kl_to_standard_normal(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """`VALM.kld`: KL to N(0, I) summed over the latent, averaged over positions, floored at 0."""
    kl = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp(), dim=-1)
    return torch.clamp(kl.mean(), min=0.0)


def _block(n_in: int, n_out: int, norm: int | None) -> nn.Sequential:
    if norm is None:
        return nn.Sequential(nn.Linear(n_in, n_out))
    return nn.Sequential(nn.Linear(n_in, n_out), nn.LayerNorm(norm), nn.LeakyReLU())
