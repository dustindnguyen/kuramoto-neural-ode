"""The pretrained Un-0 generator (CIFAR-10, 1024 oscillators), for inference only.

This is a compact re-implementation of the parts of
https://github.com/unconv-ai/Un-0 (MIT, Copyright (c) 2026 Unconventional, Inc.)
needed to run the released checkpoint. The weights are CC-BY-NC-4.0 and are
downloaded, at a pinned revision, rather than redistributed.
"""

from __future__ import annotations

import math
from itertools import pairwise

import torch
from torch import Tensor, nn

HF_REPO = "un-ai/Un-0"
HF_FILE = "cifar10_n1024.pt"
HF_REVISION = "8b2f34a8d4ad2b0610ffe84835ae0d0855180d35"

NUM_CLASSES = 10
IMAGE_SIZE = 32
LATENT_SIZE = 4  # phase features are laid out as (channels, 4, 4)


def kuramoto_coupling(theta: Tensor, sources: Tensor, coupling: Tensor) -> Tensor:
    """Return `sum_j K_ij sin(source_j - theta_i)` for each oscillator i.

    `coupling` is `(targets, sources)` or `(batch, targets, sources)`. The
    angle-difference identity turns the pairwise sum into two matrix products.
    """

    def weighted(x: Tensor) -> Tensor:
        if coupling.ndim == 2:  # shared weights: one matrix product, not one per sample
            return x @ coupling.T
        return (coupling @ x.unsqueeze(-1)).squeeze(-1)

    sin_sum, cos_sum = weighted(sources.sin()), weighted(sources.cos())
    return theta.cos() * sin_sum - theta.sin() * cos_sum


class KuramotoDynamics(nn.Module):
    """Class-conditional Kuramoto oscillators.

    A main population of `n` oscillators is coupled to itself and driven, one
    way, by `n_cond` conditioning oscillators through class-specific weights.
    """

    def __init__(self, n: int, n_cond: int, steps: int, horizon: float = 1.0) -> None:
        super().__init__()
        self.n, self.n_cond, self.steps, self.horizon = n, n_cond, steps, horizon
        self.omega = nn.Parameter(torch.randn(1, n))
        self.K = nn.Parameter(torch.randn(n, n) / math.sqrt(n))
        self.omega_cond = nn.Parameter(torch.randn(1, n_cond))
        self.K_cond = nn.Parameter(torch.randn(n_cond, n_cond) / math.sqrt(n_cond))
        self.K_drive = nn.Parameter(torch.randn(NUM_CLASSES, n, n_cond) / math.sqrt(n_cond))

    def forward(self, initial: Tensor, class_id: Tensor, keep: Tensor | None = None) -> Tensor:
        """Integrate with explicit Euler.

        Args:
            initial: Phases `(batch, n + n_cond)`; main population first.
            class_id: Labels `(batch,)`.
            keep: Optional `(batch,)` mask; where false, the class drive is switched off.

        Returns:
            Main-population phases at every step, `(steps + 1, batch, n)`.
        """
        # Oscillators do not couple to themselves.
        K = self.K - torch.diag(self.K.diagonal())
        K_cond = self.K_cond - torch.diag(self.K_cond.diagonal())
        K_drive = self.K_drive[class_id]
        if keep is not None:
            K_drive = K_drive * keep.view(-1, 1, 1)
        dt = self.horizon / self.steps

        main, cond = initial.split([self.n, self.n_cond], dim=1)
        trajectory = [main]
        for _ in range(self.steps):
            d_main = (
                self.omega
                + kuramoto_coupling(main, main, K)
                + kuramoto_coupling(main, cond, K_drive)
            )
            d_cond = self.omega_cond + kuramoto_coupling(cond, cond, K_cond)
            main, cond = main + dt * d_main, cond + dt * d_cond
            trajectory.append(main)
        return torch.stack(trajectory)


def phase_features(phases: Tensor) -> Tensor:
    """Map phases `(..., n)` to `[sin, cos]` of the phase relative to the mean, `(..., 2n)`."""
    relative = phases - phases.mean(dim=-1, keepdim=True)
    return torch.cat([relative.sin(), relative.cos()], dim=-1)


class _UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ConvDecoder(nn.Module):
    """Un-0's conventional decoder: three 2x upsampling blocks, then RGB."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.in_channels = feature_dim // LATENT_SIZE**2
        widths = [self.in_channels]
        for _ in range(3):
            widths.append(max(widths[-1] // 2, 32))
        self.cascade = nn.Sequential(*(_UpsampleBlock(a, b) for a, b in pairwise(widths)))
        self.to_output = nn.Conv2d(widths[-1], 3, 3, padding=1)
        for module in self.cascade.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(module.bias)
        nn.init.xavier_normal_(self.to_output.weight, gain=0.5 * nn.init.calculate_gain("tanh"))
        nn.init.zeros_(self.to_output.bias)

    def forward(self, features: Tensor) -> Tensor:
        """Decode `(batch, feature_dim)` to images `(batch, 3, 32, 32)` in [-1, 1]."""
        x = features.unflatten(1, (self.in_channels, LATENT_SIZE, LATENT_SIZE))
        return torch.tanh(self.to_output(self.cascade(x)))

    def macs(self) -> int:
        """Multiply-accumulates per image (convolutions only)."""
        total, size = 0, LATENT_SIZE
        for block in self.cascade:
            size *= 2
            total += sum(m.weight.numel() for m in block.net if isinstance(m, nn.Conv2d)) * size**2
        return total + self.to_output.weight.numel() * size**2


class Un0Generator(nn.Module):
    """Un-0 as released: oscillators plus the original decoder."""

    def __init__(self, n: int = 1024, n_cond: int = 8, steps: int = 10) -> None:
        super().__init__()
        self.dynamics = KuramotoDynamics(n, n_cond, steps)
        self.decoder = ConvDecoder(2 * n)

    @property
    def state_dim(self) -> int:
        """Total number of oscillators, including the conditioning ones."""
        return self.dynamics.n + self.dynamics.n_cond

    @classmethod
    def from_pretrained(cls) -> Un0Generator:
        """Download and load the released checkpoint at the pinned revision."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        config = payload["config"]
        expected = {
            "solver": "euler",
            "relativization": "mean_relative",
            "parameterization": "standard",
        }
        mismatched = {k: config[k] for k, v in expected.items() if config[k] != v}
        if mismatched:
            raise ValueError(f"Checkpoint uses unsupported settings: {mismatched}")
        model = cls(
            config["n_oscillators"], config["n_conditional_oscillators"], config["num_steps"]
        )
        # The checkpoint was saved from torch.compile-wrapped modules.
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in payload["model"].items()})
        return model.eval()

    def features(self, initial: Tensor, class_id: Tensor) -> Tensor:
        """Return phase features along the trajectory, `(steps + 1, batch, 2n)`."""
        return phase_features(self.dynamics(initial, class_id))

    def forward(self, initial: Tensor, class_id: Tensor) -> Tensor:
        """Generate images `(batch, 3, 32, 32)` in [-1, 1]."""
        return self.decoder(self.features(initial, class_id)[-1])
