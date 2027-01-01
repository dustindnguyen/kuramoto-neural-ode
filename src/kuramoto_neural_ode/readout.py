"""Readouts that turn oscillator phase features into images.

The continuous-time readouts are the contribution of this project. Pixels hold
leaky units, coupled to their neighbours and driven by the oscillators:

    tau du/dt = -u + W * tanh(u) + b + B[sin θ, cos θ]

`W` is a local convolution, fixed in time, and `B` is linear wiring. There is no
output head: the image *is* `tanh(u)` of three units per pixel once the
integration ends.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from itertools import pairwise

import torch
from torch import Tensor, nn

from kuramoto_neural_ode.config import ReadoutConfig
from kuramoto_neural_ode.generator import (
    IMAGE_SIZE,
    LATENT_SIZE,
    ConvDecoder,
    KuramotoDynamics,
    phase_features,
)

PATCH = IMAGE_SIZE // LATENT_SIZE
State = tuple[Tensor, ...]  # one tensor per spatial scale, finest last


def _init_unit_gain(conv: nn.Conv2d) -> nn.Conv2d:
    """Scale weights so activity neither dies out nor blows up at initialisation."""
    fan_in = conv.in_channels * conv.kernel_size[0] ** 2
    nn.init.normal_(conv.weight, std=1 / math.sqrt(fan_in))
    return conv


def _lateral(in_channels: int, out_channels: int) -> nn.Conv2d:
    return _init_unit_gain(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False))


class ContinuousField(nn.Module, ABC):
    """Shared integration logic for readouts defined by an ODE."""

    def __init__(self, feature_dim: int, config: ReadoutConfig) -> None:
        super().__init__()
        self.config = config
        self.in_channels = feature_dim // LATENT_SIZE**2

    @abstractmethod
    def wire(self, features: Tensor) -> State:
        """Map phase features on the 4x4 grid to the input of every sheet."""

    @abstractmethod
    def derivative(self, state: State, drive: State) -> State:
        """Return du/dt for every sheet."""

    @abstractmethod
    def macs(self, oscillator_steps: int) -> int:
        """Multiply-accumulates per image for wiring and coupling."""

    def _drives(self, features: Tensor, steps: int) -> list[State]:
        """Return the oscillator input at each Euler step."""

        def wire(x: Tensor) -> State:
            return self.wire(x.unflatten(1, (self.in_channels, LATENT_SIZE, LATENT_SIZE)))

        if self.config.drive == "final":
            return [wire(features[-1])] * steps
        # Zero-order hold: the field and the oscillators share one clock, so field
        # step k sees the phases that exist at that moment, never later ones.
        oscillator_steps = features.shape[0] - 1
        held = [k * oscillator_steps // steps for k in range(steps)]
        wired = {i: wire(features[i]) for i in set(held)}
        return [wired[i] for i in held]

    def _wiring_evaluations(self, oscillator_steps: int) -> int:
        return 1 if self.config.drive == "final" else min(self.config.steps, oscillator_steps)

    def trajectory(self, features: Tensor, extra_steps: int = 0, refine: int = 1) -> Tensor:
        """Return the image at every step, `(refine * steps + extra_steps + 1, batch, 3, 32, 32)`.

        `extra_steps` keeps integrating past the trained horizon under the last drive.
        `refine` divides the step size while keeping the same total time: a field that is
        really continuous, not just a weight-tied network, should barely notice.
        """
        steps = refine * self.config.steps
        drives = self._drives(features, steps)
        drives += [drives[-1]] * extra_steps
        dt = self.config.horizon / steps
        state = tuple(torch.zeros_like(d) for d in drives[0])
        images = [torch.tanh(state[-1][:, :3])]
        for drive in drives:
            slope = self.derivative(state, drive)
            state = tuple(u + dt * du for u, du in zip(state, slope, strict=True))
            images.append(torch.tanh(state[-1][:, :3]))
        return torch.stack(images)

    def forward(self, features: Tensor) -> Tensor:
        """Map trajectory features `(osc_steps + 1, batch, 2n)` to images in [-1, 1]."""
        return self.trajectory(features)[-1]


class PixelField(ContinuousField):
    """A single 32x32 sheet of recurrent units."""

    def __init__(self, feature_dim: int, config: ReadoutConfig) -> None:
        super().__init__(feature_dim, config)
        c = config.channels
        # Un-0 arranges phases on a 4x4 grid; each site drives its own 8x8 patch
        # of pixels, with separate weights for every pixel in the patch.
        self.wiring = nn.ConvTranspose2d(self.in_channels, c, PATCH, stride=PATCH)
        nn.init.normal_(self.wiring.weight, std=1 / math.sqrt(self.in_channels))
        nn.init.zeros_(self.wiring.bias)
        self.log_tau = nn.Parameter(torch.zeros(c, 1, 1))
        self.coupling = self._build_coupling()

    def _build_coupling(self) -> nn.Module | None:
        cfg, c = self.config, self.config.channels
        if cfg.coupling == "none":
            return None
        if cfg.coupling == "deep":
            hidden = cfg.hidden_channels
            return nn.Sequential(_lateral(c, hidden), nn.Tanh(), _lateral(hidden, c))
        return _lateral(c, c).requires_grad_(cfg.coupling != "frozen")

    def wire(self, features: Tensor) -> State:
        """Project the 4x4 grid onto the pixels."""
        return (self.wiring(features),)

    def derivative(self, state: State, drive: State) -> State:
        """Return du/dt of the sheet."""
        (u,), (total,) = state, drive
        if self.coupling is not None:
            total = total + self.coupling(torch.tanh(u))
        return ((total - u) * torch.exp(-self.log_tau),)

    def macs(self, oscillator_steps: int) -> int:
        """Multiply-accumulates per image for wiring and coupling."""
        wiring = self.wiring.weight.numel() * LATENT_SIZE**2
        total = self._wiring_evaluations(oscillator_steps) * wiring
        if self.coupling is not None:
            weights = sum(p.numel() for p in self.coupling.parameters())
            total += self.config.steps * weights * IMAGE_SIZE**2
        return total


class MultiscaleField(ContinuousField):
    """Four sheets, from 4x4 to 32x32, that all evolve at the same time.

    The oscillators drive the coarsest sheet; each sheet drives the next finer
    one through local, linear wiring of its activity.
    """

    WIDTHS = (64, 48, 32, 16)

    def __init__(self, feature_dim: int, config: ReadoutConfig) -> None:
        super().__init__(feature_dim, config)
        widths = self.WIDTHS
        self.wiring = _init_unit_gain(nn.Conv2d(self.in_channels, widths[0], 1, bias=False))
        self.lateral = nn.ModuleList(_lateral(c, c) for c in widths)
        self.upward = nn.ModuleList(
            nn.ConvTranspose2d(a, b, 4, stride=2, padding=1, bias=False)
            for a, b in pairwise(widths)
        )
        for up in self.upward:
            # Each target unit receives input from a 2x2 block of source sites.
            nn.init.normal_(up.weight, std=1 / math.sqrt(4 * up.in_channels))
        self.bias = nn.ParameterList(torch.zeros(c, 1, 1) for c in widths)
        self.log_tau = nn.ParameterList(torch.zeros(c, 1, 1) for c in widths)

    def wire(self, features: Tensor) -> State:
        """Drive the coarsest sheet; finer sheets receive no direct input."""
        coarse = self.wiring(features)
        batch, size = len(features), LATENT_SIZE
        finer = (
            coarse.new_zeros(batch, c, size * 2**i, size * 2**i)
            for i, c in enumerate(self.WIDTHS[1:], start=1)
        )
        return (coarse, *finer)

    def derivative(self, state: State, drive: State) -> State:
        """Return du/dt of every sheet, all computed from the same instant."""
        rates = [torch.tanh(u) for u in state]
        slopes = []
        for i, u in enumerate(state):
            total = drive[i] + self.bias[i] + self.lateral[i](rates[i])
            if i > 0:
                total = total + self.upward[i - 1](rates[i - 1])
            slopes.append((total - u) * torch.exp(-self.log_tau[i]))
        return tuple(slopes)

    def macs(self, oscillator_steps: int) -> int:
        """Multiply-accumulates per image for wiring and coupling."""
        sites = [(LATENT_SIZE * 2**i) ** 2 for i in range(len(self.WIDTHS))]
        wiring = self.wiring.weight.numel() * sites[0]
        per_step = sum(m.weight.numel() * n for m, n in zip(self.lateral, sites, strict=True))
        per_step += sum(m.weight.numel() * n for m, n in zip(self.upward, sites, strict=False))
        return self._wiring_evaluations(oscillator_steps) * wiring + self.config.steps * per_step


class ConvReadout(nn.Module):
    """Un-0's decoder architecture, trained from scratch like the other readouts."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.decoder = ConvDecoder(feature_dim)

    def forward(self, features: Tensor) -> Tensor:
        """Decode the final phases only."""
        return self.decoder(features[-1])

    def macs(self, oscillator_steps: int) -> int:
        """Multiply-accumulates per image."""
        del oscillator_steps  # independent of the dynamics
        return self.decoder.macs()


class Generator(nn.Module):
    """Oscillators plus a new readout, trained together."""

    def __init__(self, dynamics: KuramotoDynamics, config: ReadoutConfig) -> None:
        super().__init__()
        self.dynamics = dynamics
        self.readout = build_readout(2 * dynamics.n, config)

    @property
    def state_dim(self) -> int:
        """Total number of oscillators, including the conditioning ones."""
        return self.dynamics.n + self.dynamics.n_cond

    def features(self, initial: Tensor, class_id: Tensor, keep: Tensor | None = None) -> Tensor:
        """Return phase features along the trajectory, `(steps + 1, batch, 2n)`."""
        return phase_features(self.dynamics(initial, class_id, keep))

    def forward(self, initial: Tensor, class_id: Tensor, keep: Tensor | None = None) -> Tensor:
        """Generate images `(batch, 3, 32, 32)` in [-1, 1]."""
        return self.readout(self.features(initial, class_id, keep))


def build_readout(feature_dim: int, config: ReadoutConfig) -> ContinuousField | ConvReadout:
    """Construct the readout described by `config`."""
    if config.kind == "conv_decoder":
        return ConvReadout(feature_dim)
    if config.kind == "multiscale_field":
        return MultiscaleField(feature_dim, config)
    return PixelField(feature_dim, config)
