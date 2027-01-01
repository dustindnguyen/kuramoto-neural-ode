"""Experiment configuration, loaded from YAML and validated on construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

ReadoutKind = Literal["conv_decoder", "pixel_field", "multiscale_field"]
Coupling = Literal["none", "frozen", "trained", "deep"]
Drive = Literal["final", "concurrent"]


def _check_choice(name: str, value: str, choices: Any) -> None:
    if value not in get_args(choices):
        raise ValueError(f"{name} must be one of {get_args(choices)}, got {value!r}")


@dataclass(frozen=True)
class ReadoutConfig:
    """Which model turns oscillator phases into an image.

    The fields below `kind` do not apply to `conv_decoder`; `channels`, `coupling`
    and `hidden_channels` apply to `pixel_field` only.

    Attributes:
        channels: Units per pixel; the first three are the RGB output.
        steps: Explicit Euler steps used to integrate the field.
        horizon: Integration time, in units of the initial time constant. Because the
            time constants are learned, this sets where T/tau starts, not a limit on it.
        coupling: Lateral coupling between units: absent, fixed at its random
            initialisation, trained, or replaced by a two-layer conv net.
        drive: Whether the field sees only the final phases, or evolves at the
            same time as the oscillators.
        hidden_channels: Width of the inner layer when `coupling` is `deep`.
    """

    kind: ReadoutKind
    channels: int = 16
    steps: int = 20
    horizon: float = 4.0
    coupling: Coupling = "trained"
    drive: Drive = "final"
    hidden_channels: int = 32

    def __post_init__(self) -> None:
        _check_choice("kind", self.kind, ReadoutKind)
        _check_choice("coupling", self.coupling, Coupling)
        _check_choice("drive", self.drive, Drive)
        if self.channels < 3:
            raise ValueError(f"channels must be >= 3 to hold RGB, got {self.channels}")
        if self.steps < 1 or self.horizon <= 0:
            raise ValueError("steps must be >= 1 and horizon must be > 0")


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings, identical for every model apart from `lr` and `steps`.

    Attributes:
        lr: Peak learning rate of the readout, which starts from scratch.
        oscillator_lr_scale: The pretrained oscillators learn at `lr` times this.
        steps: Number of optimiser steps.
        classes_per_step: Classes in a batch.
        generated: Generated images per class.
        real: Real images per class that attract the generated ones.
        gamma: Weight of real images of other classes among the repelling samples.
        weight_decay: Fraction by which the readout's weights shrink per step at the peak
            learning rate; it follows the schedule and `oscillator_lr_scale`.
        class_dropout: Probability that a generated image gets no class drive.
        pixel_weight: Weight of the loss on raw pixels; DINOv2 features have weight 1.
        log_every: Training metrics are averaged over this many steps.
        val_every: Steps between validations (and checkpoints).
    """

    lr: float
    oscillator_lr_scale: float
    steps: int
    classes_per_step: int
    generated: int
    real: int
    gamma: float
    weight_decay: float
    class_dropout: float
    pixel_weight: float
    log_every: int
    val_every: int

    @property
    def other(self) -> int:
        """Real images of other classes per class, from Un-0's mixture weights."""
        return round(self.generated * self.gamma / (1 - self.gamma))


@dataclass(frozen=True)
class RunConfig:
    """One training run."""

    stage: str
    variant: str
    seed: int
    readout: ReadoutConfig
    train: TrainConfig

    @property
    def name(self) -> str:
        """Unique, file-system-safe identifier."""
        return f"{self.stage}-{self.variant}-lr{self.train.lr:g}"

    @property
    def is_continuous(self) -> bool:
        """Whether the readout is a Neural ODE."""
        return self.readout.kind != "conv_decoder"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunConfig:
        """Inverse of `to_dict`; unknown keys raise `TypeError`."""
        nested = {"readout": ReadoutConfig(**raw["readout"]), "train": TrainConfig(**raw["train"])}
        return cls(**(raw | nested))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable copy."""
        return asdict(self)


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Read the experiment file."""
    return yaml.safe_load(Path(path).read_text())


def make_run(experiment: dict[str, Any], stage: str, variant: str, lr: float) -> RunConfig:
    """Build one run of a stage."""
    return RunConfig(
        stage=stage,
        variant=variant,
        seed=experiment["seed"],
        readout=ReadoutConfig(**experiment["variants"][variant]),
        train=TrainConfig(lr=lr, steps=experiment["steps"][stage], **experiment["train"]),
    )


def pilot_runs(experiment: dict[str, Any]) -> list[RunConfig]:
    """Return every variant at every learning rate."""
    return [
        make_run(experiment, "pilot", variant, lr)
        for variant in experiment["variants"]
        for lr in experiment["learning_rates"]
    ]
