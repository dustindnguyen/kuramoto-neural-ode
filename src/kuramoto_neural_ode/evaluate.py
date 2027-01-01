"""Score the final models, and record how their images form.

Models are selected by validation distance; everything reported here uses a
separate test stream of starting phases.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from kuramoto_neural_ode.config import RunConfig
from kuramoto_neural_ode.data import TEST_SEED, VAL_SEED, RealImages, evaluation_batches
from kuramoto_neural_ode.dino import DinoFeatures
from kuramoto_neural_ode.fid import FIDAccumulator, to_uint8
from kuramoto_neural_ode.generator import (
    IMAGE_SIZE,
    LATENT_SIZE,
    NUM_CLASSES,
    Un0Generator,
    phase_features,
)
from kuramoto_neural_ode.readout import ContinuousField, Generator
from kuramoto_neural_ode.runtime import provenance, resolve_device
from kuramoto_neural_ode.train import SAMPLES_SHOWN, Validator, best, load_records

REFINEMENTS = (1, 2, 4, 8)
# Fixed before any results were seen; the first test sample of each class is shown.
SHOWCASE_CLASSES = {1: "automobile", 7: "horse", 8: "ship"}
# Chosen by eye among the 8 validation samples per class that training saves, to show the
# idea rather than typical quality. Name -> (class, sample); figures label them as picked.
PICKED = {
    "car": (1, 4),
    "bird": (2, 2),
    "cat": (3, 5),
    "frog": (6, 3),
    "horse": (7, 4),
    "ship": (8, 4),
    "truck": (9, 3),
}


def load_model(record: dict, checkpoints: Path, device: torch.device) -> Generator:
    """Rebuild a trained generator from its record and checkpoint."""
    run = RunConfig.from_dict(record["config"])
    state = torch.load(checkpoints / f"{run.name}.pt", map_location="cpu", weights_only=True)
    if state["config"] != record["config"] or state["step"] != run.train.steps:
        raise RuntimeError(f"Checkpoint of {run.name} does not match its record; retrain it.")
    model = Generator(Un0Generator().dynamics, run.readout)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.no_grad()
def fid_score(generate, state_dim: int, samples: int, batch: int, device: torch.device) -> float:
    """Return the FID of `generate(phases, labels)` against the CIFAR-10 training set."""
    fid = FIDAccumulator(device)
    batches = evaluation_batches(samples, batch, state_dim)
    for phases, labels in tqdm(batches, total=-(-samples // batch), mininterval=30):
        fid.update(generate(phases.to(device), labels.to(device)))
    return fid.compute()


def step_size_check(model: Generator, validate: Validator) -> list[dict[str, float]]:
    """Measure quality with progressively finer Euler steps over the same total time."""
    field = model.readout
    assert isinstance(field, ContinuousField)

    def refined(factor: int):
        return lambda x, y: field.trajectory(model.features(x, y), refine=factor)[-1]

    return [
        {
            "steps": factor * field.config.steps,
            "distance": validate(refined(factor), model.state_dim, TEST_SEED),
        }
        for factor in REFINEMENTS
    ]


def with_original_oscillators(model: Generator, un0: Un0Generator) -> Callable:
    """Return a generator that feeds Un-0's released oscillators to a trained readout.

    Training fine-tunes the oscillators together with the readout. This shows whether the
    readout also works on the phases exactly as Un-0 produces them.
    """
    return lambda phases, labels: model.readout(un0.features(phases, labels))


def phase_map(phases: Tensor) -> Tensor:
    """Lay out phases `(..., n)` as a square picture.

    Each site of the 4x4 grid that the decoders read becomes a block holding the
    oscillators assigned to it.
    """
    block = round((phases.shape[-1] / LATENT_SIZE**2) ** 0.5)
    grid = phases.unflatten(-1, (block, block, LATENT_SIZE, LATENT_SIZE))
    return grid.movedim((-2, -1), (-4, -2)).flatten(-2).flatten(-3, -2)


def phase_map_index() -> np.ndarray:
    """Return, for each oscillator, its cell in `phase_map`'s 32x32 picture, row by row."""
    return torch.argsort(phase_map(torch.arange(IMAGE_SIZE**2)).flatten()).numpy()


def _pack(frames: Tensor) -> np.ndarray:
    """Turn `(time, batch, 3, 32, 32)` images into 8-bit, channels-last arrays."""
    return to_uint8(frames).cpu().permute(0, 1, 3, 4, 2).numpy()


def _wrapped_phases(features: Tensor) -> np.ndarray:
    """Recover the relative phases from `[sin, cos]` features, laid out as pictures."""
    sin, cos = features.chunk(2, dim=-1)
    return phase_map(torch.atan2(sin, cos)).cpu().numpy()


@torch.no_grad()
def picked_formation(model: Generator, device: torch.device) -> dict[str, np.ndarray]:
    """Record both integrations for the hand-picked samples.

    `picked_oscillators` holds phases relative to their mean, `(time, sample, oscillator)`,
    without wrapping them to one turn, so that they can be interpolated.
    """
    count = NUM_CLASSES * SAMPLES_SHOWN
    phases, labels = next(evaluation_batches(count, count, model.state_dim, VAL_SEED))
    index = [sample * NUM_CLASSES + label for label, sample in PICKED.values()]
    path = model.dynamics(phases[index].to(device), labels[index].to(device))
    relative = (path - path.mean(dim=-1, keepdim=True)).cpu().numpy()
    settling = _pack(model.readout.trajectory(phase_features(path)))
    return {"picked_oscillators": relative, "picked_settling": settling}


@torch.no_grad()
def image_formation(
    models: dict[str, Un0Generator | Generator], device: torch.device
) -> dict[str, np.ndarray]:
    """Record how the showcase images emerge, from the same starting phases.

    For every model, `<name>_phases` holds its oscillators at each step, in radians
    relative to their mean, and `<name>_images` what its decoder makes of each of
    those states. `ode_settling` is the Neural ODE's own state over its integration,
    given the final phases. Images are `(time, class, 32, 32, 3)`, 8-bit.
    """

    # Labels in the test stream cycle through the classes, so row c has class c.
    state_dim = models["un0"].state_dim
    phases, labels = next(evaluation_batches(NUM_CLASSES, NUM_CLASSES, state_dim))
    chosen = list(SHOWCASE_CLASSES)
    start, y = phases[chosen].to(device), labels[chosen].to(device)
    frames = {}
    for name, model in models.items():
        features = model.features(start, y)
        if isinstance(model, Un0Generator):
            images = [model.decoder(f) for f in features]
        else:
            images = [model.readout(features[: k + 1]) for k in range(len(features))]
        frames[f"{name}_phases"] = _wrapped_phases(features)
        frames[f"{name}_images"] = _pack(torch.stack(images))
        if name == "ode":
            frames["ode_settling"] = _pack(model.readout.trajectory(features))
    return frames


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    device = resolve_device(args.device)
    records = load_records(args.results, "final")
    if not records:
        raise SystemExit("No final runs found; run `make train` first.")
    chosen = {
        "ode": best(records, continuous=True),
        "conv": best(records, continuous=False),
    }
    un0 = Un0Generator.from_pretrained().to(device)
    models = {"un0": un0} | {k: load_model(r, args.checkpoints, device) for k, r in chosen.items()}

    dino = DinoFeatures().to(device)
    validate = Validator(RealImages("test", dino, device), dino, RealImages("train", dino, device))
    rows = {}
    for name, model in models.items():
        readout = model.decoder if name == "un0" else model.readout
        steps = model.dynamics.steps
        rows[name] = {
            "fid": fid_score(model, model.state_dim, args.num_samples, args.batch_size, device),
            **validate.measure(model, model.state_dim, TEST_SEED),
            "readout_params": sum(p.numel() for p in readout.parameters()),
            "readout_macs": readout.macs() if name == "un0" else readout.macs(steps),
            "run": chosen[name]["name"] if name in chosen else None,
        }
        print(f"{name}: FID {rows[name]['fid']:.2f}, distance {rows[name]['distance']:.4f}")
    summary = {
        "num_samples": args.num_samples,
        "environment": provenance(device),
        "un0_val_distance": validate(un0, un0.state_dim),
        "models": rows,
        "original_oscillators": {
            name: validate.measure(
                with_original_oscillators(models[name], un0), un0.state_dim, TEST_SEED
            )
            for name in chosen
        },
        "step_size_check": step_size_check(models["ode"], validate),
    }
    (args.results / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    shown = {k: models[k] for k in ("un0", "ode")}
    frames = image_formation(shown, device) | picked_formation(models["ode"], device)
    np.savez_compressed(args.results / "formation.npz", **frames)


if __name__ == "__main__":
    main()
