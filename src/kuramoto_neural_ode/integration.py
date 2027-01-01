"""How the trained Neural ODE decoder reacts to the way it is integrated.

It was trained with 20 explicit Euler steps. Here the same weights are integrated with
other step sizes, other methods and for other lengths of time. Nothing is retrained.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import Tensor

from kuramoto_neural_ode.data import TEST_SEED, RealImages, evaluation_batches
from kuramoto_neural_ode.dino import DinoFeatures
from kuramoto_neural_ode.evaluate import load_model
from kuramoto_neural_ode.readout import ContinuousField, State
from kuramoto_neural_ode.runtime import provenance, resolve_device
from kuramoto_neural_ode.train import Validator, best, load_records

# Evaluations of du/dt per step.
STAGES = {"euler": 1, "heun": 2, "rk4": 4}
STEPS = {
    "euler": (5, 7, 10, 14, 20, 40, 80, 160, 320),
    "heun": (5, 7, 10, 20, 40, 80),
    "rk4": (5, 7, 10, 20, 40),
}
DURATIONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
REFERENCE = ("rk4", 160)
SPEED_BATCH = 100


def integrate(
    field: ContinuousField, features: Tensor, method: str, steps: int, duration: float = 1.0
) -> Tensor:
    """Return final images after `steps` steps over `duration` times the trained horizon.

    Only for fields driven by the final phases, whose du/dt does not depend on time.
    """
    if field.config.drive != "final":
        raise ValueError("expected a field driven by the final phases")
    drive = field._drives(features, 1)[0]
    dt = duration * field.config.horizon / steps
    u = tuple(torch.zeros_like(d) for d in drive)

    def slope(state: State) -> State:
        return field.derivative(state, drive)

    def move(state: State, change: State, by: float) -> State:
        return tuple(x + by * dx for x, dx in zip(state, change, strict=True))

    for _ in range(steps):
        k1 = slope(u)
        if method == "euler":
            u = move(u, k1, dt)
        elif method == "heun":
            k2 = slope(move(u, k1, dt))
            u = move(move(u, k1, dt / 2), k2, dt / 2)
        elif method == "rk4":
            k2 = slope(move(u, k1, dt / 2))
            k3 = slope(move(u, k2, dt / 2))
            k4 = slope(move(u, k3, dt))
            for k, weight in ((k1, 1), (k2, 2), (k3, 2), (k4, 1)):
                u = move(u, k, weight * dt / 6)
        else:
            raise ValueError(f"unknown method {method!r}")
    return torch.tanh(u[-1][:, :3])


@torch.no_grad()
def milliseconds_per_image(decode, features: Tensor, repeats: int = 30) -> float:
    """Time `decode(features)` on a batch, after a warm-up."""

    def run(times: int) -> float:
        start = time.perf_counter()
        for _ in range(times):
            decode(features)[0, 0, 0, 0].item()  # reading a value waits for the device
        return time.perf_counter() - start

    run(5)
    return 1000 * run(repeats) / repeats / features.shape[1]


@torch.no_grad()
def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    device = resolve_device(args.device)
    records = load_records(args.results, "final")
    model, conventional = (
        load_model(best(records, continuous=flag), args.checkpoints, device)
        for flag in (True, False)
    )
    field = model.readout
    phases, labels = next(evaluation_batches(SPEED_BATCH, SPEED_BATCH, model.state_dim))
    features = model.features(phases.to(device), labels.to(device))
    exact = integrate(field, features, *REFERENCE)
    dino = DinoFeatures().to(device)
    validate = Validator(RealImages("test", dino, device), dino, RealImages("train", dino, device))

    def measure(method: str, steps: int, duration: float = 1.0) -> dict:
        def generate(x: Tensor, y: Tensor) -> Tensor:
            return integrate(field, model.features(x, y), method, steps, duration)

        row = {"method": method, "steps": steps, "duration": duration}
        row["evaluations"] = steps * STAGES[method]
        row |= validate.measure(generate, model.state_dim, TEST_SEED)
        if duration == 1:
            # Pixels run from -1 to 1, so half the difference is a fraction of their range.
            images = integrate(field, features, method, steps)
            row["error"] = (images - exact).square().mean().sqrt().item() / 2
        print(row, flush=True)
        return row

    trained = field.config.steps
    summary = {
        "environment": provenance(device),
        "trained_steps": trained,
        "steps": [measure(m, n) for m, counts in STEPS.items() for n in counts],
        # The step size stays as in training; only the total time changes.
        "duration": [measure("euler", round(d * trained), d) for d in DURATIONS],
        "milliseconds_per_image": {
            "ode": milliseconds_per_image(field, features),
            "conv": milliseconds_per_image(conventional.readout, features),
        },
    }
    (args.results / "integration.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["milliseconds_per_image"])


if __name__ == "__main__":
    main()
