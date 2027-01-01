"""Train generators on CIFAR-10 with Un-0's drifting loss.

The readout starts from scratch and the oscillators from Un-0's released weights;
both are trained. No output of Un-0 is ever used as a target.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from tqdm import tqdm

from kuramoto_neural_ode.config import RunConfig, load_experiment, make_run, pilot_runs
from kuramoto_neural_ode.data import (
    VAL_SEED,
    RealImages,
    evaluation_batches,
    sample_phases,
    step_rng,
)
from kuramoto_neural_ode.dino import DinoFeatures
from kuramoto_neural_ode.fid import to_uint8
from kuramoto_neural_ode.generator import NUM_CLASSES, Un0Generator
from kuramoto_neural_ode.losses import drift_loss, energy_distance, fit_linear_classifier, with_bias
from kuramoto_neural_ode.readout import Generator
from kuramoto_neural_ode.runtime import provenance, resolve_device

VAL_GENERATED = 100  # per class
VAL_REAL = 500  # per class, from the CIFAR-10 test split
CLASSIFIER_REAL = 1000  # per class, from the CIFAR-10 training split
SAMPLES_SHOWN = 8  # per class, in the picture saved with every checkpoint
WARMUP = 0.1
GRAD_CLIP = 1.0
STAGES = ("pilot", "semifinal", "final")


class Validator:
    """Compares generated images with held-out photos.

    The energy distance alone can look good for images that are photo-like but show
    the wrong class. `class_accuracy` therefore reports how often a linear classifier,
    fitted to DINOv2 features of training photos, recognises the requested class.
    """

    def __init__(self, held_out: RealImages, dino: DinoFeatures, train: RealImages) -> None:
        self.dino, self.device = dino, held_out.device
        self.real = [held_out.select(pool[:VAL_REAL])[1] for pool in held_out.by_class]
        index = torch.cat([pool[:CLASSIFIER_REAL] for pool in train.by_class])
        # The last view is the class token of the last layer. The fit runs in double
        # precision on the CPU, because MPS has no float64.
        tokens = torch.from_numpy(train.features[index.numpy(), -1].astype("float64"))
        weights = fit_linear_classifier(tokens, train.labels[index], NUM_CLASSES)
        self.classifier = weights.float().to(self.device)

    def __call__(self, generate: Callable, state_dim: int, seed: int = VAL_SEED) -> float:
        """Return the energy distance; zero means indistinguishable to DINOv2."""
        return self.measure(generate, state_dim, seed)["distance"]

    @torch.no_grad()
    def measure(self, generate: Callable, state_dim: int, seed: int = VAL_SEED) -> dict[str, float]:
        """Return the distance and class accuracy of `generate(phases, labels)`."""
        features, labels = [], []
        for phases, y in evaluation_batches(VAL_GENERATED * NUM_CLASSES, 250, state_dim, seed):
            images = generate(phases.to(self.device), y.to(self.device))
            features.append(self.dino.extract(images))
            labels.append(y)
        stacked, y = torch.cat(features, dim=1), torch.cat(labels).to(self.device)
        distances = [energy_distance(stacked[:, y == c], self.real[c]) for c in range(NUM_CLASSES)]
        guesses = (with_bias(stacked[-1]) @ self.classifier).argmax(1)
        return {
            "distance": torch.stack(distances).mean().item(),
            "class_accuracy": (guesses == y).float().mean().item(),
        }


@torch.no_grad()
def save_samples(model: Generator, path: Path, device: torch.device) -> None:
    """Save a picture with one row per class, from the validation stream."""
    count = NUM_CLASSES * SAMPLES_SHOWN
    phases, labels = next(evaluation_batches(count, count, model.state_dim, VAL_SEED))
    images = to_uint8(model(phases.to(device), labels.to(device))).cpu()
    # Labels cycle through the classes, so the first axis is the sample.
    grid = images.unflatten(0, (SAMPLES_SHOWN, NUM_CLASSES)).permute(1, 3, 0, 4, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid.flatten(2, 3).flatten(0, 1).numpy()).save(path)


def learning_rate_factor(step: int, total: int) -> float:
    """Linear warm-up over the first tenth, then linear decay to zero."""
    warmup = max(1, round(WARMUP * total))
    return (step + 1) / warmup if step < warmup else (total - step) / (total - warmup)


def training_step(
    model: Generator, run: RunConfig, step: int, real: RealImages, dino: DinoFeatures
) -> dict[str, Tensor]:
    """Accumulate the gradient of one batch and return its metrics."""
    cfg, device = run.train, real.device
    rng = step_rng(run.seed, step)
    classes = torch.randperm(NUM_CLASSES, generator=rng)[: cfg.classes_per_step].tolist()
    labels = torch.tensor(classes).repeat_interleave(cfg.generated)
    phases = sample_phases(len(labels), model.state_dim, rng)
    keep = torch.rand(len(labels), generator=rng) >= cfg.class_dropout
    images = model(phases.to(device), labels.to(device), keep.to(device))

    # The loss is differentiated in three stages (features, images, weights) so that
    # DINOv2's activations never have to be stored for the whole batch.
    pixels = images.detach().requires_grad_()
    features = dino.extract(pixels).requires_grad_()
    loss, distance = 0.0, 0.0
    for i, label in enumerate(classes):
        mine = slice(i * cfg.generated, (i + 1) * cfg.generated)
        photos, photo_features = real.select(real.draw(label, cfg.real, rng))
        others, other_features = real.select(real.draw_other(label, cfg.other, rng))
        feature_loss = drift_loss(features[:, mine], photo_features, other_features)
        pixel_loss = drift_loss(
            pixels[mine].flatten(1)[None], photos.flatten(1)[None], others.flatten(1)[None]
        )
        loss = loss + (feature_loss + cfg.pixel_weight * pixel_loss) / len(classes)
        distance = distance + energy_distance(features[:, mine], photo_features) / len(classes)
    loss.backward()
    images.backward(pixels.grad + dino.pull_back(pixels, features.grad))
    return {"loss": loss.detach(), "distance": distance}


def train(
    run: RunConfig,
    model: Generator,
    real: RealImages,
    validate: Validator,
    dino: DinoFeatures,
    checkpoint: Path,
) -> dict:
    """Train one model, resuming from `checkpoint` if it exists; return its record."""
    cfg, device = run.train, real.device
    # AdamW shrinks weights by lr * weight_decay per step. Dividing by the peak rate makes
    # the shrinkage independent of it, like Un-0's DecoupledAdamW.
    optimizer = torch.optim.AdamW(
        [
            {"params": model.readout.parameters(), "lr": cfg.lr},
            {"params": model.dynamics.parameters(), "lr": cfg.lr * cfg.oscillator_lr_scale},
        ],
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay / cfg.lr,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, cfg.steps)
    )
    start, seconds = 0, 0.0
    curves: dict[str, list] = {"train": [], "val": []}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] == run.to_dict():
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start, seconds, curves = state["step"], state["seconds"], state["curves"]
    if start == 0:
        curves["val"].append({"step": 0, **validate.measure(model, model.state_dim)})

    clock, pending = time.perf_counter(), defaultdict(list)
    bar = tqdm(
        range(start, cfg.steps), initial=start, total=cfg.steps, desc=run.name, mininterval=30
    )
    for step in bar:
        metrics = training_step(model, run, step, real, dino)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        for key, value in metrics.items():
            pending[key].append(value)
        done = step + 1
        if done % cfg.log_every == 0:
            means = {k: torch.stack(v).mean().item() for k, v in pending.items()}
            if not math.isfinite(means["loss"]):
                raise FloatingPointError(f"{run.name} diverged by step {done}")
            curves["train"].append({"step": done, **means})
            pending.clear()
        if done % cfg.val_every == 0 or done == cfg.steps:
            curves["val"].append({"step": done, **validate.measure(model, model.state_dim)})
            save_samples(
                model, checkpoint.parent / "samples" / f"{run.name}-{done:05d}.png", device
            )
            now = time.perf_counter()
            seconds, clock = seconds + now - clock, now
            state = {
                "config": run.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": done,
                "seconds": seconds,
                "curves": curves,
            }
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            partial = checkpoint.with_suffix(".part")
            torch.save(state, partial)
            partial.replace(checkpoint)
    return {
        "name": run.name,
        "config": run.to_dict(),
        "readout_params": sum(p.numel() for p in model.readout.parameters()),
        "readout_macs": model.readout.macs(model.dynamics.steps),
        "val_distance": curves["val"][-1]["distance"],
        "val_class_accuracy": curves["val"][-1].get("class_accuracy"),
        "seconds": round(seconds),
        "environment": provenance(device),
        "curves": curves,
    }


def load_records(results: Path, stage: str) -> list[dict]:
    """Read the finished runs of a stage."""
    return [json.loads(p.read_text()) for p in sorted((results / "runs").glob(f"{stage}-*.json"))]


def best(records: list[dict], *, continuous: bool) -> dict:
    """Return the lowest validation distance among Neural ODEs, or among conv decoders."""
    group = [r for r in records if RunConfig.from_dict(r["config"]).is_continuous == continuous]
    return min(group, key=lambda r: r["val_distance"])


def finished(runs: list[RunConfig], results: Path, stage: str) -> list[dict]:
    """Return the records of all `runs`, or exit if any is missing."""
    names = {run.name for run in runs}
    records = [r for r in load_records(results, stage) if r["name"] in names]
    if len(records) < len(names):
        raise SystemExit(f"The {stage} is incomplete; run `--stage {stage}` first.")
    return records


def promote(experiment: dict, stage: str, records: list[dict]) -> list[RunConfig]:
    """Enter the variants and learning rates of `records` into another stage."""
    configs = [r["config"] for r in records]
    return [make_run(experiment, stage, c["variant"], c["train"]["lr"]) for c in configs]


def semifinal_runs(experiment: dict, results: Path) -> list[RunConfig]:
    """Promote the best Neural ODE variants of the pilot, and the best conv decoder."""
    records = finished(pilot_runs(experiment), results, "pilot")
    variants: dict[str, dict] = {}
    for record in sorted(records, key=lambda r: r["val_distance"]):
        if RunConfig.from_dict(record["config"]).is_continuous:
            variants.setdefault(record["config"]["variant"], record)
    winners = list(variants.values())[: experiment["semifinalists"]]
    return promote(experiment, "semifinal", [*winners, best(records, continuous=False)])


def final_runs(experiment: dict, results: Path) -> list[RunConfig]:
    """Promote the best Neural ODE and the conv decoder of the semifinal."""
    records = finished(semifinal_runs(experiment, results), results, "semifinal")
    winners = [best(records, continuous=flag) for flag in (True, False)]
    return promote(experiment, "final", winners)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--steps", type=int, help="override, e.g. for a smoke test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    experiment = load_experiment(args.config)
    if args.steps:
        experiment["steps"] = dict.fromkeys(experiment["steps"], args.steps)
    if args.stage == "pilot":
        runs = pilot_runs(experiment)
    else:
        select = semifinal_runs if args.stage == "semifinal" else final_runs
        runs = select(experiment, args.results)

    device = resolve_device(args.device)
    dino = DinoFeatures().to(device)
    real = RealImages("train", dino, device)
    validate = Validator(RealImages("test", dino, device), dino, real)
    for run in runs:
        log = args.results / "runs" / f"{run.name}.json"
        if log.exists() and json.loads(log.read_text())["config"] == run.to_dict():
            print(f"{run.name}: already trained, skipping", flush=True)
            continue
        # Build on the CPU so that the initial weights do not depend on the device.
        torch.manual_seed(run.seed)
        model = Generator(Un0Generator.from_pretrained().dynamics, run.readout).to(device)
        record = train(run, model, real, validate, dino, args.checkpoints / f"{run.name}.pt")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(record, indent=1) + "\n")
        minutes = record["seconds"] / 60
        print(f"{run.name}: val {record['val_distance']:.4f} in {minutes:.0f} min", flush=True)


if __name__ == "__main__":
    main()
