"""CIFAR-10, cached DINOv2 features of it, and seeded oscillator phases."""

from __future__ import annotations

import math
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from kuramoto_neural_ode.dino import NUM_VIEWS, VIEW_DIM, DinoFeatures
from kuramoto_neural_ode.download import cache_dir, fetch
from kuramoto_neural_ode.generator import NUM_CLASSES

_CIFAR10 = (
    "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
)
_FILES = {
    "train": [f"data_batch_{i}.bin" for i in range(1, 6)],
    "test": ["test_batch.bin"],
}

# Disjoint streams of starting phases: validation picks the best model, test reports it.
TEST_SEED = 0
VAL_SEED = 1
TRAIN_SEED_OFFSET = 1_000


def load_cifar10(split: str) -> tuple[Tensor, Tensor]:
    """Return 8-bit images `(n, 3, 32, 32)` and labels `(n,)`."""
    records = []
    with tarfile.open(fetch(*_CIFAR10)) as archive:
        for name in _FILES[split]:
            handle = archive.extractfile(f"cifar-10-batches-bin/{name}")
            assert handle is not None
            records.append(np.frombuffer(handle.read(), np.uint8).reshape(-1, 3073))
    data = np.concatenate(records)
    images = torch.from_numpy(data[:, 1:].reshape(-1, 3, 32, 32).copy())
    return images, torch.from_numpy(data[:, 0].astype(np.int64))


def to_float(images: Tensor) -> Tensor:
    """Convert 8-bit images to [-1, 1]."""
    return images.float() / 127.5 - 1


class RealImages:
    """A CIFAR-10 split with precomputed DINOv2 features (about 2.6 GB for train)."""

    def __init__(self, split: str, dino: DinoFeatures, device: torch.device) -> None:
        self.images, self.labels = load_cifar10(split)
        self.device = device
        self.by_class = [torch.where(self.labels == c)[0] for c in range(NUM_CLASSES)]
        path = cache_dir() / f"cifar10_{split}_dinov2_vits14.f16"
        self.shape = (len(self.images), NUM_VIEWS, VIEW_DIM)
        if not path.exists():
            self._build(path, dino)
        self.features = np.memmap(path, np.float16, mode="r", shape=self.shape)

    def _build(self, path: Path, dino: DinoFeatures) -> None:
        partial = path.with_name(path.name + ".part")
        bank = np.memmap(partial, np.float16, mode="w+", shape=self.shape)
        for i in tqdm(range(0, len(self.images), 256), desc=f"features of {path.stem}"):
            batch = to_float(self.images[i : i + 256]).to(self.device)
            bank[i : i + 256] = dino.extract(batch).transpose(0, 1).half().cpu().numpy()
        bank.flush()
        partial.replace(path)

    def select(self, index: Tensor) -> tuple[Tensor, Tensor]:
        """Return images `(k, 3, 32, 32)` in [-1, 1] and features `(views, k, dim)`."""
        order = index.numpy()
        features = torch.from_numpy(self.features[order].astype(np.float32)).transpose(0, 1)
        return to_float(self.images[index]).to(self.device), features.to(self.device)

    def draw(self, label: int, count: int, rng: torch.Generator) -> Tensor:
        """Return `count` distinct indices of one class."""
        pool = self.by_class[label]
        return pool[torch.randperm(len(pool), generator=rng)[:count]]

    def draw_other(self, label: int, count: int, rng: torch.Generator) -> Tensor:
        """Return `count` indices from any class but `label`."""
        pool = torch.where(self.labels != label)[0]
        return pool[torch.randint(len(pool), (count,), generator=rng)]


def sample_phases(batch: int, dim: int, rng: torch.Generator) -> Tensor:
    """Draw phases uniformly from [-pi, pi), on the CPU so every device sees the same."""
    return torch.rand(batch, dim, generator=rng) * 2 * math.pi - math.pi


def step_rng(seed: int, step: int) -> torch.Generator:
    """Return the random stream of one training step, so that runs can resume exactly."""
    return torch.Generator().manual_seed((TRAIN_SEED_OFFSET + seed) * 10_000_000 + step)


def evaluation_batches(
    num_samples: int, batch_size: int, dim: int, seed: int = TEST_SEED
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield a fixed, class-balanced set of phases and labels."""
    rng = torch.Generator().manual_seed(seed)
    labels = torch.arange(num_samples) % NUM_CLASSES
    for chunk in labels.split(batch_size):
        yield sample_phases(len(chunk), dim, rng), chunk
