"""Fréchet Inception Distance against the CIFAR-10 training set.

Follows the "clean-fid" protocol (Parmar et al., CVPR 2022): 8-bit images,
antialiased bicubic resize, the original Inception weights, and the published
reference statistics. Implemented here because the `clean-fid` package relies on
SciPy and Pillow arguments that current releases deprecate or remove.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torch import Tensor

from kuramoto_neural_ode.download import fetch

FEATURE_DIM = 2048
_INCEPTION = (
    "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt",
    "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4",
)
_CIFAR10_STATS = (
    "https://www.cs.cmu.edu/~clean-fid/stats/cifar10_clean_train_32.npz",
    "a7b9763a8316c2b03997d92ee9c3900588b563326521fba05373f16e179b0fb9",
)


def frechet_distance(mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray) -> float:
    """Return the squared Fréchet distance between two Gaussians.

    Uses `tr sqrt(C1 C2) = sum sqrt(eig(C1^½ C2 C1^½))`, which needs only
    symmetric eigendecompositions and so stays real and stable.
    """
    values, vectors = linalg.eigh(cov1)
    root = (vectors * np.sqrt(values.clip(min=0))) @ vectors.T
    cross = linalg.eigvalsh(root @ cov2 @ root)
    trace_sqrt = np.sqrt(cross.clip(min=0)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(cov1) + np.trace(cov2) - 2 * trace_sqrt)


def to_uint8(images: Tensor) -> Tensor:
    """Quantise images in [-1, 1] to 8 bits, as saving them to disk would."""
    return ((images + 1) * 127.5 + 0.5).clamp(0, 255).to(torch.uint8)


class FIDAccumulator:
    """Streams images through Inception, keeping only running moments."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        network = torch.jit.load(str(fetch(*_INCEPTION)), map_location="cpu").eval()
        self.layers = network.layers.to(device)
        self.count = 0
        self.total = np.zeros(FEATURE_DIM)
        self.outer = np.zeros((FEATURE_DIM, FEATURE_DIM))

    @torch.no_grad()
    def update(self, images: Tensor) -> None:
        """Add a batch of images `(batch, 3, h, w)` in [-1, 1]."""
        pixels = to_uint8(images).float().cpu()
        # On the CPU because antialiased bicubic is not available on every backend.
        resized = F.interpolate(
            pixels, size=(299, 299), mode="bicubic", antialias=True, align_corners=False
        ).clamp(0, 255)
        features = self.layers((resized.to(self.device) - 128) / 128)
        array = features.reshape(len(images), FEATURE_DIM).cpu().numpy().astype(np.float64)
        self.count += len(array)
        self.total += array.sum(axis=0)
        self.outer += array.T @ array

    def compute(self) -> float:
        """Return the FID of everything added so far."""
        if self.count < 2:
            raise ValueError("FID needs at least two images")
        mean = self.total / self.count
        cov = (self.outer - self.count * np.outer(mean, mean)) / (self.count - 1)
        reference = np.load(fetch(*_CIFAR10_STATS))
        return frechet_distance(mean, cov, reference["mu"], reference["sigma"])
