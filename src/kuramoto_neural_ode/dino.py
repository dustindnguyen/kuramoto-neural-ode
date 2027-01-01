"""Frozen DINOv2 features, as used by Un-0's training loss.

Adapted from https://github.com/unconv-ai/Un-0 (MIT, Copyright (c) 2026
Unconventional, Inc.). DINOv2 itself is Apache-2.0 and loaded at a pinned commit.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kuramoto_neural_ode.generator import IMAGE_SIZE

DINO_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_MODEL = "dinov2_vits14"
NUM_VIEWS = 68  # 4 layers x (4x4 pooled patches + class token)
VIEW_DIM = 384
CHUNK = 16  # larger chunks are barely faster and need far more memory


class PatchProjection(nn.Module):
    """DINOv2's patch embedding, written as a matrix product.

    Mathematically identical to the original strided convolution, whose backward
    pass inside the full network is over 100x slower on Apple GPUs.
    """

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        self.patch = conv.kernel_size[0]
        self.register_buffer("weight", conv.weight.detach().flatten(1).clone())
        self.register_buffer("bias", conv.bias.detach().clone())

    def forward(self, x: Tensor) -> Tensor:
        """Map `(batch, 3, h, w)` to `(batch, dim, h / patch, w / patch)`."""
        batch, channels, height, width = x.shape
        p, rows, cols = self.patch, height // self.patch, width // self.patch
        patches = x.reshape(batch, channels, rows, p, cols, p).permute(0, 2, 4, 1, 3, 5)
        tokens = patches.reshape(batch, rows * cols, -1) @ self.weight.T + self.bias
        return tokens.transpose(1, 2).reshape(batch, -1, rows, cols)


def resize_matrix(source: int, target: int) -> Tensor:
    """Return `R` such that `R @ image @ R.T` is an antialiased bicubic resize.

    The resize is linear and separable. As a matrix product it is differentiable
    on every backend, including MPS, which lacks PyTorch's antialiased kernel.
    """
    identity = torch.eye(source)[None, None]
    rows = F.interpolate(
        identity, size=(target, source), mode="bicubic", antialias=True, align_corners=False
    )
    return rows[0, 0]


def pool_patches(patches: Tensor) -> Tensor:
    """Average a square grid of patches `(batch, n, dim)` down to 4x4, `(batch, 16, dim)`.

    Written with reshapes on purpose. On Apple GPUs (PyTorch 2.11), the backward pass of
    `avg_pool2d` and `adaptive_avg_pool2d` is silently wrong for transposed inputs.
    """
    block = round(patches.shape[1] ** 0.5) // 4
    return patches.unflatten(1, (4, block, 4, block)).mean((2, 4)).flatten(1, 2)


class DinoFeatures(nn.Module):
    """Map images in [-1, 1] to `(NUM_VIEWS, batch, VIEW_DIM)` features."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.hub.load(DINO_REPO, DINO_MODEL, trust_repo=True, verbose=False)
        self.backbone.patch_embed.proj = PatchProjection(self.backbone.patch_embed.proj)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("resize", resize_matrix(IMAGE_SIZE, 224))
        self.requires_grad_(False).eval()

    def forward(self, images: Tensor) -> Tensor:
        """Extract every view of a small batch."""
        x = ((images + 1) / 2 - self.mean) / self.std
        x = self.resize @ x @ self.resize.T
        views = []
        for patches, cls in self.backbone.get_intermediate_layers(x, n=4, return_class_token=True):
            pooled = pool_patches(F.normalize(patches, dim=2))
            views += [pooled.transpose(0, 1), F.normalize(cls, dim=1)[None]]
        return torch.cat(views)

    @torch.no_grad()
    def extract(self, images: Tensor) -> Tensor:
        """Extract features in chunks, without gradients."""
        return torch.cat([self(chunk) for chunk in images.split(CHUNK)], dim=1)

    def pull_back(self, images: Tensor, feature_grad: Tensor) -> Tensor:
        """Turn a gradient with respect to the features into one for the images.

        Re-running the network chunk by chunk gives the exact full-batch gradient
        while only ever storing one chunk of activations.
        """
        grads = []
        for chunk, grad in zip(images.split(CHUNK), feature_grad.split(CHUNK, dim=1), strict=True):
            leaf = chunk.detach().requires_grad_()
            self(leaf).backward(grad)
            grads.append(leaf.grad)
        return torch.cat(grads)
