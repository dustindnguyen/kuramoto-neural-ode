"""The training loss, and a distance that measures progress.

`drift_loss` is Un-0's objective, "Generative Modeling via Drifting" (Deng et
al., 2026), adapted from https://github.com/unconv-ai/Un-0 (MIT, Copyright (c)
2026 Unconventional, Inc.). It pulls generated samples towards real ones and
pushes them away from each other. The size of that push is normalised at every
step, so the loss value can rise while the samples improve.

`energy_distance` is what we plot instead. It uses the same features, is zero
only if generated and real features have the same distribution, and is unbiased.
"""

from __future__ import annotations

import torch
from torch import Tensor

TEMPERATURES = (0.02, 0.05, 0.2)
EPS = 1e-12


def pairwise_distance(x: Tensor, y: Tensor) -> Tensor:
    """Euclidean distances between rows, `(..., n, d), (..., m, d) -> (..., n, m)`."""
    xx = x.square().sum(-1, keepdim=True)
    yy = y.square().sum(-1, keepdim=True).transpose(-2, -1)
    return (xx + yy - 2 * x @ y.transpose(-2, -1)).clamp_min(0).sqrt()


@torch.no_grad()
def drift_target(generated: Tensor, real: Tensor, other: Tensor) -> Tensor:
    """Return where each generated feature should move, for every temperature.

    All inputs are `(views, samples, dim)`: generated and real samples of one
    class, and real samples of other classes, which act as extra repulsion.
    """
    n = generated.shape[1]
    negative = torch.cat([generated, other], dim=1)
    to_real = pairwise_distance(generated, real)
    to_negative = pairwise_distance(generated, negative)

    itself = torch.zeros_like(to_negative)
    itself[:, :, :n] = torch.eye(n, device=generated.device)
    pairs = n * (real.shape[1] + negative.shape[1] - 1)
    total = to_real.sum((-2, -1)) + (to_negative * (1 - itself)).sum((-2, -1))
    scale = (total / pairs).clamp_min(EPS).view(-1, 1, 1)
    logits = -torch.cat([to_real / scale, to_negative / scale + 1e6 * itself], dim=-1)
    logits = logits / torch.tensor(TEMPERATURES, device=logits.device).view(-1, 1, 1, 1)
    assignment = (logits.softmax(-1) * logits.softmax(-2)).clamp_min(EPS).sqrt()

    a_real, a_negative = assignment.split([real.shape[1], negative.shape[1]], dim=-1)
    pull = (a_real * a_negative.sum(-1, keepdim=True)) @ real
    push = (a_negative * a_real.sum(-1, keepdim=True)) @ negative
    drift = pull - push
    size = drift.norm(dim=-1).mean(-1).clamp_min(EPS)
    return generated + drift / size[..., None, None]


def drift_loss(generated: Tensor, real: Tensor, other: Tensor) -> Tensor:
    """Un-0's drifting loss for one class; see `drift_target` for the shapes."""
    target = drift_target(generated.detach(), real, other)
    return (generated - target).square().mean((-2, -1)).sum(0).mean()


@torch.no_grad()
def fit_linear_classifier(features: Tensor, labels: Tensor, classes: int) -> Tensor:
    """Fit a ridge classifier; `with_bias(features) @ weights` gives class scores."""
    x = with_bias(features)
    targets = torch.nn.functional.one_hot(labels, classes).to(x.dtype)
    gram = x.T @ x
    ridge = 1e-3 * gram.diagonal().mean() * torch.eye(len(gram), dtype=x.dtype, device=x.device)
    return torch.linalg.solve(gram + ridge, x.T @ targets)


def with_bias(features: Tensor) -> Tensor:
    """Append a constant column to `(n, d)` features."""
    return torch.cat([features, torch.ones_like(features[:, :1])], dim=1)


@torch.no_grad()
def energy_distance(generated: Tensor, real: Tensor) -> Tensor:
    """Unbiased squared energy distance between two sets of features, averaged over views."""

    def within(x: Tensor) -> Tensor:
        n = x.shape[-2]
        distance = pairwise_distance(x, x)
        off_diagonal = 1 - torch.eye(n, device=x.device)
        return (distance * off_diagonal).sum((-2, -1)) / (n * (n - 1))

    between = pairwise_distance(generated, real).mean((-2, -1))
    return (2 * between - within(generated) - within(real)).mean()
