"""Tests that the feature gradients are right on every device, not just the values."""

import pytest
import torch
import torch.nn.functional as F

from kuramoto_neural_ode.dino import DinoFeatures, pool_patches

needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


def pooled_gradient(device: str) -> torch.Tensor:
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(3, 256, 8, generator=rng).to(device).requires_grad_()
    # Normalising first, as DinoFeatures does, exercises the layout that broke pooling.
    pool_patches(F.normalize(x, dim=2)).backward(torch.randn(3, 16, 8, generator=rng).to(device))
    return x.grad.cpu()


def test_pooling_matches_pytorch():
    x = torch.randn(3, 256, 8, generator=torch.Generator().manual_seed(0))
    expected = F.adaptive_avg_pool2d(x.transpose(1, 2).unflatten(2, (16, 16)), 4)
    torch.testing.assert_close(pool_patches(x), expected.flatten(2).transpose(1, 2))


@needs_mps
def test_pooling_gradient_on_apple_gpu():
    torch.testing.assert_close(pooled_gradient("mps"), pooled_gradient("cpu"))


@needs_mps
@pytest.mark.network
def test_image_gradient_on_apple_gpu():
    rng = torch.Generator().manual_seed(0)
    images = torch.rand(4, 3, 32, 32, generator=rng) * 2 - 1
    grad = torch.randn(68, 4, 384, generator=rng)
    expected = DinoFeatures().pull_back(images, grad)
    actual = DinoFeatures().to("mps").pull_back(images.to("mps"), grad.to("mps")).cpu()
    assert (actual - expected).norm() / expected.norm() < 1e-3
