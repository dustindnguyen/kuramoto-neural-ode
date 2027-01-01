import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kuramoto_neural_ode.dino import PatchProjection, resize_matrix
from kuramoto_neural_ode.losses import drift_loss, drift_target, energy_distance, pairwise_distance


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(0)


def test_pairwise_distance_matches_torch(rng):
    x, y = torch.randn(2, 5, 7, generator=rng), torch.randn(2, 6, 7, generator=rng)
    torch.testing.assert_close(pairwise_distance(x, y), torch.cdist(x, y))


def test_energy_distance_is_unbiased_and_detects_a_shift(rng):
    def sample(shift):
        return torch.randn(50, 64, 8, generator=rng) + shift

    assert energy_distance(sample(0), sample(0)).abs() < 0.01
    assert energy_distance(sample(0), sample(1.0)) > 0.5


def test_drift_points_towards_real_samples(rng):
    generated = torch.randn(1, 32, 4, generator=rng) * 0.1
    real = torch.randn(1, 32, 4, generator=rng) * 0.1 + 3
    moved = drift_target(generated, real, generated[:, :0]).mean((0, 1, 2))
    assert (moved > generated.mean((0, 1))).all()


def test_loss_value_hides_progress_but_energy_distance_does_not(rng):
    real = torch.randn(1, 128, 16, generator=rng)
    near = torch.randn(1, 64, 16, generator=rng) + 0.3
    far = torch.randn(1, 64, 16, generator=rng) + 3
    none = near[:, :0]
    assert drift_loss(far, real, none) < 3 * drift_loss(near, real, none)
    assert energy_distance(far, real) > 10 * energy_distance(near, real)


def test_matrix_resize_matches_antialiased_bicubic(rng):
    x = torch.rand(2, 3, 32, 32, generator=rng)
    expected = F.interpolate(x, (224, 224), mode="bicubic", antialias=True, align_corners=False)
    matrix = resize_matrix(32, 224)
    torch.testing.assert_close(matrix @ x @ matrix.T, expected, atol=1e-5, rtol=0)


def test_patch_projection_matches_the_convolution(rng):
    conv, x = nn.Conv2d(3, 8, 14, 14), torch.rand(2, 3, 56, 56, generator=rng)
    torch.testing.assert_close(PatchProjection(conv)(x), conv(x), atol=1e-5, rtol=1e-5)
