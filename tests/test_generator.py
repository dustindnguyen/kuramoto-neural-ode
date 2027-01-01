import math

import pytest
import torch

from kuramoto_neural_ode.data import evaluation_batches
from kuramoto_neural_ode.generator import (
    ConvDecoder,
    KuramotoDynamics,
    Un0Generator,
    kuramoto_coupling,
    phase_features,
)


@pytest.mark.parametrize("batched", [False, True])
def test_coupling_matches_pairwise_definition(batched):
    theta, sources = torch.randn(3, 5), torch.randn(3, 4)
    K = torch.randn(3, 5, 4) if batched else torch.randn(5, 4)
    difference = sources[:, None, :] - theta[:, :, None]
    expected = (K * difference.sin()).sum(-1)
    torch.testing.assert_close(kuramoto_coupling(theta, sources, K), expected)


def test_dynamics_ignore_self_coupling():
    dynamics = KuramotoDynamics(n=8, n_cond=2, steps=4)
    phases, labels = torch.randn(3, 10), torch.tensor([0, 1, 2])
    before = dynamics(phases, labels)
    dynamics.K.data.fill_diagonal_(100.0)
    torch.testing.assert_close(dynamics(phases, labels), before)


def test_dynamics_commute_with_a_global_rotation():
    dynamics = KuramotoDynamics(n=8, n_cond=2, steps=4).double()
    phases, labels = torch.randn(3, 10).double(), torch.tensor([0, 1, 2])
    rotated = dynamics(phases + 0.7, labels)
    torch.testing.assert_close(rotated, dynamics(phases, labels) + 0.7)
    torch.testing.assert_close(phase_features(rotated), phase_features(dynamics(phases, labels)))


def test_uncoupled_oscillators_advance_at_their_natural_frequency():
    dynamics = KuramotoDynamics(n=4, n_cond=1, steps=5)
    dynamics.K.data.zero_()
    dynamics.K_drive.data.zero_()
    final = dynamics(torch.zeros(1, 5), torch.tensor([0]))[-1]
    torch.testing.assert_close(final, dynamics.omega)


def test_decoder_macs_match_a_hand_count():
    # 128 -> 64 -> 32 -> 32 channels at 8, 16 and 32 pixels, then RGB.
    expected = 9 * (
        (128 * 64 + 64 * 64) * 8**2
        + (64 * 32 + 32 * 32) * 16**2
        + (32 * 32 + 32 * 32) * 32**2
        + 32 * 3 * 32**2
    )
    assert ConvDecoder(2048).macs() == expected


def test_evaluation_set_is_balanced_and_repeatable():
    first = list(evaluation_batches(40, 15, 6))
    second = list(evaluation_batches(40, 15, 6))
    labels = torch.cat([y for _, y in first])
    assert labels.bincount().tolist() == [4] * 10
    for (a, _), (b, _) in zip(first, second, strict=True):
        assert torch.equal(a, b)
        assert a.abs().max() <= math.pi


@pytest.mark.network
def test_pretrained_checkpoint_loads_and_makes_images():
    generator = Un0Generator.from_pretrained()
    phases, labels = next(evaluation_batches(10, 10, generator.state_dim))
    assert generator.features(phases, labels).shape == (11, 10, 2048)
    images = generator(phases, labels)
    assert images.shape == (10, 3, 32, 32)
    assert images.std() > 0.2


def test_class_dropout_removes_the_class_drive():
    torch.manual_seed(0)
    dynamics = KuramotoDynamics(n=6, n_cond=2, steps=4)
    initial = torch.rand(1, 8).expand(2, 8)
    labels = torch.tensor([1, 2])
    driven = dynamics(initial, labels, torch.tensor([True, True]))
    torch.testing.assert_close(driven, dynamics(initial, labels))
    assert not torch.allclose(driven[-1, 0], driven[-1, 1])
    dropped = dynamics(initial, labels, torch.tensor([False, False]))
    torch.testing.assert_close(dropped[:, 0], dropped[:, 1])
