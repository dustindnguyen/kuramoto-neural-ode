import hashlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from kuramoto_neural_ode.download import fetch
from kuramoto_neural_ode.fid import frechet_distance, to_uint8


def random_covariance(rng, dim=6):
    a = rng.normal(size=(dim, dim))
    return a @ a.T


def test_identical_gaussians_have_zero_distance():
    rng = np.random.default_rng(0)
    mu, cov = rng.normal(size=6), random_covariance(rng)
    assert frechet_distance(mu, cov, mu, cov) == pytest.approx(0, abs=1e-8)


def test_commuting_covariances_match_the_closed_form():
    a, b = np.array([1.0, 4.0]), np.array([9.0, 0.25])
    mu = np.array([1.0, 2.0])
    expected = 5 + ((np.sqrt(a) - np.sqrt(b)) ** 2).sum()
    assert frechet_distance(mu, np.diag(a), 0 * mu, np.diag(b)) == pytest.approx(expected)


def test_distance_is_symmetric():
    rng = np.random.default_rng(1)
    a, b = random_covariance(rng), random_covariance(rng)
    zero = np.zeros(6)
    assert frechet_distance(zero, a, zero, b) == pytest.approx(frechet_distance(zero, b, zero, a))


def test_quantisation_covers_the_full_range():
    assert to_uint8(torch.tensor([-1.0, 0.0, 1.0])).tolist() == [0, 128, 255]


def test_resize_matches_pillow():
    pixels = torch.randint(0, 256, (1, 1, 32, 32)).float()
    ours = F.interpolate(pixels, size=(299, 299), mode="bicubic", antialias=True)
    pillow = Image.fromarray(pixels[0, 0].numpy()).resize((299, 299), Image.Resampling.BICUBIC)
    np.testing.assert_allclose(ours[0, 0].numpy(), np.asarray(pillow), atol=1e-2)


def test_fetch_rejects_a_corrupt_file(tmp_path, monkeypatch):
    monkeypatch.setenv("KURAMOTO_NEURAL_ODE_CACHE", str(tmp_path))
    (tmp_path / "x.bin").write_bytes(b"data")
    good = hashlib.sha256(b"data").hexdigest()
    assert fetch("https://example.invalid/x.bin", good) == tmp_path / "x.bin"
    with pytest.raises(RuntimeError, match="Checksum"):
        fetch("https://example.invalid/x.bin", "0" * 64)
