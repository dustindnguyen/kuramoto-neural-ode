import pytest
import torch

from kuramoto_neural_ode.config import ReadoutConfig
from kuramoto_neural_ode.integration import integrate
from kuramoto_neural_ode.readout import build_readout


@pytest.fixture
def field_and_features():
    torch.manual_seed(0)
    field = build_readout(64, ReadoutConfig(kind="multiscale_field")).double()
    return field, torch.randn(11, 2, 64, dtype=torch.float64)


def test_euler_matches_the_model(field_and_features):
    field, features = field_and_features
    assert torch.allclose(integrate(field, features, "euler", 20), field(features))


@pytest.mark.parametrize(("method", "order"), [("euler", 1), ("heun", 2), ("rk4", 4)])
@torch.no_grad()
def test_halving_the_step_reduces_the_error_by_the_methods_order(field_and_features, method, order):
    field, features = field_and_features
    exact = integrate(field, features, "rk4", 400)
    coarse, fine = (
        (integrate(field, features, method, n) - exact).square().mean().sqrt() for n in (40, 80)
    )
    assert torch.log2(coarse / fine).item() == pytest.approx(order, abs=0.35)
