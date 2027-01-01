import pytest
import torch

from kuramoto_neural_ode.config import load_experiment, pilot_runs
from kuramoto_neural_ode.evaluate import phase_map
from kuramoto_neural_ode.report import _smooth, fill_section
from kuramoto_neural_ode.train import best, learning_rate_factor


def records():
    runs = pilot_runs(load_experiment("configs/experiment.yaml"))
    return [
        {"config": r.to_dict(), "name": r.name, "val_distance": 1 / (i + 1)}
        for i, r in enumerate(runs)
    ]


def test_selection_keeps_neural_odes_and_conv_decoders_apart():
    # The last record overall is a conv decoder and has the lowest distance.
    assert best(records(), continuous=False)["config"]["variant"] == "conv_decoder"
    assert best(records(), continuous=True)["name"] == "pilot-multiscale-lr0.003"


def test_learning_rate_warms_up_then_decays():
    factors = [learning_rate_factor(step, 100) for step in range(101)]
    assert factors[0] == pytest.approx(0.1)
    assert max(factors) == factors[9] == factors[10] == 1
    assert factors[-1] == 0


def test_smoothing_never_looks_ahead():
    assert _smooth([1, 2, 3, 100], 2).tolist() == [1, 1.5, 2.5, 51.5]


def test_fill_section_is_idempotent_and_requires_markers():
    text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb"
    once = fill_section(text, "x", "new")
    assert once == "a\n<!-- x:start -->\nnew\n<!-- x:end -->\nb"
    assert fill_section(once, "x", "new") == once
    with pytest.raises(ValueError, match="exactly one"):
        fill_section(text, "y", "new")


def test_phase_map_groups_oscillators_by_decoder_site():
    # Oscillator i belongs to site i % 16 of the 4x4 grid (row-major).
    picture = phase_map(torch.arange(1024) % 16)
    assert picture.shape == (32, 32)
    for site in range(16):
        row, column = divmod(site, 4)
        block = picture[8 * row : 8 * row + 8, 8 * column : 8 * column + 8]
        assert (block == site).all()
