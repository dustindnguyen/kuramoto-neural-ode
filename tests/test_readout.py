from pathlib import Path

import pytest
import torch

from kuramoto_neural_ode.config import ReadoutConfig, RunConfig, load_experiment, pilot_runs
from kuramoto_neural_ode.readout import ContinuousField, build_readout

FEATURES = 64  # 4 channels on the 4x4 grid
PILOT = pilot_runs(load_experiment(Path(__file__).parents[1] / "configs" / "experiment.yaml"))


def make(kind="pixel_field", **kwargs) -> ContinuousField:
    torch.manual_seed(0)
    return build_readout(FEATURES, ReadoutConfig(kind=kind, **kwargs))


@pytest.fixture
def features():
    return torch.randn(11, 2, FEATURES, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("coupling", ["none", "frozen", "trained", "deep"])
@pytest.mark.parametrize("drive", ["final", "concurrent"])
def test_output_shape_and_gradients(features, coupling, drive):
    field = make(coupling=coupling, drive=drive)
    images = field(features)
    assert images.shape == (2, 3, 32, 32)
    assert images.abs().max() <= 1
    images.square().mean().backward()
    for name, parameter in field.named_parameters():
        is_frozen = coupling == "frozen" and name.startswith("coupling")
        assert (parameter.grad is None) == is_frozen, name


def test_uncoupled_field_matches_the_exact_leaky_solution(features):
    field = make(coupling="none", steps=4000, horizon=2.0).double()
    features = features.double()
    drive = field.wiring(features[-1].unflatten(1, (4, 4, 4)))[:, :3]
    exact = torch.tanh(drive * (1 - torch.exp(torch.tensor(-2.0, dtype=torch.float64))))
    torch.testing.assert_close(field(features), exact, atol=2e-3, rtol=0)


def test_final_drive_uses_only_the_last_phases(features):
    field = make(drive="final")
    changed = features.clone()
    changed[:-1] = 0
    assert torch.equal(field(features), field(changed))


def test_concurrent_drive_is_causal(features):
    field = make(drive="concurrent", steps=20)
    changed = features.clone()
    changed[5:] = 0
    before, after = field.trajectory(features), field.trajectory(changed)
    # Two field steps per oscillator step: phases 0-4 determine images 0-10.
    assert torch.equal(before[:11], after[:11])
    assert not torch.equal(before[11], after[11])


def test_influence_spreads_one_pixel_per_step(features):
    field = make(steps=3)
    field.wiring.weight.data.zero_()
    baseline = field.trajectory(features)[-1]
    field.wiring.bias.data.zero_()
    assert torch.equal(baseline, field.trajectory(features)[-1])
    # Drive a single 8x8 patch; after 3 steps activity reaches 2 pixels beyond it.
    torch.nn.init.normal_(field.wiring.weight)
    one_patch = torch.zeros_like(features).unflatten(2, (4, 4, 4))
    one_patch[..., 0, 0] = 1.0
    active = field(one_patch.flatten(2)).abs().sum(dim=(0, 1)) > 0
    assert active[:10, :10].all()
    assert not active[10:].any()
    assert not active[:, 10:].any()


def test_extra_steps_do_not_change_the_trained_part(features):
    field = make(steps=5)
    assert torch.equal(field.trajectory(features, extra_steps=3)[:6], field.trajectory(features))


@pytest.mark.parametrize("kind", ["pixel_field", "multiscale_field"])
@pytest.mark.parametrize("drive", ["final", "concurrent"])
def test_refining_steps_converges_over_the_same_total_time(features, drive, kind):
    field = make(kind, drive=drive, steps=20)
    exact = field.trajectory(features, refine=64)[-1]
    errors = [(field.trajectory(features, refine=r)[-1] - exact).abs().mean() for r in (1, 4, 16)]
    assert errors[0] > 2 * errors[1] > 4 * errors[2]


def test_macs_count_wiring_once_for_a_constant_drive():
    wiring, coupling = 4 * 16 * 64 * 16, 16 * 16 * 9 * 1024
    assert make().macs(oscillator_steps=10) == wiring + 20 * coupling
    assert make(drive="concurrent").macs(oscillator_steps=10) == 10 * wiring + 20 * coupling


def test_invalid_configs_are_rejected():
    with pytest.raises(ValueError, match="coupling"):
        ReadoutConfig(kind="pixel_field", coupling="sideways")
    with pytest.raises(ValueError, match="channels"):
        ReadoutConfig(kind="pixel_field", channels=2)


def test_multiscale_field_passes_activity_from_coarse_to_fine(features):
    field = make("multiscale_field", steps=6)
    images = field.trajectory(features)
    assert images.shape == (7, 2, 3, 32, 32)
    # Input reaches one more sheet per step, so the finest is silent until step 4.
    assert images[:4].abs().max() == 0
    assert images[4].abs().max() > 0
    images[-1].square().mean().backward()
    assert all(p.grad is not None for p in field.parameters())


def test_multiscale_field_is_no_larger_than_the_conv_decoder():
    sizes = {
        kind: sum(p.numel() for p in build_readout(2048, ReadoutConfig(kind=kind)).parameters())
        for kind in ("multiscale_field", "conv_decoder")
    }
    assert sizes["multiscale_field"] <= 1.02 * sizes["conv_decoder"]


@pytest.mark.parametrize("run", PILOT, ids=lambda r: r.name)
def test_pilot_runs_build_and_round_trip(run):
    assert RunConfig.from_dict(run.to_dict()) == run
    build_readout(FEATURES, run.readout)


def test_pilot_names_are_unique():
    assert len({run.name for run in PILOT}) == len(PILOT)
