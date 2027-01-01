"""Tests for how runs are promoted between stages, and for the class check."""

import json

import pytest
import torch

from kuramoto_neural_ode.config import load_experiment, pilot_runs
from kuramoto_neural_ode.losses import fit_linear_classifier, with_bias
from kuramoto_neural_ode.train import final_runs, semifinal_runs

EXPERIMENT = load_experiment("configs/experiment.yaml")


def write(results, runs, distances):
    (results / "runs").mkdir(exist_ok=True)
    for run, distance in zip(runs, distances, strict=True):
        record = {"name": run.name, "config": run.to_dict(), "val_distance": distance}
        (results / "runs" / f"{run.name}.json").write_text(json.dumps(record))


def test_stages_promote_the_lowest_distances(tmp_path):
    # Order: flat, deep, wide, multiscale, conv_decoder, each at both learning rates.
    distances = [0.27, 0.28, 0.30, 0.25, 0.24, 0.19, 0.23, 0.67, 0.2, 0.1]
    write(tmp_path, pilot_runs(EXPERIMENT), distances)
    semifinal = semifinal_runs(EXPERIMENT, tmp_path)
    assert [(r.variant, r.train.lr) for r in semifinal] == [
        ("wide", 0.003),
        ("multiscale", 0.001),
        ("deep", 0.003),
        ("conv_decoder", 0.003),
    ]
    assert {r.train.steps for r in semifinal} == {EXPERIMENT["steps"]["semifinal"]}

    write(tmp_path, semifinal, [0.2, 0.1, 0.3, 0.4])
    assert [r.variant for r in final_runs(EXPERIMENT, tmp_path)] == ["multiscale", "conv_decoder"]


def test_incomplete_stage_is_refused(tmp_path):
    write(tmp_path, pilot_runs(EXPERIMENT)[:3], [0.1, 0.2, 0.3])
    with pytest.raises(SystemExit, match="pilot is incomplete"):
        semifinal_runs(EXPERIMENT, tmp_path)


def test_linear_classifier_separates_clusters():
    rng = torch.Generator().manual_seed(0)
    labels = torch.arange(300) % 3
    centres = 4 * torch.randn(3, 8, generator=rng, dtype=torch.float64)
    x = centres[labels] + torch.randn(300, 8, generator=rng, dtype=torch.float64)
    weights = fit_linear_classifier(x[:200], labels[:200], 3)
    guesses = (with_bias(x[200:]) @ weights).argmax(1)
    assert (guesses == labels[200:]).float().mean() > 0.95
