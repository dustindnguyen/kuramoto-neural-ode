import numpy as np
import torch

from kuramoto_neural_ode.evaluate import phase_map, phase_map_index
from kuramoto_neural_ode.hero import HEIGHT, LEFT, PANEL, TOP, WIDTH, draw_frame, interpolate


def test_interpolation_passes_through_every_euler_step():
    path = np.array([[0.0], [1.0], [4.0]])
    assert [interpolate(path, t).item() for t in (0, 0.5, 0.75, 1)] == [0, 1, 2.5, 4]


def test_index_agrees_with_phase_map():
    values = torch.rand(1024)
    picture = phase_map(values).flatten()
    assert torch.equal(picture[phase_map_index()], values)


def test_arranged_oscillators_fill_the_panel():
    black = np.zeros((32, 32, 3))
    frame = np.asarray(draw_frame(np.zeros(1024), black, "cat", (1, 0), arranged=1))
    assert frame.shape == (HEIGHT, WIDTH, 3)
    panel = frame[TOP : TOP + PANEL, LEFT : LEFT + PANEL].astype(int)
    site = panel[4 : PANEL // 4 - 4, 4 : PANEL // 4 - 4]
    assert np.ptp(site, axis=(0, 1)).max() <= 1  # equal phases: one flat colour, no gaps
