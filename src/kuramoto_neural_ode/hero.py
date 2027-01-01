"""The headline animation: phases on a circle, then the picture they drive.

Everything that moves is recorded from the model (`results/formation.npz`). Both
systems are integrated with explicit Euler, which follows straight lines between
steps, so the frames in between are linear interpolations.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from kuramoto_neural_ode.evaluate import PICKED, phase_map_index

FEATURED = ("bird", "horse", "car")

WIDTH, HEIGHT, PANEL = 1600, 900, 512
LEFT, RIGHT, TOP = 168, 920, 176
CELL = PANEL // 32
BACKGROUND, EMPTY, TRACK = (13, 15, 24), (27, 30, 43), (40, 44, 60)
WHITE, SOFT = (238, 240, 247), (151, 157, 179)

FPS = 30
# Seconds spent in each part of one sample.
SPREAD, OSCILLATE, PAUSE, ARRANGE, DECODE, ADMIRE, FADE = 0.5, 2.8, 0.4, 1.0, 2.6, 1.6, 0.4

OSCILLATOR_ODE = (
    r"\dot{\theta}_i = \omega_i + \sum_j K_{ij}\,\sin(\theta_j - \theta_i) + \mathrm{class\ drive}"
)
DECODER_ODE = r"\tau\,\dot{u} = -u + W * \tanh(u) + b + I(\theta)"


def _ease(x: float) -> float:
    """Smoothstep, clamped to [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def interpolate(path: np.ndarray, t: float) -> np.ndarray:
    """Return the state at `t` in [0, 1] of an Euler path whose first axis is time."""
    position = min(max(t, 0.0), 1.0) * (len(path) - 1)
    k = min(int(position), len(path) - 2)
    return path[k] + (position - k) * (path[k + 1].astype(np.float32) - path[k])


def phase_rgb(phases: np.ndarray) -> np.ndarray:
    """Colour angles by hue at constant perceived lightness (OKLCH), as floats in [0, 1]."""
    lightness, chroma = 0.76, 0.125
    a, b = chroma * np.cos(phases), chroma * np.sin(phases)
    lms = np.stack(
        [
            lightness + 0.3963377774 * a + 0.2158037573 * b,
            lightness - 0.1055613458 * a - 0.0638541728 * b,
            lightness - 0.0894841775 * a - 1.2914855480 * b,
        ],
        axis=-1,
    )
    to_rgb = np.array(
        [
            [4.0767416621, -3.3077115913, 0.2309699292],
            [-1.2684380046, 2.6097574011, -0.3413193965],
            [-0.0041960863, -0.7034186147, 1.7076147010],
        ]
    )
    linear = np.clip(lms**3 @ to_rgb.T, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def _splat(canvas: np.ndarray, xy: np.ndarray, rgb: np.ndarray, size: float, square: float) -> None:
    """Draw antialiased marks of radius `size`; `square` morphs them from discs to squares."""
    reach = int(size) + 2
    offsets = np.arange(-reach, reach + 1)
    corner = np.floor(xy).astype(int)
    dx = np.abs(corner[:, :1] + offsets + 0.5 - xy[:, :1])[:, None, :]
    dy = np.abs(corner[:, 1:] + offsets + 0.5 - xy[:, 1:])[:, :, None]
    distance = (1 - square) * np.hypot(dx, dy) + square * np.maximum(dx, dy)
    alpha = np.clip(size + 0.5 - distance, 0, 1)[..., None] * (0.88 + 0.12 * square)
    for (x, y), a, color in zip(corner, alpha, rgb * 255, strict=True):
        patch = canvas[y - reach : y + reach + 1, x - reach : x + reach + 1]
        patch += a * (color - patch)


def _halo(draw: ImageDraw.ImageDraw, phases: np.ndarray, centre: np.ndarray, inner: float) -> None:
    """Draw how many oscillators share each angle, as bars around the circle."""
    bins = 90
    angles = (np.arange(bins) + 0.5) * 2 * np.pi / bins
    # Von Mises kernel: a smooth, circular histogram. 1 means evenly spread.
    density = np.exp(40 * (np.cos(angles[:, None] - phases) - 1)).mean(1)
    density /= np.exp(40 * (np.cos(np.linspace(0, 2 * np.pi, 720)) - 1)).mean()
    for angle, height, color in zip(angles, density, phase_rgb(angles), strict=True):
        direction = np.array([np.cos(angle), -np.sin(angle)])
        start, end = centre + inner * direction, centre + (inner + 36 * height) * direction
        draw.line([*start, *end], fill=tuple(int(255 * v) for v in color), width=6)


@cache
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size)


@cache
def _formula(text: str, scale: float) -> Image.Image:
    """Typeset `text` with matplotlib and return it as a transparency mask."""
    fig = Figure(figsize=(12, 1), dpi=200)
    canvas = FigureCanvasAgg(fig)  # independent of the screen's resolution
    fig.text(0.5, 0.5, f"${text}$", fontsize=26, ha="center", va="center", math_fontfamily="cm")
    canvas.draw()
    mask = Image.fromarray(255 - np.asarray(canvas.buffer_rgba())[..., 0])
    mask = mask.crop(mask.getbbox())
    return mask.resize((round(mask.width * scale), round(mask.height * scale)))


def _mix(color: tuple, amount: float) -> tuple[int, ...]:
    """Fade `color` into the background."""
    return tuple(round(b + amount * (c - b)) for c, b in zip(color, BACKGROUND, strict=True))


def _side(image: Image.Image, x: int, words: tuple, formula: str, t: float, active: bool) -> None:
    """Draw the heading, clock and equation that frame one panel."""
    draw, (title, subtitle) = ImageDraw.Draw(image), words
    strength = 1.0 if active else 0.45
    draw.text((x, 78), title, fill=_mix(WHITE, strength), font=_font(38))
    draw.text((x, 126), subtitle, fill=_mix(SOFT, strength), font=_font(23))
    y, length = TOP + PANEL + 34, PANEL - 110
    draw.rounded_rectangle([x, y, x + length, y + 6], 3, fill=TRACK)
    if t > 0:
        bar = [x, y, x + max(6, t * length), y + 6]
        draw.rounded_rectangle(bar, 3, fill=_mix(WHITE, strength))
    clock = (x + PANEL, y + 3)
    draw.text(clock, f"t = {t:.2f}", fill=_mix(WHITE, strength), font=_font(24), anchor="rm")
    mask = _formula(formula, 0.4)
    image.paste(_mix(WHITE, strength), (x, y + 68 - mask.height // 2), mask)


def draw_frame(
    phases: np.ndarray, picture: np.ndarray, name: str, clocks: tuple[float, float], arranged: float
) -> Image.Image:
    """Draw one frame.

    Args:
        phases: The 1024 phases relative to their mean, in radians.
        picture: The decoder's current image, `(32, 32, 3)` in 0-255.
        name: The class that was asked for.
        clocks: Time in [0, 1] of the oscillators and of the decoder.
        arranged: 0 shows the phases on a circle, 1 as the grid the decoder reads.
    """
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    centre = np.array([LEFT + PANEL / 2, TOP + PANEL / 2])
    decoding = arranged >= 1

    words = ("Coupled oscillators", f"1,024 phases, steered toward “{name}”")
    _side(image, LEFT, words, OSCILLATOR_ODE, clocks[0], not decoding)
    words = ("Neural ODE decoder", "The final phases drive a field of pixels")
    _side(image, RIGHT, words, DECODER_ODE, clocks[1], decoding)
    if arranged == 0:
        note = "Angle and color show each phase, relative to the average. Radius has no meaning."
    elif not decoding:
        note = "The same phases, rearranged by the part of the image they feed."
    else:
        note = "The phases are now a fixed input I, and the image is integrated from blank."
    draw.text((LEFT, HEIGHT - 34), note, fill=SOFT, font=_font(21), anchor="lm")
    corner = (WIDTH - 40, HEIGHT - 34)
    draw.text(corner, "hand-picked samples", fill=SOFT, font=_font(18), anchor="rm")
    middle, y = (LEFT + PANEL + RIGHT) // 2, TOP + PANEL // 2
    arrow = WHITE if decoding else TRACK
    draw.line([middle - 44, y, middle + 36, y], fill=arrow, width=5)
    draw.polygon([(middle + 26, y - 15), (middle + 50, y), (middle + 26, y + 15)], fill=arrow)

    if clocks[1] > 0:
        pixels = Image.fromarray(np.round(picture).clip(0, 255).astype(np.uint8))
        image.paste(pixels.resize((PANEL, PANEL), Image.Resampling.NEAREST), (RIGHT, TOP))
    else:
        draw.rectangle([RIGHT, TOP, RIGHT + PANEL - 1, TOP + PANEL - 1], fill=EMPTY)
    if arranged == 0:
        _halo(draw, phases, centre, inner=194)

    # Fixed, evenly filled radii keep 1024 dots apart; only the angle carries meaning.
    golden = (np.arange(1024) * 0.6180339887) % 1
    radius = np.sqrt(96**2 + golden * (182**2 - 96**2))
    circle = centre + radius[:, None] * np.stack([np.cos(phases), -np.sin(phases)], axis=-1)
    row, column = np.divmod(phase_map_index(), 32)
    grid = np.array([LEFT, TOP]) + CELL * (np.stack([column, row], axis=-1) + 0.5)
    move = _ease(arranged)
    canvas = np.asarray(image).astype(np.float32)
    marks = circle + move * (grid - circle)
    _splat(canvas, marks, phase_rgb(phases), 4.5 + move * (CELL / 2 - 4.5), move)
    if decoding:  # outline the 4x4 sites that the decoder reads
        for k in range(1, 4):
            x, y = LEFT + k * PANEL // 4, TOP + k * PANEL // 4
            canvas[TOP : TOP + PANEL, x - 2 : x + 2] = BACKGROUND
            canvas[y - 2 : y + 2, LEFT : LEFT + PANEL] = BACKGROUND
    return Image.fromarray(canvas.round().astype(np.uint8))


def movie(frames: dict[str, np.ndarray], fps: float = FPS) -> Iterator[Image.Image]:
    """Yield every frame of the animation."""
    names = list(PICKED)
    ends = np.cumsum([SPREAD, OSCILLATE, PAUSE, ARRANGE, DECODE, ADMIRE])
    for name in FEATURED:
        sample = names.index(name)
        path = frames["picked_oscillators"][:, sample]
        settling = frames["picked_settling"][:, sample]
        for k in range(round((ends[-1] + FADE) * fps)):
            now = k / fps
            first = float(np.clip((now - ends[0]) / OSCILLATE, 0, 1))
            arranged = float(np.clip((now - ends[2]) / ARRANGE, 0, 1))
            second = float(np.clip((now - ends[3]) / DECODE, 0, 1))
            phases, picture = interpolate(path, first), interpolate(settling, second)
            frame = draw_frame(phases, picture, name, (first, second), arranged)
            darkness = max(1 - now / FADE, (now - ends[-1]) / FADE)
            if darkness > 0:
                blank = Image.new("RGB", frame.size, BACKGROUND)
                frame = Image.blend(frame, blank, _ease(darkness))
            yield frame


def save_video(frames: dict[str, np.ndarray], path: Path) -> None:
    """Write the animation as an H.264 file that browsers can play."""
    options = ["-crf", "20", "-preset", "slow", "-movflags", "+faststart"]
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        macro_block_size=4,
        output_params=options,
    )
    writer.send(None)
    for frame in movie(frames):
        writer.send(frame.tobytes())
    writer.close()


def save_gif(frames: dict[str, np.ndarray], path: Path, fps: float = 12.5) -> None:
    """Write a smaller looping version for places that cannot embed video."""
    size = (WIDTH // 2, HEIGHT // 2)
    small = [f.resize(size, Image.Resampling.LANCZOS) for f in movie(frames, fps)]
    # One palette for the whole film stops colours from flickering between frames.
    sheet = Image.fromarray(np.concatenate([np.asarray(f) for f in small[::12]]))
    palette = sheet.quantize(255, method=Image.Quantize.MEDIANCUT)
    reduced = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in small]
    duration = round(1000 / fps)
    reduced[0].save(path, save_all=True, append_images=reduced[1:], duration=duration, loop=0)
