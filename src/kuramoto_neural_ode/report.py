"""Build every figure and the README's tables from `results/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

from kuramoto_neural_ode.evaluate import SHOWCASE_CLASSES
from kuramoto_neural_ode.hero import save_gif, save_video
from kuramoto_neural_ode.train import STAGES, load_records

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LR_COLORS = ("#84b9f3", "#1757ac")
ODE_COLOR, CONV_COLOR = "#257de0", "#f47230"
# Dark is better, so that the strongest runs stand out.
SCORE_CMAP = LinearSegmentedColormap.from_list("score", ["#0e3d7e", "#257de0", "#cce3fd"])
LABELS = {
    "flat": "Flat field",
    "deep": "Deep field (2-layer f)",
    "wide": "Wide field (32 units)",
    "multiscale": "Multiscale field",
    "conv_decoder": "Conventional decoder",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _variant(record: dict) -> str:
    return record["config"]["variant"]


def _lr(record: dict) -> float:
    return record["config"]["train"]["lr"]


def _curve(record: dict, split: str, key: str = "distance") -> tuple[list[int], list[float]]:
    points = record["curves"][split]
    return [p["step"] for p in points], [p[key] for p in points]


def _smooth(values: list[float], window: int) -> np.ndarray:
    """Trailing mean, so that no point uses later steps."""
    total = np.cumsum(np.insert(np.asarray(values, dtype=float), 0, 0.0))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(ends - window, 0)
    return (total[ends] - total[starts]) / (ends - starts)


SPLIT_HANDLES = [
    Line2D([], [], color=MUTED, lw=2, label="validation (unseen photos)"),
    Line2D([], [], color=MUTED, lw=1, alpha=0.5, label="train"),
]


def plot_pilot_curves(records: list[dict], path: Path) -> None:
    """Train and validation curves of every pilot run, one panel per readout."""
    colors = dict(zip(sorted({_lr(r) for r in records}), LR_COLORS, strict=True))
    fig, axes = plt.subplots(1, len(LABELS), figsize=(14, 3.6), sharex=True, sharey=True)
    for ax, (variant, title) in zip(axes, LABELS.items(), strict=True):
        for record in (r for r in records if _variant(r) == variant):
            color = colors[_lr(record)]
            ax.plot(*_curve(record, "train"), color=color, lw=1, alpha=0.5)
            ax.plot(*_curve(record, "val"), color=color, lw=2)
        ax.set_title(title)
        ax.set_xlabel("Training step")
    axes[0].set_ylim(bottom=0)  # after plotting, or it would freeze the upper limit too
    axes[0].set_ylabel("Distance to real photos")
    handles = [Line2D([], [], color=c, lw=2, label=f"lr {lr:g}") for lr, c in colors.items()]
    fig.legend(handles=handles + SPLIT_HANDLES, loc="upper center", ncols=4)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def plot_final_curves(records: list[dict], un0_distance: float, path: Path) -> None:
    """The metric that tracks quality, next to the loss that is optimised."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=(3, 2))
    handles = []
    for record in sorted(records, key=lambda r: _variant(r) == "conv_decoder"):
        is_conv = _variant(record) == "conv_decoder"
        color = CONV_COLOR if is_conv else ODE_COLOR
        steps, distance = _curve(record, "train")
        left.plot(steps, _smooth(distance, 5), color=color, lw=1, alpha=0.5)
        left.plot(*_curve(record, "val"), color=color, lw=2)
        steps, loss = _curve(record, "train", "loss")
        right.plot(steps, _smooth(loss, 5), color=color, lw=1.5)
        name = LABELS[_variant(record)]
        label = name if is_conv else f"Neural ODE decoder: {name.lower()}"
        handles.append(Line2D([], [], color=color, lw=2, label=label))
    left.axhline(un0_distance, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    left.annotate(
        f"Un-0 as released: {un0_distance:.3f}", (1, un0_distance), xytext=(0, 4),
        xycoords=("axes fraction", "data"), textcoords="offset points", ha="right", color=MUTED,
    )  # fmt: skip
    left.set_yscale("log")
    low, high = left.get_ylim()
    ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if low <= t <= high]
    left.set_yticks(ticks, [f"{t:g}" for t in ticks])
    left.minorticks_off()
    left.set(xlabel="Training step", ylabel="Distance to real photos (log scale)")
    left.set_title("Quality: how far generated images are from real ones")
    left.legend(handles=handles + SPLIT_HANDLES)
    right.set_ylim(bottom=0)
    right.set(xlabel="Training step", ylabel="Drifting loss")
    right.set_title("The loss itself is rescaled every step")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_parallel_coordinates(records: list[dict], path: Path) -> None:
    """One line per pilot run, through its settings to its validation distance."""
    runs = sorted(records, key=lambda r: -r["val_distance"])  # best drawn last, on top
    designs = list(LABELS)[::-1]
    names = [d.replace("conv_decoder", "conventional") for d in designs]
    scores = [r["val_distance"] for r in runs]
    lrs = sorted({_lr(r) for r in runs})
    # name, value of a run, tick values, tick labels, log scale
    axes = [
        ("Decoder", lambda r: designs.index(_variant(r)), range(len(designs)), names, False),
        ("Learning rate", _lr, lrs, lrs, True),
        (
            "Decoder parameters",
            lambda r: r["readout_params"],
            None,
            lambda v: f"{v / 1e3:.0f}K",
            False,
        ),
        (
            "Decoder multiply-adds",
            lambda r: r["readout_macs"],
            None,
            lambda v: f"{v / 1e6:.0f}M",
            False,
        ),
        ("Validation distance", lambda r: r["val_distance"], None, lambda v: f"{v:.3f}", True),
    ]
    norm = LogNorm(min(scores), max(scores))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    columns = []
    for x, (title, value, ticks, labels, log) in enumerate(axes):
        raw = np.array([value(r) for r in runs], dtype=float)
        low, high = raw.min(), raw.max()
        if ticks is None:
            ticks = (np.geomspace if log else np.linspace)(low, high, 5)
            labels = [labels(t) for t in ticks]

        def place(v, low=low, high=high, log=log):
            v = np.asarray(v, dtype=float)
            return np.log(v / low) / np.log(high / low) if log else (v - low) / (high - low)

        columns.append(place(raw))
        ax.plot([x, x], [0, 1], color=AXIS, lw=1.2, zorder=1)
        ax.text(x, 1.07, title, ha="center", weight="bold")
        for position, label in zip(place(list(ticks)), labels, strict=True):
            ax.text(
                x - 0.03, position, str(label), ha="right", va="center", color=MUTED, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1},
            )  # fmt: skip
    grid = np.array(columns)
    t = np.linspace(0, 1, 40)
    ease = t * t * (3 - 2 * t)  # smooth curves, so that overlapping runs can be told apart
    xs = np.concatenate([x + t for x in range(len(axes) - 1)])
    for i, run in enumerate(runs):
        spans = zip(grid[:-1, i], grid[1:, i], strict=True)
        ys = np.concatenate([a + (b - a) * ease for a, b in spans])
        is_best = i == len(runs) - 1
        style = "--" if _variant(run) == "conv_decoder" else "-"
        color = SCORE_CMAP(norm(run["val_distance"]))
        ax.plot(xs, ys, color=color, ls=style, lw=4 if is_best else 1.8, zorder=3 if is_best else 2)
    label = f"best: {names[designs.index(_variant(runs[-1]))]}, lr {_lr(runs[-1]):g}"
    ax.text(len(axes) - 0.95, grid[-1, -1], label, va="center", weight="bold")
    ax.legend(
        handles=[
            Line2D([], [], color=MUTED, lw=1.8, label="Neural ODE decoder"),
            Line2D([], [], color=MUTED, lw=1.8, ls="--", label="conventional decoder"),
        ],
        loc="upper right", bbox_to_anchor=(1.25, 0.98),
    )  # fmt: skip
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm, SCORE_CMAP), ax=ax, orientation="horizontal",
        fraction=0.035, pad=0.04, aspect=50,
    )  # fmt: skip
    ticks = np.geomspace(min(scores), max(scores), 4)
    bar.set_ticks(ticks, labels=[f"{v:.3f}" for v in ticks])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.set_label("Validation distance to real photos (dark is better)")
    fig.savefig(path)
    plt.close(fig)


def phase_colors(phases: np.ndarray) -> np.ndarray:
    """Color phases with a cyclic map, so that -pi and pi look the same."""
    colors = plt.get_cmap("twilight")((phases + np.pi) / (2 * np.pi))
    return (colors[..., :3] * 255).round().astype(np.uint8)


def _strip(ax: plt.Axes, image: np.ndarray) -> None:
    ax.imshow(image, interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def plot_formation(frames: dict[str, np.ndarray], path: Path) -> None:
    """Film strips of each model's oscillators and of its decoder's reading of them."""
    steps = len(frames["un0_images"])
    rows = {
        "Un-0 oscillators": phase_colors(frames["un0_phases"]),
        "conventional decoder": frames["un0_images"],
        "our oscillators": phase_colors(frames["ode_phases"]),
        "Neural ODE decoder": frames["ode_images"],
    }
    fig = plt.figure(figsize=(11.5, 12))
    outer = fig.add_gridspec(len(SHOWCASE_CLASSES), 1, hspace=0.1)
    for c, name in enumerate(SHOWCASE_CLASSES.values()):
        grid = outer[c].subgridspec(len(rows), steps, hspace=0.04, wspace=0.04)
        for r, (label, images) in enumerate(rows.items()):
            for k in range(steps):
                ax = fig.add_subplot(grid[r, k])
                _strip(ax, images[k, c])
                if k == 0:
                    text = f"$\\bf{{{name}}}$\n{label}" if r == 0 else label
                    ax.set_ylabel(text, rotation=0, ha="right", va="center", color=INK)
                if c == r == 0:
                    ax.set_title(f"t={k / (steps - 1):.1f}", loc="center", color=MUTED, fontsize=9)
    fig.suptitle(
        "Only the oscillators evolve along this axis. Each decoder is re-run from scratch "
        "on every state.", y=0.915, fontsize=10, color=MUTED,
    )  # fmt: skip
    fig.savefig(path)
    plt.close(fig)


def plot_settling(frames: dict[str, np.ndarray], path: Path) -> None:
    """Film strip of the Neural ODE's own integration, as a fraction of its total time."""
    settling = frames["ode_settling"]
    shown = np.linspace(0, len(settling) - 1, 11).round().astype(int)
    fig, axes = plt.subplots(len(SHOWCASE_CLASSES), len(shown), figsize=(11, 3.2))
    for c, name in enumerate(SHOWCASE_CLASSES.values()):
        for ax, k in zip(axes[c], shown, strict=True):
            _strip(ax, settling[k, c])
            if c == 0:
                title = f"t={k / (len(settling) - 1):.1f}"
                ax.set_title(title, loc="center", color=MUTED, fontsize=9)
        axes[c, 0].set_ylabel(name, rotation=0, ha="right", va="center", color=INK)
    fig.subplots_adjust(hspace=0.05, wspace=0.05)
    fig.savefig(path)
    plt.close(fig)


def _tile_frame(
    columns: list[tuple[str, str, np.ndarray]], caption: str, scale: int = 5
) -> Image.Image:
    """Draw one GIF frame: a column per `(title, status, images)`, a row per class."""
    size, gap, left, top = 32 * scale, 10, 100, 78
    classes = list(SHOWCASE_CLASSES.values())
    width = left + len(columns) * (size + gap)
    canvas = Image.new("RGB", (width, top + len(classes) * (size + gap)), "white")
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(15)
    draw.text((8, 8), caption, fill=INK, font=font)
    for r, name in enumerate(classes):
        draw.text((8, top + r * (size + gap) + size // 2 - 8), name, fill=INK, font=font)
    for i, (title, status, images) in enumerate(columns):
        x = left + i * (size + gap)
        draw.text((x, 34), title, fill=INK, font=font)
        draw.text((x, 54), status, fill=MUTED, font=ImageFont.load_default(13))
        for r, image in enumerate(images):
            tile = Image.fromarray(image).resize((size, size), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, top + r * (size + gap)))
    return canvas


def _save_gif(movie: list[Image.Image], durations: list[int], path: Path) -> None:
    movie[0].save(path, save_all=True, append_images=movie[1:], duration=durations, loop=0)


def animate_pipeline(frames: dict[str, np.ndarray], path: Path) -> None:
    """GIF of generation as it really happens: oscillators first, then the decoders."""
    un0, ode = phase_colors(frames["un0_phases"]), phase_colors(frames["ode_phases"])
    settling = frames["ode_settling"]
    osc_last, field_last = len(un0) - 1, len(settling) - 1
    movie = []
    for k in range(osc_last + 1):
        clock = f"integrating, t={k / osc_last:.1f}"
        columns = [
            ("Un-0 oscillators", clock, un0[k]),
            ("Conventional decoder", "waiting", settling[0]),
            ("Our oscillators", clock, ode[k]),
            ("Neural ODE decoder", "waiting", settling[0]),
        ]
        movie.append(_tile_frame(columns, "1. The oscillators evolve"))
    for k in range(1, field_last + 1):
        columns = [
            ("Un-0 oscillators", "done", un0[-1]),
            ("Conventional decoder", "done in one pass", frames["un0_images"][-1]),
            ("Our oscillators", "done", ode[-1]),
            ("Neural ODE decoder", f"integrating, t={k / field_last:.2f}", settling[k]),
        ]
        movie.append(_tile_frame(columns, "2. The final phases become an image"))
    durations = [200] * osc_last + [700] + [150] * (field_last - 1) + [2500]
    _save_gif(movie, durations, path)


def plot_integration(study: dict, path: Path) -> None:
    """Show convergence of each method, and quality against integration time."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"wspace": 0.28})
    styles = {"euler": ("Euler", "#84b9f3", "o"), "heun": ("Heun", "#257de0", "s")}
    styles["rk4"] = ("RK4", "#0e3d7e", "^")
    for method, (name, color, marker) in styles.items():
        rows = [r for r in study["steps"] if r["method"] == method]
        steps, errors = [r["steps"] for r in rows], [100 * r["error"] for r in rows]
        left.loglog(steps, errors, color=color, marker=marker, ms=6, lw=2)
        left.annotate(
            name, (steps[-1], errors[-1]), xytext=(8, 0), textcoords="offset points", va="center"
        )
    trained = study["trained_steps"]
    left.axvline(trained, color=MUTED, lw=1, ls="--", zorder=0)
    left.text(trained * 1.05, 45, "trained with\nEuler here", color=MUTED, fontsize=9, va="top")
    ticks = [5, 10, 20, 40, 80, 160, 320]
    left.set_xticks(ticks, labels=ticks)
    left.minorticks_off()
    left.set_xlim(4.3, 520)
    left.set(xlabel="Steps", ylabel="Pixel error, % of range (log scale)")
    left.set_title("Finer steps converge to one exact solution")

    rows = study["duration"]
    right.semilogy(
        [r["duration"] for r in rows], [r["distance"] for r in rows],
        color=ODE_COLOR, marker="o", ms=6, lw=2,
    )  # fmt: skip
    right.axvline(1, color=MUTED, lw=1, ls="--", zorder=0)
    right.text(1.08, 0.6, "trained to\nstop here", color=MUTED, fontsize=9, va="top")
    values = [0.02, 0.05, 0.1, 0.2, 0.5]
    right.set_yticks(values, labels=values)
    right.minorticks_off()
    right.set(xlabel="Integration time t", ylabel="Distance to real photos (log scale)")
    right.set_title("The image is best at the trained time")
    fig.savefig(path)
    plt.close(fig)


def results_table(evaluation: dict, finals: list[dict]) -> str:
    """Markdown table of the final comparison."""
    variants = {r["name"]: _variant(r) for r in finals}
    rows = evaluation["models"]
    ode = LABELS[variants[rows["ode"]["run"]]].lower()
    names = {
        "ode": f"**Neural ODE decoder** ({ode})",
        "conv": "Conventional decoder, same training",
        "un0": "Un-0 as released (trained far longer)",
    }
    lines = [
        "| Decoder | FID ↓ | Distance to real photos ↓ | Right class ↑ "
        "| Decoder params | Decoder multiply-adds |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, name in names.items():
        row = rows[key]
        lines.append(
            f"| {name} | {row['fid']:.2f} | {row['distance']:.4f} "
            f"| {row['class_accuracy']:.1%} "
            f"| {row['readout_params'] / 1e3:.0f}K | {row['readout_macs'] / 1e6:.0f}M |"
        )
    return "\n".join(lines)


def semifinal_table(records: list[dict]) -> str:
    """Markdown table of the semifinal, best first."""
    steps = records[0]["config"]["train"]["steps"]
    lines = [
        f"| Decoder, after {steps:,} steps | Distance to real photos ↓ | Right class ↑ |",
        "| --- | --- | --- |",
    ]
    for r in sorted(records, key=lambda r: r["val_distance"]):
        name, accuracy = LABELS[_variant(r)], r["val_class_accuracy"]
        lines.append(f"| {name} | {r['val_distance']:.4f} | {accuracy:.1%} |")
    return "\n".join(lines)


def step_size_table(evaluation: dict) -> str:
    """Markdown table of quality against the number of Euler steps."""
    checks = evaluation["step_size_check"]
    return "\n".join(
        [
            "| Euler steps | " + " | ".join(str(c["steps"]) for c in checks) + " |",
            "| --- |" + " --- |" * len(checks),
            "| Distance to real photos | "
            + " | ".join(f"{c['distance']:.4f}" for c in checks)
            + " |",
        ]
    )


def fill_section(text: str, name: str, content: str) -> str:
    """Replace the text between `<!-- name:start -->` and `<!-- name:end -->`."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"README must contain exactly one {start} ... {end} section")
    head, rest = text.split(start)
    return f"{head}{start}\n{content}\n{end}{rest.split(end)[1]}"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()

    pilots, semifinals, finals = (load_records(args.results, stage) for stage in STAGES)
    evaluation = json.loads((args.results / "evaluation.json").read_text())
    study = json.loads((args.results / "integration.json").read_text())
    frames = dict(np.load(args.results / "formation.npz"))
    figures = args.results / "figures"
    figures.mkdir(exist_ok=True)

    plot_pilot_curves(pilots, figures / "pilot_curves.png")
    plot_final_curves(finals, evaluation["un0_val_distance"], figures / "final_curves.png")
    plot_parallel_coordinates(pilots, figures / "parallel_coordinates.png")
    plot_integration(study, figures / "integration.png")
    plot_formation(frames, figures / "formation.png")
    plot_settling(frames, figures / "settling.png")
    animate_pipeline(frames, figures / "pipeline.gif")
    save_gif(frames, figures / "hero.gif")
    save_video(frames, figures / "hero.mp4")

    readme = args.readme.read_text()
    readme = fill_section(readme, "results", results_table(evaluation, finals))
    readme = fill_section(readme, "semifinal", semifinal_table(semifinals))
    readme = fill_section(readme, "step-size", step_size_table(evaluation))
    args.readme.write_text(readme)
    print(f"wrote {figures} and updated {args.readme}")


if __name__ == "__main__":
    main()
