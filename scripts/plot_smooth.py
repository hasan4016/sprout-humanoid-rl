"""Plot the smoothness comparison between walking policies (2 or 3) from play.py --eval --json results.

    # once per policy, with and without --nominal:
    python scripts/play.py --checkpoint <ckpt> --eval --episodes 256 [--nominal] --json logs/eval/walk_<name>_<nom|rand>.json
    python scripts/plot_smooth.py --runs logs/eval/walk_before logs/eval/walk_smooth logs/eval/walk_balanced \
        --labels before smooth balanced --metrics media/walk_smooth_metrics.png --spectrum media/walk_smooth_spectrum.png

Metrics figure: one small panel per metric (each keeps its own unit), per policy, with and
without randomized physics + pushes. Every metric is "lower is better" (survival is shown as falls).
Spectrum figure: where the leg commands' power sits in frequency (the gait is ~1-3 Hz; >5 Hz is
jitter), and how many foot touchdowns are faster than a given speed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed per policy, in run order: before = orange, smooth = blue (as in compare_walk.py), third = aqua.
# The first three categorical slots of the reference palette validate as a set (colour-blind safe).
COLORS = ("#f47230", "#257de0", "#00b894")
# --colors picks by name instead, so a policy keeps its colour across charts. Yellow (the palette's
# next slot) is fauna-lab's policy; it is adjacent to aqua in the validated order.
NAMED_COLORS = {"orange": "#f47230", "blue": "#257de0", "aqua": "#00b894", "yellow": "#f2a600"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONDITIONS = (("nom", "nominal\nphysics"), ("rand", "randomized\n+ pushes"))
NOTE = ""  # set by --note, shown before the panel subtitle
# (key, title, unit, scale, format)
METRICS = (
    ("jitter", "Command jitter", "% of power above 5 Hz", 100, "{:.1f}"),
    ("joint_acc", "Joint acceleration", "rad/s² (RMS)", 1, "{:.0f}"),
    ("torso_wobble", "Torso wobble", "roll/pitch rate, rad/s", 1, "{:.2f}"),
    ("touchdown_mean", "Foot touchdown speed", "m/s", 1, "{:.2f}"),
    ("torso_bounce", "Torso bounce", "vertical speed, m/s", 1, "{:.3f}"),
    ("lin_vel_err", "Velocity tracking error", "m/s", 1, "{:.3f}"),
    ("yaw_rate_err", "Turn-rate tracking error", "rad/s", 1, "{:.3f}"),
    ("falls", "Falls", "% of robots in 20 s", 100, "{:.1f}"),
)


def style():
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.edgecolor": "#bbbbbb", "axes.titlecolor": TEXT})


def clean(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion p observed in n trials."""
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), c + h


def load(prefix: str) -> dict:
    out = {}
    for cond, _ in CONDITIONS:
        r = json.loads(Path(f"{prefix}_{cond}.json").read_text())
        r["falls"] = 1.0 - r["survival"]
        out[cond] = r
    return out


def plot_metrics(runs, labels, out):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
    w, gap = 0.76 / len(runs), 0.02
    x = np.arange(len(CONDITIONS))
    for ax, (key, title, unit, scale, fmt) in zip(axes.flat, METRICS):
        top = max(r[c][key] * scale for r in runs for c, _ in CONDITIONS)
        for i, (r, color) in enumerate(zip(runs, COLORS)):
            vals = [r[c][key] * scale for c, _ in CONDITIONS]
            xs = x + (i - (len(runs) - 1) / 2) * (w + gap)
            # falls are counts out of n robots: show the 95% Wilson interval (stays within 0-100%)
            err = (np.array([wilson(r[c][key], r[c]["episodes"]) for c, _ in CONDITIONS]).T * scale
                   - [vals, vals]) * [[-1], [1]] if key == "falls" else None
            ax.bar(xs, vals, w, color=color, zorder=2)
            if err is not None:
                ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2, zorder=3)
                top = max(top, max(vals + err[1]))
            for xi, v, e in zip(xs, vals, err[1] if err is not None else [0] * len(vals)):
                ax.text(xi, v + e + 0.02 * top, fmt.format(v), ha="center", va="bottom", fontsize=7 if len(runs) < 3 else 6.3, color=TEXT)
        ax.set_title(title, loc="left", fontsize=10, pad=14)
        ax.text(0, 1.02, unit, transform=ax.transAxes, fontsize=7.5, color=TEXT2)
        ax.set_xticks(x, [c[1] for c in CONDITIONS], fontsize=8)
        ax.set_ylim(0, top * 1.18)
        clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS[:len(runs)]]
    fig.legend(handles, labels, loc="upper left", ncol=len(runs), frameon=False, bbox_to_anchor=(0.01, 0.995))
    n = {c: runs[0][c]["episodes"] for c, _ in CONDITIONS}
    fig.text(0.99, 0.01, f"{NOTE}lower is better in every panel · {n['nom']} robots (nominal) and {n['rand']} "
             f"(randomized) × 20 s · falls: 95% interval", ha="right", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=2.2)
    save(fig, out)


def plot_spectrum(runs, labels, out, cond="rand"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    a1.axvspan(5, 25, color="#f2f2f2", zorder=0)
    a1.text(15, 1, "jitter band (> 5 Hz)", ha="center", va="top", transform=a1.get_xaxis_transform(),
            fontsize=8, color=TEXT2)
    for r, color, label in zip(runs, COLORS, labels):
        f, p = np.array(r[cond]["freq"]), np.array(r[cond]["spectrum"])
        k = max(1, int(round(0.25 / (f[1] - f[0]))))  # average into 0.25 Hz bins: readable, not noisy
        n = (len(f) - 1) // k * k
        fb, pb = f[1:n + 1].reshape(-1, k).mean(1), p[1:n + 1].reshape(-1, k).mean(1)
        a1.plot(fb, pb / p[1:].sum(), color=color, lw=1.8,
                label=f"{label}: {100 * r[cond]['jitter']:.0f}% above 5 Hz")
    a1.set_yscale("log")
    a1.set_xlim(0, 25)
    a1.set_xlabel("frequency (Hz)")
    a1.set_ylabel("share of power (log)")
    a1.set_title("Where the leg commands' motion sits in frequency", loc="left", fontsize=10)
    a1.legend(frameon=False, fontsize=8, loc="lower left")
    clean(a1, "both")

    v = np.linspace(0, 0.8, 161)
    for r, color, label in zip(runs, COLORS, labels):
        td = np.sort(np.array(r[cond]["touchdown"]))
        share = 100 * (1 - np.searchsorted(td, v, side="right") / len(td))  # % of touchdowns faster than v
        a2.plot(v, share, color=color, lw=1.8,
                label=f"{label}: mean {r[cond]['touchdown_mean']:.2f}, p95 {r[cond]['touchdown_p95']:.2f} m/s")
    a2.set_xlim(0, 0.8)
    a2.set_ylim(0, None)
    a2.set_xlabel("downward foot speed at touchdown (m/s)")
    a2.set_ylabel("% of touchdowns faster than this")
    a2.set_title("How hard the feet land", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=8, loc="upper right")
    clean(a2)
    fig.text(0.985, 0.015, f"randomized physics + pushes, {runs[0][cond]['episodes']} robots × 20 s", ha="right", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out)


def save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="2-3 JSON prefixes, each with <prefix>_nom.json and <prefix>_rand.json")
    ap.add_argument("--labels", nargs="+", default=["before", "with smoothness rewards"])
    ap.add_argument("--metrics", default="media/walk_smooth_metrics.png")
    ap.add_argument("--spectrum", default="media/walk_smooth_spectrum.png")
    ap.add_argument("--note", default="", help="text before the subtitle, e.g. the motor model")
    ap.add_argument("--colors", nargs="+", choices=sorted(NAMED_COLORS), help="one colour name per run")
    args = ap.parse_args()
    global NOTE, COLORS
    if args.colors:
        if len(args.colors) != len(args.runs):
            ap.error("give one --colors name per run")
        COLORS = tuple(NAMED_COLORS[c] for c in args.colors)
    NOTE = f"{args.note} · " if args.note else ""
    style()
    if not 2 <= len(args.runs) <= len(COLORS) or len(args.labels) != len(args.runs):
        ap.error(f"give 2-{len(COLORS)} --runs and one label per run")
    runs = [load(r) for r in args.runs]
    plot_metrics(runs, args.labels, args.metrics)
    if args.spectrum != "none":
        plot_spectrum(runs, args.labels, args.spectrum)


if __name__ == "__main__":
    main()
