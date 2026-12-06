"""Plot training curves from one run's progress.csv, or from a run and its continuations.

    python scripts/plot_progress.py logs/<run> --out media/training_curves.png
    python scripts/plot_progress.py logs/<run> logs/<fine-tune run> --labels "" "fine-tune" --out ...

Continuation runs (started with train.py --resume) restart their step counter; it is offset so
the curves join up, and a dashed line marks where each continuation starts. Its first rows are
left out: after a resume every robot restarts at once, so episodes finish in waves (first the
early failures, then a batch of full-length ones), and the logged 200-episode averages show a false
dip and spike until the robots fall out of step.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LINE = "#257de0"  # series color (single series per panel)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
POLICY_DT = 0.02  # s per policy step (50 Hz)


def load(run_dirs: list[str], warmup: int = 150) -> tuple[dict[str, np.ndarray], list[float]]:
    """Concatenate progress.csv files; returns columns and the step (M) where each continuation starts."""
    runs = [list(csv.DictReader(open(Path(d) / "progress.csv"))) for d in run_dirs]
    keys = list(dict.fromkeys(k for rows in runs for k in rows[0]))  # union; a run may lack a column
    cols: dict[str, list[float]] = {k: [] for k in keys}
    starts, offset = [], 0.0
    for i, rows in enumerate(runs):
        if i:
            starts.append(offset / 1e6)
        for key in keys:
            vals = [float(r[key]) if r.get(key) not in (None, "", "nan") else np.nan for r in rows]
            if i and key not in ("iteration", "env_steps", "wall_time_s"):
                vals[:warmup] = [np.nan] * min(warmup, len(vals))
            cols[key].extend(v + offset for v in vals) if key == "env_steps" else cols[key].extend(vals)
        offset = cols["env_steps"][-1]
    return {k: np.asarray(v) for k, v in cols.items()}, starts


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    """Centered moving average that ignores NaNs."""
    ok = np.isfinite(y)
    k = np.ones(n)
    num = np.convolve(np.where(ok, y, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    return np.divide(num, den, out=np.full_like(y, np.nan), where=den > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", help="a run, then any runs resumed from it, in order")
    ap.add_argument("--labels", nargs="*", default=[], help="label for each continuation's start marker")
    ap.add_argument("--out", default="media/training_curves.png")
    ap.add_argument("--smooth", type=int, default=25, help="moving-average window, in logged rows")
    ap.add_argument("--warmup", type=int, default=150,
                    help="rows hidden at the start of each continuation, until the logged averages settle")
    args = ap.parse_args()
    c, starts = load(args.run_dirs, args.warmup)
    steps = c["env_steps"] / 1e6
    if "rew/body_pos" in c:  # motion-tracking run (10 s episodes)
        panels = [("mean_reward", "Episode return", 1.0),
                  ("mean_episode_length", "Episode length before failure (s, max 10)", POLICY_DT),
                  ("rew/body_pos", "Body-position tracking reward per second", 1.0)]
    else:  # walking run (20 s episodes)
        panels = [("mean_reward", "Episode return", 1.0),
                  ("mean_episode_length", "Episode length before falling (s, max 20)", POLICY_DT),
                  ("rew/tracking_lin_vel", "Velocity-tracking reward per second", 1.0),
                  ("rew/feet_contact_phase", "Gait-phase contact reward per second", 1.0)]
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#bbbbbb"})
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.1))
    for i, (ax, (key, title, scale)) in enumerate(zip(axes, panels)):
        y = c[key] * scale
        ax.plot(steps, y, color=LINE, lw=0.6, alpha=0.22)  # raw, one point per logged iteration
        ax.plot(steps, smooth(y, args.smooth), color=LINE, lw=2)  # trend
        for s, label in zip(starts, args.labels + [""] * len(starts)):
            ax.axvline(s, color=TEXT2, lw=1, ls=(0, (4, 3)))
            if label and i == 0:
                ax.text(s, 0.04, f" {label}", transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=8,
                        ha="right", va="bottom")
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)
        ax.set_xlabel("environment steps (millions)")
        ax.set_xlim(0, steps[-1])
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
