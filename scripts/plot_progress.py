"""Plot training curves from a run's progress.csv.

    python scripts/plot_progress.py logs/<run> --out media/training_curves.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="media/training_curves.png")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(Path(args.run_dir) / "progress.csv")))
    col = lambda k: [float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan") for r in rows]  # noqa: E731
    steps = [s / 1e6 for s in col("env_steps")]
    panels = [("mean_reward", "Episode return"), ("mean_episode_length", "Episode length (steps, max 1000)"),
              ("rew/tracking_lin_vel", "Linear-velocity tracking reward / s"),
              ("rew/feet_contact_phase", "Gait-phase contact reward / s")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.2))
    for ax, (key, title) in zip(axes, panels):
        ax.plot(steps, col(key), color="#2a6f97", lw=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("environment steps (M)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
