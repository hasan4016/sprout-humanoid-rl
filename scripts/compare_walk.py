"""Compare two walking policies side by side: same scripted commands, nominal physics.

    MUJOCO_GL=egl python scripts/compare_walk.py --a logs/<old>/model_3000.pt --b logs/<new>/model_3000.pt \
        --labels "before" "smoothness rewards" --video media/walk_compare.mp4 --gif media/walk_compare.gif \
        --plot media/walk_compare.png

The plot shows the left knee's joint target (what the policy commands) and the torso's roll/pitch
rate over a few seconds of steady forward walking: jitter shows up as wiggle on top of the gait wave.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from play import DEMO_SCRIPT, controller_for, load_policy, make_env, scripted_command  # noqa: E402
from sprout_rl.fauna_policy import WALK_CHECKPOINT  # noqa: E402
from sprout_rl import robot  # noqa: E402
from record_progress import font  # noqa: E402

COLORS = ("#f47230", "#257de0")  # a = orange, b = blue (validated categorical slots 2 and 1)
# --colors keeps a policy's colour across figures (as in plot_smooth.py): final policy = aqua, fauna-lab = yellow
NAMED_COLORS = {"orange": "#f47230", "blue": "#257de0", "aqua": "#00b894", "yellow": "#f2a600"}
ENV_CONFIG = "configs/walk_smooth_dc.yaml"  # env settings for "fauna" (set by --env-config)


def load(spec: str):
    """(policy, config) for a checkpoint path, or for "fauna": fauna-lab's walk policy (sim-to-sim)."""
    if spec == "fauna":
        import yaml

        return str(WALK_CHECKPOINT), yaml.safe_load(Path(ENV_CONFIG).read_text())
    return load_policy(spec)


def rollout(ckpt: str, seconds: float, renderer=None, cam=None, opt=None):
    """Run one robot through the demo command script; returns frames and per-step signals."""
    ac, cfg = load(ckpt)
    env = make_env(cfg, 1, randomize=False)
    ctrl = controller_for(ac, env)
    knee = env.cfg.action_scale  # joint-target offset = action_scale * action
    k_idx = robot.LEG_JOINTS.index("left_knee_joint")
    frames, target, wobble = [], [], []
    for step in range(int(seconds / env.dt)):
        env.set_commands(scripted_command(step * env.dt)[None])
        _, _, _, done, _ = env.step(*ctrl(env))
        ctrl.reset(np.flatnonzero(done))
        target.append(env.default_leg_q[k_idx] + knee * env.actions[0, k_idx])
        wobble.append(np.linalg.norm(env.base_ang_vel[0, :2]))
        if renderer is not None and step % 2 == 0:  # 50 Hz -> 25 fps
            renderer.update_scene(env.datas[0], camera=cam, scene_option=opt)
            frames.append(renderer.render())
    return frames, np.array(target), np.array(wobble), env.dt, env.torso_body


def plot(a, b, labels, dt, out, t0=3.0, t1=6.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "text.color": text, "axes.labelcolor": text2,
                         "xtick.color": text2, "ytick.color": text2, "axes.edgecolor": "#bbbbbb"})
    i0, i1 = int(t0 / dt), int(t1 / dt)
    t = np.arange(i0, i1) * dt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for ax, key, title, unit in ((axes[0], 1, "Left knee joint target", "rad"),
                                 (axes[1], 2, "Torso roll/pitch rate", "rad/s")):
        for run, color, label in zip((a, b), COLORS, labels):
            ax.plot(t, run[key][i0:i1], color=color, lw=2 if run is b else 1.4, label=label)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("time (s), walking forward at 0.9 m/s")
        ax.set_ylabel(unit)
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2, frameon=False, borderaxespad=0)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    print("wrote", out)


def main():
    global COLORS, ENV_CONFIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first checkpoint (left), or 'fauna' for fauna-lab's walk policy")
    ap.add_argument("--b", required=True, help="second checkpoint (right), or 'fauna'")
    ap.add_argument("--colors", nargs=2, choices=sorted(NAMED_COLORS), help="colour names for a and b")
    ap.add_argument("--env-config", default=ENV_CONFIG, help="env settings for 'fauna'")
    ap.add_argument("--labels", nargs=2, default=["before", "after"])
    ap.add_argument("--seconds", type=float, default=sum(s[0] for s in DEMO_SCRIPT))
    ap.add_argument("--video")
    ap.add_argument("--gif", help="also write a GIF (half resolution, 10 fps)")
    ap.add_argument("--plot")
    args = ap.parse_args()
    ENV_CONFIG = args.env_config
    if args.colors:
        COLORS = tuple(NAMED_COLORS[c] for c in args.colors)

    w, h = 640, 480
    renderer = cam = opt = None
    if args.video:
        _, cfg = load(args.a)
        m = make_env(cfg, 1, randomize=False).model
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
        renderer = mujoco.Renderer(m, h, w)
        opt = mujoco.MjvOption()
        opt.geomgroup[1] = 0
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.distance, cam.elevation, cam.azimuth = 2.0, -10, 100
    runs = []
    for ck in (args.a, args.b):
        if cam is not None:
            _, cfg = load(ck)
            cam.trackbodyid = make_env(cfg, 1, randomize=False).torso_body
        runs.append(rollout(ck, args.seconds, renderer, cam, opt))
    dt = runs[0][3]
    if args.plot:
        plot(runs[0], runs[1], args.labels, dt, args.plot)
    if args.video:
        import imageio

        f_label = font(24, True)
        writer = imageio.get_writer(args.video, fps=25, quality=6, macro_block_size=1)
        gif = []
        for k, (fa, fb) in enumerate(zip(runs[0][0], runs[1][0])):
            canvas = Image.new("RGB", (2 * w, h))
            for x, frame, label, color in ((0, fa, args.labels[0], COLORS[0]), (w, fb, args.labels[1], COLORS[1])):
                tile = Image.fromarray(frame)
                d = ImageDraw.Draw(tile, "RGBA")
                d.rounded_rectangle([10, 10, 24 + d.textlength(label, font=f_label), 46], 6, fill=(15, 18, 24, 190))
                d.rectangle([10, 10, 16, 46], fill=color)
                d.text((22, 13), label, font=f_label, fill=(240, 240, 240))
                canvas.paste(tile, (x, 0))
            writer.append_data(np.asarray(canvas))
            if args.gif and k % 5 in (0, 2):  # 25 fps -> 10 fps
                gif.append(canvas.resize((w, h // 2), Image.LANCZOS))
        writer.close()
        print("wrote", args.video)
        if args.gif:
            palette = gif[len(gif) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
            q = [g.quantize(palette=palette, dither=Image.Dither.NONE) for g in gif]
            q[0].save(args.gif, save_all=True, append_images=q[1:], duration=100, loop=0, optimize=True)
            print("wrote", args.gif, f"({Path(args.gif).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
