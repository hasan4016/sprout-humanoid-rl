"""Record a "watch it learn" video: the same robots, run by checkpoints from different points in training.

    MUJOCO_GL=egl python scripts/record_progress.py logs/<run> --iterations 0 100 200 600 3000 \
        --out media/training_progress.mp4 --gif media/training_progress.gif

Iteration 0 is the untrained network with the random exploration noise it starts training with
(standard deviation 1.0), i.e. what the robots do at the very beginning of training.
Every segment uses the same seed, so the robots get identical commands, pushes and physics; only the
policy changes. Robots that fall leave a red ghost, labelled with the cause, for a couple of seconds.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from play import load_policy, make_env  # noqa: E402
from sprout_rl.ppo import ActorCritic, PPOConfig  # noqa: E402
from sprout_rl.tasks import TASKS  # noqa: E402
from watch import GHOST_RGBA, add_robot, grid_offsets  # noqa: E402

W, H = 1280, 720
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)
    except OSError:
        return ImageFont.load_default()


def project(scene: mujoco.MjvScene, p: np.ndarray) -> tuple[float, float] | None:
    """World point -> pixel, using the scene's (left) OpenGL camera frustum."""
    c = scene.camera[0]
    fwd, up = np.array(c.forward), np.array(c.up)
    right = np.cross(fwd, up)
    rel = p - np.array(c.pos)
    z = rel @ fwd
    if z <= c.frustum_near:
        return None
    x, y = (rel @ right) * c.frustum_near / z, (rel @ up) * c.frustum_near / z
    half_w = c.frustum_width or 0.5 * (c.frustum_top - c.frustum_bottom) * W / H  # 0 = from aspect ratio
    u = (x - (c.frustum_center - half_w)) / (2 * half_w) * W
    v = (c.frustum_top - y) / (c.frustum_top - c.frustum_bottom) * H
    return u, v


def panel(draw: ImageDraw.ImageDraw, xy, lines, fonts, pad=14):
    x, y = xy
    widths = [draw.textlength(t, font=f) for t, f in zip(lines, fonts)]
    heights = [f.size + 8 for f in fonts]
    draw.rounded_rectangle([x, y, x + max(widths) + 2 * pad, y + sum(heights) + 2 * pad - 8], 10,
                           fill=(15, 18, 24, 190))
    yy = y + pad
    for t, f, h in zip(lines, fonts, heights):
        draw.text((x + pad, yy), t, font=f, fill=(235, 238, 242, 255))
        yy += h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run folder with model_*.pt and progress.csv")
    ap.add_argument("--iterations", type=int, nargs="+", default=[0, 100, 200, 600, 3000])
    ap.add_argument("--seconds", type=float, default=6.0, help="per checkpoint")
    ap.add_argument("--robots", type=int, default=16)
    ap.add_argument("--spacing", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--machine", default="a Mac mini M4 (CPU)", help="shown in the overlay")
    ap.add_argument("--out", default="media/training_progress.mp4")
    ap.add_argument("--gif", help="also write a small GIF (480 px, 8 fps)")
    args = ap.parse_args()

    import imageio

    run = Path(args.run)
    with open(run / "progress.csv") as f:
        rows = {int(r["iteration"]): r for r in csv.DictReader(f)}
    total_it = max(rows)
    big, mid, small = font(30, True), font(21), font(17)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    pert = mujoco.MjvPerturb()
    offsets = grid_offsets(args.robots, args.spacing)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=25, quality=8, macro_block_size=1)
    gif_frames = []
    for seg, it in enumerate(args.iterations):
        if it == 0:  # untrained network + training-time exploration noise
            _, cfg = load_policy(str(next(run.glob("model_*.pt"))))
            env_cls = TASKS[cfg.get("task", "walk")][0]
            torch.manual_seed(cfg.get("seed", 1))
            ac = ActorCritic(env_cls.num_obs, env_cls.num_privileged_obs, env_cls.num_actions,
                             PPOConfig.from_dict(cfg.get("ppo")))
            policy = lambda o: ac.distribution(o).sample()  # noqa: E731
        else:
            ac, cfg = load_policy(str(run / f"model_{it}.pt"))
            policy = ac.act_inference
        env = make_env(cfg, args.robots, randomize=True, seed=args.seed)
        m, datas = env.model, env.datas
        renderer = mujoco.Renderer(m, H, W)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = offsets.mean(0) + [0, 0, 0.3]
        cam.distance, cam.elevation, cam.azimuth = args.spacing * np.sqrt(args.robots) * 1.1, -32, 135
        ghosts_pool = [mujoco.MjData(m) for _ in range(args.robots)]
        ghosts: dict[int, tuple[float, str]] = {}
        prev = np.array([d.qpos.copy() for d in datas])
        falls, ended = 0, 0
        r = rows.get(it, {})
        steps_m = float(r.get("env_steps", 0)) / 1e6
        minutes = float(r.get("wall_time_s", 0)) / 60
        ep_s = float(r.get("mean_episode_length", 0)) * env.dt
        n_steps = int(args.seconds / env.dt)
        for k in range(n_steps):
            t = k * env.dt
            for i, d in enumerate(datas):
                prev[i] = d.qpos
            obs, _ = env.get_obs()
            with torch.no_grad():
                _, _, _, done, info = env.step(policy(torch.as_tensor(obs)).numpy())
            ended += int(done.sum())
            for i, reason in info.get("fall_reasons", {}).items():
                falls += 1
                ghosts_pool[i].qpos[:] = prev[i]
                mujoco.mj_kinematics(m, ghosts_pool[i])
                ghosts[i] = (t + 2.0, reason)
            if k % 2:  # 50 Hz sim -> 25 fps video
                continue
            renderer.update_scene(datas[0], camera=cam, scene_option=opt)
            scn = renderer.scene
            for i in range(1, args.robots):
                add_robot(scn, m, datas[i], opt, pert, offsets[i])
            ghosts = {i: g for i, g in ghosts.items() if g[0] > t}
            for i in ghosts:
                add_robot(scn, m, ghosts_pool[i], opt, pert, offsets[i], GHOST_RGBA)
            img = Image.fromarray(renderer.render()).convert("RGBA")
            over = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(over)
            for i, (_, reason) in ghosts.items():
                uv = project(scn, ghosts_pool[i].qpos[:3] + offsets[i] + [0, 0, 0.45])
                if uv:
                    tw = draw.textlength(reason, font=small)
                    draw.rounded_rectangle([uv[0] - tw / 2 - 6, uv[1] - 13, uv[0] + tw / 2 + 6, uv[1] + 13], 6,
                                           fill=(150, 20, 15, 200))
                    draw.text((uv[0] - tw / 2, uv[1] - 11), reason, font=small, fill=(255, 255, 255, 255))
            if it == 0:
                head = ["Before training (iteration 0)", "untrained network, random exploration actions",
                        "this is where PPO starts"]
            else:
                head = [f"Training iteration {it:,} of {total_it:,}",
                        f"{steps_m:.1f} M simulated steps, {minutes:.0f} min on {args.machine}",
                        f"robots stay up {ep_s:.1f} s of {env.cfg.episode_length_s:.0f} s on average"]
            panel(draw, (20, 20), head, [big, mid, mid])
            panel(draw, (20, H - 108), ["same 16 robots, same commands and pushes in every clip",
                                        f"falls in this clip: {falls}   (red = where a robot fell)"], [small, mid])
            # training progress bar
            bx, by, bw = W - 340, H - 50, 300
            draw.rounded_rectangle([bx, by, bx + bw, by + 14], 7, fill=(255, 255, 255, 70))
            draw.rounded_rectangle([bx, by, bx + max(14, bw * it / total_it), by + 14], 7, fill=(80, 180, 255, 230))
            draw.text((bx, by - 26), f"training progress {100 * it / total_it:.0f}%", font=small,
                      fill=(235, 238, 242, 255))
            frame = np.array(Image.alpha_composite(img, over).convert("RGB"))
            writer.append_data(frame)
            if args.gif and k % 6 == 0:  # 8 fps
                gif_frames.append(Image.fromarray(frame).resize((480, 270), Image.LANCZOS))
        renderer.close()
        print(f"iteration {it:5d}: {falls} falls among {args.robots} robots in {args.seconds:.0f} s")
    writer.close()
    print("wrote", args.out)
    if args.gif:
        pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f in gif_frames]
        pal[0].save(args.gif, save_all=True, append_images=pal[1:], duration=125, loop=0, optimize=True)
        print("wrote", args.gif, f"({Path(args.gif).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
