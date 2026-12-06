"""Record a "video wall" of a multi-clip tracking policy: one tile per clip, each with its own camera.

    MUJOCO_GL=egl python scripts/record_styles.py --checkpoint logs/<run>/model_10000.pt \
        --out media/track_styles.mp4 --gif media/track_styles.gif

Robot i plays clip i from its first frame. The translucent blue figure is the reference motion
(what the policy is asked to do); the solid robot is the physics simulation driven by the policy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from play import load_policy  # noqa: E402
from play_track import REF_RGBA, track_env  # noqa: E402
from record_progress import font  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--tile", type=int, nargs=2, default=[480, 270], metavar=("W", "H"))
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--randomize", action="store_true", help="randomized physics + pushes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="media/track_styles.mp4")
    ap.add_argument("--gif", help="also write a GIF (half resolution, 8 fps, 64 shared colors)")
    ap.add_argument("--gif-seconds", type=float, default=8.0, help="GIF length (keeps it a few MB for a README)")
    ap.add_argument("--title", default="One policy, 9 human walking styles  |  Sprout in MuJoCo")
    args = ap.parse_args()

    import imageio

    ac, cfg = load_policy(args.checkpoint)
    probe = track_env(cfg, 1, False, 0)
    names = probe.lib.names
    n = len(names)
    env = track_env(cfg, n, args.randomize, args.seed)
    m, datas = env.model, env.datas
    tw, th = args.tile
    rows = int(np.ceil(n / args.cols))
    title_h = 44
    W, H = tw * args.cols, th * rows + title_h
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, tw), max(m.vis.global_.offheight, th)
    renderer = mujoco.Renderer(m, th, tw)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    pert = mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.torso_body
    cam.distance, cam.elevation, cam.azimuth = 2.4, -14, 120
    refs = [mujoco.MjData(m) for _ in range(n)]
    falls = np.zeros(n, dtype=int)
    f_label, f_title, f_small = font(20, True), font(22, True), font(15)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=25, quality=6, macro_block_size=1)
    gif = []
    obs, _ = env.get_obs()
    steps = int(args.seconds / env.dt)
    for k in range(steps):
        with torch.no_grad():
            obs, _, _, done, info = env.step(ac.act_inference(torch.as_tensor(obs)).numpy())
        falls += done & ~info["time_outs"]
        if k % 2:  # 50 Hz -> 25 fps
            continue
        canvas = Image.new("RGB", (W, H), (18, 22, 30))
        f = env._ref()
        for i in range(n):
            ref = refs[i]
            ref.qpos[:3], ref.qpos[3:7], ref.qpos[7:] = env.lib.root_pos[f[i]], env.lib.root_quat[f[i]], env.lib.joint_pos[f[i]]
            mujoco.mj_kinematics(m, ref)
            renderer.update_scene(datas[i], camera=cam, scene_option=opt)
            scn = renderer.scene
            start = scn.ngeom
            mujoco.mjv_addGeoms(m, ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
            for g in range(start, scn.ngeom):
                scn.geoms[g].rgba[:] = REF_RGBA
            tile = Image.fromarray(renderer.render())
            d = ImageDraw.Draw(tile, "RGBA")
            label = names[i].replace("_", " ")
            d.rounded_rectangle([8, 8, 16 + d.textlength(label, font=f_label), 38], 6, fill=(15, 18, 24, 190))
            d.text((12, 11), label, font=f_label, fill=(240, 240, 240))
            if falls[i]:
                txt = f"fell {falls[i]}x"
                d.text((tw - 12 - d.textlength(txt, font=f_small), 14), txt, font=f_small, fill=(255, 120, 110))
            canvas.paste(tile, ((i % args.cols) * tw, title_h + (i // args.cols) * th))
        d = ImageDraw.Draw(canvas)
        d.text((14, 10), args.title, font=f_title, fill=(240, 240, 240))
        legend = "solid = simulated robot   blue = human reference"
        d.text((W - 14 - d.textlength(legend, font=f_small), 15), legend, font=f_small, fill=(150, 190, 255))
        frame = np.asarray(canvas)
        writer.append_data(frame)
        if args.gif and k * env.dt < args.gif_seconds and (k // 2) % 25 in (0, 3, 6, 9, 12, 15, 18, 21):  # ~8 fps
            gif.append(canvas.resize((W // 2, H // 2), Image.LANCZOS))
    writer.close()
    renderer.close()
    print("wrote", args.out, "| falls per clip:", dict(zip(names, falls.tolist())))
    if args.gif:
        # one palette for all frames compresses much better than a palette per frame
        palette = gif[len(gif) // 2].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
        q = [g.quantize(palette=palette, dither=Image.Dither.NONE) for g in gif]
        q[0].save(args.gif, save_all=True, append_images=q[1:], duration=125, loop=0, optimize=True)
        print("wrote", args.gif, f"({Path(args.gif).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
