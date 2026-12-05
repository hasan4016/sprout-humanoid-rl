"""Evaluate or film a motion-tracking policy over whole clips, starting at frame 0.

    python scripts/play_track.py --checkpoint logs/<run>/model_6000.pt --eval --robots 64
    MUJOCO_GL=egl python scripts/play_track.py --checkpoint ... --video media/track_walk.mp4

Eval metrics (per robot, until the clip ends or the robot fails):
  completed      share of robots that reach the end of the clip without a tracking failure
  time to fail   mean time of failure, for robots that failed
  joint error    mean |q - q_ref| over the 25 driven joints, degrees
  body error     mean distance of 15 bodies from the reference (heading-aligned on the torso), cm
  torso drift    mean horizontal distance between the torso and the reference torso, m
The video shows Sprout and, in translucent blue, the reference motion at its true position.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from play import load_policy  # noqa: E402
from sprout_rl.tasks import make_env  # noqa: E402

REF_RGBA = (0.25, 0.55, 1.0, 0.35)


def track_env(cfg, n, randomize, seed, clip=None):
    kw = dict(random_start=False, adaptive_sampling=False, episode_length_s=10_000.0)
    if clip:
        kw["motions"] = (clip,)
    return make_env(cfg, n, randomize, seed, **kw)


def run_eval(ac, cfg, robots: int, randomize: bool, seed: int, clip=None) -> dict:
    env = track_env(cfg, robots, randomize, seed, clip)
    alive = np.ones(robots, dtype=bool)
    fail_t = np.full(robots, np.nan)
    reasons: dict[str, int] = {}
    jerr, berr, drift = [], [], []
    obs, _ = env.get_obs()
    for k in range(int(env.lib.lengths.max()) + 1):
        if not alive.any():
            break
        with torch.no_grad():
            act = ac.act_inference(torch.as_tensor(obs)).numpy()
        obs, _, _, done, info = env.step(act)
        live = alive & ~done
        f = env._ref()
        jerr.append(np.abs(env.q - env.lib.joint_pos[f][:, env.act_idx])[live].mean(1))
        berr.append(np.linalg.norm(env.ref_body_pos - env.body_pos, axis=2)[live].mean(1))
        drift.append(np.linalg.norm((env.ref_anchor_pos - env.root_pos)[live, :2], axis=1))
        for i, r in info.get("fall_reasons", {}).items():
            if alive[i]:
                reasons[r] = reasons.get(r, 0) + 1
        failed = done & ~info["time_outs"] & alive
        fail_t[failed] = (k + 1) * env.dt
        alive &= ~done
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(1)  # noqa: E731
    return {"completed": float(np.mean(np.isnan(fail_t))),
            "time_to_fail": float(np.nanmean(fail_t)) if np.isfinite(fail_t).any() else float("nan"),
            "clip_s": float(env.lib.lengths.max() * env.dt), "joint_deg": float(np.degrees(cat(jerr).mean())),
            "body_cm": float(100 * cat(berr).mean()), "drift_m": float(cat(drift).mean()), "reasons": reasons}


def run_video(ac, cfg, out: str, seconds: float | None, clip=None):
    import imageio

    env = track_env(cfg, 1, False, 0, clip)
    m, d = env.model, env.datas[0]
    ref = mujoco.MjData(m)
    W, H = 1280, 720
    renderer = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    pert = mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.torso_body
    cam.distance, cam.elevation, cam.azimuth = 2.6, -12, 120
    n = int((seconds or env.lib.lengths[0] * env.dt) / env.dt)
    writer = imageio.get_writer(out, fps=25, quality=8, macro_block_size=1)
    obs, _ = env.get_obs()
    for k in range(min(n, env.lib.lengths[0] - 1)):
        with torch.no_grad():
            obs, _, _, done, info = env.step(ac.act_inference(torch.as_tensor(obs)).numpy())
        if done[0] and not info["time_outs"][0]:
            print(f"tracking failed at {k * env.dt:.1f}s: {info['fall_reasons'][0]}")
        if k % 2:
            continue
        f = env._ref()[0]
        ref.qpos[:3], ref.qpos[3:7], ref.qpos[7:] = env.lib.root_pos[f], env.lib.root_quat[f], env.lib.joint_pos[f]
        mujoco.mj_kinematics(m, ref)
        renderer.update_scene(d, camera=cam, scene_option=opt)
        scn = renderer.scene
        start = scn.ngeom
        mujoco.mjv_addGeoms(m, ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
        for g in range(start, scn.ngeom):
            scn.geoms[g].rgba[:] = REF_RGBA
        writer.append_data(renderer.render())
    writer.close()
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--robots", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--clip", help="evaluate on this .npz instead of the training clips")
    ap.add_argument("--video")
    ap.add_argument("--seconds", type=float)
    args = ap.parse_args()
    ac, cfg = load_policy(args.checkpoint)
    if args.eval:
        for randomize in (False, True):
            r = run_eval(ac, cfg, args.robots, randomize, args.seed, args.clip)
            name = "randomized physics + pushes" if randomize else "nominal physics"
            print(f"{name:28s} completed {100 * r['completed']:5.1f}% of {r['clip_s']:.0f}s clip | "
                  f"fail at {r['time_to_fail']:5.1f}s | joint err {r['joint_deg']:4.1f} deg | "
                  f"body err {r['body_cm']:4.1f} cm | torso drift {r['drift_m']:.2f} m | {r['reasons']}")
    if args.video:
        run_video(ac, cfg, args.video, args.seconds, args.clip)
    if not (args.eval or args.video):
        ap.error("pass --eval and/or --video PATH")


if __name__ == "__main__":
    main()
