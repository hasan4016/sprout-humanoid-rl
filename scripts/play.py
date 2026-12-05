"""Run a trained policy: interactive viewer, MP4 video, or quantitative evaluation.

    # interactive (arrow keys: forward/back & turn, , . : sidestep, space: stop)
    python scripts/play.py --checkpoint logs/<run>/model_6000.pt --viewer
    # video with a scripted command sequence
    MUJOCO_GL=egl python scripts/play.py --checkpoint ... --video videos/demo.mp4
    # evaluation over many robots / commands (with domain randomization and pushes)
    python scripts/play.py --checkpoint ... --eval --episodes 64
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sprout_rl.tasks import TASKS  # noqa: E402
from sprout_rl.tasks import make_env as _make_env  # noqa: E402
from sprout_rl.ppo import ActorCritic, PPOConfig  # noqa: E402

# (seconds, vx, vy, wz): forward, faster, turn, sidestep, backward, stop
DEMO_SCRIPT = [(3, 0.5, 0, 0), (3, 0.9, 0, 0), (4, 0.5, 0, 0.8), (3, 0, 0.3, 0), (3, -0.4, 0, 0), (2, 0, 0, 0)]


def load_policy(path: str):
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    env_cls = TASKS[cfg.get("task", "walk")][0]
    ac = ActorCritic(env_cls.num_obs, env_cls.num_privileged_obs, env_cls.num_actions,
                     PPOConfig.from_dict(cfg.get("ppo")))
    ac.load_state_dict(ck["model"])
    ac.eval()
    return ac, cfg


def make_env(cfg: dict, num_envs: int, randomize: bool, seed: int = 0):
    return _make_env(cfg, num_envs, randomize, seed)


def scripted_command(t: float) -> np.ndarray:
    for dur, vx, vy, wz in DEMO_SCRIPT:
        if t < dur:
            return np.array([vx, vy, wz])
        t -= dur
    return np.zeros(3)


def run_video(ac, cfg, out: str, fps: int = 50):
    import imageio
    import mujoco

    env = make_env(cfg, 1, randomize=False)
    m, d = env.model, env.datas[0]
    renderer = mujoco.Renderer(m, 720, 1280)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0  # hide collision meshes
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.torso_body
    cam.distance, cam.elevation, cam.azimuth = 2.2, -15, 135
    total = sum(s[0] for s in DEMO_SCRIPT)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, quality=8, macro_block_size=1)
    obs, _ = env.get_obs()
    for step in range(int(total / env.dt)):
        env.set_commands(scripted_command(step * env.dt)[None])
        obs, _ = env.get_obs()
        with torch.no_grad():
            act = ac.act_inference(torch.as_tensor(obs)).numpy()
        obs, _, _, done, _ = env.step(act)
        renderer.update_scene(d, camera=cam, scene_option=opt)
        writer.append_data(renderer.render())
        if done[0]:
            print(f"robot fell at t={step * env.dt:.1f}s")
    writer.close()
    print("wrote", out)


def run_viewer(ac, cfg):
    import mujoco.viewer

    env = make_env(cfg, 1, randomize=False)
    cmd = np.zeros(3)
    keys = {265: (0, 0.1), 264: (0, -0.1), 263: (2, 0.2), 262: (2, -0.2), 44: (1, 0.1), 46: (1, -0.1)}

    def on_key(k):
        if k == 32:
            cmd[:] = 0
        elif k in keys:
            i, dv = keys[k]
            cmd[i] = np.round(cmd[i] + dv, 2)
        print(f"command vx={cmd[0]:+.1f} vy={cmd[1]:+.1f} wz={cmd[2]:+.1f}")

    with mujoco.viewer.launch_passive(env.model, env.datas[0], key_callback=on_key) as v:
        v.opt.geomgroup[1] = 0
        while v.is_running():
            t0 = time.time()
            env.set_commands(cmd[None])
            obs, _ = env.get_obs()
            with torch.no_grad():
                env.step(ac.act_inference(torch.as_tensor(obs)).numpy())
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


def run_eval(ac, cfg, episodes: int, seed: int):
    """Robots with randomized physics and pushes follow random commands for a full episode."""
    env = make_env(cfg, episodes, randomize=True, seed=seed)
    steps = env.cfg.max_episode_steps
    alive = np.ones(episodes, dtype=bool)
    lin_err, yaw_err = [], []
    obs, _ = env.get_obs()
    for _ in range(steps):
        with torch.no_grad():
            act = ac.act_inference(torch.as_tensor(obs)).numpy()
        cmd = env.commands.copy()
        obs, _, _, done, info = env.step(act)
        survived = alive & ~done
        lin_err.append(np.linalg.norm(cmd[survived, :2] - env.base_lin_vel[survived, :2], axis=1))
        yaw_err.append(np.abs(cmd[survived, 2] - env.base_ang_vel[survived, 2]))
        alive &= ~(done & ~info["time_outs"])
    lin, yaw = np.concatenate(lin_err), np.concatenate(yaw_err)
    print(f"episodes: {episodes} x {env.cfg.episode_length_s:.0f}s, pushes up to {env.cfg.push_vel} m/s")
    print(f"survival rate:            {alive.mean() * 100:.1f}%")
    print(f"lin. velocity error (xy): {lin.mean():.3f} m/s (median {np.median(lin):.3f})")
    print(f"yaw rate error:           {yaw.mean():.3f} rad/s (median {np.median(yaw):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    ac, cfg = load_policy(args.checkpoint)
    if args.video:
        run_video(ac, cfg, args.video)
    if args.eval:
        run_eval(ac, cfg, args.episodes, args.seed)
    if args.viewer:
        run_viewer(ac, cfg)
    if not (args.video or args.eval or args.viewer):
        ap.error("pass --viewer, --video PATH or --eval")


if __name__ == "__main__":
    main()
