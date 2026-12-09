"""Run a trained policy: interactive viewer, MP4 video, or quantitative evaluation.

    # interactive (arrows: forward/back & turn, , . : sidestep, space: stop, P: push, Q: quit)
    python scripts/play.py --checkpoint logs/<run>/model_6000.pt --viewer
    # video with a scripted command sequence
    MUJOCO_GL=egl python scripts/play.py --checkpoint ... --video videos/demo.mp4
    # evaluation over many robots / commands (with domain randomization and pushes)
    python scripts/play.py --checkpoint ... --eval --episodes 64
    # fauna-lab's own walk policy (Isaac Lab) on our MuJoCo robot: sim-to-sim. Any mode above works.
    python scripts/play.py --fauna-walk --eval --episodes 64
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sprout_rl import robot  # noqa: E402
from sprout_rl.fauna_policy import WALK_CHECKPOINT, FaunaController  # noqa: E402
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


class _OurController:
    """Our own policies: leg actions from the env's observation, the rest of the body at its default pose."""

    def __init__(self, ac):
        self.ac = ac

    def reset(self, ids) -> None:
        pass

    def __call__(self, env):
        obs, _ = env.get_obs()
        with torch.no_grad():
            return self.ac.act_inference(torch.as_tensor(obs)).numpy(), None


def controller_for(policy, env):
    """policy: our ActorCritic, or the path of a fauna-lab walk checkpoint (sim-to-sim)."""
    if isinstance(policy, (str, Path)):
        return FaunaController(env, policy)
    return _OurController(policy)


def with_dc_motors(cfg: dict) -> dict:
    """The same config with fauna-lab's motor model: DC torque-speed curve and a 1-2 physics-step
    (5-10 ms) delay. Lets a policy trained with ideal motors be tested under realistic ones."""
    cfg = dict(cfg)
    cfg["env"] = {**(cfg.get("env") or {}), "motor_model": "dc", "motor_delay_steps": [1, 2]}
    return cfg


def exit_after_viewer():
    """Leave right after the viewer window closes. Normal interpreter shutdown can segfault in
    MuJoCo's GLFW viewer on Wayland desktops, after all work is done; skipping the teardown avoids it."""
    import os

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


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
    ctrl = controller_for(ac, env)
    for step in range(int(total / env.dt)):
        env.set_commands(scripted_command(step * env.dt)[None])
        _, _, _, done, _ = env.step(*ctrl(env))
        ctrl.reset(np.flatnonzero(done))
        renderer.update_scene(d, camera=cam, scene_option=opt)
        writer.append_data(renderer.render())
        if done[0]:
            print(f"robot fell at t={step * env.dt:.1f}s")
    writer.close()
    print("wrote", out)


def run_viewer(ac, cfg, title: str = ""):
    """Live MuJoCo window. Arrows: forward/back and turn; , . : sidestep; space: stop; P: push; Q: quit."""
    import mujoco
    import mujoco.viewer

    env = make_env(cfg, 1, randomize=False)
    d = env.datas[0]
    cmd = np.zeros(3)
    keys = {265: (0, 0.1), 264: (0, -0.1), 263: (2, 0.2), 262: (2, -0.2), 44: (1, 0.1), 46: (1, -0.1)}
    state = {"quit": False, "push": False, "falls": 0, "msg": ""}

    def on_key(k):
        if k == 32:
            cmd[:] = 0
        elif k in keys:
            i, dv = keys[k]
            cmd[i] = np.clip(np.round(cmd[i] + dv, 2), *[(-0.5, 1.0), (-0.4, 0.4), (-1.0, 1.0)][i])
        elif k == ord("P"):
            state["push"] = True
        elif k == ord("Q"):
            state["quit"] = True

    rng = np.random.default_rng()
    ctrl = controller_for(ac, env)
    with mujoco.viewer.launch_passive(env.model, d, key_callback=on_key, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.opt.geomgroup[1] = 0
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.torso_body
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.5, -15, 135
        while v.is_running() and not state["quit"]:
            t0 = time.time()
            with v.lock():
                if state["push"]:
                    kick = rng.uniform(-0.6, 0.6, 2)
                    d.qvel[0:2] += kick
                    state["push"], state["msg"] = False, f"pushed {np.linalg.norm(kick):.2f} m/s"
                env.set_commands(cmd[None])
                _, _, _, done, info = env.step(*ctrl(env))
                ctrl.reset(np.flatnonzero(done))
                if done[0] and not info["time_outs"][0]:
                    state["falls"] += 1
                    state["msg"] = f"fell: {info['fall_reasons'][0]} (respawned)"
            v.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 "command\nforward\nsideways\nturn\n\nmeasured speed\nfalls",
                 f"\n{cmd[0]:+.1f} m/s\n{cmd[1]:+.1f} m/s\n{cmd[2]:+.1f} rad/s\n\n"
                 f"{env.base_lin_vel[0, 0]:+.2f} m/s\n{state['falls']}"),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 "arrows\n, .\nspace\nP\nQ", "forward / back, turn\nsidestep\nstop\npush the robot\nquit"),
                (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, title, state["msg"]),
            ])
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


def run_eval(ac, cfg, episodes: int, seed: int, randomize: bool = True) -> dict:
    """Robots follow random commands for a full episode, with randomized physics and pushes by default.
    Prints the results and returns them (plus the action spectrum and touchdown speeds, for plots)."""
    env = make_env(cfg, episodes, randomize=randomize, seed=seed)  # randomize=False also disables pushes and noise
    steps = env.cfg.max_episode_steps
    alive = np.ones(episodes, dtype=bool)
    lin_err, yaw_err = [], []
    touch, measured = 0, 0  # robot-steps with the legs in contact / robot-steps measured
    # smoothness: joint accelerations, torso wobble/bounce, foot touchdown speeds, action history
    dt = env.dt
    acc, wobble, bounce, touchdown = [], [], [], []
    act_hist = np.zeros((steps, episodes, env.actions.shape[1]))
    prev_dq, prev_contact, prev_sole_z = env.dq.copy(), env.contact.copy(), env.sole_pos[:, :, 2].copy()
    left, right = set(robot.leg_geoms(env.model, "left")), set(robot.leg_geoms(env.model, "right"))
    ctrl = controller_for(ac, env)
    for k in range(steps):
        act, other = ctrl(env)
        cmd = env.commands.copy()
        _, _, _, done, info = env.step(act, other)
        ctrl.reset(np.flatnonzero(done))
        survived = alive & ~done
        act_hist[k] = env.actions * env.cfg.action_scale  # joint-target offsets (rad)
        if k:
            acc.append(np.sqrt(np.mean(((env.dq - prev_dq) / dt)[survived] ** 2, 1)))
            landed = env.contact & ~prev_contact & survived[:, None]
            touchdown.append(-((env.sole_pos[:, :, 2] - prev_sole_z) / dt)[landed])
        wobble.append(np.linalg.norm(env.base_ang_vel[survived, :2], axis=1))
        bounce.append(np.abs(env.base_lin_vel[survived, 2]))
        prev_dq, prev_contact, prev_sole_z = env.dq.copy(), env.contact.copy(), env.sole_pos[:, :, 2].copy()
        lin_err.append(np.linalg.norm(cmd[survived, :2] - env.base_lin_vel[survived, :2], axis=1))
        yaw_err.append(np.abs(cmd[survived, 2] - env.base_ang_vel[survived, 2]))
        for i in np.flatnonzero(survived):
            touch += robot.leg_contact_depth(env.model, env.datas[i], left, right) > 0
        measured += int(survived.sum())
        alive &= ~(done & ~info["time_outs"])
    lin, yaw = np.concatenate(lin_err), np.concatenate(yaw_err)
    cond = f"randomized physics, pushes up to {env.cfg.push_vel} m/s" if randomize else "nominal physics"
    if env.cfg.motor_model != "ideal" or env.cfg.motor_delay_steps[1]:
        lo, hi = env.cfg.motor_delay_steps
        cond += f", {env.cfg.motor_model} motors, {lo}-{hi} step delay"
    print(f"episodes: {episodes} x {env.cfg.episode_length_s:.0f}s, {cond}")
    print(f"survival rate:            {alive.mean() * 100:.1f}%")
    print(f"lin. velocity error (xy): {lin.mean():.3f} m/s (median {np.median(lin):.3f})")
    print(f"yaw rate error:           {yaw.mean():.3f} rad/s (median {np.median(yaw):.3f})")
    print(f"legs touching:            {100 * touch / max(measured, 1):.1f}% of the time")
    # share of the joint-target signal's power above 5 Hz (the gait itself is ~1.4 Hz): jitter
    a = act_hist[:, alive] - act_hist[:, alive].mean(0)
    power = np.abs(np.fft.rfft(a, axis=0)) ** 2
    freq = np.fft.rfftfreq(len(a), dt)
    jitter = power[freq > 5.0].sum() / max(power[freq > 0].sum(), 1e-12)
    td = np.concatenate(touchdown)
    print("smoothness (lower is smoother):")
    print(f"  action jitter (>5 Hz):  {100 * jitter:.1f}% of joint-target power")
    print(f"  joint acceleration:     {np.concatenate(acc).mean():.0f} rad/s^2 (RMS over leg joints)")
    print(f"  torso wobble:           {np.concatenate(wobble).mean():.2f} rad/s (roll/pitch rate)")
    print(f"  torso bounce:           {np.concatenate(bounce).mean():.3f} m/s (vertical speed)")
    print(f"  foot touchdown speed:   {td.mean():.2f} m/s (p95 {np.percentile(td, 95):.2f})")
    spectrum = power.mean(axis=(1, 2))  # averaged over robots and joints
    return {"randomized": randomize, "episodes": episodes, "seed": seed, "motor_model": env.cfg.motor_model,
            "motor_delay_steps": list(env.cfg.motor_delay_steps),
            "survival": float(alive.mean()), "lin_vel_err": float(lin.mean()), "yaw_rate_err": float(yaw.mean()),
            "legs_touching": touch / max(measured, 1), "jitter": float(jitter),
            "joint_acc": float(np.concatenate(acc).mean()), "torso_wobble": float(np.concatenate(wobble).mean()),
            "torso_bounce": float(np.concatenate(bounce).mean()), "touchdown_mean": float(td.mean()),
            "touchdown_p95": float(np.percentile(td, 95)),
            "freq": freq.tolist(), "spectrum": spectrum.tolist(), "touchdown": np.round(td, 4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint")
    src.add_argument("--fauna-walk", nargs="?", const=str(WALK_CHECKPOINT), metavar="MODEL_PT",
                     help="run fauna-lab's walk policy instead (default: its shipped example checkpoint)")
    ap.add_argument("--env-config", default="configs/walk_smooth_dc.yaml",
                    help="with --fauna-walk: training config whose env settings to use (default: the realistic-"
                         "motor setup our final policy was evaluated with)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--nominal", action="store_true", help="eval without domain randomization or pushes")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--json", help="with --eval: also save the results here (for scripts/plot_smooth.py)")
    ap.add_argument("--dc-motors", action="store_true",
                    help="run with fauna-lab's DC motor model and 5-10 ms motor delay, whatever the policy was "
                         "trained with")
    args = ap.parse_args()
    if args.fauna_walk:
        import yaml

        ac, cfg = args.fauna_walk, yaml.safe_load(Path(args.env_config).read_text())
    else:
        ac, cfg = load_policy(args.checkpoint)
    if args.dc_motors:
        cfg = with_dc_motors(cfg)
    if args.video:
        run_video(ac, cfg, args.video)
    if args.eval:
        res = run_eval(ac, cfg, args.episodes, args.seed, randomize=not args.nominal)
        if args.json:
            import json

            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps({"checkpoint": args.checkpoint or args.fauna_walk, **res}))
    if args.viewer:
        run_viewer(ac, cfg, title="fauna-lab policy (Isaac Lab)" if args.fauna_walk
                   else f"policy: {Path(args.checkpoint).parent.name}")
        exit_after_viewer()
    if not (args.video or args.eval or args.viewer):
        ap.error("pass --viewer, --video PATH or --eval")


if __name__ == "__main__":
    main()
