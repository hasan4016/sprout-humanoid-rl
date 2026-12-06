"""Evaluate or film a motion-tracking policy over whole clips, starting at frame 0.

    python scripts/play_track.py --checkpoint logs/<run>/model_6000.pt --eval --robots 64
    MUJOCO_GL=egl python scripts/play_track.py --checkpoint ... --video media/track_walk.mp4
    python scripts/play_track.py --checkpoint ... --viewer      # live window (arrows switch clip, G ghost, P push, R restart, Q quit)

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
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from play import exit_after_viewer, load_policy  # noqa: E402
from sprout_rl import robot  # noqa: E402
from sprout_rl.tasks import make_env  # noqa: E402

REF_RGBA = (0.25, 0.55, 1.0, 0.35)


def track_env(cfg, n, randomize, seed, clip=None):
    kw = dict(random_start=False, adaptive_sampling=False, episode_length_s=10_000.0)
    if clip:
        kw["motions"] = (clip,)
    return make_env(cfg, n, randomize, seed, **kw)


def run_eval(ac, cfg, robots: int, randomize: bool, seed: int, clip=None) -> dict:
    """Every robot plays its clip (robot i -> clip i mod N) from the first frame to the end.

    Returns overall numbers plus a per-clip breakdown in "per_clip"."""
    env = track_env(cfg, robots, randomize, seed, clip)
    alive = np.ones(robots, dtype=bool)
    fail_t = np.full(robots, np.nan)
    reasons: dict[str, int] = {}
    n = np.zeros(robots)  # steps measured per robot
    jsum, bsum, dsum = np.zeros(robots), np.zeros(robots), np.zeros(robots)
    touch = np.zeros(robots)  # steps with the left and right leg in contact
    left, right = set(robot.leg_geoms(env.model, "left")), set(robot.leg_geoms(env.model, "right"))
    obs, _ = env.get_obs()
    for k in range(int(env.lib.lengths.max()) + 1):
        if not alive.any():
            break
        with torch.no_grad():
            act = ac.act_inference(torch.as_tensor(obs)).numpy()
        obs, _, _, done, info = env.step(act)
        live = alive & ~done
        f = env._ref()
        n += live
        jsum += np.where(live, np.abs(env.q - env.lib.joint_pos[f][:, env.act_idx]).mean(1), 0)
        bsum += np.where(live, np.linalg.norm(env.ref_body_pos - env.body_pos, axis=2).mean(1), 0)
        dsum += np.where(live, np.linalg.norm((env.ref_anchor_pos - env.root_pos)[:, :2], axis=1), 0)
        for i in np.flatnonzero(live):
            touch[i] += robot.leg_contact_depth(env.model, env.datas[i], left, right) > 0
        for i, r in info.get("fall_reasons", {}).items():
            if alive[i]:
                reasons[r] = reasons.get(r, 0) + 1
        failed = done & ~info["time_outs"] & alive
        fail_t[failed] = (k + 1) * env.dt
        alive &= ~done

    def summary(sel):
        m = n[sel].sum() or 1
        ft = fail_t[sel]
        return {"robots": int(sel.sum()), "completed": float(np.mean(np.isnan(ft))),
                "time_to_fail": float(np.nanmean(ft)) if np.isfinite(ft).any() else float("nan"),
                "joint_deg": float(np.degrees(jsum[sel].sum() / m)), "body_cm": float(100 * bsum[sel].sum() / m),
                "drift_m": float(dsum[sel].sum() / m), "legs_touch": float(touch[sel].sum() / m)}

    out = summary(np.ones(robots, dtype=bool))
    out.update(clip_s=float(env.lib.lengths.max() * env.dt), reasons=reasons,
               per_clip={name: summary(env.clip == c) | {"clip_s": float(env.lib.lengths[c] * env.dt)}
                         for c, name in enumerate(env.lib.names)})
    return out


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


def run_viewer(ac, cfg, clip=None):
    """Live window: Sprout tracks the clip in a loop; the reference is the blue ghost.

    Left/right arrows: previous/next clip   G: show/hide the reference   P: push   R: restart   Q: quit
    """
    import mujoco.viewer

    env = track_env(cfg, 1, False, 0, clip)
    m, d = env.model, env.datas[0]
    ref = mujoco.MjData(m)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    pert = mujoco.MjvPerturb()
    state = {"quit": False, "ghost": True, "push": False, "restart": False, "switch": 0, "fails": 0, "msg": ""}

    def on_key(k):
        key = {ord("Q"): "quit", ord("P"): "push", ord("R"): "restart"}.get(k)
        if key:
            state[key] = True
        elif k == ord("G"):
            state["ghost"] = not state["ghost"]
        elif k in (262, 263):  # right / left arrow: next / previous clip
            state["switch"] = 1 if k == 262 else -1

    rng = np.random.default_rng()
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key, show_left_ui=False, show_right_ui=False) as v:
        v.opt.geomgroup[1] = 0
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.torso_body
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.6, -12, 120
        obs, _ = env.get_obs()
        while v.is_running() and not state["quit"]:
            t0 = time.time()
            with v.lock():
                if state["switch"]:
                    env.clip_offset = (env.clip_offset + state["switch"]) % env.lib.num_clips
                    state["switch"], state["restart"], state["fails"] = 0, True, 0
                if state["restart"]:
                    env.reset_all()
                    obs, _ = env.get_obs()
                    state["restart"], state["msg"] = False, "restarted"
                if state["push"]:
                    kick = rng.uniform(-0.5, 0.5, 2)
                    d.qvel[0:2] += kick
                    state["push"], state["msg"] = False, f"pushed {np.linalg.norm(kick):.2f} m/s"
                with torch.no_grad():
                    obs, _, _, done, info = env.step(ac.act_inference(torch.as_tensor(obs)).numpy())
                if done[0] and not info["time_outs"][0]:
                    state["fails"] += 1
                    state["msg"] = f"lost the motion: {info['fall_reasons'][0]} (restarted)"
                f = env._ref()[0]
                jerr = np.degrees(np.abs(env.q[0] - env.lib.joint_pos[f, env.act_idx]).mean())
                berr = 100 * np.linalg.norm(env.ref_body_pos[0] - env.body_pos[0], axis=1).mean()
                v.user_scn.ngeom = 0
                if state["ghost"]:
                    ref.qpos[:3], ref.qpos[3:7] = env.lib.root_pos[f], env.lib.root_quat[f]
                    ref.qpos[7:] = env.lib.joint_pos[f]
                    mujoco.mj_kinematics(m, ref)
                    mujoco.mjv_addGeoms(m, ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, v.user_scn)
                    for g in range(v.user_scn.ngeom):
                        v.user_scn.geoms[g].rgba[:] = REF_RGBA
            v.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "clip\ntime\njoint error\nbody error\nlost motion",
                 f"{env.lib.names[env.clip[0]]} ({env.clip[0] + 1}/{env.lib.num_clips})\n"
                 f"{env.t[0] * env.dt:5.1f} / {env.lib.lengths[env.clip[0]] * env.dt:.0f} s\n"
                 f"{jerr:.1f} deg\n{berr:.1f} cm\n{state['fails']} times"),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "left / right\nG\nP\nR\nQ",
                 "previous / next clip\nshow / hide reference (blue)\npush the robot\nrestart clip\nquit"),
                (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, state["msg"], ""),
            ])
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


def plot_eval(nominal: dict, randomized: dict, out: str):
    """Per-clip chart: share of clips completed (nominal vs randomized) and body-position error."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, text, text2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    names = sorted(nominal["per_clip"], key=lambda c: (nominal["per_clip"][c]["completed"],
                                                       randomized["per_clip"][c]["completed"]))
    y = np.arange(len(names))
    plt.rcParams.update({"font.size": 9, "text.color": text, "axes.labelcolor": text2,
                         "xtick.color": text2, "ytick.color": text})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 0.36 * len(names) + 1.6), sharey=True,
                                 gridspec_kw={"width_ratios": [2.2, 1]})
    h = 0.38
    for off, res, color, label in ((h / 2 + 0.01, nominal, blue, "nominal physics"),
                                   (-h / 2 - 0.01, randomized, orange, "randomized physics + pushes")):
        vals = [100 * res["per_clip"][c]["completed"] for c in names]
        a1.barh(y + off, vals, height=h, color=color, label=f"{label} ({100 * res['completed']:.0f}% overall)")
        for yi, v in zip(y, vals):
            if v < 100:  # label only the clips that fall short; the rest reach the 100% line
                a1.text(v + 1, yi + off, f"{v:.0f}%", va="center", fontsize=8, color=text2)
    a1.set_xlim(0, 108)
    a1.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    a1.set_title(f"Clips completed ({nominal['per_clip'][names[0]]['robots']} robots per style, "
                 f"{nominal['clip_s']:.0f} s each)", loc="left", fontsize=10)
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2, frameon=False, fontsize=8.5,
              handlelength=1.2, borderaxespad=0)
    err = [nominal["per_clip"][c]["body_cm"] for c in names]
    a2.barh(y, err, height=0.5, color=blue)
    for yi, v in zip(y, err):
        a2.text(v + 0.1, yi, f"{v:.1f}", va="center", fontsize=8, color=text2)
    a2.set_xlim(0, max(err) * 1.25)
    a2.set_title("Body-position error (cm, nominal)", loc="left", fontsize=10)
    a1.set_yticks(y, [c.replace("highknees", "high knees") for c in names])
    for ax in (a1, a2):
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--robots", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--clip", help="evaluate on this .npz instead of the training clips")
    ap.add_argument("--video")
    ap.add_argument("--viewer", action="store_true", help="live MuJoCo window")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--plot", help="with --eval and several clips: save a per-clip results chart (PNG)")
    args = ap.parse_args()
    ac, cfg = load_policy(args.checkpoint)
    if args.eval:
        results = {}
        for randomize in (False, True):
            r = results[randomize] = run_eval(ac, cfg, args.robots, randomize, args.seed, args.clip)
            name = "randomized physics + pushes" if randomize else "nominal physics"
            fail = "  none" if np.isnan(r["time_to_fail"]) else f"{r['time_to_fail']:5.1f}s"
            print(f"{name:28s} completed {100 * r['completed']:5.1f}% of {r['clip_s']:.0f}s clip | "
                  f"mean fail time {fail} | joint err {r['joint_deg']:4.1f} deg | "
                  f"body err {r['body_cm']:4.1f} cm | torso drift {r['drift_m']:.2f} m | "
                  f"legs touching {100 * r['legs_touch']:.1f}% of time | {r['reasons']}")
            if len(r["per_clip"]) > 1:
                print(f"    {'clip':14s} robots  completed  joint deg  body cm  drift m  legs touch")
                for c, v in r["per_clip"].items():
                    print(f"    {c:14s} {v['robots']:6d}  {100 * v['completed']:8.0f}%  {v['joint_deg']:9.1f}"
                          f"  {v['body_cm']:7.1f}  {v['drift_m']:7.2f}  {100 * v['legs_touch']:9.1f}%")
        if args.plot and len(results[False]["per_clip"]) > 1:
            plot_eval(results[False], results[True], args.plot)
    if args.video:
        run_video(ac, cfg, args.video, args.seconds, args.clip)
    if args.viewer:
        run_viewer(ac, cfg, args.clip)
        exit_after_viewer()
    if not (args.eval or args.video or args.viewer):
        ap.error("pass --eval, --video PATH and/or --viewer")


if __name__ == "__main__":
    main()
