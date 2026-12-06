"""Kinematic quality report for retargeted Sprout clips (run before training on them).

    .venv/bin/python retarget/check_clip.py data/retargeted/*.npz
    .venv/bin/python retarget/check_clip.py --scan data/retargeted/full_*.npz   # find passing 30 s windows

Checks, per clip:
  foot slide    horizontal ankle speed while the foot is in stance (ankle at its lowest level)
  contact slide horizontal speed of heel/sole/toe points while they touch the floor (informational:
                unlike the ankle measure it is not inflated by heel-to-toe rolling)
  penetration   how far the lowest foot point goes below the floor
  joint limits  share of frames with any joint within 2% of its range end
  leg overlap   share of frames where the left and right leg geometries intersect, and the deepest
                overlap (in simulation the legs collide, so such a reference can't be followed)
  joint speed   joint speed relative to the motor's speed limit: the 99th percentile, and the single
                worst frame (a one-frame jump, e.g. an IK branch flip, hides in a percentile)
A clip passes when slide p95 < 10 cm/s, penetration > -2 cm, limit share < 10%, speed p99 < 80% of
limit, speed max < 150% of limit and leg overlap in < 2% of frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sprout_rl import robot  # noqa: E402

FOOT_POINTS = {"left": ("left_sole_link", "left_toe_link", "left_heel_link"),
               "right": ("right_sole_link", "right_toe_link", "right_heel_link")}
THRESH = {"slide_p95": 10.0, "penetration": -2.0, "limit_share": 10.0, "speed_ratio": 0.8, "speed_max": 1.5, "leg_overlap": 2.0}


def velocity_limits() -> np.ndarray:
    v = {j: robot.VELOCITY_LIMITS_BY_GROUP[g] for g, (joints, _, _) in robot.MOTOR_GROUPS.items() for j in joints}
    return np.array([v[n] for n in robot.JOINT_NAMES])


def analyse(path: Path) -> dict:
    clip = np.load(path)
    return analyse_arrays(path.stem, float(clip["fps"]), clip["root_pos"], clip["root_quat"], clip["joint_pos"])


def analyse_arrays(name: str, fps: float, root_pos, root_quat, q) -> dict:
    T = len(q)
    m = mujoco.MjModel.from_xml_path(str(robot.SCENE_XML))
    d = mujoco.MjData(m)
    ids = {s: [m.body(b).id for b in bs] for s, bs in FOOT_POINTS.items()}
    pts = {s: np.zeros((T, 3, 3)) for s in ids}  # (frame, point, xyz)
    foot_id = {"left": m.body("left_foot_link").id, "right": m.body("right_foot_link").id}
    ankles = {s: np.zeros((T, 3)) for s in ids}
    legs = [(a, b) for a in robot.leg_geoms(m, "left") for b in robot.leg_geoms(m, "right")]
    leg_gap = np.zeros(T)  # smallest left-right leg distance per frame (negative = intersecting)
    fromto = np.zeros(6)
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos[t], root_quat[t], q[t]
        mujoco.mj_kinematics(m, d)
        for s, bs in ids.items():
            pts[s][t] = d.xpos[bs]
            ankles[s][t] = d.xpos[foot_id[s]]
        leg_gap[t] = min(mujoco.mj_geomDistance(m, d, a, b, 0.05, fromto) for a, b in legs)

    # slide: horizontal ankle speed while that foot is in stance (ankle within 1.5 cm of its lowest level)
    slides, minz = [], np.inf
    for s, p in pts.items():
        ankle = ankles[s]
        stance = ankle[1:, 2] < ankle[:, 2].min() + 0.015
        v = np.linalg.norm(np.diff(ankle[:, :2], axis=0), axis=1) * fps
        slides.append(v[stance])
        minz = min(minz, p[:, :, 2].min())
    slide = np.concatenate(slides) * 100

    # contact slide: each heel/sole/toe point, while it is within 1 cm of the floor in two frames
    allp = np.concatenate(list(pts.values()), axis=1)  # (T, 6, 3)
    floor = np.percentile(allp[:, :, 2].min(1), 5)
    on = (allp[1:, :, 2] < floor + 0.01) & (allp[:-1, :, 2] < floor + 0.01)
    cslide = (np.linalg.norm(np.diff(allp[:, :, :2], axis=0), axis=-1) * fps)[on] * 100

    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    margin = 0.02 * (hi - lo)
    at_limit = (q < lo + margin) | (q > hi - margin)
    leg_and_arm = [i for i, n in enumerate(robot.JOINT_NAMES) if "gripper" not in n]
    share = at_limit[:, leg_and_arm].any(1).mean() * 100
    worst_limit = robot.JOINT_NAMES[int(np.argmax(at_limit.mean(0)))]

    dq = np.abs(np.diff(q, axis=0)) * fps
    ratio = dq / velocity_limits()
    speed = np.percentile(ratio.max(1), 99)
    speed_max = ratio.max()
    worst_speed = robot.JOINT_NAMES[int(np.argmax(ratio.max(0)))]

    rep = {"clip": name, "seconds": T / fps, "slide_p95": float(np.percentile(slide, 95)) if slide.size else 0.0,
           "contact_slide_p95": float(np.percentile(cslide, 95)) if cslide.size else 0.0,
           "penetration": float(minz * 100), "limit_share": float(share), "worst_limit_joint": worst_limit,
           "speed_ratio": float(speed), "speed_max": float(speed_max), "worst_speed_joint": worst_speed,
           "leg_overlap": float((leg_gap < 0).mean() * 100), "leg_overlap_cm": float(max(0.0, -leg_gap.min()) * 100)}
    rep["pass"] = (rep["slide_p95"] < THRESH["slide_p95"] and rep["penetration"] > THRESH["penetration"]
                   and rep["limit_share"] < THRESH["limit_share"] and rep["speed_ratio"] < THRESH["speed_ratio"]
                   and rep["speed_max"] < THRESH["speed_max"] and rep["leg_overlap"] < THRESH["leg_overlap"])
    return rep


def scan(path: Path, seconds: float = 30.0, step: float = 5.0):
    """Slide a window over a long clip and list the windows that pass, best first."""
    clip = np.load(path)
    fps = float(clip["fps"])
    n, k = len(clip["joint_pos"]), int(seconds * fps)
    rows = []
    for s in range(0, n - k + 1, int(step * fps)):
        sl = slice(s, s + k)
        r = analyse_arrays(f"{path.stem}[{s}:{s + k}]", fps, clip["root_pos"][sl], clip["root_quat"][sl],
                           clip["joint_pos"][sl])
        r["start"] = s
        rows.append(r)
    return rows


def main():
    args = sys.argv[1:]
    if args and args[0] == "--scan":
        for p in args[1:]:
            rows = scan(Path(p))
            good = sorted([r for r in rows if r["pass"]], key=lambda r: r["speed_ratio"])
            print(f"{Path(p).stem}: {len(good)}/{len(rows)} windows pass")
            for r in good[:3]:
                print(f"   frames {r['start']}-{r['start'] + int(30 * 30)}  slide {r['slide_p95']:.1f}  "
                      f"limit {r['limit_share']:.1f}%  speed {r['speed_ratio']:.2f}")
        return
    paths = [Path(p) for p in args]
    if not paths:
        sys.exit(__doc__)
    print(f"{'clip':28s} {'len s':>6s} {'slide p95':>10s} {'contact p95':>12s} {'min foot':>9s} {'at limit':>9s} "
          f"{'speed p99':>10s} {'speed max':>10s} {'leg overlap':>12s}  result")
    print(f"{'':28s} {'':>6s} {'cm/s':>10s} {'cm/s':>12s} {'cm':>9s} {'% frames':>9s} {'x limit':>10s} {'x limit':>10s} {'% fr / cm':>12s}")
    for p in paths:
        r = analyse(p)
        print(f"{r['clip']:28s} {r['seconds']:6.1f} {r['slide_p95']:10.1f} {r['contact_slide_p95']:12.1f} "
              f"{r['penetration']:9.1f} "
              f"{r['limit_share']:9.1f} {r['speed_ratio']:10.2f} {r['speed_max']:10.2f} {r['leg_overlap']:6.1f} /{r['leg_overlap_cm']:4.1f}  {'PASS' if r['pass'] else 'FIX'}"
              f"   (limit: {r['worst_limit_joint']}, speed: {r['worst_speed_joint']})")


if __name__ == "__main__":
    main()
