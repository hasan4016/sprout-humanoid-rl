"""Retarget 100STYLE human motion (BVH) to Sprout with GMR.

100STYLE (Mason, Starke, Komura 2022; CC BY 4.0) is one actor walking in 100 styles. Its skeleton
has the same structure as LAFAN1 with different bone names, so the bones are renamed to their LAFAN1
equivalents while loading and the LAFAN1 pipeline (body map, IK weights, calibration) is reused.

Calibration differs in one way: 100STYLE clips do not start in a T-pose, but the BVH rest pose (all
rotations zero) is a T-pose, so that is used. Its height above the floor is set from the motion: the
ankle height while a foot is planted.

    .venv-gmr/bin/python retarget/fetch_100style.py Neutral_FW
    MUJOCO_GL=egl .venv-gmr/bin/python retarget/style100_to_sprout.py Neutral_FW --seconds 20 --video

Output: data/retargeted/100style/<style>.npz, same format as lafan_to_sprout.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lafan_to_sprout import ROOT, SCENE, SKELETON, ROBOT, build_config, register_sprout, render_video  # noqa: E402

DATA = ROOT / "data" / "100style"
OUT_DIR = ROOT / "data" / "retargeted" / "100style"
CONFIG_PATH = ROOT / "retarget" / "bvh_100style_to_sprout.json"
FPS = 60

# 100STYLE bone -> LAFAN1 bone name (only the bones the pipeline uses)
RENAME = {
    "Hips": "Hips", "Chest4": "Spine2", "Head": "Head",
    "LeftHip": "LeftUpLeg", "LeftKnee": "LeftLeg", "LeftAnkle": "LeftFoot", "LeftToe": "LeftToe",
    "RightHip": "RightUpLeg", "RightKnee": "RightLeg", "RightAnkle": "RightFoot", "RightToe": "RightToe",
    "LeftShoulder": "LeftArm", "LeftElbow": "LeftForeArm", "LeftWrist": "LeftHand",
    "RightShoulder": "RightArm", "RightElbow": "RightForeArm", "RightWrist": "RightHand",
}
ELBOW_SEED = {"left_elbow_joint": -0.5, "right_elbow_joint": 0.5}  # rad, IK starting pose
Y_UP_TO_Z_UP =np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # same convention as GMR's LAFAN1 loader


def load(path: Path, start: int, end: int) -> tuple[list[dict], dict]:
    """Frames [start, end) and the rest-pose T-pose, as {lafan_bone: (pos m, quat wxyz)} in z-up."""
    from general_motion_retargeting.utils.lafan_vendor import utils as U
    from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh

    a = read_bvh(str(path))
    idx = [a.bones.index(b) for b in RENAME]
    rot_q = R.from_matrix(Y_UP_TO_Z_UP).as_quat(scalar_first=True)

    def frames_of(quats, pos):
        gq, gp = U.quat_fk(quats, pos, a.parents)
        out = []
        for f in range(len(gq)):
            fr = {}
            for i, lafan in zip(idx, RENAME.values()):
                fr[lafan] = [gp[f, i] @ Y_UP_TO_Z_UP.T / 100.0, U.quat_mul(rot_q, gq[f, i])]
            for side in ("Left", "Right"):  # ankle position, toe orientation (like GMR's FootMod)
                fr[f"{side}FootMod"] = [fr[f"{side}Foot"][0], fr[f"{side}Toe"][1]]
            out.append(fr)
        return out

    frames = frames_of(a.quats[start:end], a.pos[start:end])

    # rest pose = T-pose; lift it so its ankles sit at the planted-foot ankle height seen in the motion
    ankles = np.array([[f["LeftFoot"][0][2], f["RightFoot"][0][2]] for f in frames])
    planted = float(np.percentile(ankles, 5))
    q0 = np.zeros((1,) + a.quats.shape[1:])
    q0[..., 0] = 1.0
    tpose = frames_of(q0, a.offsets[None].copy())[0]
    lift = planted - tpose["LeftFoot"][0][2]
    for v in tpose.values():
        v[0] = v[0] + np.array([0.0, 0.0, lift])
    return frames, tpose


def widen_stance(frames: list[dict], width: float) -> None:
    """Move each leg's knee, ankle and toe targets `width` m outward (half at the knee), along the
    horizontal line through the two hip joints. People walk with their feet nearly on one line;
    Sprout's shins and shoes are much wider, so the matched targets would put one leg inside the
    other. A planted foot stays planted: its offset only turns with the pelvis, a few degrees per
    step. (The hip joints define "sideways"; the Hips bone's own axes are skeleton-specific.)"""
    for fr in frames:
        left = fr["LeftUpLeg"][0] - fr["RightUpLeg"][0]
        left = np.array([left[0], left[1], 0.0]) / np.linalg.norm(left[:2])
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            for bone, k in (("Leg", 0.5), ("Foot", 1.0), ("Toe", 1.0), ("FootMod", 1.0)):
                fr[side + bone][0] = fr[side + bone][0] + sign * k * width * left  # new array (FootMod shares Foot's)


def frame_cut(style: str, content: str) -> tuple[int, int]:
    with open(DATA / "Frame_Cuts.csv") as f:
        row = next(r for r in csv.DictReader(f) if r["STYLE_NAME"] == style)
    return int(row[f"{content}_START"]), int(row[f"{content}_STOP"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", help="100STYLE file stem, e.g. Neutral_FW")
    ap.add_argument("--skip", type=float, default=2.0, help="seconds to skip after the frame cut start")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--smooth", type=float, default=0.033,
                    help="Gaussian low-pass on the ankle angles, sigma in seconds (0 = off). The ankles follow the "
                         "toe orientation, whose mocap jitter would exceed the motor speed limit. Only ankles: "
                         "smoothing hip/knee would break the root/leg cancellation that keeps planted feet still.")
    ap.add_argument("--widen", type=float, default=0.05,
                    help="move each foot target this far outward (m, human scale) before the IK")
    ap.add_argument("--leg-clearance", type=float, default=0.01,
                    help="minimum distance kept between the left and right leg in the IK (m); 0 = no limit")
    ap.add_argument("--name", help="output name (default: style name, lowercase)")
    ap.add_argument("--video", action="store_true", help="also write a side-by-side check video")
    args = ap.parse_args()

    from general_motion_retargeting import GeneralMotionRetargeting as GMR

    style, content = args.clip.rsplit("_", 1)
    cut0, cut1 = frame_cut(style, content)
    start = cut0 + int(args.skip * FPS)
    end = min(cut1, start + int(args.seconds * FPS))
    frames, tpose = load(DATA / style / f"{args.clip}.bvh", start, end)
    if args.widen:
        widen_stance(frames, args.widen)

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    cfg = build_config(model, tpose)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=1))
    cal = cfg["_calibration"]
    print(f"calibration: leg scale {cal['leg_scale']:.3f}, arm scale {cal['arm_scale']:.3f}")

    register_sprout(CONFIG_PATH)
    gmr = GMR(src_human="bvh_lafan1", tgt_robot=ROBOT, actual_human_height=1.75, verbose=False)
    gmr.set_ground_offset(-(cal["robot_ankle_height"] - cal["leg_scale"] * cal["human_ankle_height"]))
    # People walk with their feet nearly on one line; Sprout's shins and shoes are much wider, so the
    # matched foot targets would put one leg partly inside the other (16-100% of frames, up to 7 cm).
    # Keep the legs apart in the IK itself: the solver finds the closest pose with clearance.
    import mink

    sys.path.insert(0, str(ROOT))
    from sprout_rl import robot as sprout

    if args.leg_clearance > 0:
        sprout.enable_leg_collision(gmr.model)  # mink only tests pairs that pass contype/conaffinity
        gmr.ik_limits.append(mink.CollisionAvoidanceLimit(
            gmr.model, [(sprout.leg_geoms(gmr.model, "left"), sprout.leg_geoms(gmr.model, "right"))],
            minimum_distance_from_collisions=args.leg_clearance, collision_detection_distance=0.05))
    # IK is warm-started from the previous frame. From Sprout's straight-armed zero pose an elbow has
    # no preferred bend direction and can fold backwards onto its hyperextension stop and stay there,
    # so start with both elbows slightly bent the right way (left bends negative, right positive).
    q0 = model.qpos0.copy()
    for j, a in ELBOW_SEED.items():
        q0[model.joint(j).qposadr[0]] = a
    gmr.configuration.update(q0)
    # GMR caps the solver iterations per frame, which is plenty when warm-started from the previous
    # frame but not from the zero pose: frame 0 would be left half-solved and frame 1 would snap to
    # the real solution (44 rad/s on Zombie's raised arms). Converge on frame 0 before recording.
    for _ in range(50):
        gmr.retarget(frames[0])

    qpos, human = [], []
    for k, fr in enumerate(frames):
        qpos.append(gmr.retarget(fr))
        human.append({b: np.asarray(v[0]) for b, v in gmr.scaled_human_data.items()})
        if k % 600 == 0:
            print(f"frame {k}/{len(frames)}", flush=True)
    qpos = np.array(qpos)
    from sprout_rl.robot import JOINT_NAMES

    if args.smooth > 0:
        from scipy.ndimage import gaussian_filter1d

        ankles = [7 + i for i, j in enumerate(JOINT_NAMES) if "ankle" in j]
        qpos[:, ankles] = gaussian_filter1d(qpos[:, ankles], args.smooth * FPS, axis=0, mode="nearest")

    assert tuple(model.joint(i).name for i in range(1, model.njnt)) == JOINT_NAMES
    name = args.name or style.lower()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bones = sorted({b for pair in SKELETON for b in pair})
    np.savez(OUT_DIR / f"{name}.npz", fps=FPS, root_pos=qpos[:, :3], root_quat=qpos[:, 3:7], joint_pos=qpos[:, 7:],
             joint_names=np.array(JOINT_NAMES), human_bones=np.array(bones),
             human_pos=np.array([[h[b] for b in bones] for h in human]),
             source=f"100STYLE/{style}/{args.clip}.bvh frames {start}-{end} (CC BY 4.0, Mason et al. 2022)")
    print(f"saved {OUT_DIR / (name + '.npz')} ({len(qpos)} frames, {len(qpos) / FPS:.1f}s)")
    if args.video:
        path = OUT_DIR / f"{name}.mp4"
        render_video(model, qpos[::2], human[::2], path, FPS // 2)
        print("video", path)


if __name__ == "__main__":
    main()
