"""Retarget LAFAN1 human motion (BVH) to Sprout with GMR.

Runs in the GMR environment (.venv-gmr). Sprout is registered with GMR at runtime; GMR itself is
not modified. The IK config (body map, rotation offsets, limb scales) is computed automatically
from frame 0 of a LAFAN1 clip, which is a T-pose, matched against Sprout's zero pose, also a T-pose.

    .venv-gmr/bin/python retarget/lafan_to_sprout.py --clip walk1_subject1 --start 120 --end 1020
    .venv-gmr/bin/python retarget/lafan_to_sprout.py --clip walk1_subject1 --video   # + side-by-side video

Output: data/retargeted/<name>.npz with fps, root_pos (T,3), root_quat (T,4 wxyz), joint_pos (T,27)
in sprout_rl.robot.JOINT_NAMES order, and the scaled human body positions for visual checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "sprout" / "scene.xml"
BVH_DIR = ROOT / "data" / "lafan1" / "bvh"
OUT_DIR = ROOT / "data" / "retargeted"
CONFIG_PATH = ROOT / "retarget" / "bvh_lafan1_to_sprout.json"
ROBOT = "fauna_sprout"
FPS = 30  # LAFAN1 frame rate

# robot body <- human bone, (pos weight, rot weight) for IK stage 1 and stage 2, scale group
BODY_MAP = {
    "pelvis_link": ("Hips", (0, 10), (10, 5), "leg"),
    "torso_link": ("Spine2", (0, 10), (0, 10), "leg"),
    "head_link": ("Head", (0, 5), (0, 5), "leg"),
    "left_femur_lower_link": ("LeftUpLeg", (0, 10), (0, 5), "leg"),
    "left_tibia_link": ("LeftLeg", (0, 10), (10, 5), "leg"),
    "left_foot_link": ("LeftFootMod", (100, 10), (100, 10), "leg"),
    "right_femur_lower_link": ("RightUpLeg", (0, 10), (0, 5), "leg"),
    "right_tibia_link": ("RightLeg", (0, 10), (10, 5), "leg"),
    "right_foot_link": ("RightFootMod", (100, 10), (100, 10), "leg"),
    "left_humerus_lower_link": ("LeftArm", (0, 10), (0, 5), "arm"),
    "left_radius_link": ("LeftForeArm", (0, 10), (10, 5), "arm"),
    "left_gripper_lower_link": ("LeftHand", (0, 3), (10, 3), "arm"),
    "right_humerus_lower_link": ("RightArm", (0, 10), (0, 5), "arm"),
    "right_radius_link": ("RightForeArm", (0, 10), (10, 5), "arm"),
    "right_gripper_lower_link": ("RightHand", (0, 3), (10, 3), "arm"),
}
# human bones drawn in the check video
SKELETON = [("Hips", "Spine2"), ("Spine2", "Head"), ("Spine2", "LeftArm"), ("LeftArm", "LeftForeArm"),
            ("LeftForeArm", "LeftHand"), ("Spine2", "RightArm"), ("RightArm", "RightForeArm"),
            ("RightForeArm", "RightHand"), ("Hips", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFootMod"),
            ("Hips", "RightUpLeg"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFootMod")]


def robot_zero_pose(model):
    data = mujoco.MjData(model)
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)
    lowest = min(data.xpos[model.body(b).id][2] for b in ("left_toe_link", "right_toe_link", "left_heel_link"))
    data.qpos[2] -= lowest  # soles on the floor
    mujoco.mj_forward(model, data)
    return data


def body(model, data, name):
    i = model.body(name).id
    return data.xpos[i].copy(), R.from_quat(data.xquat[i], scalar_first=True)


def build_config(model, tpose: dict) -> dict:
    """Rotation offsets and scales from the human T-pose (frame 0) and Sprout's zero pose."""
    d = robot_zero_pose(model)
    hp = {k: np.asarray(v[0]) for k, v in tpose.items()}
    hr = {k: R.from_quat(v[1], scalar_first=True) for k, v in tpose.items()}

    # put the human in Sprout's heading: its left (LeftUpLeg - RightUpLeg) along +y
    left = hp["LeftUpLeg"] - hp["RightUpLeg"]
    yaw = R.from_euler("z", np.pi / 2 - np.arctan2(left[1], left[0]))

    # limb scales: hip height above ankle, shoulder-to-wrist length
    hip_r = 0.5 * (body(model, d, "left_hip_link")[0] + body(model, d, "right_hip_link")[0])
    ankle_r = body(model, d, "left_foot_link")[0]
    leg = (hip_r[2] - ankle_r[2]) / (hp["Hips"][2] - hp["LeftFoot"][2])
    arm_r = np.linalg.norm(body(model, d, "left_humerus_upper_link")[0] - body(model, d, "left_gripper_lower_link")[0])
    arm = arm_r / np.linalg.norm(hp["LeftArm"] - hp["LeftHand"])
    scale = {"leg": leg, "arm": arm}

    table1, table2 = {}, {}
    for rb, (hb, w1, w2, group) in BODY_MAP.items():
        _, rot_r = body(model, d, rb)
        offset = ((yaw * hr[hb]).inv() * rot_r).as_quat(scalar_first=True).tolist()
        pos_off = [0.0, 0.0, 0.0]
        if rb == "pelvis_link":  # human Hips joint sits at hip height; Sprout's pelvis origin is above it
            p_pel, r_pel = body(model, d, "pelvis_link")
            pos_off = r_pel.inv().apply(p_pel - hip_r).tolist()
        table1[rb] = [hb, w1[0], w1[1], pos_off, offset]
        table2[rb] = [hb, w2[0], w2[1], pos_off, offset]

    human_scale = {hb: scale[group] for rb, (hb, _, _, group) in BODY_MAP.items()}
    return {
        "robot_root_name": "torso_link",
        "human_root_name": "Hips",
        "ground_height": 0.0,
        "human_height_assumption": 1.75,
        "use_ik_match_table1": True,
        "use_ik_match_table2": True,
        "human_scale_table": human_scale,
        "ik_match_table1": table1,
        "ik_match_table2": table2,
        "_calibration": {"leg_scale": leg, "arm_scale": arm,
                         "robot_ankle_height": float(ankle_r[2]), "human_ankle_height": float(hp["LeftFoot"][2])},
    }


def register_sprout(config_path: Path = CONFIG_PATH):
    import general_motion_retargeting.params as P

    P.ROBOT_XML_DICT[ROBOT] = SCENE
    P.IK_CONFIG_DICT.setdefault("bvh_lafan1", {})[ROBOT] = config_path
    P.ROBOT_BASE_DICT[ROBOT] = "torso_link"
    P.VIEWER_CAM_DISTANCE_DICT[ROBOT] = 2.0


def render_video(model, qpos, human, path, fps):
    """Sprout (left) and the scaled human skeleton (right, red), same timeline."""
    import imageio

    model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 720, 1280)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.0, -12, 90
    az = np.radians(cam.azimuth)
    side = 0.9 * np.array([np.sin(az), -np.cos(az), 0.0])  # camera's right-hand direction
    writer = imageio.get_writer(str(path), fps=fps, quality=8, macro_block_size=1)
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = data.qpos[:3] + 0.5 * side + np.array([0, 0, -0.1])
        renderer.update_scene(data, camera=cam, scene_option=opt)
        scn = renderer.scene
        for a, b in SKELETON:
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.9, 0.15, 0.1, 1.0], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, human[t][a] + side, human[t][b] + side)
            scn.ngeom += 1
        writer.append_data(renderer.render())
    writer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="LAFAN1 file name without .bvh, e.g. walk1_subject1")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--name", help="output name (default: clip_start_end)")
    ap.add_argument("--video", action="store_true", help="also write a side-by-side check video")
    args = ap.parse_args()

    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    frames, human_height = load_bvh_file(str(BVH_DIR / f"{args.clip}.bvh"))
    cfg = build_config(model, frames[0])
    CONFIG_PATH.write_text(json.dumps(cfg, indent=1))
    cal = cfg["_calibration"]
    print(f"calibration: leg scale {cal['leg_scale']:.3f}, arm scale {cal['arm_scale']:.3f}")

    register_sprout()
    gmr = GMR(src_human="bvh_lafan1", tgt_robot=ROBOT, actual_human_height=human_height, verbose=False)
    # lift targets so the scaled human ankle height matches Sprout's ankle height
    gmr.set_ground_offset(-(cal["robot_ankle_height"] - cal["leg_scale"] * cal["human_ankle_height"]))

    end = args.end or len(frames)
    qpos, human = [], []
    for k in range(args.start, end):
        qpos.append(gmr.retarget(frames[k]))
        human.append({b: np.asarray(v[0]) for b, v in gmr.scaled_human_data.items()})
        if (k - args.start) % 300 == 0:
            print(f"frame {k}/{end}", flush=True)
    qpos = np.array(qpos)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    sys.path.insert(0, str(ROOT))
    from sprout_rl.robot import JOINT_NAMES

    assert tuple(names) == JOINT_NAMES
    name = args.name or f"{args.clip}_{args.start}_{end}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bones = sorted({b for pair in SKELETON for b in pair})
    np.savez(OUT_DIR / f"{name}.npz", fps=FPS, root_pos=qpos[:, :3], root_quat=qpos[:, 3:7], joint_pos=qpos[:, 7:],
             joint_names=np.array(JOINT_NAMES), human_bones=np.array(bones),
             human_pos=np.array([[h[b] for b in bones] for h in human]), source=f"LAFAN1/{args.clip}.bvh")
    print(f"saved {OUT_DIR / (name + '.npz')} ({len(qpos)} frames, {len(qpos) / FPS:.1f}s)")
    if args.video:
        path = OUT_DIR / f"{name}.mp4"
        render_video(model, qpos, human, path, FPS)
        print("video", path)


if __name__ == "__main__":
    main()
