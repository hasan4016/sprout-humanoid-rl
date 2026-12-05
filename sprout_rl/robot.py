"""Sprout robot description: joint order, default pose and motor parameters.

Values are taken from the fauna-lab `walk` training config (Isaac Lab), so a policy trained here
sees the same PD gains, torque limits, rotor inertia and default pose as fauna-lab's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "sprout"
SCENE_XML = ASSET_DIR / "scene.xml"

# Order of the hinge joints (and actuators) in robot.xml.
JOINT_NAMES: tuple[str, ...] = (
    "waist_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_joint",
    "neck_yaw_joint", "neck_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_gripper_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_gripper_joint",
)

# Joints driven by the policy. Every other joint holds its default pose under PD control.
LEG_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_joint",
)

DEFAULT_JOINT_POS: dict[str, float] = {
    "left_hip_pitch_joint": -0.06981317, "right_hip_pitch_joint": -0.06981317,
    "left_knee_joint": 0.122173048, "right_knee_joint": 0.122173048,
    "left_ankle_joint": -0.034906585, "right_ankle_joint": -0.034906585,
    "left_shoulder_pitch_joint": 0.073303829, "right_shoulder_pitch_joint": 0.073303829,
    "left_shoulder_roll_joint": -1.420698011, "right_shoulder_roll_joint": 1.420698011,
    "left_shoulder_yaw_joint": 0.212930169, "right_shoulder_yaw_joint": 0.212930169,
    "left_elbow_joint": -0.174532925, "right_elbow_joint": 0.174532925,
}

KP = 32.5  # N·m/rad, every joint
KD = 1.0  # N·m·s/rad, every joint

# Motor size -> (joints, torque limit N·m, rotor armature kg·m²)
MOTOR_GROUPS: dict[str, tuple[tuple[str, ...], float, float]] = {
    "xl": (("left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint", "left_ankle_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_knee_joint", "right_ankle_joint"), 30.0, 0.03875),
    "l": (("waist_yaw_joint", "left_hip_yaw_joint", "right_hip_yaw_joint",
           "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"), 24.0, 0.024624),
    "m": (("left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
           "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"), 30.0, 0.027),
    "s": (("neck_yaw_joint", "left_wrist_roll_joint", "right_wrist_roll_joint"), 18.0, 0.027),
    "xs": (("neck_pitch_joint", "left_wrist_pitch_joint", "left_gripper_joint",
            "right_wrist_pitch_joint", "right_gripper_joint"), 3.5, 0.027),
}

# Motor no-load speed limits (rad/s) per motor size, from the fauna-lab walk config.
VELOCITY_LIMITS_BY_GROUP = {"xl": 15.4, "l": 19.04, "m": 15.72, "s": 37.48, "xs": 17.5}

FEET = ("left_foot_link", "right_foot_link")
SOLES = ("left_sole_link", "right_sole_link")
# Bodies whose contact with the ground ends an episode.
FALL_BODIES = ("torso_link", "pelvis_link", "neck_link", "head_link",
               "left_femur_lower_link", "right_femur_lower_link",
               "left_humerus_lower_link", "right_humerus_lower_link")


def default_pose() -> np.ndarray:
    return np.array([DEFAULT_JOINT_POS.get(n, 0.0) for n in JOINT_NAMES])


def effort_limits() -> np.ndarray:
    lim = {j: e for joints, e, _ in MOTOR_GROUPS.values() for j in joints}
    return np.array([lim[n] for n in JOINT_NAMES])


def armatures() -> np.ndarray:
    arm = {j: a for joints, _, a in MOTOR_GROUPS.values() for j in joints}
    return np.array([arm[n] for n in JOINT_NAMES])
