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
# Stall ("saturation") torque (N·m) of the DC-motor torque-speed line, from fauna-lab's DelayedDCMotor
# config. The torque a motor can give falls linearly from this at zero speed to 0 at the speed limit,
# and the rated limit in MOTOR_GROUPS caps it: see dc_torque_limits().
SATURATION_EFFORT_BY_GROUP = {"xl": 128.2, "l": 105.12, "m": 114.72, "s": 28.5, "xs": 4.5}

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


def _per_joint(by_group: dict[str, float]) -> np.ndarray:
    val = {j: by_group[g] for g, (joints, _, _) in MOTOR_GROUPS.items() for j in joints}
    return np.array([val[n] for n in JOINT_NAMES])


def velocity_limits() -> np.ndarray:
    return _per_joint(VELOCITY_LIMITS_BY_GROUP)


def saturation_efforts() -> np.ndarray:
    return _per_joint(SATURATION_EFFORT_BY_GROUP)


def dc_torque_limits(qd: np.ndarray, sat: np.ndarray, vel_lim: np.ndarray, effort_lim: np.ndarray):
    """(min, max) torque a DC motor can give at joint speed qd, as in fauna-lab's DelayedDCMotor.

    Driving with the motion, the available torque falls linearly from the stall torque `sat` at rest to
    0 at the speed limit; braking against the motion it rises above `sat` the same way. Both are capped
    at the rated limit `effort_lim`, so the curve only bites at high joint speed (for the leg motors,
    above 11.8 rad/s)."""
    hi = np.clip(sat * (1.0 - qd / vel_lim), 0.0, effort_lim)
    lo = np.clip(sat * (-1.0 - qd / vel_lim), -effort_lim, 0.0)
    return lo, hi


# Leg-to-leg self-collision. fauna-lab's robot.xml gives every robot geom contype=0, so in MuJoCo
# the robot only collides with the floor and a leg can pass through the other one. (fauna-lab's
# Isaac Lab training enables self-collision on the USD model; only the MJCF lacks it.) Policies
# learn to use that (cross-steps after a push) and human references ask for it (feet placed nearly
# on one line).
# The left thigh, shin and foot get bit 2, the right ones bit 4, and each also accepts the other
# side's bit: left collides with right, but not with itself (no jamming of adjacent parts), and
# arms/torso stay collision-free so the simulation stays fast. Bit 1 keeps floor contact.
LEG_PARTS: tuple[str, ...] = ("femur", "tibia", "foot")


def leg_geoms(m, side: str) -> list[int]:
    """Collision geoms of one leg ("left" or "right"): thigh, shin and foot."""
    return [g for g in range(m.ngeom)
            if m.geom_conaffinity[g] and (name := m.geom(g).name).startswith(side + "_")
            and any(p in name for p in LEG_PARTS)]


def enable_leg_collision(m) -> None:
    left, right = leg_geoms(m, "left"), leg_geoms(m, "right")
    assert left and right, "leg collision geoms not found"
    m.geom_contype[left], m.geom_conaffinity[left] = 2, 1 | 4
    m.geom_contype[right], m.geom_conaffinity[right] = 4, 1 | 2
    # The broadphase first filters bodies by the OR of their geoms' bits, computed at compile time.
    for b in set(m.geom_bodyid[left + right].tolist()):
        geoms = range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        m.body_contype[b] = np.bitwise_or.reduce([m.geom_contype[g] for g in geoms])
        m.body_conaffinity[b] = np.bitwise_or.reduce([m.geom_conaffinity[g] for g in geoms])


def leg_contact_depth(m, d, left: set[int], right: set[int]) -> float:
    """Deepest left-right leg contact in metres (0 if the legs don't touch). Pass leg_geoms() as sets."""
    depth = 0.0
    for c in d.contact[: d.ncon]:
        if (c.geom1 in left and c.geom2 in right) or (c.geom1 in right and c.geom2 in left):
            depth = max(depth, -c.dist, 1e-9)
    return depth
