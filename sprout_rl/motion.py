"""Reference motions for tracking: load retargeted clips, resample to the policy rate, precompute targets.

A clip (`retarget/` output, .npz) holds the root pose and 27 joint angles at the mocap frame rate.
`MotionLibrary` resamples every clip to the control rate (50 Hz), runs forward kinematics once to get
the world pose of every tracked body, and differentiates to get joint and body velocities. All clips
are stacked into flat arrays, so robots on different clips/frames are gathered with one index array.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import robot
from .quat import ang_vel_from_quats

# Bodies whose pose is tracked. The first one is the anchor (the floating base).
TRACKED_BODIES: tuple[str, ...] = (
    "torso_link", "pelvis_link", "head_link",
    "left_femur_lower_link", "left_tibia_link", "left_foot_link",
    "right_femur_lower_link", "right_tibia_link", "right_foot_link",
    "left_humerus_lower_link", "left_radius_link", "left_gripper_lower_link",
    "right_humerus_lower_link", "right_radius_link", "right_gripper_lower_link",
)
END_EFFECTORS = ("left_foot_link", "right_foot_link", "left_gripper_lower_link", "right_gripper_lower_link")


def _resample(arr: np.ndarray, t_src: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    flat = arr.reshape(len(arr), -1)
    out = np.stack([np.interp(t_new, t_src, flat[:, i]) for i in range(flat.shape[1])], 1)
    return out.reshape((len(t_new),) + arr.shape[1:])


class MotionLibrary:
    def __init__(self, paths: list[str | Path], model: mujoco.MjModel, dt: float):
        self.dt = dt
        self.names: list[str] = []
        self.body_ids = np.array([model.body(b).id for b in TRACKED_BODIES])
        root_pos, root_quat, q, starts, lengths = [], [], [], [], []
        n = 0
        for p in paths:
            c = np.load(p)
            names = [str(x) for x in c["joint_names"]]
            order = [names.index(j) for j in robot.JOINT_NAMES]
            fps = float(c["fps"])
            T = len(c["joint_pos"])
            t_src = np.arange(T) / fps
            t_new = np.arange(0.0, t_src[-1] + 1e-9, dt)
            rot = Slerp(t_src, R.from_quat(c["root_quat"], scalar_first=True))(t_new)
            root_pos.append(_resample(c["root_pos"], t_src, t_new))
            root_quat.append(rot.as_quat(scalar_first=True))
            q.append(_resample(c["joint_pos"][:, order], t_src, t_new))
            starts.append(n)
            lengths.append(len(t_new))
            n += len(t_new)
            self.names.append(Path(p).stem)
        self.starts, self.lengths = np.array(starts), np.array(lengths)
        self.root_pos = np.concatenate(root_pos)
        self.root_quat = np.concatenate(root_quat)
        self.joint_pos = np.concatenate(q)

        # velocities: central differences inside each clip
        self.joint_vel = np.zeros_like(self.joint_pos)
        self.root_lin_vel = np.zeros_like(self.root_pos)  # world frame
        self.root_ang_vel_b = np.zeros_like(self.root_pos)  # body frame (like the free joint's qvel[3:6])
        for s, L in zip(self.starts, self.lengths):
            sl = slice(s, s + L)
            self.joint_vel[sl] = np.gradient(self.joint_pos[sl], dt, axis=0)
            self.root_lin_vel[sl] = np.gradient(self.root_pos[sl], dt, axis=0)
            w_world = ang_vel_from_quats(self.root_quat[sl], dt)
            self.root_ang_vel_b[sl] = R.from_quat(self.root_quat[sl], scalar_first=True).inv().apply(w_world)

        # forward kinematics for every frame
        d = mujoco.MjData(model)
        N, B = len(self.joint_pos), len(self.body_ids)
        self.body_pos = np.zeros((N, B, 3))
        self.body_quat = np.zeros((N, B, 4))
        for f in range(N):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = self.root_pos[f], self.root_quat[f], self.joint_pos[f]
            mujoco.mj_kinematics(model, d)
            self.body_pos[f] = d.xpos[self.body_ids]
            self.body_quat[f] = d.xquat[self.body_ids]
        self.body_lin_vel = np.zeros_like(self.body_pos)
        self.body_ang_vel = np.zeros_like(self.body_pos)
        for s, L in zip(self.starts, self.lengths):
            sl = slice(s, s + L)
            self.body_lin_vel[sl] = np.gradient(self.body_pos[sl], dt, axis=0)
            for b in range(B):
                self.body_ang_vel[sl, b] = ang_vel_from_quats(self.body_quat[sl, b], dt)

    @property
    def num_clips(self) -> int:
        return len(self.names)

    def frame_index(self, clip: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Flat frame index for clip ids and frame numbers within each clip (clamped to the last frame)."""
        return self.starts[clip] + np.minimum(t, self.lengths[clip] - 1)
