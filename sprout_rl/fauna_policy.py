"""Run fauna-lab's own walk policy (trained in Isaac Lab / PhysX) on our MuJoCo Sprout: sim-to-sim.

fauna-lab ships an example checkpoint (`assets/checkpoints/walk/model.pt`, Apache-2.0) of a HIM
(Hybrid Internal Model) policy. This module rebuilds its inference path in plain PyTorch, as
fauna-lab's `HIMPolicyWrapper` runs it, and builds the observation it was trained on from MuJoCo state:

- one observation frame (90): velocity command (3), IMU angular velocity (3), IMU projected gravity
  (3), joint position minus default (27), joint velocity (27), last action (27). No scaling.
- history: the 6 newest frames, newest first (540). An empty history is filled with the current frame.
- estimator: MLP 540 -> 21 = base velocity (3) + one foot-height value per foot (2) + a 16-d latent,
  which is L2-normalised.
- actor: MLP [frame (90), estimate (5), latent (16)] -> 27 actions, clamped to +-5.
- joint targets: default pose + 0.25 * action, for all 27 joints.

Two conventions are not written down anywhere in fauna-lab and had to be recovered:

- Joint order. Isaac Lab lists the joints breadth-first over the robot's link tree, with sibling joints
  in alphabetical order (from the torso: left_shoulder_pitch, neck_yaw, right_shoulder_pitch,
  waist_yaw, then their children...). MuJoCo's own order is depth-first. The order was read off the
  checkpoint: left/right partners have near-identical learned action noise and input-weight norms, which
  pins down the pairs and the medial joints; the policy's velocity estimator then matched the true
  velocity (0.05 m/s error) and the policy walked.
- IMU frame. Angular velocity and gravity are both expressed in the `imu_link` frame (the torso frame
  turned 180 deg about z). Read it as the body frame (mjOBJ_XBODY): imu_link has no mass, and its
  inertial frame is turned another 180 deg, which flips the roll and pitch rates. With that one sign
  error the policy fell faster than with no actions at all.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sprout_rl import robot

FAUNA_LAB_DIR = Path(__file__).resolve().parent.parent / "third_party" / "fauna-lab"
WALK_CHECKPOINT = FAUNA_LAB_DIR / "assets" / "checkpoints" / "walk" / "model.pt"

ISAAC_JOINT_ORDER: tuple[str, ...] = (
    "left_shoulder_pitch_joint", "neck_yaw_joint", "right_shoulder_pitch_joint", "waist_yaw_joint",
    "left_shoulder_roll_joint", "neck_pitch_joint", "right_shoulder_roll_joint", "left_hip_pitch_joint",
    "right_hip_pitch_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_hip_roll_joint",
    "right_hip_roll_joint", "left_elbow_joint", "right_elbow_joint", "left_hip_yaw_joint",
    "right_hip_yaw_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_knee_joint",
    "right_knee_joint", "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_ankle_joint",
    "right_ankle_joint", "left_gripper_joint", "right_gripper_joint",
)
# ISAAC[i] = robot.JOINT_NAMES[TO_ISAAC[i]]: MuJoCo-order array -> Isaac order with x[TO_ISAAC],
# Isaac-order array -> MuJoCo order with y[TO_MUJOCO].
TO_ISAAC = np.array([robot.JOINT_NAMES.index(n) for n in ISAAC_JOINT_ORDER])
TO_MUJOCO = np.argsort(TO_ISAAC)

FRAME_DIM, N_HISTORY, N_ESTIMATED, N_LATENT = 90, 6, 5, 16
ACTION_SCALE, ACTION_LIM = 0.25, 5.0
IMU_BODY = "imu_link"


def isaac_joint_order(m: mujoco.MjModel, root: str = "torso_link") -> list[str]:
    """Hinge joints breadth-first from `root`, siblings sorted by joint name: Isaac Lab's order."""
    children: dict[int, list[int]] = {b: [] for b in range(m.nbody)}
    for b in range(1, m.nbody):
        children[int(m.body_parentid[b])].append(b)

    def hinge(b):
        js = [j for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])
              if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        return m.joint(js[0]).name if js else None

    def joint_children(b):  # nearest descendant bodies that carry a joint
        out = []
        for c in children[b]:
            out += [(hinge(c), c)] if hinge(c) else joint_children(c)
        return out

    order, queue = [], deque([m.body(root).id])
    while queue:
        for name, c in sorted(joint_children(queue.popleft())):
            order.append(name)
            queue.append(c)
    return order


def _mlp(state: dict, prefix: str, dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers)
    net.load_state_dict({k[len(prefix) + 1:]: v for k, v in state.items() if k.startswith(prefix + ".")})
    return net.eval()


class FaunaWalkPolicy:
    """Batched HIM inference with its own observation history. Actions are in ISAAC_JOINT_ORDER."""

    def __init__(self, checkpoint: str | Path = WALK_CHECKPOINT, num_envs: int = 1):
        path = Path(checkpoint)
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError(f"{path} is missing or a git-lfs pointer: clone fauna-lab into third_party/ "
                                    "and fetch its LFS files")
        state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        self.encoder = _mlp(state, "estimator.encoder", [FRAME_DIM * N_HISTORY, 128, 64, N_ESTIMATED + N_LATENT])
        self.actor = _mlp(state, "actor", [FRAME_DIM + N_ESTIMATED + N_LATENT, 512, 256, 128, 27])
        self.history = torch.zeros(num_envs, FRAME_DIM * N_HISTORY)
        self.last_estimate = torch.zeros(num_envs, N_ESTIMATED)

    def reset(self, ids=None) -> None:
        self.history[slice(None) if ids is None else ids] = 0.0

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """frames: (num_envs, 90) newest observation frame. Returns (num_envs, 27) clamped actions."""
        f = torch.as_tensor(frames, dtype=torch.float32)
        empty = (self.history == 0).all(dim=1, keepdim=True)
        old = torch.where(empty, f.repeat(1, N_HISTORY), self.history)
        self.history = torch.cat([f, old[:, :-FRAME_DIM]], dim=1)
        out = self.encoder(self.history)
        est, latent = out[:, :N_ESTIMATED], F.normalize(out[:, N_ESTIMATED:], dim=-1)
        self.last_estimate = est
        act = self.actor(torch.cat([f, est, latent], dim=1))
        return torch.clamp(act, -ACTION_LIM, ACTION_LIM).numpy()


def imu_readings(m: mujoco.MjModel, d: mujoco.MjData, imu_body: int) -> tuple[np.ndarray, np.ndarray]:
    """(angular velocity, projected gravity), both in the imu_link frame."""
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, imu_body, vel, 1)  # body frame: [ang, lin]
    gravity = d.xmat[imu_body].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    return vel[:3], gravity


def observation_frame(m, d, imu_body: int, command: np.ndarray, last_action: np.ndarray,
                      default_q: np.ndarray) -> np.ndarray:
    """One 90-d fauna-lab walk observation frame (joint terms in Isaac order)."""
    ang_vel, gravity = imu_readings(m, d, imu_body)
    q_rel = (d.qpos[7:] - default_q)[TO_ISAAC]
    qd = d.qvel[6:][TO_ISAAC]
    return np.concatenate([command, ang_vel, gravity, q_rel, qd, last_action]).astype(np.float32)


def joint_targets(actions: np.ndarray, default_q: np.ndarray) -> np.ndarray:
    """Isaac-order actions -> MuJoCo-order position targets for all 27 joints."""
    return default_q + ACTION_SCALE * actions[..., TO_MUJOCO]


class FaunaController:
    """Drives a SproutWalkEnv with fauna-lab's policy: `leg_actions, other_targets = ctrl(env)`, then
    `env.step(leg_actions, other_targets)` and `ctrl.reset(done_ids)`. Leg actions use the env's own
    action convention (target = default + 0.25 * action, the same scale fauna-lab uses), so the env's
    smoothness metrics apply unchanged."""

    def __init__(self, env, checkpoint: str | Path = WALK_CHECKPOINT):
        assert env.cfg.action_scale == ACTION_SCALE
        self.env = env
        self.policy = FaunaWalkPolicy(checkpoint, env.n)
        self.imu = env.model.body(IMU_BODY).id
        self.last = np.zeros((env.n, 27), dtype=np.float32)
        isaac_pos = {n: i for i, n in enumerate(ISAAC_JOINT_ORDER)}
        self.leg_cols = np.array([isaac_pos[n] for n in robot.LEG_JOINTS])
        self.other_cols = np.array([isaac_pos[robot.JOINT_NAMES[i]] for i in env.other_idx])
        self.default_q = robot.default_pose()

    def reset(self, ids) -> None:
        self.policy.reset(ids)
        self.last[ids] = 0.0

    def __call__(self, env=None):
        env = env or self.env
        frames = np.stack([observation_frame(env.model, d, self.imu, env.commands[i], self.last[i], self.default_q)
                           for i, d in enumerate(env.datas)])
        act = self.policy(frames)
        self.last = act
        other = self.default_q[env.other_idx] + ACTION_SCALE * act[:, self.other_cols]
        return act[:, self.leg_cols], other
