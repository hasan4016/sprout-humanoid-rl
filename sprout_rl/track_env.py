"""Motion tracking task: Sprout imitates retargeted human motion clips (BeyondMimic-style).

Every robot follows one reference clip from `MotionLibrary`. An episode starts at a random frame of
the clip (frames where robots keep failing are picked more often) with the robot placed in the
reference pose and velocity, and ends when the clip ends, after `episode_length_s`, or when the
robot drifts too far from the reference (torso height, torso tilt or hand/foot height).

Control: target = reference joint angle (next frame) + action_scale * action, for the 25 joints
without the grippers, tracked by the same PD actuators as the walk task.

Rewards (each in [0, 1], BeyondMimic's terms and widths):
  anchor_pos / anchor_ori        torso position and orientation in the world
  body_pos / body_ori            15 bodies, relative to the torso (heading-aligned)
  body_lin_vel / body_ang_vel    the same bodies' velocities
plus small penalties on action changes and joint-limit violations.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import mujoco
import numpy as np

from . import quat as Q
from . import robot
from .env import build_model
from .motion import END_EFFECTORS, TRACKED_BODIES, MotionLibrary

REPO = Path(__file__).resolve().parent.parent
ACT_JOINTS: tuple[str, ...] = tuple(j for j in robot.JOINT_NAMES if "gripper" not in j)
NUM_ACTIONS = len(ACT_JOINTS)
NUM_BODIES = len(TRACKED_BODIES)
# ref_q(25) ref_dq(25) anchor_ori_err(6) ang_vel(3) gravity(3) q(25) dq(25) last_action(25)
NUM_OBS = 4 * NUM_ACTIONS + 6 + 3 + 3 + NUM_ACTIONS
# + lin_vel(3) anchor_pos_err(3) body_pos_err(15x3) friction(1) added_mass(1) kp_scale(1) push(2)
NUM_PRIV_OBS = NUM_OBS + 3 + 3 + 3 * NUM_BODIES + 3 + 2


def _default_rewards() -> dict[str, float]:
    return {
        "anchor_pos": 0.5,
        "anchor_ori": 0.5,
        "body_pos": 1.0,
        "body_ori": 1.0,
        "body_lin_vel": 1.0,
        "body_ang_vel": 1.0,
        "action_rate": -0.1,
        "dof_pos_limits": -10.0,
    }


@dataclass
class TrackConfig:
    num_envs: int = 16
    motions: tuple[str, ...] = ("data/retargeted/walk.npz",)
    sim_dt: float = 0.005
    leg_collision: bool = True  # left and right legs collide with each other (see robot.enable_leg_collision)
    decimation: int = 4
    episode_length_s: float = 10.0
    action_scale: float = 0.25
    action_clip: float = 5.0
    # reward widths (std) and termination thresholds
    sigma_anchor_pos: float = 0.3
    sigma_anchor_ori: float = 0.4
    sigma_body_pos: float = 0.3
    sigma_body_ori: float = 0.4
    sigma_body_lin_vel: float = 1.0
    sigma_body_ang_vel: float = 3.14
    term_anchor_z: float = 0.25
    term_anchor_tilt: float = 0.8
    term_end_effector_z: float = 0.25
    # start state
    random_start: bool = True  # False: every episode starts at frame 0 of a clip (evaluation)
    adaptive_sampling: bool = True
    adaptive_bin_s: float = 1.0
    adaptive_uniform: float = 0.2  # share of starts drawn uniformly
    init_joint_noise: float = 0.05
    init_pos_noise: float = 0.03
    init_yaw_noise: float = 0.1
    init_vel_noise: float = 0.1
    # perturbations / domain randomization
    push_interval_s: tuple[float, float] = (2.0, 5.0)
    push_vel: float = 0.3
    friction_range: tuple[float, float] = (0.4, 1.25)
    added_mass_range: tuple[float, float] = (-1.0, 2.0)
    kp_scale_range: tuple[float, float] = (0.9, 1.1)
    kd_scale_range: tuple[float, float] = (0.8, 1.2)
    obs_noise: float = 1.0
    randomize: bool = True
    rewards: dict[str, float] = field(default_factory=_default_rewards)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TrackConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown track config keys: {sorted(unknown)}")
        if "rewards" in d:
            rw = _default_rewards()
            rw.update(d["rewards"] or {})
            d["rewards"] = rw
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = tuple(v)
        return cls(**d)

    @property
    def control_dt(self) -> float:
        return self.sim_dt * self.decimation

    @property
    def max_episode_steps(self) -> int:
        return int(round(self.episode_length_s / self.control_dt))


class SproutTrackEnv:
    num_obs = NUM_OBS
    num_privileged_obs = NUM_PRIV_OBS
    num_actions = NUM_ACTIONS

    def __init__(self, cfg: TrackConfig | None = None, seed: int = 0):
        self.cfg = cfg = cfg or TrackConfig()
        self.n = n = cfg.num_envs
        self.rng = np.random.default_rng(seed)
        self.model = m = build_model(cfg.sim_dt, cfg.leg_collision)
        self.datas = [mujoco.MjData(m) for _ in range(n)]
        self.dt = cfg.control_dt
        paths = [p if Path(p).is_absolute() else REPO / p for p in cfg.motions]
        self.lib = lib = MotionLibrary(paths, m, self.dt)

        self.act_idx = np.array([robot.JOINT_NAMES.index(j) for j in ACT_JOINTS])
        self.default_q = robot.default_pose()
        lo, hi = m.jnt_range[1:, 0][self.act_idx], m.jnt_range[1:, 1][self.act_idx]
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        self.soft_lo, self.soft_hi = mid - 0.95 * half, mid + 0.95 * half
        self.body_ids = lib.body_ids
        self.ee_idx = np.array([TRACKED_BODIES.index(b) for b in END_EFFECTORS])
        self.torso_body = m.body("torso_link").id
        self.floor_geom = m.geom("floor").id
        self.nominal_torso_mass = float(m.body_mass[self.torso_body])
        self.rw = {k: w for k, w in cfg.rewards.items() if w != 0.0}

        a = NUM_ACTIONS
        self.actions = np.zeros((n, a))
        self.last_actions = np.zeros((n, a))
        self.clip = np.zeros(n, dtype=int)
        self.t = np.zeros(n, dtype=int)  # frame within the clip, aligned with the current robot state
        self.episode_step = np.zeros(n, dtype=int)
        self.push_timer = np.zeros(n)
        self.last_push = np.zeros((n, 2))
        self.friction = np.full(n, 1.0)
        self.added_mass = np.zeros(n)
        self.kp_scale = np.ones(n)
        self.kd_scale = np.ones(n)
        self.last_body_pos = np.zeros((n, NUM_BODIES, 3))
        self.last_body_quat = np.zeros((n, NUM_BODIES, 4))
        self.term_reason = np.zeros(n, dtype=int)
        self.episode_sums = {k: np.zeros(n) for k in self.rw}

        # adaptive start sampling: failure counts per time bin of the stacked clips
        self.bin_len = max(1, int(round(cfg.adaptive_bin_s / self.dt)))
        self.num_bins = int(np.ceil(len(lib.joint_pos) / self.bin_len))
        self.bin_fail = np.zeros(self.num_bins)
        self.clip_offset = 0  # evaluation: robot i plays clip (i + clip_offset) mod N
        self.reset_all()

    # ----------------------------------------------------------------------------------- reset

    def reset_all(self):
        self._reset(np.arange(self.n))
        self._read_state()
        self._compute_errors()
        self._compute_obs()
        return self._obs, self._priv

    def _sample_starts(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lib, rng, k = self.lib, self.rng, len(ids)
        # last frame a start may use: 1 s before each clip's end (or the clip's first half if shorter)
        latest = np.maximum(lib.lengths - int(1.0 / self.dt), lib.lengths // 2)
        if not self.cfg.random_start:  # evaluation: robot i plays clip i mod N from its first frame
            return (ids + self.clip_offset) % lib.num_clips, np.zeros(k, dtype=int)
        if self.cfg.adaptive_sampling and self.bin_fail.sum() > 0:
            # a start bin is weighted by the failures in it and just after it
            w = self.bin_fail + 0.5 * np.r_[self.bin_fail[1:], 0] + 0.25 * np.r_[self.bin_fail[2:], 0, 0]
            p = self.cfg.adaptive_uniform / self.num_bins + (1 - self.cfg.adaptive_uniform) * w / w.sum()
            g = rng.choice(self.num_bins, k, p=p / p.sum()) * self.bin_len + rng.integers(0, self.bin_len, k)
            g = np.minimum(g, len(lib.joint_pos) - 1)
            clip = np.searchsorted(lib.starts, g, side="right") - 1
            t = np.minimum(g - lib.starts[clip], latest[clip])
        else:
            clip = rng.choice(lib.num_clips, k, p=lib.lengths / lib.lengths.sum())
            t = (rng.random(k) * latest[clip]).astype(int)
        return clip, t

    def _reset(self, ids: np.ndarray):
        cfg, rng, m, lib = self.cfg, self.rng, self.model, self.lib
        k = len(ids)
        if k == 0:
            return
        clip, t = self._sample_starts(ids)
        self.clip[ids], self.t[ids] = clip, t
        fi = lib.frame_index(clip, t)
        yaw = rng.uniform(-cfg.init_yaw_noise, cfg.init_yaw_noise, k)
        dyaw = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
        for j, i in enumerate(ids):
            d = self.datas[i]
            mujoco.mj_resetData(m, d)
            f = fi[j]
            d.qpos[0:3] = lib.root_pos[f] + np.r_[rng.uniform(-cfg.init_pos_noise, cfg.init_pos_noise, 2), 0.01]
            d.qpos[3:7] = Q.mul(dyaw[j], lib.root_quat[f])
            d.qpos[7:] = lib.joint_pos[f]
            d.qpos[7 + self.act_idx] += rng.uniform(-cfg.init_joint_noise, cfg.init_joint_noise, NUM_ACTIONS)
            d.qvel[0:3] = lib.root_lin_vel[f] + rng.uniform(-cfg.init_vel_noise, cfg.init_vel_noise, 3)
            d.qvel[3:6] = lib.root_ang_vel_b[f] + rng.uniform(-cfg.init_vel_noise, cfg.init_vel_noise, 3)
            d.qvel[6:] = lib.joint_vel[f]
            d.ctrl[:] = d.qpos[7:]
            mujoco.mj_forward(m, d)
            self.last_body_pos[i] = d.xpos[self.body_ids] - lib.body_lin_vel[f] * self.dt
            self.last_body_quat[i] = d.xquat[self.body_ids]
        self.actions[ids] = 0.0
        self.last_actions[ids] = 0.0
        self.episode_step[ids] = 0
        self.push_timer[ids] = rng.uniform(*cfg.push_interval_s, k)
        self.last_push[ids] = 0.0
        if cfg.randomize:
            self.friction[ids] = rng.uniform(*cfg.friction_range, k)
            self.added_mass[ids] = rng.uniform(*cfg.added_mass_range, k)
            self.kp_scale[ids] = rng.uniform(*cfg.kp_scale_range, k)
            self.kd_scale[ids] = rng.uniform(*cfg.kd_scale_range, k)
        for key in self.episode_sums:
            self.episode_sums[key][ids] = 0.0

    # ------------------------------------------------------------------------------------ step

    def _ref(self, offset: int = 0) -> np.ndarray:
        return self.lib.frame_index(self.clip, self.t + offset)

    def step(self, actions: np.ndarray):
        cfg, m, lib = self.cfg, self.model, self.lib
        self.last_actions[:] = self.actions
        self.actions[:] = np.clip(actions, -cfg.action_clip, cfg.action_clip)
        targets = lib.joint_pos[self._ref(1)][:, self.act_idx] + cfg.action_scale * self.actions

        self.push_timer -= self.dt
        push_ids = np.nonzero(self.push_timer <= 0)[0]
        self.last_push *= 0.9
        if len(push_ids) and cfg.push_vel > 0:
            v = self.rng.uniform(-cfg.push_vel, cfg.push_vel, (len(push_ids), 2))
            for i, vi in zip(push_ids, v):
                self.datas[i].qvel[0:2] += vi
            self.last_push[push_ids] = v
            self.push_timer[push_ids] = self.rng.uniform(*cfg.push_interval_s, len(push_ids))

        gain0, bias1, bias2 = robot.KP, -robot.KP, -robot.KD
        self.last_body_pos[:] = self.body_pos
        self.last_body_quat[:] = self.body_quat
        for i, d in enumerate(self.datas):
            m.geom_friction[self.floor_geom, 0] = self.friction[i]
            m.body_mass[self.torso_body] = self.nominal_torso_mass + self.added_mass[i]
            m.actuator_gainprm[:, 0] = gain0 * self.kp_scale[i]
            m.actuator_biasprm[:, 1] = bias1 * self.kp_scale[i]
            m.actuator_biasprm[:, 2] = bias2 * self.kd_scale[i]
            d.ctrl[self.act_idx] = targets[i]
            mujoco.mj_step(m, d, nstep=cfg.decimation)

        self.episode_step += 1
        self.t += 1
        self._read_state()
        self._compute_errors()
        terminated = self._check_termination()
        truncated = ((self.t >= self.lib.lengths[self.clip] - 1)
                     | (self.episode_step >= cfg.max_episode_steps)) & ~terminated
        rewards = self._compute_rewards()

        done = terminated | truncated
        done_ids = np.nonzero(done)[0]
        info = {"time_outs": truncated.copy()}
        if terminated.any():
            fail_ids = np.nonzero(terminated)[0]
            info["fall_reasons"] = {int(i): self.termination_reason(i) for i in fail_ids}
            np.add.at(self.bin_fail, self._ref()[fail_ids] // self.bin_len, 1.0)
        self.bin_fail *= 0.999
        if len(done_ids):
            info["episode"] = {k: float(np.mean(v[done_ids])) / cfg.episode_length_s
                               for k, v in self.episode_sums.items()}
            info["episode_length"] = float(np.mean(self.episode_step[done_ids]))
            self._reset(done_ids)
            self._read_state(done_ids)
            self._compute_errors()
        self._compute_obs()
        return self._obs, self._priv, rewards, done, info

    # ---------------------------------------------------------------------------- state / obs

    def _read_state(self, ids=None):
        n, B = self.n, NUM_BODIES
        if ids is None:
            self.root_pos = np.zeros((n, 3))
            self.root_quat = np.zeros((n, 4))
            self.root_lin_vel_w = np.zeros((n, 3))
            self.root_ang_vel = np.zeros((n, 3))
            self.q = np.zeros((n, NUM_ACTIONS))
            self.dq = np.zeros((n, NUM_ACTIONS))
            self.body_pos = np.zeros((n, B, 3))
            self.body_quat = np.zeros((n, B, 4))
            ids = range(n)
        a = self.act_idx
        for i in ids:
            d = self.datas[i]
            self.root_pos[i] = d.qpos[0:3]
            self.root_quat[i] = d.qpos[3:7]
            self.root_lin_vel_w[i] = d.qvel[0:3]
            self.root_ang_vel[i] = d.qvel[3:6]
            self.q[i] = d.qpos[7 + a]
            self.dq[i] = d.qvel[6 + a]
            self.body_pos[i] = d.xpos[self.body_ids]
            self.body_quat[i] = d.xquat[self.body_ids]
        self.gravity_b = Q.rotate_inverse(self.root_quat, np.array([0.0, 0.0, -1.0]))
        self.root_lin_vel_b = Q.rotate_inverse(self.root_quat, self.root_lin_vel_w)

    def _compute_errors(self):
        """Reference quantities for the current frame, re-anchored on the robot (BeyondMimic)."""
        lib, f = self.lib, self._ref()
        self.ref_anchor_pos = lib.root_pos[f]
        self.ref_anchor_quat = lib.root_quat[f]
        # put the reference on the robot: robot's xy and heading, reference height
        anchor = self.root_pos.copy()
        anchor[:, 2] = self.ref_anchor_pos[:, 2]
        heading = Q.yaw_only(Q.mul(self.root_quat, Q.conj(self.ref_anchor_quat)))[:, None]
        rel = lib.body_pos[f] - self.ref_anchor_pos[:, None]
        self.ref_body_pos = anchor[:, None] + Q.rotate(heading, rel)
        self.ref_body_quat = Q.mul(heading, lib.body_quat[f])
        self.ref_body_lin_vel = Q.rotate(heading, lib.body_lin_vel[f])
        self.ref_body_ang_vel = Q.rotate(heading, lib.body_ang_vel[f])
        self.body_lin_vel = (self.body_pos - self.last_body_pos) / self.dt
        self.body_ang_vel = Q.to_axis_angle(Q.mul(self.body_quat, Q.conj(self.last_body_quat))) / self.dt

    def _compute_obs(self):
        cfg, rng, lib = self.cfg, self.rng, self.lib
        nxt = self._ref(1)
        a = self.act_idx
        anchor_err = Q.mul(Q.conj(self.root_quat), lib.root_quat[nxt])
        clean = np.concatenate([
            lib.joint_pos[nxt][:, a] - self.default_q[a],
            lib.joint_vel[nxt][:, a] * 0.05,
            Q.to_6d(anchor_err),
            self.root_ang_vel * 0.25,
            self.gravity_b,
            self.q - self.default_q[a],
            self.dq * 0.05,
            self.actions,
        ], axis=1)
        k = NUM_ACTIONS
        noise_scale = np.concatenate([
            np.zeros(2 * k), np.full(6, 0.05), np.full(3, 0.2 * 0.25), np.full(3, 0.05),
            np.full(k, 0.01), np.full(k, 1.5 * 0.05), np.zeros(k),
        ]) * cfg.obs_noise
        self._obs = (clean + rng.uniform(-1, 1, clean.shape) * noise_scale).astype(np.float32)
        body_err = Q.rotate_inverse(Q.yaw_only(self.root_quat)[:, None], self.ref_body_pos - self.body_pos)
        self._priv = np.concatenate([
            clean,
            self.root_lin_vel_b * 2.0,
            Q.rotate_inverse(self.root_quat, self.ref_anchor_pos - self.root_pos),
            body_err.reshape(self.n, -1),
            self.friction[:, None],
            self.added_mass[:, None],
            self.kp_scale[:, None],
            self.last_push,
        ], axis=1).astype(np.float32)

    # ----------------------------------------------------------------------- termination / reward

    def _check_termination(self) -> np.ndarray:
        cfg = self.cfg
        ref_grav = Q.rotate_inverse(self.ref_anchor_quat, np.array([0.0, 0.0, -1.0]))
        anchor_z = np.abs(self.ref_anchor_pos[:, 2] - self.root_pos[:, 2]) > cfg.term_anchor_z
        tilt = np.abs(ref_grav[:, 2] - self.gravity_b[:, 2]) > cfg.term_anchor_tilt
        ee_err = np.abs(self.ref_body_pos[:, self.ee_idx, 2] - self.body_pos[:, self.ee_idx, 2])
        ee = (ee_err > cfg.term_end_effector_z).any(1)
        self.term_reason = np.where(anchor_z, 1, np.where(tilt, 2, np.where(ee, 3, 0)))
        self._ee_worst = self.ee_idx[np.argmax(ee_err, 1)]
        return anchor_z | tilt | ee

    def termination_reason(self, i: int) -> str:
        r = self.term_reason[i]
        if r == 1:
            return "torso height off by > 25 cm"
        if r == 2:
            return "torso tilt differs from the motion"
        name = TRACKED_BODIES[self._ee_worst[i]].replace("_link", "").replace("_lower", "")
        return f"{name} height off by > 25 cm"

    def _compute_rewards(self) -> np.ndarray:
        cfg = self.cfg
        ori_err = Q.angle(Q.mul(Q.conj(self.root_quat), self.ref_anchor_quat))
        body_ori_err = Q.angle(Q.mul(Q.conj(self.body_quat), self.ref_body_quat))
        terms = {
            "anchor_pos": np.exp(-np.sum((self.ref_anchor_pos - self.root_pos) ** 2, 1) / cfg.sigma_anchor_pos**2),
            "anchor_ori": np.exp(-ori_err**2 / cfg.sigma_anchor_ori**2),
            "body_pos": np.exp(-np.mean(np.sum((self.ref_body_pos - self.body_pos) ** 2, 2), 1)
                               / cfg.sigma_body_pos**2),
            "body_ori": np.exp(-np.mean(body_ori_err**2, 1) / cfg.sigma_body_ori**2),
            "body_lin_vel": np.exp(-np.mean(np.sum((self.ref_body_lin_vel - self.body_lin_vel) ** 2, 2), 1)
                                   / cfg.sigma_body_lin_vel**2),
            "body_ang_vel": np.exp(-np.mean(np.sum((self.ref_body_ang_vel - self.body_ang_vel) ** 2, 2), 1)
                                   / cfg.sigma_body_ang_vel**2),
            "action_rate": np.sum((self.actions - self.last_actions) ** 2, 1),
            "dof_pos_limits": np.sum(np.clip(self.soft_lo - self.q, 0, None) + np.clip(self.q - self.soft_hi, 0, None),
                                     1),
        }
        total = np.zeros(self.n)
        for k, w in self.rw.items():
            r = terms[k] * w * self.dt
            self.episode_sums[k] += r
            total += r
        return total.astype(np.float32)

    def get_obs(self):
        return self._obs, self._priv
