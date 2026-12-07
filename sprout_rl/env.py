"""Batched MuJoCo velocity-tracking walk task for Sprout.

`SproutWalkEnv` simulates `num_envs` robots that share one `MjModel` (one `MjData` each). Per-robot
domain randomization (floor friction, torso mass, PD gains) is written into the shared model right
before that robot is stepped. Everything after the physics (observations, rewards, resets) is
vectorized with NumPy.

Control: the policy outputs leg joint offsets; target = default + action_scale * action, tracked by
MuJoCo position actuators (PD, Kp = 32.5, Kd = 1.0, per-motor torque limits) at 200 Hz. The policy
runs at 50 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import mujoco
import numpy as np

from . import robot

# --------------------------------------------------------------------------------------------- config


def _default_rewards() -> dict[str, float]:
    return {
        "tracking_lin_vel": 2.0,
        "tracking_ang_vel": 1.0,
        "lin_vel_z": -2.0,
        "ang_vel_xy": -0.05,
        "orientation": -5.0,
        "base_height": -20.0,
        "torques": -1.0e-5,
        "dof_acc": -2.5e-7,
        "action_rate": -0.01,
        "action_smoothness": 0.0,  # second difference of the actions: oscillation (see configs/walk_smooth.yaml)
        "dof_pos_limits": -5.0,
        "feet_contact_phase": 1.0,
        "feet_swing_height": -20.0,
        "feet_slip": -0.2,
        "feet_impact": 0.0,  # squared downward sole speed at touchdown: stomping
        "hip_pos": -1.0,
        "alive": 0.15,
        "termination": -200.0,
    }


@dataclass
class EnvConfig:
    num_envs: int = 16
    sim_dt: float = 0.005
    leg_collision: bool = True  # left and right legs collide with each other (see robot.enable_leg_collision)
    decimation: int = 4
    # Motor model. "ideal": PD torque clipped at the rated limit. "dc": fauna-lab's DelayedDCMotor
    # torque-speed curve (robot.dc_torque_limits). motor_delay_steps: the joint targets reach the
    # motors this many physics steps late, drawn per robot at every reset (fauna-lab: 1-2, 5-10 ms).
    motor_model: str = "ideal"
    motor_delay_steps: tuple[int, int] = (0, 0)
    episode_length_s: float = 20.0
    action_scale: float = 0.25
    action_clip: float = 5.0
    # velocity commands (body frame), resampled every cmd_resample_s
    cmd_vx: tuple[float, float] = (-0.5, 1.0)
    cmd_vy: tuple[float, float] = (-0.4, 0.4)
    cmd_wz: tuple[float, float] = (-1.0, 1.0)
    cmd_resample_s: float = 8.0
    zero_cmd_prob: float = 0.1
    # gait clock
    gait_period: float = 0.7
    swing_height: float = 0.08
    base_height_target: float = 0.62
    # perturbations / domain randomization
    push_interval_s: tuple[float, float] = (5.0, 10.0)
    push_vel: float = 0.5
    # For this many seconds after a push, the terms below are not applied: smooth walking normally, but
    # quick, hard catch steps are allowed while recovering (0 = off). Training-time only: the policy has
    # to recognise a disturbance from its own sensors.
    push_recovery_s: float = 0.0
    push_recovery_terms: tuple[str, ...] = ("action_rate", "action_smoothness", "feet_impact", "dof_acc")
    friction_range: tuple[float, float] = (0.4, 1.25)
    added_mass_range: tuple[float, float] = (-1.0, 2.0)
    kp_scale_range: tuple[float, float] = (0.9, 1.1)
    kd_scale_range: tuple[float, float] = (0.8, 1.2)
    obs_noise: float = 1.0
    randomize: bool = True
    init_random_episode_time: bool = True
    rewards: dict[str, float] = field(default_factory=_default_rewards)

    @classmethod
    def from_dict(cls, d: dict | None) -> "EnvConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown env config keys: {sorted(unknown)}")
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


NUM_ACTIONS = len(robot.LEG_JOINTS)
# cmd(3) ang_vel(3) gravity(3) q(10) dq(10) last_action(10) phase(2)
NUM_OBS = 3 + 3 + 3 + 3 * NUM_ACTIONS + 2
# + lin_vel(3) height(1) contact(2) sole_height(2) friction(1) added_mass(1) kp_scale(1) push_vel(2)
NUM_PRIV_OBS = NUM_OBS + 3 + 1 + 2 + 2 + 1 + 1 + 1 + 2


# ------------------------------------------------------------------------------------------- helpers


def build_model(sim_dt: float = 0.005, leg_collision: bool = True) -> mujoco.MjModel:
    """Load scene.xml, turn its torque motors into PD position actuators, enable leg-leg collision."""
    m = mujoco.MjModel.from_xml_path(str(robot.SCENE_XML))
    if leg_collision:
        robot.enable_leg_collision(m)
    m.opt.timestep = sim_dt
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720  # offscreen video size
    assert tuple(m.joint(i).name for i in range(1, m.njnt)) == robot.JOINT_NAMES
    assert tuple(m.joint(m.actuator_trnid[a, 0]).name for a in range(m.nu)) == robot.JOINT_NAMES
    m.dof_armature[6:] = robot.armatures()
    m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[:] = 0.0
    m.actuator_biasprm[:] = 0.0
    m.actuator_gainprm[:, 0] = robot.KP
    m.actuator_biasprm[:, 1] = -robot.KP
    m.actuator_biasprm[:, 2] = -robot.KD
    m.actuator_ctrllimited[:] = 0
    m.actuator_forcelimited[:] = 1
    lim = robot.effort_limits()
    m.actuator_forcerange[:, 0] = -lim
    m.actuator_forcerange[:, 1] = lim
    return m


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vectors v (N,3) into the frames of quaternions q (N,4, wxyz)."""
    w, xyz = q[:, :1], q[:, 1:]
    a = v * (2.0 * w**2 - 1.0)
    b = np.cross(xyz, v) * w * 2.0
    c = xyz * np.sum(xyz * v, axis=1, keepdims=True) * 2.0
    return a - b + c


def yaw_quat(yaw: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], axis=1)


# ----------------------------------------------------------------------------------------------- env


class SproutWalkEnv:
    """`num_envs` Sprout robots walking on flat ground, following velocity commands."""

    num_obs = NUM_OBS
    num_privileged_obs = NUM_PRIV_OBS
    num_actions = NUM_ACTIONS

    def __init__(self, cfg: EnvConfig | None = None, seed: int = 0):
        self.cfg = cfg = cfg or EnvConfig()
        self.n = cfg.num_envs
        self.rng = np.random.default_rng(seed)
        self.model = m = build_model(cfg.sim_dt, cfg.leg_collision)
        self.datas = [mujoco.MjData(m) for _ in range(self.n)]
        self.dt = cfg.control_dt

        j = {name: i for i, name in enumerate(robot.JOINT_NAMES)}
        self.leg_idx = np.array([j[name] for name in robot.LEG_JOINTS])
        self.other_idx = np.array([i for i in range(len(robot.JOINT_NAMES)) if i not in set(self.leg_idx)])
        self.hip_rollyaw_idx = np.array([robot.LEG_JOINTS.index(n) for n in robot.LEG_JOINTS
                                         if "hip_roll" in n or "hip_yaw" in n])
        self.default_q = robot.default_pose()
        self.default_leg_q = self.default_q[self.leg_idx]
        rng_ = m.jnt_range[1:][self.leg_idx]
        mid, half = rng_.mean(1), 0.5 * (rng_[:, 1] - rng_[:, 0]) * 0.9
        self.soft_lo, self.soft_hi = mid - half, mid + half

        self.floor_geom = m.geom("floor").id
        self.torso_body = m.body("torso_link").id
        self.foot_bodies = np.array([m.body(b).id for b in robot.FEET])
        self.sole_bodies = np.array([m.body(b).id for b in robot.SOLES])
        self.fall_bodies = np.array([m.body(b).id for b in robot.FALL_BODIES])
        self.geom_body = m.geom_bodyid.copy()
        self.nominal_friction = m.geom_friction[self.floor_geom].copy()
        self.nominal_torso_mass = float(m.body_mass[self.torso_body])
        assert cfg.motor_model in ("ideal", "dc"), f"unknown motor_model {cfg.motor_model!r}"
        lo, hi = cfg.motor_delay_steps
        assert 0 <= lo <= hi <= cfg.decimation, "motor_delay_steps must lie within one control step"
        self.act_dof = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.nominal_forcerange = m.actuator_forcerange.copy()
        self.motor_sat, self.motor_vel_lim = robot.saturation_efforts(), robot.velocity_limits()
        self.motor_effort_lim = robot.effort_limits()
        self.rw = {k: v for k, v in cfg.rewards.items() if v != 0.0}

        n, a = self.n, NUM_ACTIONS
        self.actions = np.zeros((n, a))
        self.last_actions = np.zeros((n, a))
        self.last_last_actions = np.zeros((n, a))
        self.commands = np.zeros((n, 3))
        self.episode_step = np.zeros(n, dtype=np.int64)
        self.phase_time = np.zeros(n)
        self.cmd_timer = np.zeros(n)
        self.push_timer = np.zeros(n)
        self.last_push = np.zeros((n, 2))
        self.since_push = np.full(n, np.inf)
        self.friction = np.ones(n)
        self.added_mass = np.zeros(n)
        self.kp_scale = np.ones(n)
        self.kd_scale = np.ones(n)
        self.motor_delay = np.zeros(n, dtype=np.int64)
        self.prev_targets = np.tile(self.default_leg_q, (n, 1))  # what the motors are still executing
        self.prev_other_targets = np.tile(self.default_q[self.other_idx], (n, 1))
        self.last_dq = np.zeros((n, a))
        self.last_sole_pos = np.zeros((n, 2, 3))
        self.last_contact = np.zeros((n, 2), dtype=bool)
        self.episode_sums = {k: np.zeros(n) for k in self.rw}
        self._obs = self._priv = None
        self.reset_all()

    # ----------------------------------------------------------------------------------- reset

    def reset_all(self):
        self._reset(np.arange(self.n))
        if self.cfg.init_random_episode_time:
            self.episode_step[:] = self.rng.integers(0, self.cfg.max_episode_steps, self.n)
        self._read_state()
        self._compute_obs()
        return self._obs, self._priv

    def _reset(self, ids: np.ndarray):
        cfg, rng, m = self.cfg, self.rng, self.model
        for i in ids:
            d = self.datas[i]
            mujoco.mj_resetData(m, d)
            d.qpos[0:2] = rng.uniform(-0.5, 0.5, 2)
            d.qpos[2] = 0.65
            d.qpos[3:7] = yaw_quat(np.array([rng.uniform(-np.pi, np.pi)]))[0]
            q = self.default_q.copy()
            q[self.leg_idx] += rng.uniform(-0.05, 0.05, NUM_ACTIONS)
            d.qpos[7:] = q
            d.qvel[0:6] = rng.uniform(-0.1, 0.1, 6)
            d.ctrl[:] = self.default_q
            mujoco.mj_forward(m, d)
        k = len(ids)
        self.actions[ids] = 0.0
        self.last_actions[ids] = 0.0
        self.last_last_actions[ids] = 0.0
        self.last_dq[ids] = 0.0
        self.episode_step[ids] = 0
        self.phase_time[ids] = rng.uniform(0, cfg.gait_period, k)
        self.push_timer[ids] = rng.uniform(*cfg.push_interval_s, k)
        self.last_push[ids] = 0.0
        self.since_push[ids] = np.inf
        self._resample_commands(ids)
        if cfg.randomize:
            self.friction[ids] = rng.uniform(*cfg.friction_range, k)
            self.added_mass[ids] = rng.uniform(*cfg.added_mass_range, k)
            self.kp_scale[ids] = rng.uniform(*cfg.kp_scale_range, k)
            self.kd_scale[ids] = rng.uniform(*cfg.kd_scale_range, k)
        lo, hi = cfg.motor_delay_steps
        # draw only for a real range, so configs without a delay keep their random sequence (and results)
        self.motor_delay[ids] = rng.integers(lo, hi + 1, k) if hi > lo else lo
        self.prev_targets[ids] = self.default_leg_q
        self.prev_other_targets[ids] = self.default_q[self.other_idx]
        for i in ids:
            d = self.datas[i]
            self.last_sole_pos[i] = d.xpos[self.sole_bodies]
        for key in self.episode_sums:
            self.episode_sums[key][ids] = 0.0

    def _resample_commands(self, ids: np.ndarray):
        cfg, rng, k = self.cfg, self.rng, len(ids)
        if k == 0:
            return
        cmd = np.stack([rng.uniform(*cfg.cmd_vx, k), rng.uniform(*cfg.cmd_vy, k), rng.uniform(*cfg.cmd_wz, k)], 1)
        cmd[np.linalg.norm(cmd[:, :2], axis=1) < 0.1, :2] = 0.0
        cmd[np.abs(cmd[:, 2]) < 0.1, 2] = 0.0
        cmd[rng.random(k) < cfg.zero_cmd_prob] = 0.0
        self.commands[ids] = cmd
        self.cmd_timer[ids] = cfg.cmd_resample_s

    def set_commands(self, commands: np.ndarray):
        """Override the velocity commands (vx, vy, wz) for every robot; disables resampling."""
        self.commands[:] = commands
        self.cmd_timer[:] = np.inf
        self._compute_obs()

    # ------------------------------------------------------------------------------------ step

    def step(self, actions: np.ndarray, other_targets: np.ndarray | None = None):
        """actions: (n, 10) leg actions. other_targets: optional (n, 17) position targets for the other
        joints (waist, neck, arms, in robot.JOINT_NAMES order), for a whole-body policy such as
        fauna-lab's; by default they hold the default pose."""
        cfg, m = self.cfg, self.model
        self.last_last_actions[:] = self.last_actions
        self.last_actions[:] = self.actions
        self.actions[:] = np.clip(actions, -cfg.action_clip, cfg.action_clip)
        targets = self.default_leg_q + cfg.action_scale * self.actions
        if other_targets is not None:
            other_targets = np.asarray(other_targets, dtype=float)
            assert other_targets.shape == (self.n, len(self.other_idx)), other_targets.shape

        # pushes: set a random horizontal base velocity
        self.push_timer -= self.dt
        push_ids = np.nonzero(self.push_timer <= 0)[0]
        self.last_push *= 0.9
        self.since_push += self.dt
        if len(push_ids) and cfg.push_vel > 0:
            v = self.rng.uniform(-cfg.push_vel, cfg.push_vel, (len(push_ids), 2))
            for i, vi in zip(push_ids, v):
                self.datas[i].qvel[0:2] += vi
            self.last_push[push_ids] = v
            self.since_push[push_ids] = 0.0
            self.push_timer[push_ids] = self.rng.uniform(*cfg.push_interval_s, len(push_ids))

        gain0, bias1, bias2 = robot.KP, -robot.KP, -robot.KD
        for i, d in enumerate(self.datas):
            m.geom_friction[self.floor_geom, 0] = self.friction[i]
            m.body_mass[self.torso_body] = self.nominal_torso_mass + self.added_mass[i]
            m.actuator_gainprm[:, 0] = gain0 * self.kp_scale[i]
            m.actuator_biasprm[:, 1] = bias1 * self.kp_scale[i]
            m.actuator_biasprm[:, 2] = bias2 * self.kd_scale[i]
            if cfg.motor_model == "ideal" and cfg.motor_delay_steps[1] == 0:
                d.ctrl[self.leg_idx] = targets[i]
                if other_targets is not None:
                    d.ctrl[self.other_idx] = other_targets[i]
                mujoco.mj_step(m, d, nstep=cfg.decimation)
                continue
            for sub in range(cfg.decimation):
                # the first motor_delay substeps still execute the previous target
                late = sub < self.motor_delay[i]
                d.ctrl[self.leg_idx] = self.prev_targets[i] if late else targets[i]
                if other_targets is not None:
                    d.ctrl[self.other_idx] = self.prev_other_targets[i] if late else other_targets[i]
                if cfg.motor_model == "dc":
                    lo, hi = robot.dc_torque_limits(d.qvel[self.act_dof], self.motor_sat, self.motor_vel_lim,
                                                    self.motor_effort_lim)
                    m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1] = lo, hi
                mujoco.mj_step(m, d)
        m.actuator_forcerange[:] = self.nominal_forcerange
        self.prev_targets[:] = targets
        if other_targets is not None:
            self.prev_other_targets[:] = other_targets

        self.episode_step += 1
        self.phase_time += self.dt
        self.cmd_timer -= self.dt
        self._resample_commands(np.nonzero(self.cmd_timer <= 0)[0])

        self._read_state()
        terminated = self._check_termination()
        truncated = (self.episode_step >= cfg.max_episode_steps) & ~terminated
        rewards = self._compute_rewards(terminated)

        done = terminated | truncated
        done_ids = np.nonzero(done)[0]
        info = {"time_outs": truncated.copy()}
        if terminated.any():
            info["fall_reasons"] = {int(i): self.termination_reason(i) for i in np.nonzero(terminated)[0]}
        if len(done_ids):
            info["episode"] = {k: float(np.mean(v[done_ids])) / cfg.episode_length_s
                               for k, v in self.episode_sums.items()}
            info["episode_length"] = float(np.mean(self.episode_step[done_ids]))
            self._reset(done_ids)
            self._read_state(done_ids)
        self._compute_obs()
        self.last_dq[:] = self.dq
        self.last_sole_pos[:] = self.sole_pos
        self.last_contact[:] = self.contact
        return self._obs, self._priv, rewards, done, info

    # ---------------------------------------------------------------------------- state / obs

    def _read_state(self, ids: np.ndarray | None = None):
        if ids is None:
            n, a = self.n, NUM_ACTIONS
            self.base_pos = np.zeros((n, 3))
            self.base_quat = np.zeros((n, 4))
            self.base_lin_vel_w = np.zeros((n, 3))
            self.base_ang_vel = np.zeros((n, 3))
            self.q = np.zeros((n, a))
            self.dq = np.zeros((n, a))
            self.tau = np.zeros((n, a))
            self.sole_pos = np.zeros((n, 2, 3))
            self.contact = np.zeros((n, 2), dtype=bool)
            self.fall_contact = np.zeros(n, dtype=bool)
            self.fall_body = np.full(n, -1)  # body id of the first fall body touching the floor
            ids = range(self.n)
        leg = self.leg_idx
        for i in ids:
            d = self.datas[i]
            self.base_pos[i] = d.qpos[0:3]
            self.base_quat[i] = d.qpos[3:7]
            self.base_lin_vel_w[i] = d.qvel[0:3]
            self.base_ang_vel[i] = d.qvel[3:6]  # free joint angular velocity is in the body frame
            self.q[i] = d.qpos[7 + leg]
            self.dq[i] = d.qvel[6 + leg]
            self.tau[i] = d.actuator_force[leg]
            self.sole_pos[i] = d.xpos[self.sole_bodies]
            nc = d.ncon
            if nc:
                g = d.contact.geom[:nc]
                on_floor = (g[:, 0] == self.floor_geom) | (g[:, 1] == self.floor_geom)
                other = self.geom_body[np.where(g[:, 0] == self.floor_geom, g[:, 1], g[:, 0])][on_floor]
                self.contact[i, 0] = np.any(other == self.foot_bodies[0])
                self.contact[i, 1] = np.any(other == self.foot_bodies[1])
                hit = other[np.isin(other, self.fall_bodies)]
                self.fall_contact[i] = len(hit) > 0
                self.fall_body[i] = hit[0] if len(hit) else -1
            else:
                self.contact[i] = False
                self.fall_contact[i] = False
                self.fall_body[i] = -1
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.base_lin_vel_w)
        self.gravity_b = quat_rotate_inverse(self.base_quat, np.tile([0.0, 0.0, -1.0], (self.n, 1)))

    @property
    def phase(self) -> np.ndarray:
        return (self.phase_time / self.cfg.gait_period) % 1.0

    def _compute_obs(self):
        cfg, rng, n = self.cfg, self.rng, self.n
        ph = 2 * np.pi * self.phase
        clock = np.stack([np.sin(ph), np.cos(ph)], 1)
        clean = np.concatenate([
            self.commands,
            self.base_ang_vel * 0.25,
            self.gravity_b,
            self.q - self.default_leg_q,
            self.dq * 0.05,
            self.actions,
            clock,
        ], axis=1)
        noise_scale = np.concatenate([
            np.zeros(3), np.full(3, 0.2 * 0.25), np.full(3, 0.05),
            np.full(NUM_ACTIONS, 0.01), np.full(NUM_ACTIONS, 1.5 * 0.05),
            np.zeros(NUM_ACTIONS), np.zeros(2),
        ]) * cfg.obs_noise
        self._obs = (clean + rng.uniform(-1, 1, clean.shape) * noise_scale).astype(np.float32)
        self._priv = np.concatenate([
            clean,
            self.base_lin_vel * 2.0,
            self.base_pos[:, 2:3] - cfg.base_height_target,
            self.contact.astype(np.float64),
            self.sole_pos[:, :, 2] * 10.0,
            self.friction[:, None],
            self.added_mass[:, None],
            self.kp_scale[:, None],
            self.last_push,
        ], axis=1).astype(np.float32)
        assert self._obs.shape[1] == NUM_OBS and self._priv.shape[1] == NUM_PRIV_OBS

    def termination_reason(self, i: int) -> str:
        """Human-readable cause of robot i's termination (valid right after the terminating step)."""
        if self.fall_contact[i]:
            name = self.model.body(int(self.fall_body[i])).name.replace("_link", "")
            return f"{name} hit the ground"
        if self.gravity_b[i, 2] > -0.5:
            return "tilted more than 60 deg"
        return "pelvis dropped below 35 cm"

    def _check_termination(self) -> np.ndarray:
        return self.fall_contact | (self.gravity_b[:, 2] > -0.5) | (self.base_pos[:, 2] < 0.35)

    # -------------------------------------------------------------------------------- rewards

    def _compute_rewards(self, terminated: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        stance = np.stack([self.phase < 0.5, self.phase >= 0.5], 1)  # left stance first half
        sole_vel = (self.sole_pos - self.last_sole_pos) / self.dt
        terms = {
            "tracking_lin_vel": np.exp(-np.sum((self.commands[:, :2] - self.base_lin_vel[:, :2]) ** 2, 1) / 0.25),
            "tracking_ang_vel": np.exp(-((self.commands[:, 2] - self.base_ang_vel[:, 2]) ** 2) / 0.25),
            "lin_vel_z": self.base_lin_vel[:, 2] ** 2,
            "ang_vel_xy": np.sum(self.base_ang_vel[:, :2] ** 2, 1),
            "orientation": np.sum(self.gravity_b[:, :2] ** 2, 1),
            "base_height": (self.base_pos[:, 2] - cfg.base_height_target) ** 2,
            "torques": np.sum(self.tau**2, 1),
            "dof_acc": np.sum(((self.dq - self.last_dq) / self.dt) ** 2, 1),
            "action_rate": np.sum((self.actions - self.last_actions) ** 2, 1),
            "action_smoothness": np.sum((self.actions - 2 * self.last_actions + self.last_last_actions) ** 2, 1),
            "dof_pos_limits": np.sum(np.clip(self.soft_lo - self.q, 0, None) + np.clip(self.q - self.soft_hi, 0, None), 1),
            # stepping in place is fine for a zero command, so the gait terms stay on for every robot
            "feet_contact_phase": np.sum(self.contact == stance, 1) / 2.0,
            "feet_swing_height": np.sum(((self.sole_pos[:, :, 2] - cfg.swing_height) ** 2) * (~stance), 1),
            "feet_slip": np.sum(np.sum(sole_vel[:, :, :2] ** 2, 2) * self.contact, 1),
            "feet_impact": np.sum(np.clip(-sole_vel[:, :, 2], 0, None) ** 2 * (self.contact & ~self.last_contact), 1),
            "hip_pos": np.sum((self.q - self.default_leg_q)[:, self.hip_rollyaw_idx] ** 2, 1),
            "alive": np.ones(self.n),
            "termination": terminated.astype(np.float64),
        }
        recovering = self.since_push < cfg.push_recovery_s
        total = np.zeros(self.n)
        for k, w in self.rw.items():
            r = terms[k] * w * self.dt
            if k in cfg.push_recovery_terms:
                r = np.where(recovering, 0.0, r)
            self.episode_sums[k] += r
            total += r
        return total.astype(np.float32)

    # ------------------------------------------------------------------------------- utility

    def get_obs(self):
        return self._obs, self._priv
