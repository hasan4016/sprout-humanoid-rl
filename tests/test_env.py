import mujoco
import numpy as np
import pytest

from sprout_rl import robot
from sprout_rl.env import NUM_OBS, NUM_PRIV_OBS, EnvConfig, SproutWalkEnv, build_model, quat_rotate_inverse


@pytest.fixture(scope="module")
def env():
    return SproutWalkEnv(EnvConfig(num_envs=4, init_random_episode_time=False), seed=0)


def test_model_matches_robot_description():
    m = build_model()
    assert m.nu == len(robot.JOINT_NAMES)
    assert np.allclose(m.actuator_forcerange[:, 1], robot.effort_limits())
    assert m.opt.timestep == pytest.approx(0.005)


def _leg_contacts(leg_collision: bool) -> tuple[int, int]:
    """Legs crossed into each other (hips rolled inward): (left-right contacts, same-leg contacts)."""
    m = build_model(leg_collision=leg_collision)
    d = mujoco.MjData(m)
    d.qpos[7:] = robot.default_pose()
    d.qpos[7 + robot.JOINT_NAMES.index("left_hip_roll_joint")] = -0.35
    d.qpos[7 + robot.JOINT_NAMES.index("right_hip_roll_joint")] = 0.35
    mujoco.mj_forward(m, d)
    left, right = set(robot.leg_geoms(m, "left")), set(robot.leg_geoms(m, "right"))
    pairs = [(c.geom1, c.geom2) for c in d.contact[: d.ncon]]
    cross = sum((a in left and b in right) or (a in right and b in left) for a, b in pairs)
    same = sum((a in left and b in left) or (a in right and b in right) for a, b in pairs)
    return cross, same


def test_legs_collide_with_each_other_only_when_enabled():
    cross, same = _leg_contacts(True)
    assert cross > 0 and same == 0
    assert _leg_contacts(False)[0] == 0


def test_pd_actuator_holds_target():
    m = build_model()
    d = mujoco.MjData(m)
    d.qpos[2] = 2.0  # in the air, nothing touches the ground
    m.opt.gravity[:] = 0
    d.ctrl[:] = robot.default_pose()
    for _ in range(400):
        mujoco.mj_step(m, d)
    assert np.allclose(d.qpos[7:], robot.default_pose(), atol=2e-2)


def test_quat_rotate_inverse_matches_mujoco():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(16, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    v = rng.normal(size=(16, 3))
    ref = np.zeros_like(v)
    for i in range(16):
        qi = np.zeros(4)
        mujoco.mju_negQuat(qi, q[i])
        mujoco.mju_rotVecQuat(ref[i], v[i], qi)
    assert np.allclose(quat_rotate_inverse(q, v), ref, atol=1e-9)


def test_shapes_and_finite(env):
    obs, priv = env.reset_all()
    assert obs.shape == (4, NUM_OBS) and priv.shape == (4, NUM_PRIV_OBS)
    for _ in range(20):
        obs, priv, r, done, info = env.step(np.zeros((4, env.num_actions)))
        assert np.isfinite(obs).all() and np.isfinite(priv).all() and np.isfinite(r).all()
        assert done.dtype == bool and info["time_outs"].shape == (4,)


def test_standing_start_has_ground_contact(env):
    env.reset_all()
    for _ in range(10):
        env.step(np.zeros((4, env.num_actions)))
    assert env.contact.any(axis=1).all()
    assert (env.base_pos[:, 2] > 0.55).all()


def test_set_commands_appears_in_obs(env):
    env.set_commands(np.array([[0.7, -0.2, 0.3]]))
    obs, _ = env.get_obs()
    assert np.allclose(obs[:, :3], [0.7, -0.2, 0.3])
    env.cmd_timer[:] = 0  # back to random commands


def test_fall_terminates():
    e = SproutWalkEnv(EnvConfig(num_envs=2, init_random_episode_time=False, randomize=False, push_vel=0), seed=1)
    for d in e.datas:
        d.qvel[0] = 3.0  # shove it over
    terminated = False
    for _ in range(200):
        *_, done, info = e.step(np.zeros((2, e.num_actions)))
        terminated |= bool((done & ~info["time_outs"]).any())
    assert terminated


def test_timeout_is_truncation():
    e = SproutWalkEnv(EnvConfig(num_envs=1, episode_length_s=0.1, init_random_episode_time=False,
                                randomize=False, push_vel=0), seed=0)
    for _ in range(4):
        *_, done, info = e.step(np.zeros((1, e.num_actions)))
    *_, done, info = e.step(np.zeros((1, e.num_actions)))
    assert done[0] and info["time_outs"][0]


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        EnvConfig.from_dict({"not_a_key": 1})
    cfg = EnvConfig.from_dict({"rewards": {"feet_slip": -1.0}})
    assert cfg.rewards["feet_slip"] == -1.0 and "tracking_lin_vel" in cfg.rewards


def test_push_recovery_window_switches_smoothness_penalties_off():
    rewards = {"action_rate": -1.0, "alive": 1.0}
    env = SproutWalkEnv(EnvConfig(num_envs=2, init_random_episode_time=False, push_recovery_s=0.5,
                                  push_interval_s=(100.0, 100.0), rewards=rewards), seed=0)
    env.push_timer[0] = 0.0  # robot 0 is pushed on the next step, robot 1 is not
    rng = np.random.default_rng(0)
    for _ in range(5):  # 0.1 s: inside the window
        env.step(rng.uniform(-1, 1, (2, env.num_actions)))
    assert env.episode_sums["action_rate"][0] == 0.0 and env.episode_sums["action_rate"][1] < 0.0
    assert env.episode_sums["alive"][0] == env.episode_sums["alive"][1] > 0.0  # other terms unaffected
    for _ in range(30):  # 0.7 s: window over
        env.step(rng.uniform(-1, 1, (2, env.num_actions)))
    assert env.episode_sums["action_rate"][0] < 0.0


def test_dc_torque_limits_follow_fauna_lab_curve():
    sat, vel, lim = robot.saturation_efforts(), robot.velocity_limits(), robot.effort_limits()
    k = robot.JOINT_NAMES.index("left_knee_joint")  # XL motor: 30 N·m rated, 128.2 stall, 15.4 rad/s
    lo, hi = robot.dc_torque_limits(np.zeros(len(sat)), sat, vel, lim)
    assert (lo[k], hi[k]) == (-30.0, 30.0)  # at rest the rated limit applies
    lo, hi = robot.dc_torque_limits(np.full(len(sat), 13.0), sat, vel, lim)
    assert hi[k] == pytest.approx(128.2 * (1 - 13.0 / 15.4)) and lo[k] == -30.0  # less drive, full braking
    lo, hi = robot.dc_torque_limits(np.full(len(sat), 16.0), sat, vel, lim)
    assert hi[k] == 0.0  # past the speed limit the motor can only brake


def test_motor_delay_executes_the_previous_target():
    """With a delay of a whole control step the new target never reaches the motors in that step, so
    the robot moves exactly as if it had been sent the previous (default) target."""
    def make(delay):
        cfg = EnvConfig(num_envs=1, init_random_episode_time=False, randomize=False, push_vel=0.0,
                        motor_delay_steps=(delay, delay))
        return SproutWalkEnv(cfg, seed=0)
    delayed, instant = make(4), make(0)
    delayed.step(np.full((1, delayed.num_actions), 2.0))
    instant.step(np.zeros((1, instant.num_actions)))
    assert np.allclose(delayed.datas[0].qpos, instant.datas[0].qpos)
    assert np.allclose(delayed.prev_targets, instant.default_leg_q + 0.25 * 2.0)  # applied next step
