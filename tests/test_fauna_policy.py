"""Sim-to-sim: running fauna-lab's walk policy (Isaac Lab) on our MuJoCo robot."""

import mujoco
import numpy as np
import pytest

from sprout_rl import fauna_policy as fp
from sprout_rl import robot
from sprout_rl.env import EnvConfig, SproutWalkEnv, build_model

HAS_CHECKPOINT = fp.WALK_CHECKPOINT.is_file() and fp.WALK_CHECKPOINT.stat().st_size > 1024


def test_isaac_joint_order_follows_the_breadth_first_alphabetical_rule():
    assert fp.isaac_joint_order(build_model()) == list(fp.ISAAC_JOINT_ORDER)
    assert sorted(fp.ISAAC_JOINT_ORDER) == sorted(robot.JOINT_NAMES)
    x = np.arange(27.0)
    assert np.array_equal(x[fp.TO_ISAAC][fp.TO_MUJOCO], x)


def test_imu_readings_are_in_the_imu_link_frame():
    """imu_link is the torso frame turned 180 deg about z: a positive torso roll rate reads negative.
    (Reading the massless body's inertial frame instead flips this sign and the policy falls.)"""
    m = build_model()
    d = mujoco.MjData(m)
    d.qpos[2], d.qpos[3] = 0.7, 1.0
    d.qvel[3:6] = [0.4, 0.2, 0.3]  # free-joint angular velocity, torso frame
    mujoco.mj_forward(m, d)
    ang_vel, gravity = fp.imu_readings(m, d, m.body(fp.IMU_BODY).id)
    assert np.allclose(ang_vel, [-0.4, -0.2, 0.3], atol=1e-6)
    assert np.allclose(gravity, [0.0, 0.0, -1.0], atol=1e-6)


def test_other_targets_drive_the_upper_body_with_the_same_delay():
    def make(delay):
        cfg = EnvConfig(num_envs=1, init_random_episode_time=False, randomize=False, push_vel=0.0,
                        motor_delay_steps=(delay, delay))
        return SproutWalkEnv(cfg, seed=0)
    elbow = robot.JOINT_NAMES.index("left_elbow_joint")
    col = list(make(0).other_idx).index(elbow)

    env = make(0)
    other = np.tile(env.default_q[env.other_idx], (1, 1))
    other[0, col] += 0.5
    for _ in range(10):
        env.step(np.zeros((1, env.num_actions)), other)
    assert env.datas[0].qpos[7 + elbow] > env.default_q[elbow] + 0.3

    delayed, held = make(4), make(4)  # a whole-step delay: the new arm target is not applied yet
    delayed.step(np.zeros((1, 10)), other)
    held.step(np.zeros((1, 10)))
    assert np.allclose(delayed.datas[0].qpos, held.datas[0].qpos)
    assert np.allclose(delayed.prev_other_targets, other)


@pytest.mark.skipif(not HAS_CHECKPOINT, reason="fauna-lab checkpoint not in third_party/")
def test_fauna_walk_policy_stands_and_walks_in_mujoco():
    cfg = EnvConfig(num_envs=3, init_random_episode_time=False, randomize=False, push_vel=0.0,
                    motor_model="dc", motor_delay_steps=(1, 2))
    env = SproutWalkEnv(cfg, seed=0)
    env.set_commands(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.8]]))
    ctrl = fp.FaunaController(env)
    start = env.base_pos.copy()
    for _ in range(150):  # 3 s
        _, _, _, done, info = env.step(*ctrl(env))
        assert not (done & ~info["time_outs"]).any()
    walked = quat_forward_distance(env, start)
    assert walked[1] > 0.8  # 0.5 m/s for 3 s
    assert abs(walked[0]) < 0.3


def quat_forward_distance(env, start):
    """Distance travelled along each robot's heading."""
    w, x, y, z = env.base_quat.T
    heading = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)], 1)
    return np.sum((env.base_pos[:, :2] - start[:, :2]) * heading, 1)
