import numpy as np
import pytest

from sprout_rl import quat as Q
from sprout_rl import robot
from sprout_rl.track_env import NUM_ACTIONS, NUM_OBS, NUM_PRIV_OBS, SproutTrackEnv, TrackConfig


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A synthetic 4 s clip: standing in the default pose, waving the arms, turning slowly."""
    fps, T = 30, 120
    t = np.arange(T) / fps
    q = np.tile(robot.default_pose(), (T, 1))
    for side, sign in (("left", 1), ("right", -1)):
        q[:, robot.JOINT_NAMES.index(f"{side}_elbow_joint")] += sign * 0.5 * np.sin(2 * np.pi * 0.5 * t)
    yaw = 0.2 * t
    path = tmp_path_factory.mktemp("clips") / "wave.npz"
    np.savez(path, fps=fps, root_pos=np.c_[np.zeros((T, 2)), np.full(T, 0.62)],
             root_quat=np.c_[np.cos(yaw / 2), np.zeros((T, 2)), np.sin(yaw / 2)],
             joint_pos=q, joint_names=np.array(robot.JOINT_NAMES))
    return str(path)


def make(clip, **kw):
    base = dict(num_envs=4, motions=(clip,), randomize=False, push_vel=0.0, obs_noise=0.0, init_joint_noise=0.0,
                init_pos_noise=0.0, init_yaw_noise=0.0, init_vel_noise=0.0)
    base.update(kw)
    return SproutTrackEnv(TrackConfig(**base), seed=0)


def test_quat_helpers():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(10, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    v = rng.normal(size=(10, 3))
    assert np.allclose(Q.rotate_inverse(q, Q.rotate(q, v)), v)
    assert np.allclose(Q.angle(Q.mul(q, Q.conj(q))), 0, atol=1e-6)
    aa = np.array([0.0, 0.0, 0.3])
    qz = np.array([np.cos(0.15), 0, 0, np.sin(0.15)])
    assert np.allclose(Q.to_axis_angle(qz), aa)
    assert np.allclose(Q.yaw_only(qz), qz)


def test_shapes_and_reference(clip):
    e = make(clip)
    o, p = e.get_obs()
    assert o.shape == (4, NUM_OBS) and p.shape == (4, NUM_PRIV_OBS)
    assert e.lib.lengths[0] == 199  # 119 frame gaps / 30 fps = 3.967 s -> 199 frames at 50 Hz
    # the turn rate of the reference is recovered from the quaternions (body frame z)
    assert np.allclose(e.lib.root_ang_vel_b[:, 2], 0.2, atol=1e-3)
    # robots start on the reference: body errors are only the 1 cm drop height
    assert np.abs(e.ref_body_pos - e.body_pos).max() < 0.012
    o, p, r, d, info = e.step(np.zeros((4, NUM_ACTIONS)))
    assert np.isfinite(o).all() and np.isfinite(p).all() and not d.any()


def test_rewards_high_on_reference_and_termination_off_it(clip):
    e = make(clip)
    r = e._compute_rewards() / e.dt
    assert (r > 4.5).all()  # 5 tracking terms (weights 0.5 + 0.5 + 4 x 1.0), penalties ~0
    # drop robot 0's torso by 30 cm: torso height termination
    e.datas[0].qpos[2] -= 0.3
    import mujoco
    mujoco.mj_kinematics(e.model, e.datas[0])
    e._read_state()
    e._compute_errors()
    term = e._check_termination()
    assert term[0] and not term[1:].any()
    assert "torso height" in e.termination_reason(0)


def test_episodes_end_at_clip_end_as_timeouts(clip):
    e = make(clip, num_envs=2, episode_length_s=100.0)
    e.t[:] = e.lib.lengths[0] - 3
    e._compute_errors()
    timeouts = 0
    for _ in range(3):
        _, _, _, d, info = e.step(np.zeros((2, NUM_ACTIONS)))
        timeouts += info["time_outs"].sum()
    assert timeouts == 2
    assert (e.t < e.lib.lengths[0]).all()


def test_adaptive_sampling_prefers_failing_bins(clip):
    e = make(clip, num_envs=1)
    e.bin_fail[:] = 0
    e.bin_fail[2] = 100.0
    _, t = e._sample_starts(np.arange(2000))
    in_bin = ((t >= 2 * e.bin_len) & (t < 3 * e.bin_len)).mean()
    assert in_bin > 0.5
    assert (t <= e.lib.lengths[0] - int(1 / e.dt)).all()
