# sprout-rl: teaching the Sprout humanoid to walk with PPO in MuJoCo

![Sprout walking in MuJoCo](media/demo.gif)

*Policy trained from scratch for 25M steps (about 75 min on a 4-core laptop CPU): forward, faster, turning, sidestepping. Full video: [media/demo.mp4](media/demo.mp4).*

A from-scratch reinforcement-learning pipeline that trains a velocity-following walking policy for
[Fauna Robotics' Sprout](https://github.com/Fauna-Robotics/fauna-lab) humanoid in **MuJoCo**, using
a **PPO implementation written from scratch in PyTorch**. It trains on a laptop CPU, with no GPU
or Isaac Sim needed.

The official [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab) trains Sprout in NVIDIA Isaac
Lab and needs an RTX GPU. This project ports the walking task to MuJoCo. It uses the same robot
model, PD gains, per-motor torque limits, rotor inertia, default pose and control rate as
fauna-lab's `walk` config. The environment, vectorization, PPO, evaluation and export are written
here from scratch.

## Highlights

- **Batched MuJoCo environment** ([sprout_rl/env.py](sprout_rl/env.py)): N robots per process sharing one
  `MjModel`. Physics runs at 200 Hz and the policy at 50 Hz. MuJoCo position actuators reproduce
  fauna-lab's PD drives (Kp 32.5, Kd 1.0, 3.5–30 N·m limits), with implicit integration.
- **Multi-process rollout** ([sprout_rl/vec_env.py](sprout_rl/vec_env.py)): one worker per core,
  ~6k env-steps/s on a 4-core laptop CPU.
- **PPO from scratch** ([sprout_rl/ppo.py](sprout_rl/ppo.py)):
  - **Asymmetric actor-critic.** The actor gets only the robot's own sensors; the critic also gets privileged state.
  - **Advantage and loss.** GAE, a clipped surrogate and clipped value loss.
  - **Training stability.** A KL-adaptive learning rate, running obs normalization and value bootstrapping on time-outs.
- **Sim-to-real habits.** Randomized friction, payload and motor gains; random pushes; sensor
  noise; a gait clock with contact-schedule rewards; a policy that only uses onboard-measurable
  inputs.
- **Evaluation and deployment.** Survival and tracking-error metrics under randomization; MP4
  rendering; ONNX/TorchScript export with an onnxruntime parity check.
- **Tests and CI**: unit tests for the physics setup, GAE, normalization, PPO learning a bandit,
  export parity.

## Task

| | |
|---|---|
| Robot | Sprout, 27 actuated joints, 25 kg (MJCF from fauna-lab) |
| Controlled joints | 10 leg joints (hip pitch/roll/yaw, knee, ankle ×2); arms, waist and neck hold their default pose |
| Action | joint target offset: `q_target = q_default + 0.25 · a` |
| Policy input (41) | velocity command, base angular velocity, gravity in body frame, leg joint pos/vel, last action, gait clock (sin, cos) |
| Critic extra input (+13) | base linear velocity, height, foot contacts, foot heights, friction, payload, motor gain scale, last push |
| Commands | vx ∈ [-0.5, 1.0] m/s, vy ∈ [-0.4, 0.4] m/s, yaw rate ∈ [-1, 1] rad/s, resampled every 8 s |
| Episode | 20 s; ends early if the torso, head, thighs or arms touch the ground, or the robot tilts more than 60° |

Reward terms (all in [env.py](sprout_rl/env.py), weights in [configs/walk.yaml](configs/walk.yaml)):
- **Tracking:** linear and yaw velocity, using exponential kernels.
- **Gait:**
  - a foot-contact schedule from a 0.7 s gait clock;
  - a swing-foot height target;
  - a foot-slip penalty.
- **Regularization:**
  - base stability: vertical velocity, roll/pitch rate, tilt and height;
  - effort and smoothness: torque, joint acceleration and action rate;
  - joint limits and hip roll/yaw drift.
- **Survival:** an alive bonus and a termination penalty.

## Quick start

```bash
git clone https://github.com/hasan4016/sprout-humanoid-rl && cd sprout-humanoid-rl
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[export,dev]"
pytest -q                                              # ~15 s

# train (set num_workers in the config to CPU cores - 1)
python scripts/train.py --config configs/walk.yaml
tensorboard --logdir logs

# watch / record / evaluate / export
python scripts/play.py --checkpoint logs/<run>/model_6000.pt --viewer      # arrow keys steer
MUJOCO_GL=egl python scripts/play.py --checkpoint ... --video media/demo.mp4
python scripts/play.py --checkpoint ... --eval --episodes 64
python scripts/export.py --checkpoint ... --out exported/
python scripts/plot_progress.py logs/<run> --out media/training_curves.png
MUJOCO_GL=egl python scripts/record_progress.py logs/<run> --iterations 0 100 200 600 3000 \
    --out media/training_progress.mp4 --gif media/training_progress.gif     # "watch it learn" video
```

### Watch training live

`scripts/watch.py` opens a MuJoCo window with a grid of robots running the newest checkpoint of a run,
under the same conditions as training (random commands, pushes, randomized physics). It picks up
each new checkpoint as the trainer saves it. When a robot fails, a red ghost stays where it fell,
labelled with the cause, for example `torso hit the ground` or `tilted more than 60 deg`. Overlays
show the checkpoint, fall counts by cause, and the reward and episode-length curves.

```bash
python scripts/watch.py --run logs/<run>          # a run on this machine
python scripts/watch.py --host mac                # a run on another machine, over ssh (key login)
```

Press Q to quit.

### Motion tracking (imitating human mocap)

`task: track` trains Sprout to imitate a retargeted human motion clip (see [retarget/](retarget/)),
following [BeyondMimic](https://arxiv.org/abs/2508.08241):
- **Rewards:** tracking of the torso pose and of 15 body poses and velocities, each body measured
  relative to the torso.
- **Actions:** residual joint targets on top of the reference.
- **Starts:** random start frames, with more starts where robots keep failing.
- **Termination:** when the torso height or tilt, or a hand or foot height, drifts too far from
  the reference.

```bash
python scripts/train.py --config configs/track_walk.yaml
python scripts/play_track.py --checkpoint logs/<run>/model_6000.pt --eval            # full-clip test
MUJOCO_GL=egl python scripts/play_track.py --checkpoint ... --video track.mp4        # reference = blue ghost
```

First result: a 30 s LAFAN1 walk, 6,000 iterations (73M steps, 57 min on the Mac mini). Every
test starts at frame 0 and runs the whole clip, which is 3x longer than the 10 s training episodes:

| Test (64 robots) | Clip completed | Joint error | Body position error | Torso drift |
|---|---|---|---|---|
| Nominal physics | **100%** | 4.6 deg | 2.8 cm | 0.22 m |
| Randomized physics + pushes (0.3 m/s every 2-5 s) | **84%** | 4.8 deg | 3.1 cm | 0.50 m |

Most failures under pushes start with a hand drifting more than 25 cm from its reference height.
With that check turned off, the same robots fail a little later by dropping their torso (86%
complete), so the hand drift is an early sign of a fall rather than the cause.

## Results

The policy was trained for 4,700 PPO iterations: 25.3M environment steps in **76 minutes** on a
Ryzen 5 7520U (4 cores), with 224 robots in parallel. The final checkpoint was evaluated on 64
robots, each over a 20 s episode, with randomized physics and random commands:

| Test | Survival (20 s) | Linear velocity error | Yaw rate error |
|---|---|---|---|
| Domain randomization + pushes up to 0.5 m/s | **96.9%** | 0.19 m/s (median 0.15) | 0.12 rad/s (median 0.10) |
| Nominal physics, no pushes | **98.4%** | 0.16 m/s (median 0.13) | 0.10 rad/s (median 0.07) |

A second run on a Mac mini M4 (504 robots, 3,000 iterations, 36M steps in **23 minutes**) reaches the
same quality. On 256 randomized episodes with pushes, it scored 98.4% survival against 97.3% for the
laptop run, with the same velocity errors (0.18 vs 0.19 m/s). On nominal physics it scored 100% on
64 episodes.

![Training curves](media/training_curves.png)

### Watch it learn

![Sprout learning to walk: the same 16 robots before training and after 100, 200, 600 and 3,000 PPO iterations](media/training_progress.gif)

*The same 16 robots, commands and pushes, run by the policy at different points in training (a
second run on a Mac mini M4 with 504 robots, 36M steps in 23 min). Before training, the untrained
network with exploration noise falls within a second; red ghosts mark the falls and their causes.
After 100 iterations (1 minute) the robots mostly stay up, and by 3,000 they walk steadily under
pushes. Full video: [media/training_progress.mp4](media/training_progress.mp4).*

The exported policy is in [exported/walk_v1/](exported/walk_v1/): `policy.onnx`, `policy.pt` and a
`policy.json` that lists the observation layout, joint order, gains and action scaling. The ONNX
output matches PyTorch to within 6e-6.

## Project layout

```
sprout_rl/robot.py     joint order, default pose, motor groups (from fauna-lab)
sprout_rl/env.py       batched MuJoCo walk task: obs, rewards, randomization, resets
sprout_rl/track_env.py motion-tracking task (imitate a retargeted mocap clip)
sprout_rl/motion.py    clip loading, resampling, reference body poses and velocities
sprout_rl/tasks.py     task registry (config `task: walk | track`)
sprout_rl/vec_env.py   multi-process vector env
sprout_rl/ppo.py       actor-critic, rollout storage, GAE, PPO update, normalizer, export module
scripts/               train / play (viewer, video, eval) / watch (live) / record_progress / export / plot
configs/               walk.yaml, walk_mac.yaml (9 x 56 robots), track_walk.yaml
retarget/              human mocap -> Sprout joint trajectories (GMR), clip quality checks
assets/sprout/         Sprout MJCF + meshes (CC BY 4.0, from fauna-lab)
tests/                 unit tests
```

## Limitations and next steps

- Flat ground only; fauna-lab also trains on rough terrain and stairs (needs height-field terrain).
- No actuator latency or DC-motor torque-speed curve yet; fauna-lab models both for sim-to-real.
- No mirror-symmetry loss (fauna-lab uses one), so gaits can be slightly asymmetric.
- Next: fauna-lab's *compliant walk* task (yield to forces applied to arms and waist), terrain
  curriculum, and a sim-to-sim check by running the exported ONNX policy in fauna-lab's Isaac Lab
  environment.

## Credits and license

- Sprout robot model: **Sprout robot model, Copyright Amazon.com, Inc. or its affiliates, licensed
  under CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), from
  [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab). See [assets/LICENSE](assets/LICENSE)
  and [assets/sprout/NOTICE](assets/sprout/NOTICE). No trademark rights are granted, and this
  project is not affiliated with Fauna Robotics or Amazon.
- Motor parameters, default pose and reward design are adapted from fauna-lab's `walk`
  configuration. The reward structure also follows *legged_gym* (Rudin et al., 2022).
- Code: MIT, see [LICENSE](LICENSE).
