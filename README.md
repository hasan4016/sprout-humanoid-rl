# Sprout Humanoid RL: Locomotion and Human Motion Imitation in MuJoCo

[![tests](https://github.com/hasan4016/sprout-humanoid-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/hasan4016/sprout-humanoid-rl/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-ee4c2c)
![License](https://img.shields.io/badge/code-MIT-green)

![One policy imitating 9 human walking styles](media/track_styles.gif)

*One neural-network policy controls the simulated Sprout humanoid (solid) as it imitates nine
human walking styles from motion capture (blue reference). Full video: [media/track_styles.mp4](media/track_styles.mp4).*

This repository is an end-to-end reinforcement-learning pipeline for
[Fauna Robotics' Sprout](https://github.com/Fauna-Robotics/fauna-lab) humanoid (27 joints, 25 kg),
built in **MuJoCo** with a **PPO implementation written from scratch in PyTorch**. It teaches the
robot two skills:

1. **Locomotion:** walk at a commanded velocity (forward, backward, sideways, turning) and stay
   up under random pushes.
2. **Motion imitation:** reproduce human motion-capture clips with the robot's whole body, in the
   style of [BeyondMimic](https://arxiv.org/abs/2508.08241). The pipeline goes from raw mocap,
   through retargeting and data-quality checks, to a physics-based tracking policy.

Everything trains on a **CPU**: a 4-core laptop or a Mac mini M4. There's no GPU or Isaac Sim
dependency.

## Results at a glance

| Skill | Result | Training cost |
|---|---|---|
| Velocity walking | **98.4%** of robots survive 20 s episodes with randomized physics and pushes; velocity error 0.18 m/s | 36M steps, **22 min** (Mac mini M4) |
| Smooth walking (fine-tuned) | Motor-command vibration (power above 5 Hz) cut **7×**, from 17% to 2.5%; 100% survival on nominal physics, 94.9% with randomized physics and hard pushes | +36M steps, +24 min |
| Realistic motors (fauna-lab DC motor model, 5–10 ms delay) | Smooth policy fine-tuned with the motor model: **96.0%** survival with randomized physics and pushes, 99.6% nominal; jitter 2.6% | +18M steps, +13 min |
| Sim-to-sim (fauna-lab's Isaac Lab policy run on this MuJoCo model) | Walks unchanged: **100%** survival with randomized physics and pushes (0 falls in 1,024), better than our own policy on almost every metric | no training |
| Imitating one human walk (30 s clip) | **100%** clip completion; 4.6° joint error, 2.8 cm body-position error | 73M steps, 57 min |
| Imitating **9 walking styles with one policy** | **98%** clip completion over 20 s clips (7 of 9 styles at 100%, none below 88%); 4.6° joint error, 3.1 cm body-position error. 75% with randomized physics and pushes | 130M steps, **2 h 3 min** (Mac mini M4) |

Every number comes from separate evaluation runs, not training curves: fresh robots with fixed
seeds, and for imitation the whole clip played from its first frame. The left and right legs
collide with each other in every run, so no result relies on one leg passing through the other. The evaluation scripts are
in [scripts/](scripts/).

## How it works

```mermaid
flowchart LR
    subgraph data [Motion data]
        A[Human mocap<br/>BVH] --> B[Retargeting<br/>IK scaled to Sprout]
        B --> C[Quality gate<br/>foot slide, joint limits,<br/>motor speed, leg overlap]
    end
    C --> D[Motion library<br/>50 Hz references,<br/>body poses, velocities]
    subgraph rl [Reinforcement learning]
        E[Batched MuJoCo env<br/>504 robots, 200 Hz physics] <--> F[PPO from scratch<br/>asymmetric actor-critic]
    end
    D --> E
    F --> G[Policy export<br/>ONNX / TorchScript]
```

| Component | What it does |
|---|---|
| [sprout_rl/env.py](sprout_rl/env.py) | Batched walking task. Many robots share one `MjModel`; physics at 200 Hz, policy at 50 Hz. PD position actuators match fauna-lab's motor gains and torque limits. The left and right legs collide with each other: fauna-lab's MJCF has no robot self-collision (its Isaac Lab training enables it), so it is added here. |
| [sprout_rl/track_env.py](sprout_rl/track_env.py) | Motion-imitation task: BeyondMimic-style rewards on 15 body poses, residual actions on top of the reference, adaptive start sampling. |
| [sprout_rl/ppo.py](sprout_rl/ppo.py) | PPO: GAE, clipped surrogate and value losses, KL-adaptive learning rate with a configurable floor, running observation normalization, asymmetric actor-critic. |
| [sprout_rl/vec_env.py](sprout_rl/vec_env.py) | Multi-process rollouts, one worker per CPU core (about 16k env-steps/s on a Mac mini M4). |
| [retarget/](retarget/) | Human mocap → Sprout joint trajectories with [GMR](https://github.com/YanjieZe/GMR), automatic calibration, data-quality report. |
| [scripts/](scripts/) | Train, evaluate, live viewer, "watch it learn" videos, video wall, ONNX export. |

## Skill 1: velocity-command walking

![Sprout walking in MuJoCo](media/demo.gif)

The policy sees only signals a real robot can measure: IMU angular velocity, gravity direction,
joint positions and velocities, its last action and a gait clock. The critic also gets privileged
simulator state during training, such as true velocity, friction and contacts. That's asymmetric
actor-critic, a standard sim-to-real technique.

| Design choice | Details |
|---|---|
| Action | Leg joint targets around a default pose: `q_target = q_default + 0.25·a` (10 joints) |
| Rewards | Velocity tracking (exponential kernels), gait-clock contact schedule, swing height, foot slip, stability and smoothness penalties |
| Robustness | Randomized friction, payload and motor gains; random pushes; sensor noise |
| Commands | vx ∈ [−0.5, 1.0] m/s, vy ∈ [−0.4, 0.4] m/s, yaw rate ∈ [−1, 1] rad/s |

| Evaluation (20 s episodes, random commands) | Survival | Velocity error |
|---|---|---|
| Randomized physics + pushes up to 0.5 m/s (256 episodes) | **98.4%** | 0.18 m/s |
| Nominal physics, no pushes (64 episodes) | **100%** | 0.15 m/s |

### Watch it learn

![The same 16 robots before training and after 100, 200, 600 and 3,000 PPO iterations](media/training_progress.gif)

*The same 16 robots, commands and pushes, run by checkpoints from different points in training.
Red ghosts mark falls and their causes. The untrained network falls within a second. After 100
iterations (1 minute) most robots stay up, and by 3,000 they walk steadily under pushes.*

![Training curves](media/training_curves.png)

### Smoother walking: removing actuator vibration

![Before and after: the same commands, original policy (left) and smooth policy (right)](media/walk_compare.gif)

The first walking policy stayed up well, but its joint commands buzzed: about a third of the
command signal's power sat above 5 Hz, while the walking rhythm itself is 1.4 Hz. In simulation
that costs nothing. On a real robot it heats the motors, wears the gearboxes, makes noise, and
excites dynamics the simulator doesn't model, which widens the sim-to-real gap.

**What was done**

1. Two reward terms were added to [env.py](sprout_rl/env.py):
   - `action_smoothness` penalises the second difference of the commands (a_t − 2a_{t−1} + a_{t−2}), which is oscillation.
   - `feet_impact` penalises downward foot speed at touchdown, which is stomping.

   The existing `action_rate`, `dof_acc` and `ang_vel_xy` penalties were raised.
2. Training a policy with these rewards from scratch made it smooth, but it fell twice as often
   under pushes. An ablation that relaxed two of the raised penalties
   ([walk_balanced.yaml](configs/walk_balanced.yaml)) fell even more. The cause was the smoothing
   terms themselves, not the extra penalties.
3. Final recipe: start from the robust policy and **fine-tune** it with the smoothness rewards
   ([walk_smooth_ft.yaml](configs/walk_smooth_ft.yaml), 1,500 iterations). Then continue
   ([walk_smooth_ft2.yaml](configs/walk_smooth_ft2.yaml), 1,500 more) with the smoothing
   penalties switched off for 2 s after each push (`push_recovery_s`), so the robot is allowed a
   hard catch step. That is about 24 min of extra training on the Mac mini.

| Evaluation (20 s episodes, random commands) | Original | Smooth (final) |
|---|---|---|
| Command power above 5 Hz (jitter), nominal / randomized | 17.0% / 31.6% | **2.5% / 6.9%** |
| Joint acceleration (RMS), randomized | 68 rad/s² | **37 rad/s²** |
| Torso wobble (roll/pitch rate), randomized | 0.52 rad/s | **0.37 rad/s** |
| Velocity error, nominal / randomized | 0.154 / 0.184 m/s | **0.144 / 0.179 m/s** |
| Survival, nominal physics (256 robots) | 99.6% | **100%** |
| Survival, randomized physics + pushes (1,024 robots) | **97.6%** | 94.9% |

**How to read the graphs**

![Left knee command and torso rate over 3 s of walking](media/walk_compare.png)

- **What it shows:** the left knee's commanded angle and the torso's tilting speed over 3 s of
  walking at 0.9 m/s, for one robot with the same commands.
- **What we learn:**
  - The original knee command (orange) has spikes and kinks on top of each step. The smooth one
    (blue) is a clean, repeating wave.
  - The torso jolts at each footstep are lower (about 1.3 vs 1.8 rad/s).
- **Why this graph:** it is the most direct look at what a motor would be asked to do, and the
  easiest way to see jitter.

![Frequency spectrum of the leg commands, and foot touchdown speeds](media/walk_smooth_spectrum.png)

- **What it shows:**
  - Left: how the leg commands' power is spread over frequency (log scale).
  - Right: what share of footsteps hit the ground faster than a given speed.
- **What we learn:**
  - Both policies share the same walking peaks at 1.4 and 2.8 Hz, so the gait itself is
    unchanged.
  - Above 5 Hz (shaded), the smooth policy carries 3–5× less power across the whole band. The
    vibration was removed, not just shifted to another frequency.
  - Hard landings above 0.4 m/s drop from about 20% of steps to about 6%.
- **Why this graph:** a time plot shows a few seconds of one robot, while the spectrum summarises
  20 s of 1,024 robots in one curve. The spectrum is also how "jitter" is defined here: the share
  of power above 5 Hz.

![Before/after metrics: lower is better in every panel](media/walk_smooth_metrics.png)

- **What it shows:** eight metrics, each in its own panel and units, with nominal physics and
  with randomized physics and pushes. Survival is shown as falls, so lower is better everywhere.
- **What we learn:**
  - Seven of the eight metrics improve.
  - The one cost is falls under hard pushes: 2.4% → 5.1%. The 95% error bars don't overlap, so
    this is a real effect, not noise.
- **Why this graph:** one figure that puts the gains and the price side by side.
  - The error bars matter: with 256 robots, the fall counts were 4, 8 and 10. That is too few to
    rank the policies, and they pointed the wrong way, which is why falls are evaluated on 1,024.

**The trade-off.** A per-fall diagnosis (time since the last push, push size, friction, motor
strength) showed:
- Nearly all falls follow a shove of 0.4–0.7 m/s.
- Most come 1–3 s *after* it: the smooth policy catches the push, then recovers with steps that
  are too small and sinks.
- Friction and motor strength make no difference.

Part of the original policy's "jitter" was fast balance correction. Removing it lowers the
bandwidth of the controller, which shows up only under the hardest pushes. Both policies are
exported:
- [exported/walk_smooth](exported/walk_smooth) is the smooth one, for hardware-like use.
- [exported/walk](exported/walk) is the original, the most push-robust with ideal motors (see below).

### Realistic motors: the first sim-to-real step

Until now every motor was ideal: a new joint target took effect instantly, and the full rated
torque was available at any speed. Real motors have neither property. This step adds fauna-lab's
own motor model (`DelayedDCMotor` in fauna-lab's Isaac Lab training config), with their values for
every motor group:

- **Torque-speed curve.** A DC motor's available torque falls with speed: from the stall torque at
  rest to zero at the no-load speed, capped at the rated torque
  ([robot.dc_torque_limits](sprout_rl/robot.py)). For the leg motors, the cap starts falling at
  11.8 rad/s and reaches zero at 15.4 rad/s.
- **Motor delay.** Joint targets reach the motors 1–2 physics steps (5–10 ms) late, drawn again
  for each robot at every reset. In the environment, the first 1–2 substeps after a new command
  still execute the previous target.

Both are options in [env.py](sprout_rl/env.py) (`motor_model: dc`, `motor_delay_steps: [1, 2]`);
they are off by default, so earlier configs and results are unchanged. `play.py --dc-motors` runs
any policy under the realistic model, which makes it possible to measure the gap before retraining.

![All metrics under realistic motors](media/walk_dc_metrics.png)

| Survival under realistic motors | Original | Smooth (trained with ideal motors) | Smooth + realistic-motor training |
|---|---|---|---|
| Randomized physics + pushes (1,024 robots) | 95.1% (was 97.6% with ideal motors) | 94.8% (was 94.9%) | **96.0%** |
| Nominal physics (256 robots) | 98.4% (was 99.6%) | 100% | 99.6% |

- **What it shows:** every metric of the walking evaluation, with all three policies run under
  realistic motors.
- **What we learn:**
  - The original policy loses the most: with a 5–10 ms delay its fast corrections arrive late and
    push at the wrong moment, so falls about double.
  - The smooth policy does not notice the delay: slow, regular commands are still right when they
    arrive a few milliseconds late.
  - Under realistic motors the robustness gap between the two disappears (95.1% vs 94.8%), so the
    original policy's advantage came from instant corrections real motors cannot deliver.
  - Fine-tuning with the motor model ([walk_smooth_dc.yaml](configs/walk_smooth_dc.yaml), 1,500
    iterations, about 13 min) gives the best or near-best value on every metric. Its survival lead
    (41 vs 53 falls out of 1,024) is not yet statistically significant.
- **Why this graph:** it is the reality-gap measurement: what each policy would lose if it were
  deployed as it is, and whether training under the realistic model recovers it.

The recommended policy for hardware-like use is
[exported/walk_smooth_dc](exported/walk_smooth_dc), trained and evaluated with the motor model.

### Sim-to-sim: fauna-lab's own policy on this MuJoCo robot

fauna-lab ships an example walking policy trained in Isaac Lab (PhysX physics, 4,096 robots, 20,000
iterations, rough terrain). Running it here, unchanged, tests two things at once: whether this MuJoCo
model behaves like the robot it was trained on, and how a policy from a different physics engine
copes. It is the same kind of check a real robot makes, one step earlier.

[fauna_policy.py](sprout_rl/fauna_policy.py) rebuilds its network (a HIM policy: an estimator reads
the last 6 observations and infers the body velocity, the actor drives all 27 joints) and feeds it
the observation it was trained on. Two conventions are written down nowhere in fauna-lab, and both
had to be found before it could stand:

- **Joint order.** Isaac Lab lists joints breadth-first over the robot's link tree, with sibling
  joints sorted by name; MuJoCo uses depth-first. The order was read off the checkpoint itself:
  left/right partners end up with near-identical learned action noise and input weights, which
  reveals the pairs; inputs the policy relies on grow large weights while ignored ones (neck,
  wrists, grippers) keep their initial size, which tells legs from arms. With that order, the
  policy's velocity estimator matched the true velocity of a walking robot within 0.05 m/s (it
  read 0 m/s with the naive order).
- **IMU frame.** Angular velocity and gravity are both measured in the `imu_link` frame, the torso
  turned 180° about the vertical. In MuJoCo that must be read as the body frame (`mjOBJ_XBODY`):
  the IMU link has no mass, and its inertial frame is turned another 180°. With that single sign
  error on the roll and pitch rates, the policy fell faster (1.1 s) than with no actions at all
  (1.4 s); with it fixed, it walks.

![fauna-lab's policy next to ours, same commands](media/sim2sim_compare.gif)

![All metrics: our final policy vs fauna-lab's, both in MuJoCo](media/sim2sim_metrics.png)

| Realistic motors, same evaluation | Ours (trained in MuJoCo) | fauna-lab (trained in Isaac Lab) |
|---|---|---|
| Survival, randomized physics + pushes (1,024 robots) | 96.0% (41 falls) | **100% (0 falls)** |
| Survival, nominal physics (256 robots) | 99.6% | **100%** |
| Velocity error, randomized | 0.177 m/s | **0.131 m/s** |
| Command jitter, randomized | 6.6% | **1.7%** |

- **What it shows:** fauna-lab's policy and our final policy, run through exactly the same
  evaluation (same robots, seeds, pushes, randomization and DC motor model), so every difference
  comes from the policy.
- **What we learn:**
  - The transfer works: a policy trained in a different physics engine walks on this MuJoCo model
    without any retraining, and does not fall once in 1,024 randomized episodes. That is evidence
    that the model, the PD gains, the motor model and the observation pipeline match fauna-lab's
    robot.
  - It also outperforms our best policy on almost every metric (only our nominal turn-rate error,
    0.081 vs 0.092 rad/s, is better). The difference in falls, 0 vs 41, is far beyond chance
    (Fisher exact test, p < 10⁻¹²). The gap is what large-scale training buys: about 100× more
    experience, rough terrain, a velocity estimator and a mirror-symmetry loss.
  - Sim-to-sim debugging is mostly about conventions, not physics: joint order and one sensor frame
    decided between falling in a second and never falling.
- **Why this graph:** it measures our MuJoCo setup against an independent reference, and shows how
  far our own training still is from a production-grade walking policy.

The checkpoint isn't redistributed here: it is loaded from a fauna-lab clone in `third_party/`
(`git clone https://github.com/Fauna-Robotics/fauna-lab third_party/fauna-lab`, with its Git LFS
files).

## Skill 2: imitating human motion

### Data pipeline

1. **Retargeting.** Human and robot have different proportions and joints, so joint angles can't
   be copied directly. [GMR](https://github.com/YanjieZe/GMR) solves inverse kinematics so Sprout's
   feet, hands and torso follow the human's, scaled to Sprout's size. The calibration (limb scales,
   per-bone rotation offsets, ankle height) is computed automatically by matching the human T-pose
   to Sprout's zero pose. There's no hand tuning. Sprout's legs are much bulkier than a person's,
   so the stance is widened by 5 cm per foot and the IK keeps 1 cm of clearance between the legs.
2. **Data-quality gate.** Before any training, [check_clip.py](retarget/check_clip.py) measures
   foot sliding, floor penetration, time at joint limits, peak joint speed against the motor
   limits, and whether the two legs intersect. A clip the robot physically can't perform would waste hours of training.
3. **Tracking policy.** The policy outputs corrections on top of the reference joint angles. It's
   rewarded for matching the pose and velocity of 15 bodies, measured relative to the torso so
   small drift isn't punished forever. Episodes start at random frames, and frames where robots
   keep failing are sampled more often.

### Multi-style result: 9 walking styles, one policy

One policy (the same network weights for every style) imitates nine 20 s walking styles from
[100STYLE](https://doi.org/10.1145/3522618). The policy is never told which style to perform: it
reads the upcoming reference frames and has to follow them.

| Style | Character | Completed, nominal | Completed, randomized + pushes | Joint error | Body error |
|---|---|---|---|---|---|
| Neutral | baseline walk | **100%** | 75% | 4.2° | 2.6 cm |
| Elated | bouncy, energetic | 91% | 53% | 4.9° | 3.5 cm |
| March | raised knees, arm swing | **100%** | 88% | 4.4° | 2.8 cm |
| High knees | exaggerated knee lift | **100%** | 78% | 5.0° | 3.2 cm |
| Strutting | swaggering walk | 88% | 69% | 4.5° | 2.9 cm |
| Robot | stiff, mechanical | **100%** | 81% | 3.7° | 2.4 cm |
| Aeroplane | arms held out to the sides | **100%** | **91%** | 5.4° | 3.6 cm |
| Akimbo | hands on hips | **100%** | 69% | 4.7° | 2.6 cm |
| Zombie | torso leaned forward, arms raised in front | **100%** | 69% | 4.9° | 4.0 cm |
| **All 9** | | **97.6%** | **74.7%** | 4.6° | 3.1 cm |

*288 robots (32 per style), each playing its whole 20 s clip from the first frame: twice the
length of the 10 s training episodes. Every robot starts with a small random offset from the
reference pose. "Randomized" means randomized friction, mass and motor
gains, sensor noise and pushes of up to 0.3 m/s every 2–5 s. Joint and body errors are for
nominal physics. The legs touch each other 0.0% (nominal) and 0.2% (randomized) of the time.*

![Per-style evaluation: clips completed and body-position error](media/track_styles_eval.png)

#### Legs that passed through each other

Pushing an earlier version in the live viewer showed a problem the numbers didn't: to catch
itself, the robot stepped one leg straight *through* the other. Two causes stacked up:

1. **The physics allowed it.** fauna-lab's MuJoCo model (MJCF) gives every robot geometry
   `contype="0"`, so in MuJoCo the robot only collides with the floor, never with itself.
   fauna-lab's own training runs in Isaac Lab, which turns self-collision on
   (`enabled_self_collisions=True`) and penalises foot contact with the other leg, so this gap
   only affects using the MJCF directly, as this project does.
2. **The data asked for it.** People walk with their feet nearly on one line, and Sprout's shins
   and shoes are much wider than a person's. After retargeting, the two legs intersected in
   16–100% of reference frames, up to 7 cm deep, and the policy was rewarded for copying that.

The fix works on both levels. In simulation, the left leg's geometry now collides with the
right's (and arms and torso stay collision-free, so it costs about 15% speed). In retargeting,
the foot targets move 5 cm outward before the IK, with a 1 cm clearance limit as a safety net;
overlap in the references dropped to 0–0.1% of frames and foot sliding went *down*. The quality
gate now rejects clips whose legs intersect, and the evaluation reports how often the legs touch.

The old policy, evaluated with collisions on (and the corrected clips), completed only 47% of
clips instead of 96%, so part of its score had depended on legs passing through each other.
Retrained from scratch, the new policy completes 98%. Under pushes it completes 75% instead of
88%; the old policy could recover with steps that are now physically blocked.

![Multi-style training curves](media/track_styles_curves.png)

*Training on 504 parallel robots (faint: every iteration; solid: moving average). Episode length
levels off near 6 of 10 s because adaptive sampling keeps starting robots at the moments they
fail most, under randomized physics and pushes; the full-clip evaluation above is the real
measure. Training ran for 10,000 iterations, then 3,000 more (dashed line). Clip-level results
swing between nearby checkpoints, so the published policy is the checkpoint (iteration 10,750)
that scored best on a separate evaluation seed; the tables use a different seed.*

### Engineering problems solved

| Problem | Diagnosis | Fix |
|---|---|---|
| The left elbow bent backwards onto its hard stop for a whole clip (march, akimbo) | IK is warm-started from the previous frame. From Sprout's straight-armed zero pose an elbow has no preferred bend direction, so it took the wrong branch and stayed there. | Seed the IK with elbows slightly bent the correct way. For one clip, also start the solve later, from an easier pose. |
| Zombie (arms raised forward) failed from its first frame every time: 0% completion | The arm reference jumped at 44 rad/s between frames 0 and 1. GMR caps the IK iterations per frame, enough when warm-started from the previous frame but not from the zero pose, so frame 0 was left half-solved and frame 1 snapped to the real solution. Training starts at random frames, which hid the bug; evaluation starts at frame 0. | Converge the IK on frame 0 before recording (the rest of every clip is unchanged). The quality gate missed it because it checked the 99th-percentile joint speed, and a one-frame jump hides in a percentile; it now also checks the single worst frame (the broken clip asked for 2.8× the motor limit). |
| Ankle joints up to 1.5× faster than the motors allow | The ankle angle follows the toe orientation, which carries mocap jitter. | Low-pass filter only the ankle angles (σ = 33 ms). Smoothing all joints was tried and rejected: it breaks the root/leg cancellation that keeps planted feet still, and foot sliding rose 20–45%. |
| Every 100STYLE clip failed the foot-slide check | The check measured the ankle, which moves during normal heel-to-toe rolling. | Added a contact-point slide metric (heel, sole and toe while touching the floor). By that measure, 5 of the 9 selected clips slide less than the LAFAN1 walk that trained to 100% completion, and none slides more than 1.4× as much. |
| The legs passed through each other, most visibly when pushed | No self-collision in the MJCF (fauna-lab's Isaac Lab setup enables it, the MuJoCo file does not), and references that put the feet closer together than Sprout's legs allow (see above). | Leg-to-leg collision in simulation, a wider stance and a clearance limit in retargeting, an overlap check in the quality gate and the evaluation. |
| Per-style results jumped between checkpoints (one style 100% → 38% after more training) | With nominal physics, the 32 robots on a clip differ only by a tiny start offset, so they pass or fail one hard moment together: each style is close to a single trial. | Score saved checkpoints on one evaluation seed, pick the best, and report on a different seed. |
| The smooth walking policy fell twice as often under pushes; the first guess (stronger torso-tilt and joint-acceleration penalties) was wrong | An ablation without those two penalties fell even more. A 256-robot test had pointed the other way: 4–10 falls per policy is too few to rank. A per-fall diagnosis on 1,024 robots showed the falls come 1–3 s after a hard push, during recovery. | Fine-tune the robust policy instead of training from scratch, and relax the smoothing penalties for 2 s after a push. Vibration down 7×; the remaining push cost is documented (see Smoother walking). |
| Learning slowed to a crawl after about 500 iterations | The KL-adaptive learning rate sank to about 5e-5 and stayed there. | Configurable `min_lr` floor (1e-4). |
| The 1.5 GB dataset downloaded at 25 KB/s | Slow server, and only about 1% of the archive was needed. | [fetch_100style.py](retarget/fetch_100style.py) reads the zip's table of contents over HTTP range requests and downloads only the selected clips. |

### Single-clip baseline

A 30 s walk from LAFAN1, evaluated from frame 0 over the whole clip, which is 3× longer than the
10 s training episodes (trained and evaluated before leg-to-leg collision was added):

| Test (64 robots) | Clip completed | Joint error | Body-position error |
|---|---|---|---|
| Nominal physics | **100%** | 4.6° | 2.8 cm |
| Randomized physics + pushes (0.3 m/s every 2–5 s) | **84%** | 4.8° | 3.1 cm |

*LAFAN1's license doesn't allow redistributing derived motion, so this clip and its videos stay
out of the repository. The multi-style results use 100STYLE (CC BY 4.0), which can be shared.*

## Getting started

```bash
git clone https://github.com/hasan4016/sprout-humanoid-rl && cd sprout-humanoid-rl
python -m venv .venv && source .venv/bin/activate          # Python 3.10+
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[export,dev]"
pytest -q
```

**Walking**

```bash
python scripts/train.py --config configs/walk.yaml          # set num_workers to CPU cores - 1
python scripts/play.py --checkpoint logs/<run>/model_3000.pt --viewer   # arrows steer, P push, Q quit
python scripts/play.py --checkpoint ... --eval --episodes 64
python scripts/watch.py --run logs/<run>                     # live view of training, with fall causes
python scripts/export.py --checkpoint ... --out exported/    # ONNX + TorchScript + metadata
```

**Smoother walking** (fine-tune, then compare)

```bash
python scripts/train.py --config configs/walk_smooth_ft.yaml --resume logs/<walk run>/model_3000.pt
python scripts/train.py --config configs/walk_smooth_ft2.yaml --resume logs/<smooth_ft run>/model_4500.pt
python scripts/play.py --checkpoint ... --eval --episodes 1024 --seed 7 --json logs/eval/final/smooth_rand.json
python scripts/plot_smooth.py --runs logs/eval/final/before logs/eval/final/smooth --labels before "smooth (final)"
MUJOCO_GL=egl python scripts/compare_walk.py --a <original>.pt --b <smooth>.pt --plot media/walk_compare.png --gif media/walk_compare.gif
python scripts/play.py --checkpoint ... --dc-motors --eval --episodes 1024 --seed 7    # any policy, realistic motors
python scripts/train.py --config configs/walk_smooth_dc.yaml --resume logs/<smooth_ft2 run>/model_6000.pt
```

**Sim-to-sim** (needs a fauna-lab clone with its Git LFS files in `third_party/fauna-lab`)

```bash
python scripts/play.py --fauna-walk --viewer                 # fauna-lab's walk policy in MuJoCo; same keys as above
python scripts/play.py --fauna-walk --eval --episodes 1024 --seed 7 --json logs/eval/final/fauna_dc_rand.json
python scripts/plot_smooth.py --runs logs/eval/final/smoothdc_dc logs/eval/final/fauna_dc --colors aqua yellow \
    --labels "ours" "fauna-lab" --metrics media/sim2sim_metrics.png --spectrum none
MUJOCO_GL=egl python scripts/compare_walk.py --a <walk_smooth_dc>.pt --b fauna --colors aqua yellow --gif media/sim2sim_compare.gif
```

**Motion imitation** (retargeting runs in a separate environment; see [retarget/README.md](retarget/README.md))

```bash
.venv-gmr/bin/python retarget/fetch_100style.py Neutral_FW Elated_FW Zombie_FW
MUJOCO_GL=egl .venv-gmr/bin/python retarget/style100_to_sprout.py Neutral_FW --seconds 20 --video
python retarget/check_clip.py data/retargeted/100style/*.npz
python scripts/train.py --config configs/track_styles.yaml
python scripts/train.py --config configs/track_styles.yaml --resume logs/<run>/model_10000.pt --max-iterations 3000
python scripts/plot_progress.py logs/<run> logs/<continued run> --labels "continued training" --out media/track_styles_curves.png
python scripts/play_track.py --checkpoint logs/<continued run>/model_10750.pt --eval --robots 288 --plot media/track_styles_eval.png
python scripts/play_track.py --checkpoint ... --viewer      # arrows switch style, G ghost, P push, R restart, Q quit
MUJOCO_GL=egl python scripts/record_styles.py --checkpoint ... --gif media/track_styles.gif
```

## Repository structure

```
sprout_rl/      environments (walk, track), motion library, PPO, vectorized rollouts, fauna-lab policy adapter
scripts/        train, play/eval, live viewers, video tools, export
retarget/       mocap download, retargeting (LAFAN1, 100STYLE), data-quality checks
configs/        walk.yaml, walk_mac.yaml, walk_smooth*.yaml (incl. walk_smooth_dc), walk_balanced.yaml, track_walk.yaml, track_styles.yaml
assets/sprout/  Sprout MJCF and meshes (CC BY 4.0, from fauna-lab)
exported/       walking policies: original, smooth, smooth + realistic motors (ONNX, TorchScript, metadata)
tests/          unit tests (physics setup, GAE, normalization, PPO, export parity, tracking env, sim-to-sim)
```

## Limitations and next steps

- **Push robustness.** About 4% of robots still fall under the hardest pushes with realistic
  motors. With ideal motors the smooth policy fell more often than the original (5.1% vs 2.4%),
  but with realistic motors the two are level. Candidates are a push-strength curriculum.
- **Flat ground only.** Rough terrain and stairs need height-field terrain and a curriculum.
- **Sim-to-real gaps.** Motor delay and the torque-speed curve are now modelled (fauna-lab's
  values), and fauna-lab's own policy walks on this model unchanged (sim-to-sim). Sensor latency,
  joint friction and backlash are not modelled, and nothing has been validated on hardware.
- **Our training vs fauna-lab's.** Their policy beats ours on almost every metric in our own
  simulator. The likely ingredients, in order of cost: a mirror-symmetry loss, a velocity
  estimator from observation history, rough terrain, and far more experience. The next step is to
  add them one at a time and measure each against their policy.
- **Push recovery while imitating** is the weakest point: most failures under pushes start with a
  hand drifting off its reference.
- **Self-collision covers the legs only.** Arms can still pass through the torso; none of the 9
  styles needs it, but arm-heavy motions (dance, gestures) would.
- **Retargeting matches poses, not dynamics.** It ignores balance and contact forces; a
  centre-of-mass term in the IK would make demanding styles easier to follow.
- **Next:** more motion types (dance, gestures) from openly licensed data, a mirror-symmetry loss,
  and a single policy that switches styles on command.

## Acknowledgements and licenses

- **Sprout robot model:** Copyright Amazon.com, Inc. or its affiliates, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from
  [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab). See [assets/LICENSE](assets/LICENSE)
  and [assets/sprout/NOTICE](assets/sprout/NOTICE). This project isn't affiliated with Fauna
  Robotics or Amazon, and no trademark rights are granted.
- **fauna-lab walk policy** (used for the sim-to-sim check, not redistributed): Copyright
  Amazon.com, Inc. or its affiliates, licensed under the
  [Apache License 2.0](https://github.com/Fauna-Robotics/fauna-lab/blob/main/LICENSE), from
  [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab).
- **100STYLE dataset:** I. Mason, S. Starke, T. Komura, *Real-Time Style Modelling of Human
  Locomotion via Feature-Wise Transformations and Local Motion Phases*, Proc. ACM CGIT 2022
  ([doi:10.1145/3522618](https://doi.org/10.1145/3522618)), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The motion in the multi-style videos is
  derived from it.
- **LAFAN1** (Ubisoft La Forge, CC BY-NC-ND 4.0) is used only locally and isn't redistributed.
- Method references: [BeyondMimic](https://arxiv.org/abs/2508.08241) (motion tracking),
  [GMR](https://github.com/YanjieZe/GMR) (retargeting),
  [legged_gym](https://github.com/leggedrobotics/legged_gym) (reward structure), fauna-lab's `walk`
  configuration (motor parameters and default pose).
- **Code:** MIT, see [LICENSE](LICENSE).
