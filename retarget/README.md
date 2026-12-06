# Human motion → Sprout (retargeting)

Turns human motion capture into Sprout joint trajectories that a tracking policy can learn from.

```
LAFAN1 BVH ──► GMR (IK, scaled to Sprout) ──► data/retargeted/<name>.npz ──► check_clip.py ──► RL tracking
```

## Setup (once)

GMR runs in its own environment so its dependencies don't touch the training stack:

```bash
git clone https://github.com/YanjieZe/GMR third_party/GMR
uv venv --python 3.12 .venv-gmr
uv pip install --python .venv-gmr/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-gmr/bin/python -e third_party/GMR

# LAFAN1 (Ubisoft La Forge, CC BY-NC-ND 4.0): download yourself, never commit it
mkdir -p data/lafan1 && curl -L -o data/lafan1/lafan1.zip \
  https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip
unzip data/lafan1/lafan1.zip -d data/lafan1/bvh
```

## Use

```bash
# retarget 30 s of walking and render a side-by-side check video (Sprout | human skeleton)
MUJOCO_GL=egl .venv-gmr/bin/python retarget/lafan_to_sprout.py --clip walk1_subject1 --start 150 --end 1050 --name walk --video

# quality report; --scan finds passing 30 s windows in a long clip
.venv/bin/python retarget/check_clip.py data/retargeted/walk.npz
.venv/bin/python retarget/check_clip.py --scan data/retargeted/full_dance1_subject1.npz
```

## How Sprout is calibrated

GMR needs, for every mapped body, a rotation offset between the human bone's frame and Sprout's
link frame. Instead of tuning these by hand, [lafan_to_sprout.py](lafan_to_sprout.py) computes them.
Frame 0 of every LAFAN1 clip is a T-pose, and Sprout's zero joint pose is also a T-pose, so for each
pair `offset = human_rot⁻¹ · robot_rot` (after turning the human to face +x). The same frame gives
the limb scales:
- **legs:** hip height above the ankle, 0.586;
- **arms:** shoulder-to-wrist length, 0.548.

It also gives the height lift that puts Sprout's ankles at their real height above the soles. The
generated config is written to `bvh_lafan1_to_sprout.json`. Sprout is registered with GMR at
runtime, so GMR stays unmodified.

| Sprout link | Human bone | Used for |
|---|---|---|
| `pelvis_link`, `torso_link`, `head_link` | Hips, Spine2, Head | body orientation; pelvis position |
| `*_femur_lower_link`, `*_tibia_link` | UpLeg, Leg | thigh orientation; knee position |
| `*_foot_link` | FootMod (ankle position, toe orientation) | feet, highest weight |
| `*_humerus_lower_link`, `*_radius_link`, `*_gripper_lower_link` | Arm, ForeArm, Hand | arm orientation; elbow, wrist position |

## Quality gate

A clip goes to training only if [check_clip.py](check_clip.py) passes it:

| Check | Pass if |
|---|---|
| foot slide during stance (p95) | < 10 cm/s |
| lowest foot point | > −2 cm (penetration) |
| frames with a joint at its limit | < 10% |
| peak joint speed (p99) | < 80% of the motor's speed limit |
| peak joint speed (worst single frame) | < 150% of the motor's speed limit; catches one-frame IK jumps that a percentile hides |
| leg overlap | left and right leg geometry intersect in < 2% of frames (the simulator makes the legs collide, so such a reference can't be followed) |

The report also prints a **contact slide** column: the speed of the heel, sole and toe points
while they touch the floor. The ankle-based slide check over-penalizes actors who roll heel to toe
(the ankle moves while the heel or toe stays planted), so for 100STYLE clips were selected by contact
slide. The LAFAN1 walk, which trained to 100% completion, measures 22 cm/s on it.

## 100STYLE (shareable data)

[100STYLE](https://doi.org/10.1145/3522618) (Mason, Starke, Komura 2022; **CC BY 4.0**) is one
actor walking in 100 styles, at 60 fps. Unlike LAFAN1, videos and clips derived from it may be
published with attribution.

```bash
# fetch only the files you need (reads the 1.5 GB zip's index over HTTP ranges, then just those files)
.venv/bin/python retarget/fetch_100style.py --list
.venv/bin/python retarget/fetch_100style.py Neutral_FW Elated_FW March_FW

# retarget 20 s of forward walking (FW) per style, skipping the first 2 s after the dataset's frame cut
MUJOCO_GL=egl .venv-gmr/bin/python retarget/style100_to_sprout.py Neutral_FW --seconds 20 --video
MUJOCO_GL=egl .venv-gmr/bin/python retarget/style100_to_sprout.py March_FW --skip 5 --seconds 20
```

[style100_to_sprout.py](style100_to_sprout.py) reuses the LAFAN1 pipeline with four differences:

| Difference | Why |
|---|---|
| Bones renamed while loading (`LeftHip` → `LeftUpLeg`, `Chest4` → `Spine2`, ...) | Same skeleton structure, different names; the LAFAN1 body map and IK weights then apply unchanged |
| Calibration on the BVH rest pose (all rotations zero), lifted to the planted-foot ankle height | 100STYLE clips don't start in a T-pose, but the rest pose is one |
| IK seeded with both elbows bent 30° the correct way | From a straight arm the solver can fold an elbow backwards onto its stop and stay there |
| IK converged on frame 0 (50 solves) before recording | GMR caps the iterations per frame; from the zero pose frame 0 was left half-solved and frame 1 snapped (Zombie's arms: 44 rad/s) |
| Stance widened: knee, ankle and toe targets moved 5 cm outward (half at the knee) along the hip-to-hip line | People walk with their feet nearly on one line, and Sprout's shins and shoes are much wider: before this the legs intersected in 16–100% of frames, up to 7 cm deep. Moving the targets keeps a planted foot planted; foot sliding went down, not up. |
| IK collision-avoidance limit between the legs (1 cm clearance) | A safety net for the frames widening doesn't cover. Used alone it shoved the stance foot aside whenever the swing leg passed, and foot sliding doubled. |
| Ankle angles low-pass filtered (σ = 33 ms) | Toe-orientation jitter otherwise drives the ankles past the motor speed limit. Only the ankles: smoothing hip and knee makes planted feet slide. |

Selected for training (20 s each, see [configs/track_styles.yaml](../configs/track_styles.yaml)):
neutral, elated, march, highknees, strutting, robot, zombie, aeroplane, akimbo. Rejected: penguin
(shuffling feet), wildarms (shoulders at their limit, heavy slide), old (neck at its limit), proud
(borderline slide).
