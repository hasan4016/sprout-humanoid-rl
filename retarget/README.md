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
