"""Render a retargeted clip: Sprout (left) beside the scaled human skeleton (right, red).

    MUJOCO_GL=egl .venv/bin/python retarget/render_clip.py data/retargeted/dance.npz
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lafan_to_sprout import SCENE, render_video  # noqa: E402

for p in map(Path, sys.argv[1:]):
    c = np.load(p)
    qpos = np.concatenate([c["root_pos"], c["root_quat"], c["joint_pos"]], axis=1)
    bones = list(c["human_bones"])
    human = [{b: h[i] for i, b in enumerate(bones)} for h in c["human_pos"]]
    render_video(mujoco.MjModel.from_xml_path(str(SCENE)), qpos, human, p.with_suffix(".mp4"), int(c["fps"]))
    print("wrote", p.with_suffix(".mp4"))
