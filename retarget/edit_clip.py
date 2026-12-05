"""Cut, slow down and lift a retargeted clip so it fits Sprout's limits.

    .venv/bin/python retarget/edit_clip.py data/retargeted/full_dance1_subject1.npz data/retargeted/dance.npz \
        --start 0 --end 900 --speed 0.8 --lift 0.005

--speed 0.8 plays the motion at 80% speed: joint speeds drop by 20% and the clip gets 25% longer.
Root orientation is interpolated with slerp, everything else linearly. The frame rate is unchanged.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


def retime(arr: np.ndarray, t_src: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    flat = arr.reshape(len(arr), -1)
    out = np.stack([np.interp(t_new, t_src, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((len(t_new),) + arr.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lift", type=float, default=0.0, help="raise the whole motion by this many metres")
    args = ap.parse_args()

    c = dict(np.load(args.src))
    fps = float(c["fps"])
    sl = slice(args.start, args.end)
    root_pos, root_quat, q, human = c["root_pos"][sl], c["root_quat"][sl], c["joint_pos"][sl], c["human_pos"][sl]

    n = len(q)
    t_src = np.arange(n) / fps
    t_new = np.arange(int((n - 1) / args.speed) + 1) / fps * args.speed
    rot = Slerp(t_src, R.from_quat(root_quat, scalar_first=True))(t_new)
    c.update(root_pos=retime(root_pos, t_src, t_new) + [0, 0, args.lift],
             root_quat=rot.as_quat(scalar_first=True),
             joint_pos=retime(q, t_src, t_new),
             human_pos=retime(human, t_src, t_new) + [0, 0, args.lift],
             source=f"{c['source']} frames[{args.start}:{args.end}] speed {args.speed} lift {args.lift}")
    np.savez(args.dst, **c)
    print(f"wrote {args.dst}: {len(t_new)} frames ({len(t_new) / fps:.1f}s)")


if __name__ == "__main__":
    main()
