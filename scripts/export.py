"""Export a trained policy to ONNX and TorchScript (observation normalizer folded in).

    python scripts/export.py --checkpoint logs/<run>/model_6000.pt --out exported/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.play import load_policy  # noqa: E402
from sprout_rl import robot  # noqa: E402
from sprout_rl.env import EnvConfig, SproutWalkEnv  # noqa: E402
from sprout_rl.ppo import PolicyExport  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="exported")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ac, cfg = load_policy(args.checkpoint)
    policy = PolicyExport(ac).eval()
    dummy = torch.zeros(1, SproutWalkEnv.num_obs)

    torch.jit.trace(policy, dummy).save(str(out / "policy.pt"))
    torch.onnx.export(policy, (dummy,), str(out / "policy.onnx"), input_names=["obs"], output_names=["actions"],
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, opset_version=17, dynamo=False)

    env_cfg = EnvConfig.from_dict(cfg.get("env"))
    meta = {
        "observation": ["command(vx,vy,wz)", "base_ang_vel*0.25 (body)", "projected_gravity (body)",
                        "leg_q - default", "leg_dq*0.05", "last_action", "sin(2pi*phase)", "cos(2pi*phase)"],
        "num_obs": SproutWalkEnv.num_obs,
        "num_actions": SproutWalkEnv.num_actions,
        "action": "leg joint target = default + action_scale * clip(action, -action_clip, action_clip)",
        "action_scale": env_cfg.action_scale,
        "action_clip": env_cfg.action_clip,
        "leg_joints": list(robot.LEG_JOINTS),
        "default_joint_pos": {n: robot.DEFAULT_JOINT_POS.get(n, 0.0) for n in robot.JOINT_NAMES},
        "kp": robot.KP, "kd": robot.KD,
        "control_hz": 1.0 / env_cfg.control_dt,
        "gait_period_s": env_cfg.gait_period,
        "checkpoint": str(args.checkpoint),
    }
    (out / "policy.json").write_text(json.dumps(meta, indent=2))

    # parity check: ONNX vs PyTorch
    import onnxruntime as ort

    x = np.random.default_rng(0).normal(size=(8, SproutWalkEnv.num_obs)).astype(np.float32)
    ref = policy(torch.as_tensor(x)).detach().numpy()
    got = ort.InferenceSession(str(out / "policy.onnx")).run(None, {"obs": x})[0]
    err = float(np.abs(ref - got).max())
    print(f"wrote {out}/policy.onnx, policy.pt, policy.json (onnx max abs diff {err:.2e})")
    assert err < 1e-4


if __name__ == "__main__":
    main()
