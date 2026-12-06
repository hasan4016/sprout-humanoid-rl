"""Train a Sprout policy with PPO (the config's `task:` picks walk or track).

    python scripts/train.py --config configs/walk.yaml
    python scripts/train.py --config configs/track_walk.yaml
    python scripts/train.py --config configs/walk.yaml --resume logs/<run>/model_1000.pt
    tensorboard --logdir logs
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sprout_rl.ppo import PPO, ActorCritic, PPOConfig  # noqa: E402
from sprout_rl.tasks import get_task  # noqa: E402
from sprout_rl.vec_env import SubprocVecEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/walk.yaml")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--envs-per-worker", type=int)
    ap.add_argument("--max-iterations", type=int)
    ap.add_argument("--run-name")
    ap.add_argument("--resume", help="checkpoint .pt to continue from")
    ap.add_argument("--device")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.num_workers:
        cfg["num_workers"] = args.num_workers
    if args.envs_per_worker:
        cfg.setdefault("env", {})["num_envs"] = args.envs_per_worker
    if args.max_iterations:
        cfg["max_iterations"] = args.max_iterations
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.device:
        cfg["device"] = args.device

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(cfg.get("torch_threads", 1))
    device = cfg["device"]
    env_cls, env_cfg = get_task(cfg)
    ppo_cfg = PPOConfig.from_dict(cfg.get("ppo"))

    run_dir = Path(cfg["log_dir"]) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{cfg['run_name']}"
    run_dir.mkdir(parents=True)
    yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"), sort_keys=False)
    shutil.copy(args.config, run_dir / "config_source.yaml")

    envs = SubprocVecEnv(env_cls, env_cfg, cfg["num_workers"], seed=cfg["seed"])
    N = envs.num_envs
    ac = ActorCritic(envs.num_obs, envs.num_privileged_obs, envs.num_actions, ppo_cfg)
    ppo = PPO(ac, ppo_cfg, N, envs.num_obs, envs.num_privileged_obs, envs.num_actions, device)
    start_it = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        ac.load_state_dict(ck["model"])
        ppo.optimizer.load_state_dict(ck["optimizer"])
        ppo.lr = ck.get("lr", ppo.lr)
        start_it = ck["iteration"]
        print(f"resumed from {args.resume} at iteration {start_it}")

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(run_dir))
    csv_file = open(run_dir / "progress.csv", "w", newline="")
    csv_writer = None
    pending: list[dict] = []  # rows held back until the CSV header is known

    def save(it: int):
        path = run_dir / f"model_{it}.pt"
        torch.save({"model": ac.state_dict(), "optimizer": ppo.optimizer.state_dict(), "iteration": it,
                    "lr": ppo.lr, "config": cfg}, path)
        return path

    obs, priv = envs.reset()
    to_t = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
    obs, priv = to_t(obs), to_t(priv)
    ep_rewards, ep_lengths = [], []
    cur_reward = torch.zeros(N, device=device)
    cur_len = torch.zeros(N, device=device)
    total_steps = 0
    t_start = time.time()
    it = start_it
    print(f"training {N} robots ({cfg['num_workers']} workers x {env_cfg.num_envs}), run dir {run_dir}")
    try:
        for it in range(start_it, start_it + cfg["max_iterations"]):
            t0 = time.time()
            ep_info: dict[str, list[float]] = {}
            for _ in range(ppo_cfg.num_steps_per_env):
                actions = ppo.act(obs, priv)
                o, p, r, d, info = envs.step(actions.cpu().numpy())
                obs, priv = to_t(o), to_t(p)
                rew, done = to_t(r), to_t(d.astype(np.float32))
                ppo.process_step(rew, done, to_t(info["time_outs"].astype(np.float32)))
                cur_reward += rew
                cur_len += 1
                ids = done.nonzero().squeeze(-1)
                if len(ids):
                    ep_rewards.extend(cur_reward[ids].tolist())
                    ep_lengths.extend(cur_len[ids].tolist())
                    cur_reward[ids] = 0
                    cur_len[ids] = 0
                if "episode" in info:
                    for k, v in info["episode"].items():
                        ep_info.setdefault(k, []).append(v)
            t_collect = time.time() - t0
            torch.set_num_threads(cfg.get("learn_threads", 4))
            stats = ppo.update(priv)
            torch.set_num_threads(cfg.get("torch_threads", 1))
            t_learn = time.time() - t0 - t_collect
            steps = N * ppo_cfg.num_steps_per_env
            total_steps += steps
            ep_rewards, ep_lengths = ep_rewards[-200:], ep_lengths[-200:]

            row = {"iteration": it + 1, "env_steps": total_steps, "wall_time_s": round(time.time() - t_start, 1),
                   "fps": round(steps / (t_collect + t_learn)),
                   "mean_reward": float(np.mean(ep_rewards)) if ep_rewards else float("nan"),
                   "mean_episode_length": float(np.mean(ep_lengths)) if ep_lengths else float("nan"), **stats}
            for k, v in ep_info.items():
                row[f"rew/{k}"] = float(np.mean(v))
            for k, v in row.items():
                if k != "iteration":
                    writer.add_scalar(("Train/" if "/" not in k else "") + k, v, it + 1)
            if csv_writer is None:
                # The header is fixed by the first row written, and the reward-term columns only exist
                # once an episode has ended (not yet in the first iterations, e.g. after --resume),
                # so hold rows back until one has them.
                pending.append(row)
                if ep_info or len(pending) >= 100:
                    csv_writer = csv.DictWriter(csv_file, fieldnames=list(row), extrasaction="ignore")
                    csv_writer.writeheader()
                    csv_writer.writerows(pending)
            else:
                csv_writer.writerow(row)
            csv_file.flush()

            if (it + 1) % 10 == 0 or it == start_it:
                key = "rew/tracking_lin_vel" if "rew/tracking_lin_vel" in row else "rew/body_pos"
                track = row.get(key, float("nan"))
                print(f"it {it + 1:5d} | steps {total_steps / 1e6:7.2f}M | fps {row['fps']:6d} | "
                      f"reward {row['mean_reward']:8.2f} | ep_len {row['mean_episode_length']:6.1f} | "
                      f"{key[4:]} {track:.3f} | std {stats['action_std']:.2f} | lr {stats['learning_rate']:.1e} | "
                      f"collect {t_collect:.2f}s learn {t_learn:.2f}s", flush=True)
            if (it + 1) % cfg["save_interval"] == 0:
                save(it + 1)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        print("saved", save(it + 1))
        envs.close()
        writer.close()
        csv_file.close()


if __name__ == "__main__":
    main()
