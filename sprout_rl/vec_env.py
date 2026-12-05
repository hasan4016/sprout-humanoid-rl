"""Run several env batches (walk or track) in worker processes (one per CPU core).

Each worker owns a batch of `envs_per_worker` robots; the main process sends actions and receives
stacked observations, so the PPO learner sees one big batch of `num_workers * envs_per_worker`
robots. Workers never import torch.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import replace

import numpy as np



def _worker(remote, env_cls, cfg, seed: int):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    env = env_cls(cfg, seed=seed)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(env.step(data))
            elif cmd == "reset":
                remote.send(env.reset_all())
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        remote.close()


class SubprocVecEnv:
    def __init__(self, env_cls, cfg, num_workers: int, seed: int = 0):
        self.num_workers = num_workers
        self.envs_per_worker = cfg.num_envs
        self.num_envs = num_workers * cfg.num_envs
        self.num_obs = env_cls.num_obs
        self.num_privileged_obs = env_cls.num_privileged_obs
        self.num_actions = env_cls.num_actions
        self.cfg = cfg
        ctx = mp.get_context("spawn")
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(num_workers)])
        self.procs = []
        for w, (wr, r) in enumerate(zip(work_remotes, self.remotes)):
            p = ctx.Process(target=_worker, args=(wr, env_cls, replace(cfg), seed + 1000 * w), daemon=True)
            p.start()
            wr.close()
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        res = [r.recv() for r in self.remotes]
        return np.concatenate([o for o, _ in res]), np.concatenate([p for _, p in res])

    def step(self, actions: np.ndarray):
        k = self.envs_per_worker
        for w, r in enumerate(self.remotes):
            r.send(("step", actions[w * k:(w + 1) * k]))
        res = [r.recv() for r in self.remotes]
        obs = np.concatenate([x[0] for x in res])
        priv = np.concatenate([x[1] for x in res])
        rew = np.concatenate([x[2] for x in res])
        done = np.concatenate([x[3] for x in res])
        info = {"time_outs": np.concatenate([x[4]["time_outs"] for x in res])}
        eps = [x[4] for x in res if "episode" in x[4]]
        if eps:
            info["episode"] = {key: float(np.mean([e["episode"][key] for e in eps])) for key in eps[0]["episode"]}
            info["episode_length"] = float(np.mean([e["episode_length"] for e in eps]))
        return obs, priv, rew, done, info

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
