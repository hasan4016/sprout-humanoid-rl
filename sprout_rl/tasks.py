"""Task registry: the config's `task:` key picks the environment class and its config class."""

from __future__ import annotations

from dataclasses import fields

from .env import EnvConfig, SproutWalkEnv
from .track_env import SproutTrackEnv, TrackConfig

TASKS = {"walk": (SproutWalkEnv, EnvConfig), "track": (SproutTrackEnv, TrackConfig)}


def get_task(cfg: dict):
    """(env class, env config) for a full training config dict."""
    name = cfg.get("task", "walk")
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}, expected one of {sorted(TASKS)}")
    env_cls, cfg_cls = TASKS[name]
    return env_cls, cfg_cls.from_dict(cfg.get("env"))


def make_env(cfg: dict, num_envs: int, randomize: bool, seed: int = 0, **overrides):
    """Build a single-process env from a training config, e.g. for playback or evaluation."""
    name = cfg.get("task", "walk")
    env_cls, cfg_cls = TASKS[name]
    env_cfg = dict(cfg.get("env") or {})
    env_cfg.update(num_envs=num_envs, randomize=randomize, **overrides)
    if "init_random_episode_time" in {f.name for f in fields(cfg_cls)}:
        env_cfg["init_random_episode_time"] = False
    if not randomize:
        env_cfg.update(push_vel=0.0, obs_noise=0.0)
    return env_cls(cfg_cls.from_dict(env_cfg), seed=seed)
