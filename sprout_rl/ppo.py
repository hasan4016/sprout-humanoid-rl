"""Proximal Policy Optimization with an asymmetric actor-critic.

The actor sees only what the real robot can measure (IMU, joint encoders, command, gait clock); the
critic also sees privileged simulator state (base linear velocity, contacts, randomized physics).
Features: GAE, clipped surrogate and value losses, KL-adaptive learning rate, running observation
normalization, and value bootstrapping on time-outs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import torch.nn as nn
from torch.distributions import Normal


@dataclass
class PPOConfig:
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    schedule: str = "adaptive"  # "adaptive" (KL-based) or "fixed"
    desired_kl: float = 0.01
    min_lr: float = 1e-5  # floor for the adaptive schedule (it can otherwise stall learning)
    max_lr: float = 1e-2
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    value_loss_coef: float = 1.0
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    init_noise_std: float = 1.0
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)

    @classmethod
    def from_dict(cls, d: dict | None) -> "PPOConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown ppo config keys: {sorted(unknown)}")
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = tuple(v)
        return cls(**d)


# --------------------------------------------------------------------------------------- modules


class EmpiricalNormalization(nn.Module):
    """Running mean / variance normalizer (Welford, batched)."""

    def __init__(self, shape: int, eps: float = 1e-2, until: int | None = None):
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if self.until is not None and self.count >= self.until:
            return
        n = x.shape[0]
        total = self.count + n
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * n / total
        m_a = self.var * self.count
        m_b = batch_var * n
        self.var.copy_((m_a + m_b + delta**2 * self.count * n / total) / total)
        self.mean.copy_(new_mean)
        self.count.add_(n)


def mlp(inp: int, hidden: tuple[int, ...], out: int, act=nn.ELU) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, num_obs: int, num_priv_obs: int, num_actions: int, cfg: PPOConfig):
        super().__init__()
        self.obs_norm = EmpiricalNormalization(num_obs)
        self.priv_norm = EmpiricalNormalization(num_priv_obs)
        self.actor = mlp(num_obs, cfg.actor_hidden_dims, num_actions)
        self.critic = mlp(num_priv_obs, cfg.critic_hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((num_actions,), float(torch.log(torch.tensor(cfg.init_noise_std)))))
        # small last layer -> near-default pose at the start of training
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.actor(self.obs_norm(obs))
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.obs_norm(obs))

    def value(self, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(self.priv_norm(priv)).squeeze(-1)


class PolicyExport(nn.Module):
    """Deterministic policy with the observation normalizer folded in (for ONNX / TorchScript)."""

    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.mean = ac.obs_norm.mean.clone()
        self.std = torch.sqrt(ac.obs_norm.var + ac.obs_norm.eps).clone()
        self.actor = ac.actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor((obs - self.mean) / self.std)


# --------------------------------------------------------------------------------------- storage


class RolloutStorage:
    def __init__(self, T: int, N: int, num_obs: int, num_priv: int, num_act: int, device: str):
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.obs, self.priv = z(T, N, num_obs), z(T, N, num_priv)
        self.actions, self.log_probs = z(T, N, num_act), z(T, N)
        self.mu, self.sigma = z(T, N, num_act), z(T, N, num_act)
        self.rewards, self.dones, self.values = z(T, N), z(T, N), z(T, N)
        self.returns, self.advantages = z(T, N), z(T, N)
        self.T, self.N, self.step = T, N, 0

    def add(self, obs, priv, actions, log_probs, mu, sigma, values, rewards, dones):
        t = self.step
        self.obs[t], self.priv[t], self.actions[t], self.log_probs[t] = obs, priv, actions, log_probs
        self.mu[t], self.sigma[t], self.values[t] = mu, sigma, values
        self.rewards[t], self.dones[t] = rewards, dones
        self.step += 1

    @torch.no_grad()
    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float):
        adv = torch.zeros_like(last_values)
        for t in reversed(range(self.T)):
            next_v = last_values if t == self.T - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_v * not_done - self.values[t]
            adv = delta + gamma * lam * not_done * adv
            self.returns[t] = adv + self.values[t]
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def mini_batches(self, num_mini_batches: int, epochs: int):
        B = self.T * self.N
        mb = B // num_mini_batches
        flat = lambda x: x.reshape(B, *x.shape[2:])  # noqa: E731
        data = [flat(x) for x in (self.obs, self.priv, self.actions, self.log_probs, self.mu, self.sigma,
                                  self.values, self.returns, self.advantages)]
        for _ in range(epochs):
            perm = torch.randperm(B, device=self.obs.device)
            for i in range(num_mini_batches):
                idx = perm[i * mb:(i + 1) * mb]
                yield [x[idx] for x in data]


# ------------------------------------------------------------------------------------------- PPO


class PPO:
    def __init__(self, ac: ActorCritic, cfg: PPOConfig, num_envs: int, num_obs: int, num_priv: int,
                 num_act: int, device: str = "cpu"):
        self.ac, self.cfg, self.device = ac.to(device), cfg, device
        self.lr = cfg.learning_rate
        self.optimizer = torch.optim.Adam(ac.parameters(), lr=self.lr)
        self.storage = RolloutStorage(cfg.num_steps_per_env, num_envs, num_obs, num_priv, num_act, device)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, priv: torch.Tensor):
        # normalizers stay frozen during a rollout so the stored action distributions match the
        # ones recomputed in update(); they are refreshed from the rollout afterwards.
        dist = self.ac.distribution(obs)
        actions = dist.sample()
        self._pending = (obs, priv, actions, dist.log_prob(actions).sum(-1), dist.mean, dist.stddev,
                         self.ac.value(priv))
        return actions

    @torch.no_grad()
    def process_step(self, rewards: torch.Tensor, dones: torch.Tensor, time_outs: torch.Tensor):
        obs, priv, actions, logp, mu, sigma, values = self._pending
        # time-outs are not failures: bootstrap with the value of the last state
        rewards = rewards + self.cfg.gamma * values * time_outs
        self.storage.add(obs, priv, actions, logp, mu, sigma, values, rewards, dones)

    def update(self, last_priv: torch.Tensor) -> dict[str, float]:
        cfg, st = self.cfg, self.storage
        with torch.no_grad():
            st.compute_returns(self.ac.value(last_priv), cfg.gamma, cfg.lam)
        stats = {"value_loss": 0.0, "surrogate_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        n = 0
        epoch_kl: list[float] = []
        for obs, priv, actions, old_logp, old_mu, old_sigma, old_v, ret, adv in st.mini_batches(
                cfg.num_mini_batches, cfg.num_learning_epochs):
            dist = self.ac.distribution(obs)
            logp = dist.log_prob(actions).sum(-1)
            value = self.ac.value(priv)
            entropy = dist.entropy().sum(-1)
            mu, sigma = dist.mean, dist.stddev

            with torch.no_grad():
                kl = torch.sum(torch.log(sigma / old_sigma + 1e-5)
                               + (old_sigma**2 + (old_mu - mu) ** 2) / (2.0 * sigma**2) - 0.5, -1).mean()
            epoch_kl.append(kl.item())

            ratio = torch.exp(logp - old_logp)
            surrogate = -torch.min(adv * ratio, adv * ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param)).mean()
            if cfg.use_clipped_value_loss:
                v_clip = old_v + (value - old_v).clamp(-cfg.clip_param, cfg.clip_param)
                value_loss = torch.max((value - ret) ** 2, (v_clip - ret) ** 2).mean()
            else:
                value_loss = ((value - ret) ** 2).mean()
            loss = surrogate + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.ac.parameters(), cfg.max_grad_norm)
            self.optimizer.step()

            stats["value_loss"] += value_loss.item()
            stats["surrogate_loss"] += surrogate.item()
            stats["entropy"] += entropy.mean().item()
            stats["kl"] += kl.item()
            n += 1
            if n % cfg.num_mini_batches == 0:
                # adapt the learning rate once per epoch, from the epoch's mean KL
                mean_kl = sum(epoch_kl) / len(epoch_kl)
                epoch_kl.clear()
                if cfg.schedule == "adaptive":
                    if mean_kl > cfg.desired_kl * 2.0:
                        self.lr = max(cfg.min_lr, self.lr / 1.5)
                    elif mean_kl < cfg.desired_kl / 2.0:
                        self.lr = min(cfg.max_lr, self.lr * 1.5)
                    for g in self.optimizer.param_groups:
                        g["lr"] = self.lr
        st.step = 0
        self.ac.obs_norm.update(st.obs.reshape(-1, st.obs.shape[-1]))
        self.ac.priv_norm.update(st.priv.reshape(-1, st.priv.shape[-1]))
        stats = {k: v / n for k, v in stats.items()}
        stats["learning_rate"] = self.lr
        stats["action_std"] = self.ac.log_std.exp().mean().item()
        return stats
