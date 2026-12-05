import numpy as np
import torch

from sprout_rl.ppo import PPO, ActorCritic, EmpiricalNormalization, PolicyExport, PPOConfig, RolloutStorage


def test_normalizer_matches_numpy():
    torch.manual_seed(0)
    norm = EmpiricalNormalization(5)
    chunks = [torch.randn(37, 5) * 3 + 2 for _ in range(6)]
    for c in chunks:
        norm.update(c)
    allx = torch.cat(chunks).numpy()
    assert np.allclose(norm.mean.numpy(), allx.mean(0), atol=1e-5)
    assert np.allclose(norm.var.numpy(), allx.var(0), atol=1e-4)


def test_gae_single_env_matches_manual():
    st = RolloutStorage(3, 1, 1, 1, 1, "cpu")
    st.rewards[:, 0] = torch.tensor([1.0, 0.0, 2.0])
    st.values[:, 0] = torch.tensor([0.5, 0.2, 0.1])
    st.dones[:, 0] = torch.tensor([0.0, 1.0, 0.0])
    gamma, lam = 0.9, 0.8
    st.compute_returns(torch.tensor([0.3]), gamma, lam)
    # t=2: delta = 2 + .9*.3 - .1 ; t=1 terminal: delta = 0 - .2 ; t=0: delta = 1 + .9*.2 - .5, adv0 = d0 + .72*a1
    a2 = 2 + 0.9 * 0.3 - 0.1
    a1 = -0.2
    a0 = 1 + 0.9 * 0.2 - 0.5 + 0.72 * a1
    assert np.allclose(st.returns[:, 0].numpy(), [a0 + 0.5, a1 + 0.2, a2 + 0.1], atol=1e-6)


def test_ppo_update_improves_on_bandit():
    """A 1-step task: reward = -(a - 0.5)^2. The policy mean should move towards 0.5."""
    torch.manual_seed(0)
    cfg = PPOConfig(num_steps_per_env=8, actor_hidden_dims=(32,), critic_hidden_dims=(32,), init_noise_std=0.5,
                    learning_rate=3e-3, schedule="fixed")
    n = 64
    ac = ActorCritic(2, 2, 1, cfg)
    ppo = PPO(ac, cfg, n, 2, 2, 1)
    obs = torch.ones(n, 2)
    for _ in range(40):
        for _ in range(cfg.num_steps_per_env):
            a = ppo.act(obs, obs)
            ppo.process_step(-(a[:, 0] - 0.5) ** 2, torch.ones(n), torch.zeros(n))
        stats = ppo.update(obs)
        assert all(np.isfinite(v) for v in stats.values())
    assert abs(ac.act_inference(obs[:1]).item() - 0.5) < 0.1


def test_policy_export_matches_actor():
    cfg = PPOConfig(actor_hidden_dims=(16,), critic_hidden_dims=(16,))
    ac = ActorCritic(4, 6, 2, cfg)
    ac.obs_norm.update(torch.randn(100, 4) * 2 + 1)
    x = torch.randn(10, 4)
    assert torch.allclose(PolicyExport(ac)(x), ac.act_inference(x), atol=1e-6)
