"""Diagonal-Gaussian actor and a value critic."""
from __future__ import annotations

import numpy as np

from .nn import MLP, Params

LOG2PI = float(np.log(2 * np.pi))


class ActorCritic:
    def __init__(self, obs_dim: int, act_dim: int, hidden: list[int], init_log_std: float = -0.5, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.pi = MLP("pi", [obs_dim, *hidden, act_dim], rng, out_scale=0.01)
        self.vf = MLP("vf", [obs_dim, *hidden, 1], rng, out_scale=1.0)

        self.init_params: Params = {**self.pi.init, **self.vf.init, "pi.log_std": np.full(act_dim, init_log_std)}

    # ---- actor ----
    def mean(self, p: Params, obs: np.ndarray) -> np.ndarray:
        return self.pi.forward(p, obs)

    def act(self, p: Params, obs: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> np.ndarray:
        mu = self.mean(p, obs)
        if deterministic:
            return mu
        return mu + np.exp(p["pi.log_std"]) * rng.standard_normal(mu.shape)

    @staticmethod
    def log_prob(mu: np.ndarray, log_std: np.ndarray, a: np.ndarray) -> np.ndarray:
        z = (a - mu) / np.exp(log_std)
        return -0.5 * (z * z + 2 * log_std + LOG2PI).sum(axis=-1)

    # ---- critic ----
    def value(self, p: Params, obs: np.ndarray) -> np.ndarray:
        return self.vf.forward(p, obs)[:, 0]


def policy_params(p: Params) -> Params:
    """Subset needed by rollout workers (smaller weight broadcast)."""
    return {k: v for k, v in p.items() if k.startswith("pi.")}
