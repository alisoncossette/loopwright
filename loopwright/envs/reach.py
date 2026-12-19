"""Vectorized two-link planar reaching task (numpy).

Must stay numerically identical to envd/internal/sim/reach.go; this is
checked by tests/test_envd_parity.py.

Observation (9): cos q1, sin q1, cos q2, sin q2, target x, target y,
end-effector x, end-effector y, t / horizon.
Action (2): normalized joint deltas in [-1, 1], scaled by MAX_DQ radians.
"""
from __future__ import annotations

import numpy as np

L1 = 0.5
L2 = 0.5
MAX_DQ = 0.1
SUCCESS_R = 0.05
HORIZON = 50
OBS_DIM = 9
ACT_DIM = 2
ACT_COST = 0.01
SUCCESS_RW = 1.0


def wrap(a: np.ndarray) -> np.ndarray:
    return np.mod(a + np.pi, 2 * np.pi) - np.pi


def fk(q: np.ndarray) -> np.ndarray:
    x = L1 * np.cos(q[..., 0]) + L2 * np.cos(q[..., 0] + q[..., 1])
    y = L1 * np.sin(q[..., 0]) + L2 * np.sin(q[..., 0] + q[..., 1])
    return np.stack([x, y], axis=-1)


class ReachVecEnv:
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    horizon = HORIZON

    def __init__(self, num_envs: int, seed: int = 0):
        self.num_envs = num_envs
        self.q = np.zeros((num_envs, 2))
        self.target = np.zeros((num_envs, 2))
        self.t = np.zeros(num_envs, dtype=np.int64)
        self.ep_ret = np.zeros(num_envs)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_idx(np.arange(self.num_envs))
        return self.obs()

    def set_state(self, q: np.ndarray, target: np.ndarray) -> np.ndarray:
        self.q = np.array(q, dtype=np.float64).reshape(self.num_envs, 2)
        self.target = np.array(target, dtype=np.float64).reshape(self.num_envs, 2)
        self.t[:] = 0
        self.ep_ret[:] = 0
        return self.obs()

    def _reset_idx(self, idx: np.ndarray) -> None:
        n = len(idx)
        if n == 0:
            return
        self.q[idx] = self.rng.uniform(-np.pi, np.pi, (n, 2))
        rad = self.rng.uniform(0.2, 0.9, n)
        ang = self.rng.uniform(-np.pi, np.pi, n)
        self.target[idx] = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
        self.t[idx] = 0
        self.ep_ret[idx] = 0.0

    def obs(self) -> np.ndarray:
        ee = fk(self.q)
        return np.concatenate(
            [np.cos(self.q[:, :1]), np.sin(self.q[:, :1]), np.cos(self.q[:, 1:]), np.sin(self.q[:, 1:]),
             self.target, ee, (self.t / HORIZON)[:, None]],
            axis=1,
        )

    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        self.q = wrap(self.q + a * MAX_DQ)
        self.t += 1
        d = np.linalg.norm(fk(self.q) - self.target, axis=1)
        rew = -d - ACT_COST * (a * a).sum(axis=1)
        success = d < SUCCESS_R
        rew = rew + SUCCESS_RW * success
        self.ep_ret += rew
        done = success | (self.t >= HORIZON)
        ep_return = np.where(done, self.ep_ret, 0.0)
        self._reset_idx(np.flatnonzero(done))
        return self.obs(), rew, done, {"success": success, "episode_return": ep_return}

    def close(self) -> None:
        pass
