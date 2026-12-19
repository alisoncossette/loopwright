"""Teacher policies used for SFT demonstrations and on-policy distillation.

A teacher maps a batch of observations to target actions. It can run in the
rollout worker (``ik``) or as a remote inference service (``http``, e.g. the
``/v1/teacher`` endpoint of envd, or any server that speaks the same JSON).
"""
from __future__ import annotations

import numpy as np

from .envs.reach import L1, L2, MAX_DQ, wrap
from .envs.remote import _Conn


class IKTeacher:
    """Analytic inverse-kinematics expert for the reach task."""

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        q1 = np.arctan2(obs[:, 1], obs[:, 0])
        q2 = np.arctan2(obs[:, 3], obs[:, 2])
        tx, ty = obs[:, 4], obs[:, 5]
        c2 = np.clip((tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1.0, 1.0)
        best_e = None
        best_cost = None
        for s in (1.0, -1.0):
            d2 = s * np.arccos(c2)
            d1 = np.arctan2(ty, tx) - np.arctan2(L2 * np.sin(d2), L1 + L2 * np.cos(d2))
            e = np.stack([wrap(d1 - q1), wrap(d2 - q2)], axis=1)
            cost = np.abs(e).sum(axis=1)
            if best_e is None:
                best_e, best_cost = e, cost
            else:
                take = cost < best_cost  # strict, same tie-break as Go
                best_e = np.where(take[:, None], e, best_e)
                best_cost = np.where(take, cost, best_cost)
        return np.clip(best_e / MAX_DQ, -1.0, 1.0)


class HTTPTeacher:
    def __init__(self, url: str, timeout: float = 30.0, transport: str = "binary", act_dim: int = 2):
        self._c = _Conn(url, timeout)
        self.transport, self.act_dim = transport, act_dim

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.transport == "binary":
            raw = self._c.request_raw("/v1/teacher.bin", np.ascontiguousarray(obs, dtype="<f8").tobytes())
            return np.frombuffer(raw, dtype="<f8").reshape(len(obs), self.act_dim).copy()
        out = self._c.request("POST", "/v1/teacher", {"obs": np.asarray(obs, dtype=np.float64).tolist()})
        return np.asarray(out["actions"])


def make_teacher(kind: str, url: str | None = None, transport: str = "binary"):
    if kind == "ik":
        return IKTeacher()
    if kind == "http":
        if not url:
            raise ValueError("teacher.kind=http requires teacher.url")
        return HTTPTeacher(url, transport=transport)
    if kind == "none":
        return None
    raise ValueError(f"unknown teacher kind {kind!r}")
