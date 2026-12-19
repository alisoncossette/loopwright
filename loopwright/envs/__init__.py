from __future__ import annotations

from .reach import ReachVecEnv
from .remote import RemoteVecEnv


def make_env(kind: str, num_envs: int, seed: int, url: str | None = None, transport: str = "binary"):
    if kind == "reach":
        return ReachVecEnv(num_envs, seed)
    if kind == "remote":
        if not url:
            raise ValueError("env.kind=remote requires env.url")
        return RemoteVecEnv(url, num_envs, seed, transport=transport)
    raise ValueError(f"unknown env kind {kind!r}")


__all__ = ["ReachVecEnv", "RemoteVecEnv", "make_env"]
