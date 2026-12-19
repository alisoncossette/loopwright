"""Pluggable reward functions, computed in the rollout worker.

Each function receives the env reward and info for one vectorized step and
returns the reward the learner trains on. Register new ones with @register.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

RewardFn = Callable[[np.ndarray, dict], np.ndarray]
_REGISTRY: dict[str, RewardFn] = {}


def register(name: str):
    def deco(fn: RewardFn) -> RewardFn:
        _REGISTRY[name] = fn
        return fn
    return deco


@register("env")
def env_reward(rew: np.ndarray, info: dict) -> np.ndarray:
    return rew


@register("sparse")
def sparse_success(rew: np.ndarray, info: dict) -> np.ndarray:
    return info["success"].astype(np.float64)


def get_reward(name: str) -> RewardFn:
    if name not in _REGISTRY:
        raise ValueError(f"unknown reward {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]
