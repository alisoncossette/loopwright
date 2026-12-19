"""Minimal numpy neural-network primitives with explicit backprop.

The reference learner is deliberately dependency-free so the whole system
(rollouts, fault recovery, checkpointing, algorithms) runs and is tested on a
laptop CPU. The learner sits behind a small interface (params dict in, grads
dict out), so a PyTorch / DDP learner can replace it without touching the
rollout or checkpoint layers. See ARCHITECTURE.md.
"""
from __future__ import annotations

import numpy as np

Params = dict[str, np.ndarray]


class MLP:
    """tanh MLP with a linear output layer. Parameters live in a flat dict."""

    def __init__(self, prefix: str, sizes: list[int], rng: np.random.Generator, out_scale: float = 0.01):
        self.prefix = prefix
        self.sizes = sizes
        self.n_layers = len(sizes) - 1
        self.init: Params = {}
        for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == self.n_layers - 1
            scale = out_scale if last else np.sqrt(1.0 / fan_in)
            self.init[f"{prefix}.W{i}"] = rng.normal(0.0, scale, (fan_in, fan_out))
            self.init[f"{prefix}.b{i}"] = np.zeros(fan_out)

    def forward(self, p: Params, x: np.ndarray, cache: bool = False):
        acts = [x]
        h = x
        for i in range(self.n_layers):
            h = h @ p[f"{self.prefix}.W{i}"] + p[f"{self.prefix}.b{i}"]
            if i < self.n_layers - 1:
                h = np.tanh(h)
            acts.append(h)
        return (h, acts) if cache else h

    def backward(self, p: Params, acts: list[np.ndarray], dout: np.ndarray) -> Params:
        grads: Params = {}
        g = dout
        for i in reversed(range(self.n_layers)):
            if i < self.n_layers - 1:
                g = g * (1.0 - acts[i + 1] ** 2)  # tanh'
            grads[f"{self.prefix}.W{i}"] = acts[i].T @ g
            grads[f"{self.prefix}.b{i}"] = g.sum(axis=0)
            if i > 0:
                g = g @ p[f"{self.prefix}.W{i}"].T
        return grads


class Adam:
    def __init__(self, lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.t = 0
        self.m: Params = {}
        self.v: Params = {}

    def step(self, params: Params, grads: Params) -> None:
        self.t += 1
        for k, g in grads.items():
            if k not in self.m:
                self.m[k] = np.zeros_like(g)
                self.v[k] = np.zeros_like(g)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mhat = self.m[k] / (1 - self.b1**self.t)
            vhat = self.v[k] / (1 - self.b2**self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def state(self) -> Params:
        out = {f"m:{k}": v for k, v in self.m.items()}
        out.update({f"v:{k}": v for k, v in self.v.items()})
        out["t"] = np.array(self.t)
        return out

    def load(self, st: Params) -> None:
        self.t = int(st["t"])
        self.m = {k[2:]: v.copy() for k, v in st.items() if k.startswith("m:")}
        self.v = {k[2:]: v.copy() for k, v in st.items() if k.startswith("v:")}


def clip_grad_norm(grads: Params, max_norm: float) -> float:
    total = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
    if max_norm > 0 and total > max_norm:
        s = max_norm / (total + 1e-12)
        for k in grads:
            grads[k] = grads[k] * s
    return total


def add_grads(a: Params, b: Params, scale: float = 1.0) -> Params:
    for k, v in b.items():
        a[k] = a[k] + scale * v if k in a else scale * v
    return a
