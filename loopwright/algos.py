"""Learner-side algorithms: SFT (behavior cloning), OPD (on-policy
distillation) and PPO. Each consumes rollout batches and returns gradients.

Batch layout (one per rollout task), time-major:
    obs [T, N, obs_dim]   act [T, N, act_dim]   rew [T, N]   done [T, N]
    teacher [T, N, act_dim] (when the algorithm needs teacher labels)
    last_obs [N, obs_dim] (observation after the final step, for bootstrapping)
"""
from __future__ import annotations

import numpy as np

from .config import AlgoCfg, TeacherCfg
from .nn import Adam, Params, add_grads, clip_grad_norm
from .policy import ActorCritic


def _flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, *x.shape[2:])


def gae(rew, done, values, last_value, gamma, lam):
    """Generalized advantage estimation over a [T, N] block."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    nxt_adv = np.zeros(rew.shape[1])
    nxt_val = last_value
    for t in reversed(range(T)):
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nonterm * nxt_val - values[t]
        nxt_adv = delta + gamma * lam * nonterm * nxt_adv
        adv[t] = nxt_adv
        nxt_val = values[t]
    return adv, adv + values


class Algorithm:
    behavior = "policy"      # what the rollout workers execute: policy | teacher
    needs_teacher = False

    def __init__(self, model: ActorCritic, cfg: AlgoCfg, teacher_cfg: TeacherCfg):
        self.model, self.cfg, self.tcfg = model, cfg, teacher_cfg

    def prepare(self, p: Params, batches: list[dict]) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def loss_and_grads(self, p: Params, mb: dict[str, np.ndarray]) -> tuple[Params, dict]:
        raise NotImplementedError

    def update(self, p: Params, opt: Adam, batches: list[dict], rng: np.random.Generator) -> dict:
        data = self.prepare(p, batches)
        n = len(next(iter(data.values())))
        mb = min(self.cfg.minibatch, n)
        agg: dict[str, list[float]] = {}
        for _ in range(self.cfg.epochs):
            perm = rng.permutation(n)
            for start in range(0, n - mb + 1, mb):
                idx = perm[start:start + mb]
                grads, stats = self.loss_and_grads(p, {k: v[idx] for k, v in data.items()})
                stats["grad_norm"] = clip_grad_norm(grads, self.cfg.max_grad_norm)
                opt.step(p, grads)
                for k, v in stats.items():
                    agg.setdefault(k, []).append(float(v))
        out = {k: float(np.mean(v)) for k, v in agg.items()}
        out["samples"] = n
        return out


class SFT(Algorithm):
    """Behavior cloning on teacher-driven rollouts: min 0.5 * ||mu(s) - a_teacher||^2."""
    behavior = "teacher"
    needs_teacher = True

    def prepare(self, p, batches):
        return {"obs": np.concatenate([_flat(b["obs"]) for b in batches]),
                "target": np.concatenate([_flat(b["teacher"]) for b in batches])}

    def loss_and_grads(self, p, mb):
        mu, acts = self.model.pi.forward(p, mb["obs"], cache=True)
        diff = mu - mb["target"]
        B = len(diff)
        grads = self.model.pi.backward(p, acts, diff / B)
        return grads, {"loss": 0.5 * float((diff * diff).sum(axis=1).mean())}


class OPD(Algorithm):
    """On-policy distillation.

    The student acts; the teacher labels the states the *student* visits (so
    the student is corrected on its own mistakes, unlike SFT). We minimize the
    reverse KL(student || teacher) with teacher = N(a_teacher, std^2), which
    has a closed form for diagonal Gaussians.
    """
    behavior = "policy"
    needs_teacher = True

    def prepare(self, p, batches):
        return {"obs": np.concatenate([_flat(b["obs"]) for b in batches]),
                "target": np.concatenate([_flat(b["teacher"]) for b in batches])}

    def loss_and_grads(self, p, mb):
        mu, acts = self.model.pi.forward(p, mb["obs"], cache=True)
        log_std = p["pi.log_std"]
        var_s = np.exp(2 * log_std)
        var_t = self.tcfg.std ** 2
        diff = mu - mb["target"]
        B = len(diff)
        kl = (np.log(self.tcfg.std) - log_std + (var_s + diff * diff) / (2 * var_t) - 0.5).sum(axis=1)
        # We optimize var_t * KL. Same minimizer, and Adam is scale-invariant,
        # but unscaled the log_std gradient (~1/var_t) dominates the global
        # grad norm, so clipping starves the mean network. (Observed: grad
        # norm ~46 vs clip 1.0, eval success stuck at 0.71.)
        grads = self.model.pi.backward(p, acts, diff / B)
        grads["pi.log_std"] = var_s - var_t
        return grads, {"loss": float(kl.mean()), "std": float(np.exp(log_std).mean())}


class PPO(Algorithm):
    behavior = "policy"
    needs_teacher = False

    def prepare(self, p, batches):
        c = self.cfg
        obs, act, adv, ret = [], [], [], []
        for b in batches:
            T, N = b["rew"].shape
            v = self.model.value(p, _flat(b["obs"])).reshape(T, N)
            lv = self.model.value(p, b["last_obs"])
            a, r = gae(b["rew"], b["done"].astype(np.float64), v, lv, c.gamma, c.lam)
            obs.append(_flat(b["obs"])); act.append(_flat(b["act"]))
            adv.append(a.reshape(-1)); ret.append(r.reshape(-1))
        obs, act = np.concatenate(obs), np.concatenate(act)
        adv, ret = np.concatenate(adv), np.concatenate(ret)
        logp_old = self.model.log_prob(self.model.mean(p, obs), p["pi.log_std"], act)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return {"obs": obs, "act": act, "adv": adv, "ret": ret, "logp_old": logp_old}

    def loss_and_grads(self, p, mb):
        c = self.cfg
        B = len(mb["obs"])
        log_std = p["pi.log_std"]
        var = np.exp(2 * log_std)

        mu, pacts = self.model.pi.forward(p, mb["obs"], cache=True)
        logp = self.model.log_prob(mu, log_std, mb["act"])
        ratio = np.exp(logp - mb["logp_old"])
        A = mb["adv"]
        unclipped = ratio * A
        clipped = np.clip(ratio, 1 - c.clip, 1 + c.clip) * A
        pg_loss = -np.minimum(unclipped, clipped).mean()
        # gradient flows only where the unclipped term is the active minimum
        active = unclipped <= clipped
        dlogp = np.where(active, -ratio * A, 0.0) / B

        diff = mb["act"] - mu
        grads = self.model.pi.backward(p, pacts, dlogp[:, None] * diff / var)  # dL/dmu = dL/dlogp * dlogp/dmu
        grads["pi.log_std"] = (dlogp[:, None] * (diff * diff / var - 1.0)).sum(axis=0) - c.ent_coef

        v, vacts = self.model.vf.forward(p, mb["obs"], cache=True)
        verr = v[:, 0] - mb["ret"]
        add_grads(grads, self.model.vf.backward(p, vacts, (c.vf_coef * verr / B)[:, None]))

        entropy = float((log_std + 0.5 * (1 + np.log(2 * np.pi))).sum())
        return grads, {
            "loss": float(pg_loss), "value_loss": 0.5 * float((verr ** 2).mean()),
            "approx_kl": float((mb["logp_old"] - logp).mean()),
            "clip_frac": float((np.abs(ratio - 1) > c.clip).mean()), "entropy": entropy,
        }


ALGOS = {"sft": SFT, "opd": OPD, "ppo": PPO}


def make_algo(model: ActorCritic, cfg: AlgoCfg, tcfg: TeacherCfg) -> Algorithm:
    if cfg.name not in ALGOS:
        raise ValueError(f"unknown algo {cfg.name!r}; known: {sorted(ALGOS)}")
    return ALGOS[cfg.name](model, cfg, tcfg)
