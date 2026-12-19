"""Finite-difference checks for every hand-written gradient."""
import numpy as np
import pytest

from loopwright.algos import OPD, PPO, SFT
from loopwright.config import AlgoCfg, TeacherCfg
from loopwright.policy import ActorCritic


def fd_check(loss_fn, params, grads, keys, n_probe=12, eps=1e-6, rtol=1e-4):
    rng = np.random.default_rng(0)
    for k in keys:
        flat = params[k].reshape(-1)
        for i in rng.choice(flat.size, size=min(n_probe, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps; lp = loss_fn()
            flat[i] = old - eps; lm = loss_fn()
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[k].reshape(-1)[i]
            assert abs(num - ana) <= rtol * max(1.0, abs(num), abs(ana)), f"{k}[{i}]: numeric {num} vs analytic {ana}"


@pytest.fixture
def setup():
    model = ActorCritic(9, 2, [16, 16], init_log_std=-0.3, seed=1)
    rng = np.random.default_rng(2)
    p = {k: v + rng.normal(0, 0.1, v.shape) for k, v in model.init_params.items()}
    B = 32
    mb = {"obs": rng.normal(size=(B, 9)), "target": np.clip(rng.normal(size=(B, 2)), -1, 1),
          "act": rng.normal(size=(B, 2)), "adv": rng.normal(size=B), "ret": rng.normal(size=B)}
    return model, p, mb


def test_sft(setup):
    model, p, mb = setup
    algo = SFT(model, AlgoCfg(), TeacherCfg())
    grads, _ = algo.loss_and_grads(p, mb)
    fd_check(lambda: algo.loss_and_grads(p, mb)[1]["loss"], p, grads, ["pi.W0", "pi.b1", "pi.W2"])


def test_opd(setup):
    model, p, mb = setup
    tcfg = TeacherCfg(std=0.2)
    algo = OPD(model, AlgoCfg(), tcfg)
    grads, _ = algo.loss_and_grads(p, mb)
    # grads are for var_t * KL (see OPD docstring)
    fd_check(lambda: tcfg.std ** 2 * algo.loss_and_grads(p, mb)[1]["loss"], p, grads,
             ["pi.W0", "pi.W2", "pi.log_std"])


@pytest.mark.parametrize("clip", [0.2, 0.02])  # 0.02 forces many clipped samples
def test_ppo(setup, clip):
    model, p, mb = setup
    cfg = AlgoCfg(clip=clip, vf_coef=0.5, ent_coef=0.01)
    algo = PPO(model, cfg, TeacherCfg())
    rng = np.random.default_rng(3)
    mb = dict(mb)
    mb["logp_old"] = model.log_prob(model.mean(p, mb["obs"]), p["pi.log_std"], mb["act"]) + rng.normal(0, 0.1, 32)
    grads, _ = algo.loss_and_grads(p, mb)

    def total():
        s = algo.loss_and_grads(p, mb)[1]
        return s["loss"] + cfg.vf_coef * s["value_loss"] - cfg.ent_coef * s["entropy"]

    fd_check(total, p, grads, ["pi.W0", "pi.W2", "pi.log_std", "vf.W0", "vf.b2"])


def test_gae_matches_reference():
    from loopwright.algos import gae
    rng = np.random.default_rng(0)
    T, N, g, lam = 7, 3, 0.9, 0.8
    rew, val, last = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.normal(size=N)
    done = rng.random((T, N)) < 0.3
    adv, ret = gae(rew, done.astype(float), val, last, g, lam)
    for n in range(N):  # brute-force definition
        for t in range(T):
            a, disc = 0.0, 1.0
            for k in range(t, T):
                nv = last[n] if k == T - 1 else val[k + 1, n]
                delta = rew[k, n] + g * nv * (1 - done[k, n]) - val[k, n]
                a += disc * delta
                if done[k, n]:
                    break
                disc *= g * lam
            assert np.isclose(adv[t, n], a)
    assert np.allclose(ret, adv + val)
