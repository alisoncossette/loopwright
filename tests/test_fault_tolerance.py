"""Chaos tests: crashes, hangs and dead dependencies must not change results."""
import numpy as np
import pytest

from loopwright.policy import ActorCritic, policy_params
from loopwright.rollout import RolloutFailure, RolloutPool


def _tasks(n=6):
    m = ActorCritic(9, 2, [64, 64])
    pp = policy_params(m.init_params)
    return [{"seed": 100 + j, "n_steps": 20, "params": pp, "behavior": "policy", "needs_teacher": True,
             "policy_version": 0} for j in range(n)]


def _run(cfg):
    with RolloutPool(cfg, 9, 2) as pool:
        res = pool.collect(_tasks())
        return res, pool.stats.snapshot_and_reset()


def _same(a, b):
    for x, y in zip(a, b):
        for k in ("obs", "act", "rew", "done", "teacher", "last_obs"):
            assert np.array_equal(x[k], y[k]), k


@pytest.mark.parametrize("spares", [0, 1])
def test_worker_crashes_are_recovered_bit_identically(small_cfg, spares):
    clean, s0 = _run(small_cfg())
    chaos, s1 = _run(small_cfg("rollout.kill_prob=0.4", f"rollout.spares={spares}"))
    assert s0["restarts"] == 0
    assert s1["crashes"] > 0 and s1["restarts"] == s1["crashes"]
    if spares:
        assert s1["spares_promoted"] > 0
    else:
        assert s1["spares_promoted"] == 0
    _same(clean, chaos)


def test_hung_worker_times_out(small_cfg):
    clean, _ = _run(small_cfg())
    hung, s = _run(small_cfg("rollout.hang_prob=0.45", "rollout.task_timeout_s=1.5", "rollout.max_attempts=8"))
    assert s["timeouts"] > 0
    _same(clean, hung)


def test_unreachable_dependency_fails_loudly(small_cfg):
    cfg = small_cfg("env.kind=remote", "env.url=http://127.0.0.1:9", "rollout.max_attempts=2")
    with pytest.raises(RolloutFailure, match="failed 2 times"):
        _run(cfg)
