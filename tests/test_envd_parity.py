"""The Go simulator/teacher must match the Python reference numerically."""
import numpy as np
import pytest

from loopwright.config import load_config
from loopwright.envs.reach import ReachVecEnv
from loopwright.envs.remote import RemoteVecEnv
from loopwright.teacher import HTTPTeacher, IKTeacher


@pytest.mark.parametrize("transport", ["binary", "json"])
def test_step_parity(envd_url, transport):
    N = 64
    rng = np.random.default_rng(0)
    q = rng.uniform(-np.pi, np.pi, (N, 2))
    ang = rng.uniform(-np.pi, np.pi, N)
    rad = rng.uniform(0.2, 0.9, N)
    target = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)

    py, go = ReachVecEnv(N, 0), RemoteVecEnv(envd_url, N, 0, transport=transport)
    assert np.allclose(py.set_state(q, target), go.set_state(q, target), atol=1e-12)
    alive = np.ones(N, dtype=bool)  # compare each env until its first episode end (reset RNGs differ)
    for _ in range(49):
        act = rng.uniform(-1.5, 1.5, (N, 2))  # includes out-of-range actions to test clipping
        op, rp, dp, ip = py.step(act)
        og, rg, dg, ig = go.step(act)
        assert np.array_equal(dp[alive], dg[alive])
        assert np.allclose(rp[alive], rg[alive], atol=1e-9)
        cont = alive & ~dp
        assert np.allclose(op[cont], og[cont], atol=1e-9)
        alive = cont
    assert alive.sum() > N // 2
    go.close()


@pytest.mark.parametrize("transport", ["binary", "json"])
def test_teacher_parity(envd_url, transport):
    env = ReachVecEnv(512, 3)
    obs = env.reset(3)
    assert np.allclose(IKTeacher()(obs), HTTPTeacher(envd_url, transport=transport)(obs), atol=1e-9)


@pytest.mark.parametrize("transport", ["binary", "json"])
def test_train_against_envd(envd_url, small_cfg, transport):
    from loopwright.trainer import Trainer
    cfg = small_cfg("env.kind=remote", f"env.url={envd_url}", "teacher.kind=http", f"teacher.url={envd_url}",
                    f"env.transport={transport}", f"teacher.transport={transport}", "algo.name=opd", "run.iters=2")
    hist = Trainer(cfg).train()
    assert len(hist) == 2 and hist[-1]["env_steps"] == 4 * 8 * 20
