import numpy as np

from loopwright.envs.reach import HORIZON, ReachVecEnv
from loopwright.rewards import get_reward
from loopwright.teacher import IKTeacher


def test_seed_determinism():
    a, b = ReachVecEnv(16, 5), ReachVecEnv(16, 5)
    act = np.random.default_rng(0).uniform(-1, 1, (16, 2))
    for _ in range(120):
        oa, ra, da, _ = a.step(act)
        ob, rb, db, _ = b.step(act)
        assert np.array_equal(oa, ob) and np.array_equal(ra, rb) and np.array_equal(da, db)


def test_horizon_auto_reset():
    env = ReachVecEnv(8, 0)
    for _ in range(HORIZON):
        obs, _, done, info = env.step(np.zeros((8, 2)))
    assert done.all()
    assert np.all(obs[:, 8] == 0)  # time feature reset
    assert np.all(info["episode_return"] < 0)


def test_ik_teacher_solves_task():
    env, teacher = ReachVecEnv(256, 1), IKTeacher()
    obs, succ = env.reset(1), []
    for _ in range(HORIZON * 3):
        obs, _, done, info = env.step(teacher(obs))
        succ.extend(info["success"][done])
    assert np.mean(succ) > 0.95


def test_rewards_registry():
    info = {"success": np.array([True, False])}
    assert np.array_equal(get_reward("sparse")(np.array([-0.3, -0.5]), info), [1.0, 0.0])
    assert np.array_equal(get_reward("env")(np.array([-0.3, -0.5]), info), [-0.3, -0.5])
