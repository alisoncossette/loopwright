"""Rollout worker process.

A worker owns one vectorized environment (local or remote) and a teacher
client. It receives *tasks* over a private pipe and returns trajectory blocks.

Tasks are idempotent: a task carries its own seed, so running it twice gives
the same result bit-for-bit. That is what makes retry-on-failure safe and
checkpoint/resume deterministic.
"""
from __future__ import annotations

import os
import time
import traceback

import numpy as np

from ..envs import make_env
from ..policy import ActorCritic
from ..rewards import get_reward
from ..teacher import make_teacher


def run_task(env, teacher, reward_fn, model: ActorCritic, task: dict) -> dict:
    params = task["params"]
    behavior = task["behavior"]
    needs_teacher = task["needs_teacher"] or behavior == "teacher"
    T = task["n_steps"]
    rng = np.random.default_rng([task["seed"], 1])

    t_env = t_pol = t_teach = 0.0
    obs = env.reset(task["seed"])
    N = obs.shape[0]
    buf_obs = np.zeros((T, N, obs.shape[1]))
    buf_act = np.zeros((T, N, model.act_dim))
    buf_rew = np.zeros((T, N))
    buf_done = np.zeros((T, N), dtype=bool)
    buf_teacher = np.zeros((T, N, model.act_dim)) if needs_teacher else None
    ep_returns: list[float] = []
    ep_success: list[bool] = []

    for t in range(T):
        label = None
        if needs_teacher:
            t0 = time.perf_counter()
            label = teacher(obs)
            t_teach += time.perf_counter() - t0
        t0 = time.perf_counter()
        if behavior == "teacher":
            act = label
        else:
            act = model.act(params, obs, rng, deterministic=(behavior == "mean"))
        t_pol += time.perf_counter() - t0

        t0 = time.perf_counter()
        nobs, rew, done, info = env.step(act)
        t_env += time.perf_counter() - t0

        buf_obs[t], buf_act[t], buf_done[t] = obs, act, done
        buf_rew[t] = reward_fn(rew, info)
        if needs_teacher:
            buf_teacher[t] = label
        if done.any():
            ep_returns.extend(info["episode_return"][done].tolist())
            ep_success.extend(info["success"][done].tolist())
        obs = nobs

    out = {
        "obs": buf_obs, "act": buf_act, "rew": buf_rew, "done": buf_done, "last_obs": obs,
        "ep_returns": ep_returns, "ep_success": ep_success,
        "env_steps": T * N, "policy_version": task["policy_version"],
        "timing": {"env": t_env, "policy": t_pol, "teacher": t_teach},
    }
    if needs_teacher:
        out["teacher"] = buf_teacher
    return out


def worker_main(wid: int, conn, cfg: dict) -> None:
    env_cfg, roll_cfg, teach_cfg, model_cfg = cfg["env"], cfg["rollout"], cfg["teacher"], cfg["model"]
    env = teacher = None
    model = ActorCritic(cfg["obs_dim"], cfg["act_dim"], model_cfg["hidden"], model_cfg["init_log_std"])
    reward_fn = get_reward(cfg["algo"]["reward"])

    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            break
        if task is None:
            break
        try:
            if env is None:
                env = make_env(env_cfg["kind"], env_cfg["envs_per_worker"], seed=wid, url=env_cfg["url"],
                               transport=env_cfg["transport"])
                teacher = make_teacher(teach_cfg["kind"], teach_cfg["url"], teach_cfg["transport"])
            t0 = time.perf_counter()
            result = run_task(env, teacher, reward_fn, model, task)
            result["timing"]["total"] = time.perf_counter() - t0

            # --- chaos hooks (deterministic per task+attempt so tests are reproducible)
            chaos = np.random.default_rng([task["seed"], task["attempt"], 7919])
            if chaos.random() < roll_cfg["kill_prob"]:
                os._exit(17)                       # die after doing the work, before reporting it
            if chaos.random() < roll_cfg["hang_prob"]:
                time.sleep(10 * roll_cfg["task_timeout_s"] + 3600)

            conn.send(("ok", task["task_id"], task["attempt"], result))
        except Exception:
            # Report and drop the env: a remote env's connection may be broken.
            try:
                conn.send(("err", task["task_id"], task["attempt"], traceback.format_exc()))
            except (BrokenPipeError, OSError):
                break
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
            env = None
    if env is not None:
        env.close()
