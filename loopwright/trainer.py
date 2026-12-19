"""Synchronous on-policy training loop: broadcast weights -> parallel rollouts
(+ teacher labels) -> learner update -> metrics/checkpoint."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import yaml

from . import checkpoint
from .algos import make_algo
from .config import Config
from .envs import make_env
from .nn import Adam
from .policy import ActorCritic, policy_params
from .rollout import RolloutPool

log = logging.getLogger("loopwright")


def task_seed(run_seed: int, it: int, j: int, kind: int) -> int:
    return int(np.random.SeedSequence([run_seed, it, j, kind]).generate_state(1)[0])


class Trainer:
    def __init__(self, cfg: Config, resume: bool = False):
        self.cfg = cfg
        self.run_dir = cfg.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

        probe = make_env(cfg.env.kind, 1, 0, cfg.env.url, cfg.env.transport)
        self.obs_dim, self.act_dim = probe.obs_dim, probe.act_dim
        probe.close()

        self.model = ActorCritic(self.obs_dim, self.act_dim, cfg.model.hidden, cfg.model.init_log_std, cfg.run.seed)
        self.params = {k: v.copy() for k, v in self.model.init_params.items()}
        self.opt = Adam(cfg.algo.lr)
        self.rng = np.random.default_rng(cfg.run.seed)
        self.algo = make_algo(self.model, cfg.algo, cfg.teacher)
        self.start_iter = 0

        ck = checkpoint.latest(self.run_dir) if resume else None
        if resume and ck is None:
            log.info("no checkpoint found in %s; starting fresh", self.run_dir)
        if ck is None and cfg.run.init_from:
            self._warm_start(Path(cfg.run.init_from))
        if ck is not None:
            self.params, optim, meta = checkpoint.load(ck)
            self.opt.load(optim)
            self.rng.bit_generator.state = meta["rng_state"]
            self.start_iter = meta["iteration"] + 1
            log.info("resumed from %s (next iteration %d)", ck.name, self.start_iter)

        self.metrics_path = self.run_dir / "metrics.jsonl"
        if not resume and self.metrics_path.exists():
            self.metrics_path.unlink()
        self.pool: RolloutPool | None = None

    def _warm_start(self, src: Path) -> None:
        ck = src if (src / checkpoint.COMPLETE).exists() else checkpoint.latest(src)
        if ck is None:
            raise FileNotFoundError(f"init_from: no checkpoint at {src}")
        params, _, meta = checkpoint.load(ck)
        loaded = [k for k in self.params if k in params and params[k].shape == self.params[k].shape]
        for k in loaded:
            self.params[k] = params[k].copy()
        log.info("warm-started %d tensors from %s (%s, iter %d)", len(loaded), ck, meta.get("algo"), meta["iteration"])

    # ------------------------------------------------------------------ helpers
    def _tasks(self, it: int, n: int, behavior: str, kind: int) -> list[dict]:
        pp = policy_params(self.params)
        return [{
            "seed": task_seed(self.cfg.run.seed, it, j, kind), "n_steps": self.cfg.rollout.steps_per_task,
            "params": pp, "behavior": behavior, "needs_teacher": self.algo.needs_teacher and kind == 0,
            "policy_version": it,
        } for j in range(n)]

    @staticmethod
    def _episode_stats(batches: list[dict], prefix: str) -> dict:
        rets = [r for b in batches for r in b["ep_returns"]]
        succ = [s for b in batches for s in b["ep_success"]]
        return {
            f"{prefix}episodes": len(rets),
            f"{prefix}return": float(np.mean(rets)) if rets else float("nan"),
            f"{prefix}success": float(np.mean(succ)) if succ else float("nan"),
        }

    def evaluate(self, it: int) -> dict:
        assert self.pool is not None
        batches = self.pool.collect(self._tasks(it, self.cfg.run.eval_tasks, "mean", kind=1))
        return self._episode_stats(batches, "eval_")

    def _save(self, it: int) -> None:
        meta = {"rng_state": self.rng.bit_generator.state, "algo": self.cfg.algo.name}
        checkpoint.save(self.run_dir, it, self.params, self.opt.state(), meta, keep=self.cfg.run.keep_ckpts)

    # ------------------------------------------------------------------ main loop
    def train(self) -> list[dict]:
        cfg = self.cfg
        history = []
        self.pool = RolloutPool(cfg, self.obs_dim, self.act_dim)
        try:
            for it in range(self.start_iter, cfg.run.iters):
                t0 = time.perf_counter()
                batches = self.pool.collect(self._tasks(it, cfg.rollout.tasks_per_iter, self.algo.behavior, kind=0))
                t_roll = time.perf_counter() - t0
                stale = [b["policy_version"] for b in batches if b["policy_version"] != it]
                if stale:
                    raise RuntimeError(f"off-policy data in on-policy update: versions {stale}")

                t1 = time.perf_counter()
                upd = self.algo.update(self.params, self.opt, batches, self.rng)
                t_learn = time.perf_counter() - t1

                env_steps = sum(b["env_steps"] for b in batches)
                timing = {k: sum(b["timing"][k] for b in batches) for k in ("env", "policy", "teacher")}
                rec = {
                    "iter": it, "algo": cfg.algo.name, "env_steps": env_steps,
                    "rollout_s": t_roll, "learn_s": t_learn, "env_steps_per_s": env_steps / t_roll,
                    **{f"worker_{k}_s": v for k, v in timing.items()},
                    **self._episode_stats(batches, "behavior_"),
                    **{f"learn_{k}": v for k, v in upd.items()},
                    **{f"pool_{k}": v for k, v in self.pool.stats.snapshot_and_reset().items()},
                }
                last = it == cfg.run.iters - 1
                if cfg.run.eval_every and ((it + 1) % cfg.run.eval_every == 0 or last):
                    rec.update(self.evaluate(it))
                if cfg.run.ckpt_every and ((it + 1) % cfg.run.ckpt_every == 0 or last):
                    t2 = time.perf_counter()
                    self._save(it)
                    rec["ckpt_s"] = time.perf_counter() - t2
                rec["iter_s"] = time.perf_counter() - t0
                with self.metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                history.append(rec)
                log.info(
                    "it %3d | %s loss %.4f | %7.0f steps/s | eval success %s | restarts %d",
                    it, cfg.algo.name, upd.get("loss", float("nan")), rec["env_steps_per_s"],
                    f"{rec['eval_success']:.2f}" if "eval_success" in rec else "  - ", rec["pool_restarts"],
                )
        finally:
            self.pool.close()
            self.pool = None
        return history


def load_policy(run_dir: Path):
    """Load the latest checkpointed params for a run."""
    ck = checkpoint.latest(run_dir)
    if ck is None:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    params, _, meta = checkpoint.load(ck)
    return params, meta


def evaluate_run(run_dir: Path, episodes: int = 1000, num_envs: int = 100, seed: int = 12345) -> dict:
    """Deterministic (mean-action) evaluation of a run's latest checkpoint on fresh seeds."""
    from .config import Config, _build

    run_dir = Path(run_dir)
    cfg = _build(Config, yaml.safe_load((run_dir / "config.yaml").read_text()))
    params, meta = load_policy(run_dir)
    env = make_env(cfg.env.kind, num_envs, seed, cfg.env.url, cfg.env.transport)
    model = ActorCritic(env.obs_dim, env.act_dim, cfg.model.hidden)
    obs = env.reset(seed)
    rets, succ = [], []
    while len(rets) < episodes:
        obs, _, done, info = env.step(model.mean(params, obs))
        rets.extend(info["episode_return"][done].tolist())
        succ.extend(info["success"][done].tolist())
    env.close()
    return {"iteration": meta["iteration"], "success": float(np.mean(succ[:episodes])),
            "return": float(np.mean(rets[:episodes])), "episodes": episodes}
