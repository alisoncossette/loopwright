"""Rollout throughput, fault-recovery cost and checkpoint latency.

    python bench/bench_rollout.py [--envd http://127.0.0.1:7070] [--out docs/benchmarks.md]

Numbers depend heavily on the machine; the point is the *shape* (scaling with
envs/workers, local vs remote, chaos overhead), and a harness you can rerun on
real hardware.
"""
from __future__ import annotations

import argparse
import logging
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from loopwright import checkpoint
from loopwright.config import load_config
from loopwright.policy import ActorCritic, policy_params
from loopwright.rollout import RolloutPool


def run_case(env_kind, url, workers, envs, steps, tasks, kill_prob=0.0, reps=3, transport="binary", spares=0):
    cfg = load_config(None, [f"env.kind={env_kind}", f"env.url={url}", f"env.transport={transport}",
                             f"rollout.spares={spares}", f"rollout.workers={workers}",
                             f"env.envs_per_worker={envs}", f"rollout.kill_prob={kill_prob}",
                             "rollout.max_attempts=20", "algo.name=opd"])
    pp = policy_params(ActorCritic(9, 2, [64, 64]).init_params)
    mk = lambda r: [{"seed": 1000 * r + j, "n_steps": steps, "params": pp, "behavior": "policy",
                     "needs_teacher": True, "policy_version": 0} for j in range(tasks)]
    with RolloutPool(cfg, 9, 2) as pool:
        pool.collect(mk(99))  # warm-up: process start, env construction, connections
        pool.stats.snapshot_and_reset()
        rates, timing = [], {"env": 0.0, "policy": 0.0, "teacher": 0.0}
        for r in range(reps):
            t0 = time.perf_counter()
            res = pool.collect(mk(r))
            dt = time.perf_counter() - t0
            rates.append(sum(b["env_steps"] for b in res) / dt)
            for b in res:
                for k in timing:
                    timing[k] += b["timing"][k]
        stats = pool.stats.snapshot_and_reset()
    tot = sum(timing.values())
    split = "/".join(f"{100 * timing[k] / tot:.0f}" for k in ("env", "policy", "teacher"))
    return statistics.median(rates), split, stats


def bench_checkpoint(hidden):
    m = ActorCritic(9, 2, hidden)
    p = m.init_params
    optim = {**{f"m:{k}": v for k, v in p.items()}, **{f"v:{k}": v for k, v in p.items()}, "t": np.array(1)}
    nbytes = sum(v.nbytes for v in p.values()) * 3
    with tempfile.TemporaryDirectory() as d:
        ts = []
        for i in range(5):
            t0 = time.perf_counter()
            checkpoint.save(Path(d), i, p, optim, {"rng_state": {}}, keep=2)
            ts.append(time.perf_counter() - t0)
    return nbytes, statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envd", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    logging.disable(logging.WARNING)

    lines = [f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} CPUs, "
             f"Python {platform.python_version()}, numpy {np.__version__}. Median of 3 repetitions.", ""]

    lines += ["### Rollout throughput (policy + teacher labels + env step)", "",
              "| env | workers | envs/worker | env-steps/s | time split env/policy/teacher % |", "|---|---|---|---|---|"]
    kinds = [("reach", None, "binary", "local numpy")]
    if args.envd:
        kinds += [("remote", args.envd, "json", "envd, HTTP + JSON"), ("remote", args.envd, "binary", "envd, HTTP + binary")]
    for kind, url, transport, label in kinds:
        for workers in (1, 2):
            for envs in (16, 64, 256):
                rate, split, _ = run_case(kind, url, workers, envs, steps=100, tasks=8, transport=transport)
                row = f"| {label} | {workers} | {envs} | {rate:,.0f} | {split} |"
                print(row)
                lines.append(row)

    lines += ["", "### Fault recovery (2 workers, 64 envs, 16 tasks of 1,000 steps)", "",
              "Recovery latency = time from detecting a failed task to receiving its re-run result.", "",
              "| warm spares | injected crash prob / task | env-steps/s | crashes recovered | mean recovery latency (s) |",
              "|---|---|---|---|---|"]
    for spares in (0, 1):
        for kp in (0.0, 0.1):
            rate, _, st = run_case("reach", None, 2, 64, steps=1000, tasks=16, kill_prob=kp, spares=spares)
            lat = f"{st['mean_recovery_s']:.2f}" if st["crashes"] else "-"
            row = f"| {spares} | {kp} | {rate:,.0f} | {st['crashes']} | {lat} |"
            print(row)
            lines.append(row)

    lines += ["", "### Checkpoint save (atomic, fsynced; params + Adam state)", "", "| model | bytes | save (ms) |", "|---|---|---|"]
    for hidden in ([64, 64], [256, 256], [1024, 1024]):
        nb, t = bench_checkpoint(hidden)
        row = f"| MLP {hidden} | {nb / 1e6:.2f} MB | {1000 * t:.1f} |"
        print(row)
        lines.append(row)

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
