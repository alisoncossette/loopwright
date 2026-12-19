"""Aggregate training runs into docs/results.md and docs/curves.png.

    bash bench/train_all.sh && python bench/report.py

Expects runs/<config>{,_s1,_s2} produced by bench/train_all.sh.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from loopwright.envs.reach import ReachVecEnv
from loopwright.teacher import IKTeacher
from loopwright.trainer import evaluate_run

RUNS = Path("runs")
DOCS = Path("docs")
NAMES = {
    "sft_reach": "SFT (behavior cloning)",
    "opd_reach": "OPD (on-policy distillation)",
    "ppo_reach": "PPO (RL from scratch)",
    "sft_then_opd": "SFT -> OPD",
    "sft_then_ppo": "SFT -> PPO",
}
WARM = {"sft_then_opd": "sft_reach", "sft_then_ppo": "sft_reach"}


def metrics(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def teacher_baseline(episodes=1000, seed=12345):
    env, t = ReachVecEnv(100, seed), IKTeacher()
    obs, s, r = env.reset(seed), [], []
    while len(s) < episodes:
        obs, _, d, i = env.step(t(obs))
        s += i["success"][d].tolist()
        r += i["episode_return"][d].tolist()
    return float(np.mean(s[:episodes])), float(np.mean(r[:episodes]))


def main():
    rows = ["| method | eval success (mean ± sd, 3 seeds) | eval return | env steps (incl. warm-start) | train wall-clock |",
            "|---|---|---|---|---|"]
    curves = {}
    for key, label in NAMES.items():
        seeds = [p for p in (RUNS / key, RUNS / f"{key}_s1", RUNS / f"{key}_s2") if p.exists()]
        if not seeds:
            continue
        ev = [evaluate_run(p) for p in seeds]
        m = [metrics(p) for p in seeds]
        steps = sum(r["env_steps"] for r in m[0])
        wall = np.mean([sum(r["iter_s"] for r in mm) for mm in m])
        if key in WARM:
            steps += sum(r["env_steps"] for r in metrics(RUNS / WARM[key]))
        succ = [e["success"] for e in ev]
        ret = [e["return"] for e in ev]
        rows.append(f"| {label} | {np.mean(succ):.3f} ± {np.std(succ):.3f} | {np.mean(ret):.2f} | "
                    f"{steps / 1e6:.2f}M | {wall:.0f}s |")
        offset = sum(r["env_steps"] for r in metrics(RUNS / WARM[key])) if key in WARM else 0
        pts = {}
        for mm in m:
            cum = offset
            for r in mm:
                cum += r["env_steps"]
                if "eval_success" in r:
                    pts.setdefault(cum, []).append(r["eval_success"])
        curves[label] = sorted((k, float(np.mean(v))) for k, v in pts.items())
    ts, tr = teacher_baseline()
    rows.append(f"| IK teacher (reference) | {ts:.3f} | {tr:.2f} | - | - |")

    DOCS.mkdir(exist_ok=True)
    (DOCS / "results.md").write_text(
        "Deterministic evaluation of the final checkpoint on 1,000 fresh episodes per seed "
        "(`loopwright eval`). Wall-clock is for the training run itself on a 2-CPU machine.\n\n"
        + "\n".join(rows) + "\n")
    print("\n".join(rows))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    for label, pts in curves.items():
        xs, ys = zip(*pts)
        ax.plot(np.array(xs) / 1e6, ys, marker="o", ms=3, lw=1.6, label=label)
    ax.axhline(ts, color="0.5", ls="--", lw=1, label="IK teacher")
    ax.set_xlabel("environment steps (millions, incl. warm-start)")
    ax.set_ylabel("eval success rate (mean of 3 seeds)")
    ax.set_title("Two-link reach: SFT vs on-policy distillation vs PPO")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(DOCS / "curves.png")


if __name__ == "__main__":
    main()
