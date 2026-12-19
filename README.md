# loopwright

**Open-source on-policy training infrastructure for embodied policies: SFT, RL (PPO) and on-policy distillation, with fault-tolerant rollout workers, a Go simulation/teacher service, crash-safe checkpoints and bit-identical resume.**

loopwright is a compact, fully tested version of the plumbing under modern post-training stacks. A learner coordinates rollout workers, simulation environments, teacher-model inference and reward computation. It survives worker crashes and hangs without changing results, and it can chain stages (SFT -> distillation -> RL) the way real pipelines do. Everything runs on a laptop CPU, and the [architecture](ARCHITECTURE.md) maps each piece to its GPU-cluster equivalent.

![learning curves](docs/curves.png)

## Results

Two-link planar reaching task (a simplified robot arm). Final checkpoints evaluated deterministically on 1,000 fresh episodes, 3 seeds each:

| method | eval success (mean ± sd) | eval return | env steps | train time (2 CPUs) |
|---|---|---|---|---|
| SFT (behavior cloning) | 0.905 ± 0.023 | -9.65 | 0.38M | 5s |
| OPD (on-policy distillation) | 0.903 ± 0.044 | -9.41 | 0.38M | 11s |
| PPO (RL from scratch) | 0.961 ± 0.006 | -6.91 | 1.92M | 47s |
| SFT -> OPD | 0.950 ± 0.001 | -9.24 | 0.77M | 11s |
| **SFT -> PPO** | **0.980 ± 0.003** | -7.36 | 0.77M | 9s |
| IK teacher (reference) | 1.000 | -7.19 | - | - |

What the table shows:
- **Staging pays off.** Warm-starting PPO from SFT beats PPO from scratch with 40% of the environment steps and under a third of the wall-clock, counting the SFT stage.
- **On-policy distillation alone is high-variance here**: about the same mean as SFT, with twice the spread. Warm-started from SFT, it's the most stable method in the table (sd 0.001).
- **RL can beat the teacher on the reward that matters.** PPO's return (-6.9) is better than the IK teacher's (-7.2) because the reward penalizes effort and the teacher saturates its actions. Imitation can't learn that.

Reproduce: `make train-all && make report` (about 4 minutes on 2 CPUs).

## Systems properties (each one is tested)

| Property | How | Test |
|---|---|---|
| Worker crashes don't change results | Idempotent seeded tasks, per-worker pipes, re-dispatch to warm spares | `test_worker_crashes_are_recovered_bit_identically` |
| Hung workers are detected and replaced | Per-task deadlines, kill + respawn | `test_hung_worker_times_out` |
| Dead dependencies fail loudly, not silently | Bounded retries, then `RolloutFailure` | `test_unreachable_dependency_fails_loudly` |
| Resume is bit-identical to an uninterrupted run | Seeds from (run, iter, task); learner RNG checkpointed | `test_resume_is_bit_identical` |
| A crash mid-checkpoint can't corrupt the run | Temp dir -> fsync -> atomic rename -> atomic pointer | `test_latest_ignores_incomplete_and_prunes` |
| No silent off-policy updates | Policy version stamped on every rollout | trainer assertion |
| Go and Python sims agree, over both wire formats | Same states and actions, tolerance 1e-9 | `test_step_parity`, `test_teacher_parity` |
| Hand-written gradients are correct | Finite differences for SFT/OPD/PPO, brute-force GAE | `test_gradients.py` |
| Concurrent env serving is race-free | `go test -race` with 8 concurrent clients | `TestConcurrentBatches` |

## Benchmarks (2 CPUs; full table in [docs/benchmarks.md](docs/benchmarks.md))

- Local rollouts: **~950K env-steps/s** with policy inference and teacher labels (2 workers x 256 envs).
- Go simulator in-process: **~3.3M env-steps/s**, so transport is the bottleneck for remote rollouts. The binary wire protocol is **2.3x faster than JSON** (~342K vs ~147K env-steps/s, 2 workers x 256 envs).
- Under injected crashes, results stay bit-identical; warm standby workers cut recovery latency from 0.37 s to 0.30 s (more on workers with heavy start-up, such as CUDA).
- End-to-end check: a 20-iteration PPO run with 22 injected worker crashes and hangs finishes with **bit-identical weights** to a clean run.

## Quickstart

```bash
git clone <this repo> && cd loopwright
pip install -e ".[dev]"
loopwright train -c configs/opd_reach.yaml          # ~10 s
loopwright eval runs/opd_reach --episodes 1000
make test                                           # Go + Python suites (needs Go 1.22+)
```

Chain stages:

```bash
loopwright train -c configs/sft_reach.yaml
loopwright train -c configs/sft_then_ppo.yaml       # run.init_from: runs/sft_reach
```

Run the environments and teacher out-of-process in Go:

```bash
make envd && ./envd/envd -addr 127.0.0.1:7070 &
loopwright train -c configs/opd_reach.yaml \
  --set env.kind=remote --set env.url=http://127.0.0.1:7070 \
  --set teacher.kind=http --set teacher.url=http://127.0.0.1:7070
curl -s localhost:7070/metrics
```

Chaos-test a training run:

```bash
loopwright train -c configs/ppo_reach.yaml --set rollout.kill_prob=0.2 --set rollout.hang_prob=0.05 \
  --set rollout.task_timeout_s=5
```

Resume after an interruption: rerun the same command with `--resume`.

## Configuration

YAML files in `configs/`. Any value can be overridden with `--set section.key=value`.

| Section | Key settings |
|---|---|
| `run` | `name`, `iters`, `seed`, `ckpt_every`, `keep_ckpts`, `eval_every`, `init_from` |
| `env` | `kind` (`reach` \| `remote`), `url`, `transport` (`binary` \| `json`), `envs_per_worker` |
| `rollout` | `workers`, `spares`, `tasks_per_iter`, `steps_per_task`, `task_timeout_s`, `max_attempts`, `kill_prob`, `hang_prob` |
| `teacher` | `kind` (`ik` \| `http` \| `none`), `url`, `transport`, `std` (OPD target std) |
| `model` | `hidden`, `init_log_std` |
| `algo` | `name` (`sft` \| `opd` \| `ppo`), `reward` (`env` \| `sparse`), `lr`, `epochs`, `minibatch`, `max_grad_norm`, PPO `gamma`/`lam`/`clip`/`vf_coef`/`ent_coef` |

Metrics are written per iteration to `runs/<name>/metrics.jsonl`. They include throughput, a worker time split (env / policy / teacher), learner stats, and pool restarts, timeouts and retries.

## Layout

```
loopwright/        trainer, algorithms, rollout pool + workers, envs, teacher, rewards, checkpointing
envd/              Go service: vectorized simulator, teacher endpoint, metrics (+ Dockerfile)
tests/             gradient checks, chaos tests, resume determinism, Go/Python parity
bench/             throughput/recovery/checkpoint benchmarks, training + report scripts
configs/           SFT, OPD, PPO and staged pipelines
docs/              results, benchmarks, curves
```

## Roadmap

Ordered by what moves it closest to production post-training infrastructure:

1. **PyTorch learner + DDP/FSDP** under `torchrun`, behind the existing params/grads contract; NCCL all-reduce, GPU utilization metrics.
2. **Ray backend** for the rollout pool (actors on CPU nodes), keeping the idempotent-task contract.
3. **Shared-memory transport** for co-located sims and a fused step+teacher call (binary transport is done: 2.3x over JSON).
4. **Weight broadcast once per policy version** (shared memory / object store) instead of per task.
5. **Async rollouts with bounded staleness** (turn the policy-version check into a max-lag check, with importance correction).
6. **Real robot tasks**: MuJoCo / LeRobot environments (SO-101 arm) served from envd.
7. **LLM-scale OPD**: a vLLM teacher service and token-level reverse KL for language and multimodal students.
8. **Kubernetes deployment** (envd and teacher as services, learner as a GPU job) with Prometheus dashboards.

## Contributing

Issues and PRs are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). The bar for a change is that `make test` passes and any new failure mode comes with a test that injects it.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
