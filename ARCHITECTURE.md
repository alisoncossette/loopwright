# Architecture

loopwright is a small, complete version of the infrastructure that sits under modern post-training: a synchronous on-policy loop that coordinates rollout workers, simulation environments, teacher-model inference, reward computation and a learner, with failure handling, determinism and checkpointing designed in from the start.

## Components

```mermaid
flowchart LR
    subgraph Learner process
        T[Trainer loop] --> A[Algorithm<br/>SFT / OPD / PPO]
        A --> O[Adam + grad clip]
        T --> C[(Checkpoints<br/>atomic, fsynced)]
        T --> M[(metrics.jsonl)]
    end
    T -- "tasks: seed, policy weights, version" --> P[RolloutPool<br/>health checks, retry, dedupe]
    P -- "per-worker pipe" --> W1[Worker 1]
    P -- "per-worker pipe" --> W2[Worker N]
    W1 --> E1[Env: local numpy<br/>or envd over HTTP]
    W1 --> TE[Teacher: in-process IK<br/>or HTTP inference service]
    W1 --> R[Reward fn registry]
    E1 -.-> G[(envd - Go<br/>vectorized sims + /v1/teacher)]
    TE -.-> G
```

| Component | File | Responsibility |
|---|---|---|
| Trainer | `loopwright/trainer.py` | Iteration loop: build tasks, collect, check policy version, update, eval, checkpoint, log |
| RolloutPool | `loopwright/rollout/pool.py` | Schedules tasks onto worker processes; detects crashes, hangs and errors; re-dispatches |
| Worker | `loopwright/rollout/worker.py` | Owns an env and a teacher client; runs one task (T steps x N envs) and returns a time-major block |
| Algorithms | `loopwright/algos.py` | SFT (behavior cloning), OPD (reverse-KL on-policy distillation), PPO (clipped, GAE) |
| Envs | `loopwright/envs/` | `ReachVecEnv` (numpy reference), `RemoteVecEnv` (client for envd) |
| envd | `envd/` (Go) | Vectorized simulator + teacher endpoint over HTTP/JSON, Prometheus-style metrics |
| Checkpointing | `loopwright/checkpoint.py` | Crash-safe save, pruning, resume, warm start |

## The task abstraction

All rollout work is expressed as **tasks**: `(seed, n_steps, policy weights, policy_version, behavior)`. A worker resets its environments from the task seed and draws action noise from a generator seeded by the task seed. So:

1. **Tasks are idempotent.** Running a task twice gives the same bytes. Retrying after a crash or timeout is always safe, and a late duplicate result is simply discarded.
2. **Runs are deterministic.** Task seeds are derived from `(run seed, iteration, task index)` via `SeedSequence`, and results are reassembled in task order regardless of which worker finished first. Combined with checkpointing the learner RNG, a resumed run is bit-identical to an uninterrupted one (`tests/test_checkpoint.py::test_resume_is_bit_identical`).
3. **Data is never silently off-policy.** Each result carries the policy version it was generated with, and the trainer refuses to update on stale data.

Episodes don't span tasks: environments are reset at the start of each task. That trades a little sample efficiency for the properties above; with `steps_per_task` a multiple of the horizon nothing is lost.

## Failure model

| Failure | Detection | Response |
|---|---|---|
| Worker process dies (segfault, OOM kill, `os._exit`) | `Process.is_alive()` / EOF on its pipe | Promote a warm spare (or cold-start one), re-queue its in-flight task |
| Worker hangs (deadlocked sim, stuck socket) | Per-task deadline (`rollout.task_timeout_s`) | Kill, respawn, re-queue |
| Task raises (bad action, envd 5xx, unreachable teacher) | Error message from the worker | Drop the worker's env/connection, re-queue |
| Repeated failure of one task | Attempt counter | Fail the iteration loudly after `rollout.max_attempts` |
| Learner crashes mid-checkpoint | `COMPLETE` marker + `LATEST` pointer | `latest()` returns the newest complete checkpoint |

Each worker has a **private pipe** rather than a shared result queue. A process killed mid-write can only corrupt its own channel, which is thrown away on respawn. (A shared `multiprocessing.Queue` can be left in a broken state by a writer that dies mid-put.)

Chaos hooks (`rollout.kill_prob`, `rollout.hang_prob`) are deterministic per task and attempt, so the chaos tests are reproducible: they assert that results under injected crashes and hangs are **bit-identical** to a clean run.

## Algorithms

- **SFT.** Workers execute the teacher; the learner regresses the policy mean onto teacher actions. Cheap and strong when the teacher is good, but it only sees states the teacher visits.
- **OPD (on-policy distillation).** Workers execute the *student*; the teacher labels the states the student actually visits; the learner minimizes the closed-form reverse KL between the student Gaussian and `N(a_teacher, std²)`. The loss is scaled by `std²` so the log-std gradient doesn't dominate global grad-norm clipping. Without that scaling the grad norm sat around 46 against a clip of 1.0 and learning stalled.
- **PPO.** Clipped surrogate, GAE(λ), value loss, optional entropy bonus.

Every hand-written gradient is checked against finite differences (`tests/test_gradients.py`), and GAE is checked against a brute-force reference.

Stages chain with `run.init_from`, for example SFT -> OPD or SFT -> PPO, which is how real post-training pipelines are usually staged.

## Why numpy for the learner?

So the whole system, including fault injection, resume determinism and the cross-language parity tests, runs in CI and on a laptop with two dependencies. The learner contract is narrow (`params dict -> grads dict`, plus optimizer state for checkpoints), and replacing it with a PyTorch/DDP learner is the first roadmap item. Nothing in the rollout, envd or checkpoint layers assumes numpy.

## Path to GPU scale

| Here | At scale |
|---|---|
| `RolloutPool` worker processes | Ray actors (or k8s jobs) on CPU nodes; the same idempotent-task contract |
| numpy learner, single process | PyTorch learner under `torchrun` (DDP/FSDP) on GPU nodes; all-reduce over NCCL |
| Weights pickled into each task | Broadcast once per version via shared memory / object store / NCCL broadcast |
| In-process or HTTP teacher | Batched teacher inference service (vLLM / TensorRT-LLM for language teachers) |
| envd over HTTP (binary float64 or JSON) | Same protocol, one pod per sim shard, autoscaled; shared memory when co-located |
| Synchronous on-policy | Optional async rollouts with bounded staleness (the policy-version check becomes a max-lag check) |
| Local checkpoint dir | Sharded async checkpoints to object storage, same atomic-commit protocol |

## Cross-language parity

`envd/internal/sim/reach.go` and `loopwright/envs/reach.py` implement the same dynamics, and `envd`'s `/v1/teacher` implements the same IK expert. `tests/test_envd_parity.py` drives both from identical states and actions (including out-of-range actions) and requires agreement to 1e-9. Any change to the task must change both, or CI fails.
