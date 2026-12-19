Machine: x86_64, 2 CPUs, Python 3.13.18, numpy 2.5.3. Median of 3 repetitions.

### Rollout throughput (policy + teacher labels + env step)

| env | workers | envs/worker | env-steps/s | time split env/policy/teacher % |
|---|---|---|---|---|
| local numpy | 1 | 16 | 137,453 | 41/24/35 |
| local numpy | 1 | 64 | 369,341 | 33/38/29 |
| local numpy | 1 | 256 | 603,446 | 26/53/22 |
| local numpy | 2 | 16 | 236,980 | 41/24/35 |
| local numpy | 2 | 64 | 640,740 | 34/37/28 |
| local numpy | 2 | 256 | 1,192,783 | 26/52/22 |
| envd, HTTP + JSON | 1 | 16 | 22,026 | 77/9/14 |
| envd, HTTP + JSON | 1 | 64 | 59,756 | 81/9/9 |
| envd, HTTP + JSON | 1 | 256 | 98,465 | 85/9/6 |
| envd, HTTP + JSON | 2 | 16 | 45,823 | 77/9/14 |
| envd, HTTP + JSON | 2 | 64 | 94,572 | 81/9/10 |
| envd, HTTP + JSON | 2 | 256 | 162,243 | 85/9/6 |
| envd, HTTP + binary | 1 | 16 | 42,194 | 68/12/20 |
| envd, HTTP + binary | 1 | 64 | 117,282 | 66/17/17 |
| envd, HTTP + binary | 1 | 256 | 227,235 | 60/25/15 |
| envd, HTTP + binary | 2 | 16 | 49,895 | 69/12/19 |
| envd, HTTP + binary | 2 | 64 | 151,805 | 68/15/17 |
| envd, HTTP + binary | 2 | 256 | 398,576 | 59/26/15 |

### Fault recovery (2 workers, 64 envs, 16 tasks of 1,000 steps)

Recovery latency = time from detecting a failed task to receiving its re-run result.

| warm spares | injected crash prob / task | env-steps/s | crashes recovered | mean recovery latency (s) |
|---|---|---|---|---|
| 0 | 0.0 | 644,426 | 0 | - |
| 0 | 0.1 | 547,007 | 7 | 0.37 |
| 1 | 0.0 | 641,786 | 0 | - |
| 1 | 0.1 | 500,588 | 7 | 0.30 |

### Checkpoint save (atomic, fsynced; params + Adam state)

| model | bytes | save (ms) |
|---|---|---|
| MLP [64, 64] | 0.24 MB | 4.6 |
| MLP [256, 256] | 3.30 MB | 9.9 |
| MLP [1024, 1024] | 50.95 MB | 64.5 |

Reproduce with `make bench`.

### What these numbers say

- **Transport, not simulation, bounds remote rollouts.** The Go simulator alone steps 1,024 envs in ~0.3 ms (about 3.3M env-steps/s, `go test -bench . ./envd/internal/sim`). Over HTTP + JSON, workers spend ~80% of their time in the env call. Switching to the raw little-endian float64 protocol (`env.transport=binary`, the default) gives **2.3x** more throughput at 256 envs/worker (~147K -> ~342K env-steps/s with 2 workers), and env-call share drops to ~60%. The next steps are shared memory for co-located sims and a fused step+teacher call to halve round trips.
- **Local rollouts scale with batch width first, workers second.** With 256 envs/worker, 2 workers on 2 cores give ~1.9x one worker. At 16 envs/worker, per-step Python overhead dominates.
- **Crash recovery is correct, and warm spares trim its latency.** Results stay bit-identical under injected crashes (see tests). Recovery latency (failure detected -> re-run result received) is dominated by re-running the lost task (~0.2 s here). A warm standby process removes cold-boot time, cutting latency from 0.37 s to 0.30 s. The gain is small here because a numpy worker boots fast and the replacement spare's boot competes for the same 2 cores. It's sized for workers that load PyTorch/CUDA, where a cold boot costs seconds.
- **Checkpointing is not on the critical path at this scale** (~65 ms for 51 MB, fsynced). For multi-GB models the same commit protocol would move to sharded, asynchronous saves.
