Deterministic evaluation of the final checkpoint on 1,000 fresh episodes per seed (`loopwright eval`). Wall-clock is for the training run itself on a 2-CPU machine.

| method | eval success (mean ± sd, 3 seeds) | eval return | env steps (incl. warm-start) | train wall-clock |
|---|---|---|---|---|
| SFT (behavior cloning) | 0.905 ± 0.023 | -9.65 | 0.38M | 5s |
| OPD (on-policy distillation) | 0.903 ± 0.044 | -9.41 | 0.38M | 11s |
| PPO (RL from scratch) | 0.961 ± 0.006 | -6.91 | 1.92M | 47s |
| SFT -> OPD | 0.950 ± 0.001 | -9.24 | 0.77M | 11s |
| SFT -> PPO | 0.980 ± 0.003 | -7.36 | 0.77M | 9s |
| IK teacher (reference) | 1.000 | -7.19 | - | - |
