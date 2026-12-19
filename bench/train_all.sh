#!/usr/bin/env bash
# Reproduce docs/results.md: every method x 3 seeds (about 4 minutes on 2 CPUs).
set -euo pipefail
for s in 0 1 2; do
  sfx=$([ "$s" = 0 ] && echo "" || echo "_s$s")
  for c in sft_reach opd_reach ppo_reach; do
    loopwright train -c "configs/$c.yaml" --set run.seed=$s --set run.name=$c$sfx
  done
  for c in sft_then_opd sft_then_ppo; do
    loopwright train -c "configs/$c.yaml" --set run.seed=$s --set run.name=$c$sfx --set run.init_from=runs/sft_reach$sfx
  done
done
