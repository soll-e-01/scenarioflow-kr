#!/usr/bin/env bash
# 시드별 학습(기본 학습 → 경로 미세조정)을 MAX_PARALLEL개까지 겹쳐 돌린다. 끝난 시드는 건너뜀.
# 16GB 맥 기본값은 1: 학습 1개와 GPU 생성 1개가 메모리 한도다. 학습 2개에 생성까지 겹치면 스왑으로 거의 멈춘다.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS="$ROOT/runs/us_stage1"
LOG="$RUNS/logs"
SEEDS="${SEEDS:-1001 1002 1003}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
mkdir -p "$LOG"

say() { echo "$(date '+%F %T') $*"; }
running_drivers() { pgrep -f "experiments/us_stage1/train_seeds.sh" | wc -l | tr -d ' '; }

say "train_parallel start (max $MAX_PARALLEL)"
for seed in $SEEDS; do
  if [ -f "$RUNS/models/scenarioflow_seed_$seed/stage2/train_summary.json" ]; then
    say "seed $seed already trained"
    continue
  fi
  until [ "$(running_drivers)" -lt "$MAX_PARALLEL" ]; do sleep 30; done
  say "seed $seed start"
  SEEDS="$seed" bash "$ROOT/experiments/us_stage1/train_seeds.sh" >> "$LOG/train_seeds_driver_$seed.log" 2>&1 &
  sleep 5
done
wait
say "train_parallel done"
