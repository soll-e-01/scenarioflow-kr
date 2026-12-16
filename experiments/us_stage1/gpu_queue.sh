#!/usr/bin/env bash
# GPU 줄 (10거래일 간격). 16GB 맥에서 메모리 부족으로 느려지지 않게:
#   - 2단계 학습이 2개 돌고 있으면 생성을 시작하지 않음 (학습 1개 + 생성 1개까지)
#   - 생성은 창 16개 × 경로 32개씩 묶어 메모리를 줄임
# 순서: 재학습 시드의 구간 B(판정용) → 재학습 시드의 구간 A(2단계 보정용) → 공개 체크포인트 구간 B·A(참고용)
# 같은 생성이 이미 돌고 있으면 기다리고, 끝난 것은 건너뜀.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/third_party/ScenarioFlow/.venv/bin/python"
RUNS="$ROOT/runs/us_stage1"
LOG="$RUNS/logs"
SEEDS="1001 1002 1003"
export PYTORCH_ENABLE_MPS_FALLBACK=1

say() { echo "$(date '+%F %T') $*"; }
running_stage2() { pgrep -f "scenarioflow.reproduction.finetune_rollouts" | wc -l | tr -d ' '; }

wait_for() {
  local f="$1" waited=0
  until [ -f "$f" ]; do
    sleep 60; waited=$((waited + 60))
    if [ "$waited" -ge 172800 ]; then say "timeout waiting for $f"; return 1; fi
  done
}

gen() {
  local model="$1" period="$2" out="$RUNS/decks/$1/$2.npz"
  while pgrep -f "generate.py --model $model --period $period" > /dev/null; do sleep 60; done
  if [ -f "$out" ]; then say "gen $model $period already done"; return 0; fi
  until [ "$(running_stage2)" -le 1 ]; do sleep 60; done
  say "gen $model $period (mps) start"
  if (cd "$ROOT" && "$PY" experiments/us_stage1/generate.py --model "$model" --period "$period" \
        --device mps --window-batch 16 --chunk-size 32) > "$LOG/gen_${model}_${period}.log" 2>&1; then
    say "gen $model $period done"
  else
    say "gen $model $period FAILED (see $LOG/gen_${model}_${period}.log)"
  fi
}

say "gpu queue start"
for seed in $SEEDS; do
  wait_for "$RUNS/models/scenarioflow_seed_$seed/stage2/train_summary.json" || continue
  gen "sf_seed_$seed" B10
done
for seed in $SEEDS; do
  gen "sf_seed_$seed" A10
done
gen sf_released B10
gen sf_released A10
say "gpu queue done"
