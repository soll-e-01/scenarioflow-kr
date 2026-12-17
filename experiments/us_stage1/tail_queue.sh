#!/usr/bin/env bash
# 꼬리 학습 전체 순서 (사전 등록 변경 기록 2026-12-17 10:00)
#   1) 시드 1001 후보 학습: λ 0.005(tag 1), 0.02(tag 2). CPU 2개 동시
#   2) 두 후보 구간 A10 생성 (MPS)
#   3) A10 주 지표로 λ 선택 (tail_select.py → results/us_stage1/tail/selection.json)
#   4) 고른 λ로 시드 1001 B10 생성(MPS)과 시드 1002·1003 학습(CPU)을 동시에
#   5) 시드 1002·1003 B10 생성 (MPS 2개 동시)
# 끝난 단계는 건너뜀. 로그: runs/us_stage1/logs/tail_queue.log, tail_train_*.log, gen_sf_tail*.log
# 채점·판정(evaluate.py에 꼬리 학습 모델 추가)은 이 스크립트 밖에서.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/third_party/ScenarioFlow/.venv/bin/python"
RUNS="$ROOT/runs/us_stage1"
LOG="$RUNS/logs"
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$LOG"

say() { echo "$(date '+%F %T') $*"; }

train() {
  local seed="$1" weight="$2" tag="$3" out="$RUNS/models/scenarioflow_tail$3_seed_$1"
  if [ -f "$out/train_summary.json" ]; then say "train tail$tag seed $seed already done"; return 0; fi
  say "train tail$tag seed $seed (λ=$weight) start"
  if (cd "$ROOT" && OMP_NUM_THREADS=5 "$PY" experiments/us_stage1/tail_finetune.py \
        --seed "$seed" --weight "$weight" --tag "$tag" --device cpu) > "$LOG/tail_train_${tag}_seed_${seed}.log" 2>&1; then
    say "train tail$tag seed $seed done"
  else
    say "train tail$tag seed $seed FAILED"
  fi
}

gen() {
  local model="$1" period="$2" out="$RUNS/decks/$1/$2.npz"
  if [ -f "$out" ]; then say "gen $model $period already done"; return 0; fi
  if [ ! -f "$RUNS/models/scenarioflow_${model#sf_}/best_model.pt" ]; then say "gen $model $period skipped (no model)"; return 1; fi
  while pgrep -f "generate.py --model sf_released" > /dev/null; do sleep 60; done
  say "gen $model $period (mps) start"
  if (cd "$ROOT" && "$PY" experiments/us_stage1/generate.py --model "$model" --period "$period" \
        --device mps --window-batch 16 --chunk-size 32) > "$LOG/gen_${model}_${period}.log" 2>&1; then
    say "gen $model $period done"
  else
    say "gen $model $period FAILED"
  fi
}

say "tail_queue start"
train 1001 0.005 1 &
train 1001 0.02 2 &
wait

gen sf_tail1_seed_1001 A10 &
sleep 5
gen sf_tail2_seed_1001 A10 &
wait

TAG="$(cd "$ROOT/experiments/us_stage1" && "$PY" tail_select.py 2> "$LOG/tail_select.err")" || { say "select FAILED"; exit 1; }
case "$TAG" in
  1) W=0.005 ;;
  2) W=0.02 ;;
  *) say "select gave unexpected tag '$TAG'"; exit 1 ;;
esac
say "selected tail$TAG (λ=$W)"

gen "sf_tail${TAG}_seed_1001" B10 &
train 1002 "$W" "$TAG" &
train 1003 "$W" "$TAG" &
wait

gen "sf_tail${TAG}_seed_1002" B10 &
sleep 5
gen "sf_tail${TAG}_seed_1003" B10 &
wait
say "tail_queue done"
