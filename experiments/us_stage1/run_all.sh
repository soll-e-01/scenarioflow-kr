#!/usr/bin/env bash
# 미국 1차 실험 전체 실행. 끝난 단계는 건너뛰므로 다시 실행해도 됨.
#   학습: train_parallel.sh. 시드 1001~1003, 기본 학습 → 경로 미세조정
#   GPU: gpu_queue.sh. 학습이 끝난 시드부터 ScenarioFlow 경로 생성 (Apple GPU)
#   CPU: 기준 모델(FHS·HS·GARCH) 경로 생성 → 검증 구간 재현 점검 (원 저장소 평가 명령)
# 실행: nohup bash experiments/us_stage1/run_all.sh > runs/us_stage1/logs/run_all.log 2>&1 &
# 채점: third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/evaluate.py --period B10
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UP="$ROOT/third_party/ScenarioFlow"
PY="$UP/.venv/bin/python"
EXP="$ROOT/experiments/us_stage1"
RUNS="$ROOT/runs/us_stage1"
LOG="$RUNS/logs"
SEEDS="1001 1002 1003"
mkdir -p "$LOG"

say() { echo "$(date '+%F %T') $*"; }

wait_for() {  # 파일이 생길 때까지 최대 48시간 대기
  local f="$1" waited=0
  until [ -f "$f" ]; do
    sleep 60; waited=$((waited + 60))
    if [ "$waited" -ge 172800 ]; then say "timeout waiting for $f"; return 1; fi
  done
}

# 기준 모델 경로. 5거래일 간격(A5·B5)으로 만들고, 채점 때 10거래일 창만 고른다 (사전 등록 변경 기록).
gen_baseline() {
  local model="$1" period="$2" out="$RUNS/decks/$1/$2.npz"
  if [ -f "$out" ]; then return 0; fi
  say "gen $model $period (cpu) start"
  if (cd "$ROOT" && "$PY" experiments/us_stage1/generate.py --model "$model" --period "$period" --device cpu) \
      > "$LOG/gen_${model}_${period}.log" 2>&1; then
    say "gen $model $period done"
  else
    say "gen $model $period FAILED (see $LOG/gen_${model}_${period}.log)"
  fi
}

COMMON_EVAL=(--history_len 30 --future_len 30 --test_start 4511 --val_size 441 --iv_count 25
  --iv_transform bounded_logit --iv_lower_bound 0.0001 --iv_upper_bound 1.0
  --positive_level_policy reference_based --max_windows 441 --batch_size 32 --seed 2001 --device cpu)

repro_baselines() {
  local out="$RUNS/repro/baselines"
  if [ -f "$out/garch_ccc/results_current_panel.json" ]; then return 0; fi
  say "repro baselines start"
  (cd "$UP" && "$PY" -m scenarioflow.benchmark.evaluate_baselines --baselines filtered_hs historical_sim garch_ccc \
    "${COMMON_EVAL[@]}" --n_samples 64 --output_dir "$out") > "$LOG/repro_baselines.log" 2>&1 \
    && say "repro baselines done" || say "repro baselines FAILED"
}

repro_sf() {  # repro_sf 이름 체크포인트
  local name="$1" ckpt="$2" out="$RUNS/repro/$1"
  if [ -f "$out/results_current_panel.json" ]; then return 0; fi
  say "repro $name start"
  (cd "$UP" && "$PY" -m scenarioflow.benchmark.evaluate_scenarioflow --checkpoint "$ckpt" --state_scope joint38 \
    "${COMMON_EVAL[@]}" --samples 64 --n_steps 30 --chunk_size 8 --output_dir "$out" --candidate scenarioflow) \
    > "$LOG/repro_$name.log" 2>&1 && say "repro $name done" || say "repro $name FAILED"
}

cpu_lane() {
  for model in filtered_hs historical_sim garch_ccc; do
    gen_baseline "$model" B5
    gen_baseline "$model" A5
  done
  repro_baselines
  repro_sf sf_released "$UP/artifacts/cache/models/core/stage2/best_model.pt"
  for seed in $SEEDS; do
    wait_for "$RUNS/models/scenarioflow_seed_$seed/stage2/train_summary.json" || continue
    repro_sf "sf_seed_$seed" "$RUNS/models/scenarioflow_seed_$seed/stage2/best_model.pt"
  done
  say "cpu lane done"
}

say "run_all start"
SEEDS="$SEEDS" bash "$EXP/train_parallel.sh" >> "$LOG/train_parallel.log" 2>&1 &
bash "$EXP/gpu_queue.sh" >> "$LOG/gpu_queue.log" 2>&1 &
cpu_lane &
wait
say "run_all done"
