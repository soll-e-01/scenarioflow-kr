#!/usr/bin/env bash
# 미국 1차 비교: ScenarioFlow를 학습 시드 3개(1001~1003)로 다시 학습한다.
# 명령은 원 저장소 공개 재현 계획(scripts/reproduce.sh --dry-run)의 시드별 명령과 같고,
# 바꾼 것은 장치(DEVICE)와 저장 위치뿐이다. 끝난 단계는 train_summary.json으로 건너뛴다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UP="$ROOT/third_party/ScenarioFlow"
PY="$UP/.venv/bin/python"
OUT="$ROOT/runs/us_stage1/models"
LOG="$ROOT/runs/us_stage1/logs"
SEEDS="${SEEDS:-1001 1002 1003}"
DEVICE="${DEVICE:-cpu}"
mkdir -p "$OUT" "$LOG"

for seed in $SEEDS; do
  s1="$OUT/scenarioflow_seed_$seed/stage1"
  s2="$OUT/scenarioflow_seed_$seed/stage2"

  if [ ! -f "$s1/train_summary.json" ]; then
    echo "$(date '+%F %T') seed $seed stage1 start"
    (cd "$UP" && "$PY" -m scenarioflow.reproduction.train_next_step \
      --state_scope joint38 --history_len 30 --future_len 30 --test_start 4511 --val_size 441 \
      --iv_count 25 --max_train_windows 2048 --positive_level_policy reference_based \
      --iv_transform bounded_logit --iv_lower_bound 0.0001 --iv_upper_bound 1.0 \
      --scale_half_life 0.0 --scale_floor 0.0001 --center_mode zero --drift_feature_mode none \
      --innovation_coordinate normalized --sticky_score_zero_eps 1e-10 --sticky_score_zero_rate_gate 0.25 \
      --tail_asinh_scale_quantile 0.5 --tail_asinh_min_scale 0.5 --sticky_observation_loss none \
      --sticky_observation_zero_weight 0.0 --n_quantiles 401 --cdf_eps 0.0001 --epochs 8 --batch_size 32 \
      --lr 0.0007 --weight_decay 1e-5 --memory_dim 128 --memory_layers 3 --memory_heads 4 --memory_ff 256 \
      --token_dim 128 --token_layers 3 --token_heads 4 --token_ff 256 --time_dim 32 --model_dropout 0.05 \
      --flow_steps 16 --sample_temperature 1.0 --base_noise_rho 0.0 --base_noise_scale_min 0.5 \
      --base_noise_scale_max 2.0 --prefix_feature_mode scale --condition_contrast_weight 0.0 \
      --condition_contrast_margin 0.0 --risk_state_dim 0 --risk_state_weight 0.0 --risk_state_rank_weight 0.0 \
      --seed "$seed" --device "$DEVICE" --output_dir "$s1") > "$LOG/train_${seed}_stage1.log" 2>&1
  fi

  if [ ! -f "$s2/train_summary.json" ]; then
    echo "$(date '+%F %T') seed $seed stage2 start"
    (cd "$UP" && "$PY" -m scenarioflow.reproduction.finetune_rollouts \
      --checkpoint "$s1/best_model.pt" \
      --state_scope joint38 --history_len 30 --future_len 30 --test_start 4511 --val_size 441 \
      --iv_count 25 --positive_level_policy reference_based --iv_transform bounded_logit \
      --iv_lower_bound 0.0001 --iv_upper_bound 1.0 --scale_half_life 0.0 --scale_floor 0.0001 \
      --center_mode zero --drift_feature_mode none --epochs 3 --batch_size 8 --lr 2e-5 --weight_decay 1e-5 \
      --clip_grad 1.0 --train_sample_count 2 --rollout_flow_steps 4 --energy_weight 0.2 \
      --marginal_crps_weight 0.0 --variogram_weight 0.0 --variogram_power 0.5 --level_energy_weight 0.0 \
      --channel_level_energy_weight 0.05 --channel_level_energy_coordinate level \
      --condition_rollout_contrast_weight 0.0 --condition_rollout_contrast_margin 0.0 \
      --condition_rollout_negative_mode roll --risk_state_weight 0.0 --risk_state_rank_weight 0.0 \
      --dispersion_calibration_weight 0.0 --dispersion_calibration_mode window --velocity_readout_mode shared \
      --fm_anchor_weight 1.0 --horizon_end_weight 1.2 --energy_eps 1e-6 --temperature 1.0 \
      --base_noise_scale_min 0.5 --base_noise_scale_max 2.0 --max_train_batches 0 --max_val_batches 0 \
      --max_train_windows 0 --seed "$seed" --device "$DEVICE" --output_dir "$s2") > "$LOG/train_${seed}_stage2.log" 2>&1
  fi
  echo "$(date '+%F %T') seed $seed done"
done
