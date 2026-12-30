#!/bin/bash
set -e
cd "$(dirname "$0")/.."
SAVE_DIR=${SAVE_DIR:-$PWD/checkpoints/qwen3-4b-delegation}
export EVAL_OUTPUT_DIR=${EVAL_OUTPUT_DIR:-$SAVE_DIR/eval}
source scripts/common.sh

run_slime \
  --load "$SAVE_DIR" --save "$SAVE_DIR" --save-interval 50 \
  --prompt-data "$PWD/data/train.jsonl" --rollout-shuffle \
  --num-rollout 850 --rollout-temperature 1.0 --balance-data \
  --rollout-sample-filter-path delegation.reward.difficulty_aware_shaping \
  --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.002 --kl-loss-type low_var_kl \
  --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.28 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  --sglang-mem-fraction-static 0.7 \
  --eval-interval 10 --eval-prompt-data aime2025 "$PWD/data/aime2025.jsonl" --n-samples-per-eval-prompt 16 \
  "$@"
