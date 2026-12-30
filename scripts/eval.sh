#!/bin/bash
set -e
cd "$(dirname "$0")/.."
DATASET=${DATASET:-aime2025}
export EVAL_OUTPUT_DIR=${EVAL_OUTPUT_DIR:-$PWD/eval_outputs}
source scripts/common.sh

run_slime --num-rollout 0 --eval-interval 1 --no-load-rng --sglang-mem-fraction-static 0.6 \
  --eval-prompt-data "$DATASET" "$PWD/data/$DATASET.jsonl" --n-samples-per-eval-prompt "${N_SAMPLES:-16}" \
  "$@"
