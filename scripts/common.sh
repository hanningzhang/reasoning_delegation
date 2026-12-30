SLIME_DIR=${SLIME_DIR:-/root/slime}
MODEL_DIR=${MODEL_DIR:-/root/models/Qwen3-4B-Instruct-2507}
export PYTHONPATH=$PWD:$SLIME_DIR:/root/Megatron-LM CUDA_DEVICE_MAX_CONNECTIONS=1
[ "${USE_EXPERT:-1}" = 0 ] || : "${EXPERT_BASE_URLS:?set EXPERT_BASE_URLS to the comma-separated expert endpoints}"

source "$SLIME_DIR/scripts/models/qwen3-4B-Instruct-2507.sh"

COMMON_ARGS=(
  "${MODEL_ARGS[@]}"
  --actor-num-gpus-per-node 8 --colocate
  --hf-checkpoint "$MODEL_DIR" --ref-load "$MODEL_DIR"
  --input-key prompt --label-key label --reward-key score --eval-reward-key acc
  --custom-generate-function-path delegation.generate.generate
  --custom-rm-path delegation.reward.reward_func
  --custom-eval-rollout-log-function-path delegation.reward.log_eval
  --rollout-batch-size 64 --n-samples-per-prompt 8 --global-batch-size 512 --rollout-max-response-len 12288
  --eval-temperature 0.6 --eval-top-p 0.95 --eval-max-response-len 40960
  --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-dynamic-batch-size --max-tokens-per-gpu 12288
  --rollout-num-gpus-per-engine 2 --sglang-context-length 40960
  --attention-dropout 0.0 --hidden-dropout 0.0 --attention-backend flash
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
)

run_slime() {
  ray stop --force
  ray start --head --num-gpus 8 --disable-usage-stats
  ray job submit --address=http://127.0.0.1:8265 -- python3 "$SLIME_DIR/train.py" "${COMMON_ARGS[@]}" "$@"
}
