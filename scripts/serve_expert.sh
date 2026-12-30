#!/bin/bash
python3 -c "import openai_harmony as h; h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS)"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((2 * i)),$((2 * i + 1)) vllm serve openai/gpt-oss-20b --tensor-parallel-size 2 \
    --port $((8000 + i)) --max-model-len 65536 --max-num-seqs 16 &
done
wait
