# Delegate Only the Hard Ones: Difficulty-Aware RL for Efficient Hybrid Intelligence

[[Paper]](https://arxiv.org/abs/2612.01473) [[Model]](https://huggingface.co/HanningZhang/hybrid-orchestrator-qwen3-4b)

Code for training a small local model (Qwen3-4B-Instruct-2507) to decide **when** to delegate a problem to a
cloud expert (GPT-OSS-20B), and for the evaluations in the paper. The orchestrator calls the expert as a tool at any
point in its reasoning, reads the response and writes the final answer itself.

The orchestrator is trained with GRPO alone (no SFT warm-up, delegation budget or difficulty labels) and a
**difficulty-aware reward shaping**. For each rollout that is correct and
called the expert, the reward is shifted by

```
shaping = -α · p_solve + β · (1 - p_solve)
```

where `p_solve` is the success rate of the no-expert rollouts of the same problem in the GRPO group. Calls on problems
the orchestrator already solves are penalized, calls on problems it cannot solve are rewarded. The expert's tokens are
masked out of the loss.

## Repository

```
delegation/          slime plugin: multi-turn rollout with the expert tool, reward, shaping
scripts/             training, evaluation, expert serving and checkpoint conversion
data/prepare_data.py training and evaluation data
claw/                Claw-Eval with expert takeover
```

## Setup

Training and evaluation run in the `slimerl/slime` docker image (we used the cu129 build) with
[slime](https://github.com/THUDM/slime) at commit `05e3b017`. The expert is served with
[vLLM](https://github.com/vllm-project/vllm).

```bash
git -C /root/slime fetch && git -C /root/slime checkout 05e3b017
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir /root/models/Qwen3-4B-Instruct-2507
python data/prepare_data.py
```

`prepare_data.py` writes the AIME-2025, GPQA-Diamond, MATH-500 and AMC23 test sets and a training set built from DeepScaleR and
DAPO-Math-17k. The paper also trains on SCP-116K, Reasoning Gym and the math subset of Nemotron-RL-Super. Any JSONL
file with the same format can be added with `--extra`:

```json
{"prompt": [{"role": "user", "content": "..."}], "label": "42"}
```
`label` here is the ground-truth.

## Training

Start the expert on a second node (4 instances of GPT-OSS-20B on 8 GPUs):

```bash
bash scripts/serve_expert.sh
```

Then train on an 8-GPU node:

```bash
export EXPERT_BASE_URLS=http://expert-node:8000/v1,http://expert-node:8001/v1,http://expert-node:8002/v1,http://expert-node:8003/v1
bash scripts/train.sh
```

The default setting is the one in the paper: α = 0.25, β = 0.5, 8 rollouts per problem, at most 4 turns,
learning rate 1e-6 and a global batch of 512. Set `ALPHA` and `BETA` to change the shaping. Extra slime arguments
can be appended to the command. AIME-2025 is evaluated every 10 steps during training and the per-sample results are
written to `checkpoints/qwen3-4b-delegation/eval`.

## Evaluation

### AIME-2025, GPQA, MATH-500, AMC23

With `EXPERT_BASE_URLS` exported as above:

```bash
CKPT="--load $PWD/checkpoints/qwen3-4b-delegation --ckpt-step 849"
DATASET=aime2025 bash scripts/eval.sh $CKPT
DATASET=math500 N_SAMPLES=3 bash scripts/eval.sh $CKPT
DATASET=amc23 N_SAMPLES=3 bash scripts/eval.sh $CKPT
```

Accuracy, delegation rate and Budget-Oracle Efficiency (BOE) are computed from the per-sample results. BOE needs
the no-expert accuracy `a0` of the untrained model and the expert-only accuracy `a1`:

```bash
USE_EXPERT=0 EVAL_OUTPUT_DIR=$PWD/eval_outputs/a0 bash scripts/eval.sh --eval-max-response-len 49152 --sglang-context-length 65536
python scripts/metrics.py eval_outputs/a0/aime2025_step0.jsonl
PYTHONPATH=. python scripts/expert_only.py data/aime2025.jsonl
python scripts/metrics.py eval_outputs/aime2025_step0.jsonl --a0 0.49 --a1 0.78
```

For GPQA-Diamond the paper uses GPT-OSS-120B with high reasoning effort as the expert. Serve
`openai/gpt-oss-120b` in place of GPT-OSS-20B (e.g. in `scripts/serve_expert.sh`) and run:

```bash
export EXPERT_MODEL=openai/gpt-oss-120b EXPERT_REASONING_EFFORT=high EXPERT_MAX_TOKENS=32768
DATASET=gpqa bash scripts/eval.sh $CKPT
python scripts/metrics.py eval_outputs/gpqa_step0.jsonl --a0 0.616 --a1 0.801
```

GPQA answers are graded by the option letter (`delegation/gpqa.py`); if the orchestrator gives no letter, the last
expert reply is graded. `a1 = 0.801` is the official GPT-OSS-120B (high) score.

### Claw-Eval

[Claw-Eval](https://github.com/claw-eval/claw-eval) is run on its 199 text-only tasks (general workflow and
multi-turn dialogue). Once the orchestrator calls the expert, the expert takes over the whole task with the
conversation so far. Convert a checkpoint to Hugging Face format and serve the orchestrator and the expert:

```bash
python scripts/convert_to_hf.py --input-dir checkpoints/qwen3-4b-delegation/iter_0000849 \
  --output-dir hf/orchestrator --origin-hf-dir /root/models/Qwen3-4B-Instruct-2507
CUDA_VISIBLE_DEVICES=0 vllm serve hf/orchestrator --served-model-name orchestrator --port 8000 \
  --max-model-len 131072 --enable-auto-tool-choice --tool-call-parser hermes &
CUDA_VISIBLE_DEVICES=1 vllm serve openai/gpt-oss-120b --port 8001 --enable-auto-tool-choice --tool-call-parser openai &
```

Install Claw-Eval with its sandbox image and run:

```bash
git clone https://github.com/claw-eval/claw-eval && git -C claw-eval checkout 5680b8b
pip install -e "claw-eval[mock,sandbox]"
docker build -f claw-eval/Dockerfile.agent -t claw-eval-agent:latest claw-eval
export ORCHESTRATOR_BASE_URL=http://localhost:8000/v1 EXPERT_BASE_URLS=http://localhost:8001/v1 EXPERT_MODEL=openai/gpt-oss-120b
export JUDGE_BASE_URL=... JUDGE_API_KEY=... JUDGE_MODEL=... USER_AGENT_MODEL=...
PYTHONPATH=. python claw/run.py --claw-eval-dir claw-eval --out claw_outputs
```

As in the paper, GPT-OSS-120B is the expert here, and also the judge and the user simulator. `JUDGE_API_KEY` must be non-empty (any string for a
keyless endpoint), otherwise Claw-Eval skips the judge. `CLAW_MODE=orchestrator` runs the orchestrator alone and
`CLAW_MODE=expert` the expert alone, and `EXPERT_REASONING_EFFORT=low|medium|high` (default medium) sets the expert's
effort. The script prints the pass rate (score ≥ 0.75), accuracy (score ≥ 0.5), mean score and delegation rate.

## Citation

```bibtex
@misc{zhang2026helpcostdifficultyawarerl,
      title={Delegate Only the Hard Ones: Difficulty-Aware RL for Efficient Hybrid Intelligence},
      author={Hanning Zhang and Huizi Mao and Shizhe Diao and Jindong Jiang and Hao Zhang and Zhen Dong and Song Han and Pavlo Molchanov},
      year={2026},
      eprint={2612.01473},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.01473},
}
```

This code was organized by the authors with the help of [Claude Code](https://claude.com/claude-code).
