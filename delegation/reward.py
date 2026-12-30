import json
import os
import re
from pathlib import Path

from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_verl

from delegation.gpqa import extract_letter

ALPHA = float(os.environ.get("ALPHA", "0.25"))
BETA = float(os.environ.get("BETA", "0.5"))


def is_correct(text, label, choices=None):
    if choices:
        return extract_letter(text, choices) == label
    if extract_answer(text) is None:
        tags = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
        return bool(tags) and tags[-1].strip() == str(label).strip()
    return grade_answer_verl(text, str(label))


async def reward_func(args, sample, **kwargs):
    text, choices = sample.metadata["own_text"], sample.metadata.get("choices")
    if choices and extract_letter(text, choices) is None:
        text = sample.metadata["expert_text"]
    correct = is_correct(text, sample.label, choices)
    return {"score": 1.0 if correct else -1.0, "acc": float(correct), "tool_calls": sample.metadata["tool_calls"]}


def difficulty_aware_shaping(args, groups):
    for group in groups:
        solo = [s.reward["acc"] for s in group if s.reward["tool_calls"] == 0]
        p_solve = sum(solo) / len(solo) if solo else 0.0
        for s in group:
            if s.reward["acc"] and s.reward["tool_calls"]:
                s.reward["score"] += BETA * (1 - p_solve) - ALPHA * p_solve


def log_eval(rollout_id, args, data, extra_metrics):
    out = Path(os.environ.get("EVAL_OUTPUT_DIR", "eval_outputs"))
    out.mkdir(parents=True, exist_ok=True)
    for name, result in data.items():
        with open(out / f"{name}_step{rollout_id}.jsonl", "w") as f:
            for s in result["samples"]:
                row = {"prompt": s.prompt, "label": s.label, "response": s.response,
                       "acc": s.reward["acc"], "tool_calls": s.reward["tool_calls"]}
                f.write(json.dumps(row) + "\n")
