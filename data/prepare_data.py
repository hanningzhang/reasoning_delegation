import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

BOXED = " Let's think step by step and output the final answer within \\boxed{}."


def record(problem, label):
    return {"prompt": [{"role": "user", "content": problem}], "label": str(label)}


def aime2025():
    rows = load_dataset("zhuzilin/aime-2025", split="train")
    return [record(r["prompt"][0]["content"], r["label"]) for r in rows]


def math500():
    rows = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [record(r["problem"], r["answer"]) for r in rows]


def amc23():
    rows = load_dataset("math-ai/amc23", split="test")
    return [record(r["question"], r["answer"]) for r in rows]


def gpqa():
    rows = load_dataset("fingertap/GPQA-Diamond", split="test")
    out = []
    for r in rows:
        question, *choices = re.fullmatch(r"(.*)\n\nA\. (.*)\nB\. (.*)\nC\. (.*)\nD\. (.*)", r["question"], re.S).groups()
        options = "\n".join(f"({letter}) {choice}" for letter, choice in zip("ABCD", choices))
        out.append(record(f"{question}\n\n{options}", r["answer"]) | {"metadata": {"choices": choices}})
    return out


def deepscaler():
    rows = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    return [record(r["problem"] + BOXED, r["answer"]) for r in rows]


def dapo():
    rows = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
    return [record(r["prompt"] + BOXED, r["solution"]) for r in rows]


def write(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{path}: {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()

    out = Path(__file__).parent
    for name, build in [("aime2025", aime2025), ("gpqa", gpqa), ("math500", math500), ("amc23", amc23)]:
        write(out / f"{name}.jsonl", build())

    train = deepscaler() + dapo() + [json.loads(line) for path in args.extra for line in open(path)]
    write(out / "train.jsonl", train)


if __name__ == "__main__":
    main()
