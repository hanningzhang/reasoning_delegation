import argparse
import asyncio
import json

from delegation.expert import ask_expert
from delegation.reward import is_correct


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("--n-samples", type=int, default=16)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.data)] * args.n_samples
    replies = await asyncio.gather(*(ask_expert(row["prompt"]) for row in rows))
    acc = [is_correct(reply, row["label"], row.get("metadata", {}).get("choices")) for row, reply in zip(rows, replies)]
    print(f"expert-only accuracy (a1) {sum(acc) / len(acc):.4f}")


if __name__ == "__main__":
    asyncio.run(main())
