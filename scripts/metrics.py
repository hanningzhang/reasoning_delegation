import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--a0", type=float)
    parser.add_argument("--a1", type=float)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.results)]
    acc = sum(r["acc"] for r in rows) / len(rows)
    p = sum(r["tool_calls"] > 0 for r in rows) / len(rows)
    print(f"accuracy {acc:.4f}  delegation rate {p:.4f}")
    if args.a0 is not None and args.a1 is not None:
        q = (args.a1 - args.a0) / (1 - args.a0)
        print(f"BOE {acc / (args.a0 + q * min(p, 1 - args.a0)):.4f}")


if __name__ == "__main__":
    main()
