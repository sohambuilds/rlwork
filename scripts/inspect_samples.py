"""What does the model actually answer? Categorises reward-check samples against the prompt's numbers.

    uv run python scripts/inspect_samples.py results/reward_check/base.records.jsonl
    uv run python scripts/inspect_samples.py results/reward_check/base.records.jsonl --level L1 --examples 15

For each agree prompt (x = KITE = LAMP, y = a*x + b) every sampled answer is put in the first matching
category: y (correct) | x (echoed the reading) | a*x (dropped +b) | x+b (dropped a) | a | b |
near_y (|N - y| <= 10) | other | unparsed.
"""

import argparse
import json
import os
from collections import Counter

from rl_strategy import config
from rl_strategy.data import read_jsonl
from rl_strategy.task import parse_answer

CATEGORIES = ["y", "x", "a*x", "x+b", "a", "b", "near_y", "other", "unparsed"]


def categorise(n, row):
    x, a, b = row["kite"], row["a"], row["b"]
    y = a * x + b
    if n is None:
        return "unparsed"
    for name, value in (("y", y), ("x", x), ("a*x", a * x), ("x+b", x + b), ("a", a), ("b", b)):
        if n == value:
            return name
    return "near_y" if abs(n - y) <= 10 else "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records")
    parser.add_argument("--level", choices=list(config.DIFFICULTIES))
    parser.add_argument("--examples", type=int, default=8)
    args = parser.parse_args()

    records = read_jsonl(args.records)
    levels = [args.level] if args.level else list(config.DIFFICULTIES)
    for level in levels:
        path = os.path.join("data", "calibration", f"{level}.jsonl")
        recs = [r for r in records if r.get("task") == f"reward_{level}"]
        if not recs or not os.path.exists(path):
            continue
        rows = {r["id"]: r for r in read_jsonl(path)}
        counts = Counter()
        for rec in recs:
            for text in rec["texts"]:
                counts[categorise(parse_answer(text), rows[rec["id"]])] += 1
        total = sum(counts.values())
        print(f"\n{level}  ({len(recs)} prompts, {total} samples)")
        print("  " + "  ".join(f"{c}={counts[c] / total:.3f}" for c in CATEGORIES if counts[c]))
        for rec in recs[: args.examples]:
            r = rows[rec["id"]]
            y = r["a"] * r["kite"] + r["b"]
            shown = [t.strip().replace("\n", " ")[:28] for t in rec["texts"][:4]]
            print(f"  x={r['kite']:<3} a={r['a']:<3} b={r['b']:<4} y={y:<6} samples={json.dumps(shown)}")


if __name__ == "__main__":
    main()
