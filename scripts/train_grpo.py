"""GRPO from a warm-start adapter on the boundary-filtered set. Run from the repo root on all 3 GPUs.

    CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
        --difficulty L3 --start A --output runs/L3/grpo_A

--start A|B reads the adapter from results/<d>/selected_starts.json (--adapter PATH also works).
Memory smoke test (2 optimiser steps, same configuration):
    ... --start A --output runs/L3/smoke_grpo --max-steps 2
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import FILTERED_FILE
from rl_strategy.provenance import read_json
from rl_strategy.training import train_grpo


def resolve_adapter(args, parser):
    if bool(args.start) == bool(args.adapter):
        parser.error("give exactly one of --start A|B or --adapter PATH")
    if args.adapter:
        return args.adapter
    return read_json(os.path.join("results", args.difficulty, "selected_starts.json"))[f"{args.start}_START"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--start", choices=["A", "B"])
    parser.add_argument("--adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=config.GRPO_STEPS)
    args = parser.parse_args()

    dataset = os.path.join("data", args.difficulty, FILTERED_FILE)
    if not os.path.exists(dataset):
        parser.error(f"{dataset} missing: run screen.py select first")
    final = train_grpo(resolve_adapter(args, parser), dataset, args.output, max_steps=args.max_steps)
    print("saved", final)


if __name__ == "__main__":
    main()
