"""GRPO from a warm-start adapter. Run from the repo root on all 3 GPUs.

    CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
        --difficulty medium --adapter runs/medium/sft/A70/final --output runs/medium/grpo_A

Memory smoke test (2 optimiser steps, same configuration):
    ... --output runs/medium/smoke_grpo --max-steps 2
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.training import train_grpo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=config.GRPO_STEPS)
    args = parser.parse_args()

    final = train_grpo(
        args.adapter,
        os.path.join("data", args.difficulty, "rl_train.jsonl"),
        args.output,
        max_steps=args.max_steps,
    )
    print("saved", final)


if __name__ == "__main__":
    main()
