"""GRPO from a merged start with the shared fresh LoRA, on the boundary-filtered set. Run from the repo root on
all 3 GPUs.

    CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
        --difficulty L3 --start A --output runs/L3/grpo_A

--start A|B reads the gated merged start and the LoRA init from results/<d>/rl_starts.json (README section 2c).
The init is checked byte-identical in memory, the optimiser state is fresh, and an output dir that already holds
checkpoints is refused. Memory smoke test (2 optimiser steps, same configuration):
    ... --start A --output runs/L3/smoke_grpo --max-steps 2
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import FILTERED_FILE
from rl_strategy.starts import load_rl_starts
from rl_strategy.training import train_grpo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--start", choices=["A", "B"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=config.GRPO_STEPS)
    args = parser.parse_args()

    dataset = os.path.join("data", args.difficulty, FILTERED_FILE)
    if not os.path.exists(dataset):
        parser.error(f"{dataset} missing: run screen.py select first")
    rl = load_rl_starts(args.difficulty)
    start, init = rl[args.start], rl["lora_init"]
    final = train_grpo(start["model"], init["path"], dataset, args.output, max_steps=args.max_steps,
                       expected_start_sha256=start["weights_sha256"], expected_init_sha256=init["sha256"])
    print("saved", final)


if __name__ == "__main__":
    main()
