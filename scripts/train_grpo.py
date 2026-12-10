"""GRPO from a merged start with the shared fresh LoRA, on the boundary-filtered set. Run from the repo root on
all 3 GPUs.

    CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
        --difficulty L3 --start A --output runs/L3/grpo_A

--start A|B reads the gated merged start and the LoRA init from results/<d>/rl_starts.json (README section 2c).
The init is checked byte-identical in memory, the optimiser state is fresh, and an output dir that already holds
checkpoints is refused. Memory smoke test (2 optimiser steps, same configuration):
    ... --start A --output runs/L3/smoke_grpo --max-steps 2

LR calibration (README section 5b): config.LR_CAL_STEPS steps from start config.LR_CAL_START at the given LR,
checkpoints every config.LR_CAL_SAVE_EVERY steps, written to runs/<d>/lrcal/grpo_lr<LR>:
    ... --difficulty L3 --calibrate-lr 3e-5
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import FILTERED_FILE
from rl_strategy.starts import load_rl_starts
from rl_strategy.training import lr_calibration_dir, train_grpo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--start", choices=["A", "B"])
    parser.add_argument("--output")
    parser.add_argument("--max-steps", type=int, help="smoke test only")
    parser.add_argument("--calibrate-lr", type=float, metavar="LR",
                        help="LR calibration run (README section 5b); start, steps and output are fixed")
    args = parser.parse_args()

    if args.calibrate_lr is not None:
        if args.start or args.output or args.max_steps:
            parser.error("--calibrate-lr fixes the start (config.LR_CAL_START), steps and output dir")
        side, lr, purpose = config.LR_CAL_START, args.calibrate_lr, "lr_calibration"
        output, max_steps, save_every = (lr_calibration_dir(args.difficulty, "grpo", lr), config.LR_CAL_STEPS,
                                         config.LR_CAL_SAVE_EVERY)
    else:
        if not args.start or not args.output:
            parser.error("--start A|B and --output are required")
        side, lr, purpose = args.start, config.GRPO_LR, "main"
        output, max_steps, save_every = args.output, args.max_steps or config.GRPO_STEPS, config.SAVE_EVERY

    dataset = os.path.join("data", args.difficulty, FILTERED_FILE)
    if not os.path.exists(dataset):
        parser.error(f"{dataset} missing: run screen.py select first")
    rl = load_rl_starts(args.difficulty)
    start, init = rl[side], rl["lora_init"]
    final = train_grpo(start["model"], init["path"], dataset, output, max_steps=max_steps, lr=lr,
                       save_every=save_every, purpose=purpose, expected_start_sha256=start["weights_sha256"],
                       expected_init_sha256=init["sha256"])
    print("saved", final)


if __name__ == "__main__":
    main()
