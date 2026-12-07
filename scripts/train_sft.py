"""Supervised training. Run from the repo root on ONE GPU.

Warm start (fixed WARM_STEPS budget, new LoRA on the base model):
    CUDA_VISIBLE_DEVICES=0 python scripts/train_sft.py --mode warm --difficulty medium --name A70
        -> data/medium/sft_warm_A70.jsonl  ->  runs/medium/sft/A70/final

Agree-only SFT control (continues the warm-start adapter; same prompts/order/steps/LoRA/optimiser/LR as GRPO):
    CUDA_VISIBLE_DEVICES=0 python scripts/train_sft.py --mode control --difficulty medium \
        --adapter runs/medium/sft/A70/final --output runs/medium/sftctl_A
    Secondary, clearly labelled, only if the primary never overlaps GRPO's competence range:
        ... --lr 3e-5 --output runs/medium/sftctl_A_secondary_lr3e-5
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.training import train_sft_control, train_warm_sft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["warm", "control"], required=True)
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--name", help="warm: dataset name, e.g. A70, B70, N50")
    parser.add_argument("--adapter", help="control: start adapter (the selected warm start)")
    parser.add_argument("--output", help="control: output run dir")
    parser.add_argument("--lr", type=float, default=config.CONTROL_LR, help="control only")
    parser.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    args = parser.parse_args()

    data_dir = os.path.join("data", args.difficulty)
    if args.mode == "warm":
        if not args.name:
            parser.error("--name is required for --mode warm")
        final = train_warm_sft(
            os.path.join(data_dir, f"sft_warm_{args.name}.jsonl"),
            os.path.join("runs", args.difficulty, "sft", args.name),
            max_steps=args.max_steps or config.WARM_STEPS,
        )
    else:
        if not (args.adapter and args.output):
            parser.error("--adapter and --output are required for --mode control")
        if args.lr != config.CONTROL_LR and "secondary" not in args.output:
            parser.error("a non-primary LR must be written to an output dir containing 'secondary'")
        final = train_sft_control(
            args.adapter,
            os.path.join(data_dir, "sft_control.jsonl"),
            args.output,
            max_steps=args.max_steps or config.CONTROL_STEPS,
            lr=args.lr,
        )
    print("saved", final)


if __name__ == "__main__":
    main()
