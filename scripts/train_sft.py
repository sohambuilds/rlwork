"""Supervised training. Run from the repo root on ONE GPU.

Warm start (fixed WARM_STEPS budget, new LoRA on the base model):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode warm --difficulty L3 --name A70
        -> data/L3/sft_warm_A70.jsonl  ->  runs/L3/sft/A70/final

Agree-only SFT control (from the same merged start with the same fresh LoRA as GRPO, on the SAME boundary-filtered
prompts, in the same order, with the same steps / LoRA / optimiser / LR; --start reads results/<d>/rl_starts.json):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode control --difficulty L3 \
        --start A --output runs/L3/sftctl_A
    Secondary, clearly labelled, only if the primary never overlaps GRPO's competence range:
        ... --lr 3e-5 --output runs/L3/sftctl_A_secondary_lr3e-5
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import CONTROL_FILE
from rl_strategy.starts import load_rl_starts
from rl_strategy.training import train_sft_control, train_warm_sft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["warm", "control"], required=True)
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--name", help="warm: dataset name, e.g. A70, B70, N50")
    parser.add_argument("--start", choices=["A", "B"], help="control: merged start (results/<d>/rl_starts.json)")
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
        if not args.start or not args.output:
            parser.error("--mode control needs --start A|B and --output")
        if args.lr != config.CONTROL_LR and "secondary" not in args.output:
            parser.error("a non-primary LR must be written to an output dir containing 'secondary'")
        dataset = os.path.join(data_dir, CONTROL_FILE)
        if not os.path.exists(dataset):
            parser.error(f"{dataset} missing: run screen.py select first")
        rl = load_rl_starts(args.difficulty)
        start, init = rl[args.start], rl["lora_init"]
        final = train_sft_control(
            start["model"],
            init["path"],
            dataset,
            args.output,
            max_steps=args.max_steps or config.CONTROL_STEPS,
            lr=args.lr,
            expected_start_sha256=start["weights_sha256"],
            expected_init_sha256=init["sha256"],
        )
    print("saved", final)


if __name__ == "__main__":
    main()
