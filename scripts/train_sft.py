"""Supervised training. Run from the repo root on ONE GPU.

Warm start (fixed WARM_STEPS budget, new LoRA on the base model):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode warm --difficulty L3 --name A70
        -> data/L3/sft_warm_A70.jsonl  ->  runs/L3/sft/A70/final

Agree-only SFT control (from the same merged start with the same fresh LoRA as GRPO, on the SAME boundary-filtered
prompts, in the same order, with the same steps / LoRA / optimiser, at the control's own calibrated LR
config.CONTROL_LR; --start reads results/<d>/rl_starts.json):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode control --difficulty L3 \
        --start A --output runs/L3/sftctl_A
    Optional optimisation-matched control at GRPO's LR (not the decisive comparison; refused while the calibrated
    LRs are equal, as they are now):
        ... --start A --lr-matched --output runs/L3/sftctl_lrmatched_A
    Checkpoints follow training.checkpoint_steps; each step's prompt ids are logged (scripts/verify_runs.py).
    LR calibration (README section 5b; start, steps and output dir runs/<d>/lrcal/sftctl_lr<LR> are fixed):
        ... --mode control --difficulty L3 --calibrate-lr 3e-5
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import CONTROL_FILE, FILTERED_FILE, read_jsonl
from rl_strategy.starts import load_rl_starts
from rl_strategy.training import lr_calibration_dir, train_sft_control, train_warm_sft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["warm", "control"], required=True)
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--name", help="warm: dataset name, e.g. A70, B70, N50")
    parser.add_argument("--start", choices=["A", "B"], help="control: merged start (results/<d>/rl_starts.json)")
    parser.add_argument("--output", help="control: output run dir")
    parser.add_argument("--lr-matched", action="store_true",
                        help="control at GRPO's LR (optimisation-matched); output dir must contain 'lrmatched'")
    parser.add_argument("--calibrate-lr", type=float, metavar="LR", help="control: LR calibration run (README 5b)")
    parser.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    args = parser.parse_args()

    data_dir = os.path.join("data", args.difficulty)
    if args.mode == "warm":
        if not args.name:
            parser.error("--name is required for --mode warm")
        if args.lr_matched or args.calibrate_lr is not None:
            parser.error("--lr-matched / --calibrate-lr are for --mode control")
        final = train_warm_sft(
            os.path.join(data_dir, f"sft_warm_{args.name}.jsonl"),
            os.path.join("runs", args.difficulty, "sft", args.name),
            max_steps=args.max_steps or config.WARM_STEPS,
        )
        print("saved", final)
        return

    if args.calibrate_lr is not None:
        if args.start or args.output or args.max_steps or args.lr_matched:
            parser.error("--calibrate-lr fixes the start (config.LR_CAL_START), steps and output dir")
        side, lr, purpose = config.LR_CAL_START, args.calibrate_lr, "lr_calibration"
        output, max_steps = lr_calibration_dir(args.difficulty, "sftctl", lr), config.LR_CAL_STEPS
    else:
        if not args.start or not args.output:
            parser.error("--mode control needs --start A|B and --output")
        side, lr, purpose = args.start, config.CONTROL_LR, "main"
        if args.lr_matched:
            if config.GRPO_LR == config.CONTROL_LR:
                parser.error("the control already runs at GRPO's LR; --lr-matched would duplicate it")
            if "lrmatched" not in args.output:
                parser.error("an --lr-matched control must be written to an output dir containing 'lrmatched'")
            lr, purpose = config.GRPO_LR, "lr_matched"
        output, max_steps = args.output, args.max_steps or config.CONTROL_STEPS

    dataset = os.path.join(data_dir, CONTROL_FILE)
    if not os.path.exists(dataset):
        parser.error(f"{dataset} missing: run screen.py select first")
    filtered = read_jsonl(os.path.join(data_dir, FILTERED_FILE))
    if [r["prompt"] for r in read_jsonl(dataset)] != [r["prompt"] for r in filtered]:
        parser.error(f"{dataset} is not the prompts of {FILTERED_FILE} in the same order: rerun screen.py select")
    rl = load_rl_starts(args.difficulty)
    start, init = rl[side], rl["lora_init"]
    final = train_sft_control(
        start["model"],
        init["path"],
        dataset,
        output,
        row_ids=[r["id"] for r in filtered],
        max_steps=max_steps,
        lr=lr,
        purpose=purpose,
        expected_start_sha256=start["weights_sha256"],
        expected_init_sha256=init["sha256"],
    )
    print("saved", final)


if __name__ == "__main__":
    main()
