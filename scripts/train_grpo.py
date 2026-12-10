"""GRPO from a merged start with the shared fresh LoRA, on the boundary-filtered set. Run from the repo root on
all 3 GPUs.

    CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
        --difficulty L3 --start A --output runs/L3/grpo_A

--start A|B reads the gated merged start and the LoRA init from results/<d>/rl_starts.json (README section 2c).
The init is checked byte-identical in memory, the optimiser state is fresh, and an output dir that already holds
checkpoints is refused. Checkpoints follow training.checkpoint_steps; each step's prompt ids and every completion's
reward are logged (scripts/verify_runs.py checks them). Memory smoke test (2 optimiser steps, same configuration):
    ... --start A --output runs/L3/smoke_grpo --max-steps 2

Rollout-seed replication (README section 9): the main configuration with seed config.ROLLOUT_SEED_BASE + S, written
to runs/<d>/grpo_<start>_r<S>; refused unless results/<d>/manifest_rollout.json records the current commit on a clean
tree (write_manifest.py --phase rollout):
    ... --difficulty L3 --start A --rollout-seed 1

LR calibration (README section 5b): config.LR_CAL_STEPS steps from start config.LR_CAL_START at the given LR,
written to runs/<d>/lrcal/grpo_lr<LR>:
    ... --difficulty L3 --calibrate-lr 3e-5
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import FILTERED_FILE
from rl_strategy.provenance import git_state, read_json
from rl_strategy.starts import load_rl_starts
from rl_strategy.training import lr_calibration_dir, rollout_seed_run, train_grpo


def check_rollout_freeze(difficulty):
    """The rollout phase trains only at the commit its freeze record names, on a clean tree."""
    path = os.path.join("results", difficulty, "manifest_rollout.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run write_manifest.py --phase rollout first (README section 9)")
    frozen, git = read_json(path)["git"]["commit"], git_state()
    if git["commit"] != frozen or git["dirty"]:
        raise SystemExit(f"the rollout phase is frozen at {frozen}; this tree is {git['commit']} "
                         f"dirty={git['dirty']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--start", choices=["A", "B"])
    parser.add_argument("--output")
    parser.add_argument("--max-steps", type=int, help="smoke test only")
    parser.add_argument("--rollout-seed", type=int, choices=range(1, config.N_ROLLOUT_SEEDS + 1), metavar="S",
                        help=f"rollout-seed replicate 1..{config.N_ROLLOUT_SEEDS} (README section 9); output fixed")
    parser.add_argument("--calibrate-lr", type=float, metavar="LR",
                        help="LR calibration run (README section 5b); start, steps and output are fixed")
    args = parser.parse_args()

    rollout_seed = None
    if args.calibrate_lr is not None:
        if args.start or args.output or args.max_steps or args.rollout_seed:
            parser.error("--calibrate-lr fixes the start (config.LR_CAL_START), steps and output dir")
        side, lr, purpose = config.LR_CAL_START, args.calibrate_lr, "lr_calibration"
        output, max_steps = lr_calibration_dir(args.difficulty, "grpo", lr), config.LR_CAL_STEPS
    elif args.rollout_seed is not None:
        if not args.start or args.output or args.max_steps:
            parser.error("--rollout-seed needs --start and fixes the output dir and the steps")
        check_rollout_freeze(args.difficulty)
        side, lr, purpose, rollout_seed = args.start, config.GRPO_LR, "rollout_seed", args.rollout_seed
        output = os.path.join("runs", args.difficulty, rollout_seed_run(side, rollout_seed))
        max_steps = config.GRPO_STEPS
    else:
        if not args.start or not args.output:
            parser.error("--start A|B and --output are required")
        side, lr, purpose = args.start, config.GRPO_LR, "main"
        output, max_steps = args.output, args.max_steps or config.GRPO_STEPS

    dataset = os.path.join("data", args.difficulty, FILTERED_FILE)
    if not os.path.exists(dataset):
        parser.error(f"{dataset} missing: run screen.py select first")
    rl = load_rl_starts(args.difficulty)
    start, init = rl[side], rl["lora_init"]
    final = train_grpo(start["model"], init["path"], dataset, output, max_steps=max_steps, lr=lr, purpose=purpose,
                       rollout_seed=rollout_seed, expected_start_sha256=start["weights_sha256"],
                       expected_init_sha256=init["sha256"])
    print("saved", final)


if __name__ == "__main__":
    main()
