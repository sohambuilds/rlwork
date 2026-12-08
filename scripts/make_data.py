"""Generate and verify datasets. Run from the repo root.

    uv run python scripts/make_data.py --calibration          # data/calibration/L1..L5.jsonl
    uv run python scripts/make_data.py --difficulty L3        # data/L3/* (+ verification + hashes)
    uv run python scripts/make_data.py --difficulty L3 --verify-only   # also verifies the filtered set if present

The boundary-filtered training set (rl_train_filtered.jsonl, sft_control.jsonl) is written later by
scripts/screen.py select.

Generation is deterministic: the same commit produces byte-identical files on Windows and Linux.
The real Qwen tokenizer check (equal KITE/LAMP target lengths, completion budget) runs by default;
--skip-token-check exists only for offline machines.
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import (
    FILTERED_FILE,
    build_experiment,
    completion_budget_violations,
    experiment_dir,
    read_jsonl,
    task_key,
    verify_experiment_files,
    verify_filtered_files,
    verify_tokenization,
    write_calibration,
    write_experiment,
)
from rl_strategy.provenance import now_iso, sha256_file, write_json


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.MODEL_ID)


def print_hashes(paths):
    for path in sorted(paths):
        print(f"  {sha256_file(path)}  {path.replace(os.sep, '/')}")


def calibration(root, token_check):
    paths = write_calibration(root)
    tok = load_tokenizer() if token_check else None
    for path in paths:
        rows = read_jsonl(path)
        assert len(rows) == config.N_CALIBRATION
        assert all(r["kite"] == r["lamp"] and r["target"] == r["answer_kite"] for r in rows)
        assert len({task_key(r) for r in rows}) == len(rows)
        assert sum(r["order"] == "KL" for r in rows) * 2 == len(rows)
        if tok is not None:
            over = completion_budget_violations(rows, tok)
            assert not over, f"{path}: completions exceed {config.MAX_COMPLETION_TOKENS} tokens: {over[:10]}"
    print("PASS: calibration sets are agree-only, unique and order-balanced"
          + (" and fit the completion budget" if tok is not None else ""))
    print_hashes(paths)


def experiment(difficulty, root, verify_only, token_check):
    out = experiment_dir(difficulty, root)
    if not verify_only:
        write_experiment(build_experiment(difficulty), root)
    lines = verify_experiment_files(difficulty, root)
    if os.path.exists(os.path.join(out, FILTERED_FILE)):
        lines += verify_filtered_files(difficulty, root)
    if token_check:
        lines += verify_tokenization(difficulty, load_tokenizer(), root)
    else:
        print("WARNING: tokenizer check skipped (not allowed for data used on the server)")
    for line in lines:
        print("PASS:", line)
    paths = [os.path.join(out, f) for f in os.listdir(out) if f.endswith(".jsonl")]
    hashes = {os.path.basename(p): sha256_file(p) for p in paths}
    write_json(os.path.join(out, "data_meta.json"), {
        "difficulty": difficulty,
        "difficulty_params": config.DIFFICULTIES[difficulty],
        "tokenizer_checked": token_check,
        "generated_or_verified": now_iso(),
        "sha256": dict(sorted(hashes.items())),
    })
    print_hashes(paths)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--calibration", action="store_true")
    group.add_argument("--difficulty", choices=list(config.DIFFICULTIES))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-token-check", action="store_true")
    parser.add_argument("--root", default="data")
    args = parser.parse_args()

    if args.calibration:
        calibration(args.root, not args.skip_token_check)
    else:
        experiment(args.difficulty, args.root, args.verify_only, not args.skip_token_check)


if __name__ == "__main__":
    main()
