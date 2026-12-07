"""Generate and verify datasets. Run from the repo root.

    python scripts/make_data.py --calibration              # data/calibration/{easy,medium,hard}.jsonl
    python scripts/make_data.py --difficulty medium        # data/medium/* (+ verification + hashes)
    python scripts/make_data.py --difficulty medium --verify-only

Generation is deterministic: the same commit produces byte-identical files on Windows and Linux.
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.data import (
    build_experiment,
    experiment_dir,
    read_jsonl,
    task_key,
    verify_experiment_files,
    write_calibration,
    write_experiment,
)
from rl_strategy.provenance import now_iso, sha256_file, write_json


def print_hashes(paths):
    for path in sorted(paths):
        print(f"  {sha256_file(path)}  {path.replace(os.sep, '/')}")


def calibration(root):
    paths = write_calibration(root)
    for path in paths:
        rows = read_jsonl(path)
        assert len(rows) == config.N_CALIBRATION
        assert all(r["kite"] == r["lamp"] and r["target"] == r["answer_kite"] for r in rows)
        assert len({task_key(r) for r in rows}) == len(rows)
        assert sum(r["order"] == "KL" for r in rows) * 2 == len(rows)
    print("PASS: calibration sets are agree-only, unique and order-balanced")
    print_hashes(paths)


def experiment(difficulty, root, verify_only):
    out = experiment_dir(difficulty, root)
    if not verify_only:
        write_experiment(build_experiment(difficulty), root)
    for line in verify_experiment_files(difficulty, root):
        print("PASS:", line)
    paths = [os.path.join(out, f) for f in os.listdir(out) if f.endswith(".jsonl")]
    hashes = {os.path.basename(p): sha256_file(p) for p in paths}
    write_json(os.path.join(out, "data_meta.json"), {
        "difficulty": difficulty,
        "difficulty_params": config.DIFFICULTIES[difficulty],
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
    parser.add_argument("--root", default="data")
    args = parser.parse_args()

    if args.calibration:
        calibration(args.root)
    else:
        experiment(args.difficulty, args.root, args.verify_only)


if __name__ == "__main__":
    main()
