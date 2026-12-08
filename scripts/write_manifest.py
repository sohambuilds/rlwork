"""Freeze record written immediately before the RL / control runs. Run from the repo root.

    uv run python scripts/write_manifest.py --difficulty L3

Reads results/<d>/selected_starts.json, the screening selection and the launch gate; refuses a dirty git
tree (tracked files) or a launch gate that did not pass on the current filtered set; records data hashes,
uv.lock hash, package versions, GPU inventory and the frozen config.
"""

import argparse
import os
import subprocess
import sys

from rl_strategy import config
from rl_strategy.data import FILTERED_FILE
from rl_strategy.provenance import (
    config_snapshot,
    git_state,
    now_iso,
    package_versions,
    read_json,
    sha256_file,
    write_json,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        print("Tracked files have uncommitted changes. Commit (or pull the frozen commit) first.")
        sys.exit(1)

    sel = read_json(os.path.join("results", args.difficulty, "selected_starts.json"))
    data_dir = os.path.join("data", args.difficulty)
    if not read_json(os.path.join(data_dir, "data_meta.json")).get("tokenizer_checked"):
        print("data was generated with --skip-token-check; regenerate it with the tokenizer check first.")
        sys.exit(1)
    data_hashes = {
        f: sha256_file(os.path.join(data_dir, f)) for f in sorted(os.listdir(data_dir)) if f.endswith(".jsonl")
    }
    gate_path = os.path.join("results", args.difficulty, "launch_gate.json")
    if not os.path.exists(gate_path):
        print(f"{gate_path} missing: run choose.py launch first.")
        sys.exit(1)
    gate = read_json(gate_path)
    if not gate["passed"] or gate["filtered_sha256"] != data_hashes.get(FILTERED_FILE):
        print("the launch gate did not pass on the current filtered set; do not run RL.")
        sys.exit(1)
    selection = read_json(os.path.join("results", args.difficulty, "screen", "selection.json"))
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        smi = None

    manifest = {
        "date": now_iso(),
        "model": config.MODEL_ID,
        "seed": config.SEED,
        "difficulty": args.difficulty,
        "mixture": sel["mixture"],
        "A_START": sel["A_START"],
        "B_START": sel["B_START"],
        "start_metrics": {"A": sel["A"], "B": sel["B"], "delta_0": sel["delta_0"]},
        "screening": {k: selection[k] for k in ("rule", "starts", "chunks_used", "stats", "sha256")},
        "launch_gate": gate,
        "git": git,
        "uv_lock_sha256": sha256_file("uv.lock") if os.path.exists("uv.lock") else None,
        "data_sha256": data_hashes,
        "packages": package_versions(),
        "config": config_snapshot(),
        "nvidia_smi": smi,
    }
    path = os.path.join("results", args.difficulty, "manifest.json")
    write_json(path, manifest)
    print(f"wrote {path}")
    print(f"  commit {git['commit']} dirty={git['dirty']}")
    print(f"  A_START={sel['A_START']}  B_START={sel['B_START']}  mixture={sel['mixture']}")
    print(f"  {FILTERED_FILE} sha256 {data_hashes.get(FILTERED_FILE)}")


if __name__ == "__main__":
    main()
