"""Freeze record written immediately before the RL / control runs. Run from the repo root.

    uv run python scripts/write_manifest.py --difficulty L3

Reads the gated merged starts (results/<d>/rl_starts.json), the screening selection, the launch gate and the LR
calibration (results/<d>/lr_choice.json); refuses a dirty git tree (tracked files), start weights or LoRA init that
changed since they were gated, a launch gate that did not pass on the current filtered set, or config LRs that are
not the calibrated ones; records the start choice (grid, blend), the LR choice, data hashes, uv.lock hash, package
versions, GPU inventory and the frozen config. Re-hashing the two start models takes about a minute.

A deliberate departure from the calibrated LRs is recorded by hand in lr_choice.json as
"override": {"grpo": ..., "sftctl": ..., "reason": "..."}.
"""

import argparse
import math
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
from rl_strategy.starts import SIDES, hash_weights, load_rl_starts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    git = git_state()
    if git["dirty"] and not args.allow_dirty:
        print("Tracked files have uncommitted changes. Commit (or pull the frozen commit) first.")
        sys.exit(1)

    rl = load_rl_starts(args.difficulty)
    for side in SIDES:
        if hash_weights(rl[side]["model"])[1] != rl[side]["weights_sha256"]:
            print(f"{rl[side]['model']} changed since it was merged and gated; do not run RL.")
            sys.exit(1)
    if sha256_file(os.path.join(rl["lora_init"]["path"], "adapter_model.safetensors")) != rl["lora_init"]["sha256"]:
        print(f"{rl['lora_init']['path']} changed since it was created; do not run RL.")
        sys.exit(1)
    results = os.path.join("results", args.difficulty)
    choices = {name: read_json(os.path.join(results, f"{name}.json"))
               for name in ("selected_starts", "blend_choice") if os.path.exists(os.path.join(results, f"{name}.json"))}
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
    gated = {side: rl[side]["weights_sha256"] for side in SIDES}
    if {side: selection["starts"][side]["sha256"] for side in SIDES} != gated:
        print("the filtered set was screened under other starts than the gated merged starts; do not run RL.")
        sys.exit(1)
    if gate.get("start_identity") != gated:
        print("the launch gate was computed for other starts than the gated merged starts; do not run RL.")
        sys.exit(1)
    lr_path = os.path.join(results, "lr_choice.json")
    if not os.path.exists(lr_path):
        print(f"{lr_path} missing: run the LR calibration and choose.py lr first (README section 5b).")
        sys.exit(1)
    lr_choice = read_json(lr_path)
    chosen = lr_choice.get("override") or lr_choice["choice"]
    if chosen.get("grpo") is None or chosen.get("sftctl") is None:
        print("the LR calibration chose no LR for GRPO and/or the SFT control; do not run RL.")
        sys.exit(1)
    if not (math.isclose(config.GRPO_LR, chosen["grpo"], rel_tol=1e-9)
            and math.isclose(config.CONTROL_LR, chosen["sftctl"], rel_tol=1e-9)):
        print(f"config.py has GRPO_LR {config.GRPO_LR:.0e} / CONTROL_LR {config.CONTROL_LR:.0e}, but {lr_path} "
              f"chose {chosen['grpo']:.0e} / {chosen['sftctl']:.0e}.")
        sys.exit(1)
    if lr_choice["start_weights_sha256"] != rl[lr_choice["start"]]["weights_sha256"]:
        print("the LR calibration ran from other weights than the gated merged start; do not run RL.")
        sys.exit(1)
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        smi = None

    manifest = {
        "date": now_iso(),
        "model": config.MODEL_ID,
        "seed": config.SEED,
        "difficulty": args.difficulty,
        "question": rl["question"],
        "starts": rl,
        "start_choice": {
            "grid": {k: v for k, v in choices.get("selected_starts", {}).items() if k != "notes"},
            "blend": ({k: choices["blend_choice"][k] for k in ("selected_w", "A", "B", "verdicts", "gates")}
                      if "blend_choice" in choices else None),
        },
        "screening": {k: selection[k] for k in ("rule", "starts", "chunks_used", "stats", "sha256")},
        "launch_gate": gate,
        "lr_calibration": lr_choice,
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
    print(f"  starts {rl['A']['model']} / {rl['B']['model']} (source {rl['source']}, w = {rl['w']:.2f}), "
          f"LoRA init {rl['lora_init']['path']}")
    print(f"  question: {rl['question']}")
    print(f"  LR: GRPO {config.GRPO_LR:.0e}, SFT control {config.CONTROL_LR:.0e}"
          + (f" (override: {lr_choice['override'].get('reason')})" if lr_choice.get("override") else " (calibrated)"))
    print(f"  {FILTERED_FILE} sha256 {data_hashes.get(FILTERED_FILE)}")


if __name__ == "__main__":
    main()
