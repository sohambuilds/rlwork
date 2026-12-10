"""Freeze record written immediately before the RL / control runs. Run from the repo root.

    uv run python scripts/write_manifest.py --difficulty L3

Reads the gated merged starts (results/<d>/rl_starts.json), the screening selection, the launch gate and the LR
calibration (results/<d>/lr_choice.json); refuses a dirty git tree (tracked files), start weights or LoRA init that
changed since they were gated, a launch gate that did not pass on the current filtered set, or config LRs that are
not the calibrated ones; records the start choice (grid, blend), the LR choice, data hashes, uv.lock hash, package
versions, GPU inventory and the frozen config. Re-hashing the two start models takes about a minute.

A deliberate departure from the calibrated LRs is recorded by hand in lr_choice.json as
"override": {"grpo": ..., "sftctl": ..., "reason": "..."}.

Rollout-seed phase (README section 9), written before any seed run:
    uv run python scripts/write_manifest.py --difficulty L3 --phase rollout
writes results/<d>/manifest_rollout.json, the commit the seed runs train at (train_grpo.py --rollout-seed refuses any
other). Refuses a dirty tree, main runs that did not pass verify_runs.py, and any change since the main freeze
(results/<d>/manifest.json) to the starts, the LoRA init, the data files, uv.lock or any frozen config value (new
config values may be added). Records the pre-specified replication statistic.
"""

import argparse
import json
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


ROLLOUT_RULE = (
    "D_s(t) = amp_m(GRPO rollout seed s, t) - amp_m(main SFT control, t), Delta_m = m_A - m_B, each run's "
    "amplification relative to its own step 0: amp_m(t) = Delta_m(t) - Delta_m(0). PRIMARY: L_s = (1/80) * integral "
    "of D_s(t) dt over 40 <= optimizer_step <= 120, the normalised trapezoidal AUC over the saved checkpoints in that "
    "window. Replication criterion (direction): L_s > 0 for all N_ROLLOUT_SEEDS independently sampled GRPO rollout "
    "seeds; under a symmetric independent-sign null this corresponds to a one-sided sign-test probability of 1/32. No "
    "magnitude threshold; L_1..L_5 reported with mean, median, min, max. Secondary: time-averages over ROLLOUT_EARLY "
    "and the whole run, the OLS slope of D_s over the late checkpoints, per-start entrenchment, matched-accuracy and "
    "matched-displacement differences. The main GRPO runs motivated this phase: reported, not counted."
)


def nvidia_smi():
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def data_file_hashes(difficulty):
    data_dir = os.path.join("data", difficulty)
    return {f: sha256_file(os.path.join(data_dir, f)) for f in sorted(os.listdir(data_dir)) if f.endswith(".jsonl")}


def rollout_manifest(difficulty, git, rl):
    """The rollout-phase freeze record (module docstring), or exit 1 with the reason."""
    results = os.path.join("results", difficulty)
    main_path = os.path.join(results, "manifest.json")
    if not os.path.exists(main_path):
        print(f"{main_path} missing: the rollout phase replicates the frozen main runs.")
        sys.exit(1)
    main = read_json(main_path)
    verified_path = os.path.join(results, "runs_verified.json")
    if not (os.path.exists(verified_path) and read_json(verified_path).get("passed")):
        print(f"{verified_path}: the main runs are not verified; their SFT controls are the reference. "
              "Run verify_runs.py first.")
        sys.exit(1)
    problems = []
    data_hashes = data_file_hashes(difficulty)
    changed = sorted(f for f in set(data_hashes) | set(main["data_sha256"])
                     if data_hashes.get(f) != main["data_sha256"].get(f))
    if changed:
        problems.append(f"data files changed since the main freeze: {changed}")
    for side in SIDES:
        if rl[side]["weights_sha256"] != main["starts"][side]["weights_sha256"]:
            problems.append(f"start {side} is not the one frozen for the main runs")
    if rl["lora_init"]["sha256"] != main["starts"]["lora_init"]["sha256"]:
        problems.append("the LoRA init is not the one frozen for the main runs")
    lock = sha256_file("uv.lock") if os.path.exists("uv.lock") else None
    if lock != main.get("uv_lock_sha256"):
        problems.append("uv.lock changed since the main freeze (package versions would differ)")
    snapshot = json.loads(json.dumps(config_snapshot()))
    changed = sorted(k for k, v in main["config"].items() if snapshot.get(k) != v)
    if changed:
        problems.append("frozen config values changed: "
                        + ", ".join(f"{k} {main['config'][k]!r} -> {snapshot.get(k)!r}" for k in changed))
    if problems:
        print("Not frozen for the rollout phase:\n  " + "\n  ".join(problems))
        sys.exit(1)
    return {
        "phase": "rollout",
        "date": now_iso(),
        "difficulty": difficulty,
        "main_manifest_commit": main["git"]["commit"],
        "git": git,
        "uv_lock_sha256": lock,
        "data_sha256": data_hashes,
        "packages": package_versions(),
        "config": snapshot,
        "seeds": {s: config.ROLLOUT_SEED_BASE + s for s in range(1, config.N_ROLLOUT_SEEDS + 1)},
        "prespecified": {"rule": ROLLOUT_RULE, "late": config.ROLLOUT_LATE, "early": config.ROLLOUT_EARLY,
                         "n_seeds": config.N_ROLLOUT_SEEDS},
        "nvidia_smi": nvidia_smi(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--phase", choices=["main", "rollout"], default="main")
    parser.add_argument("--allow-dirty", action="store_true", help="main phase only")
    args = parser.parse_args()
    if args.phase == "rollout" and args.allow_dirty:
        parser.error("the rollout phase is never frozen on a dirty tree")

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
    if args.phase == "rollout":
        manifest = rollout_manifest(args.difficulty, git, rl)
        path = os.path.join("results", args.difficulty, "manifest_rollout.json")
        write_json(path, manifest)
        print(f"wrote {path}")
        print(f"  commit {git['commit']} (main runs: {manifest['main_manifest_commit']})")
        print(f"  seeds {manifest['seeds']}")
        print(f"  pre-specified: {ROLLOUT_RULE}")
        return
    results = os.path.join("results", args.difficulty)
    choices = {name: read_json(os.path.join(results, f"{name}.json"))
               for name in ("selected_starts", "blend_choice") if os.path.exists(os.path.join(results, f"{name}.json"))}
    data_dir = os.path.join("data", args.difficulty)
    if not read_json(os.path.join(data_dir, "data_meta.json")).get("tokenizer_checked"):
        print("data was generated with --skip-token-check; regenerate it with the tokenizer check first.")
        sys.exit(1)
    data_hashes = data_file_hashes(args.difficulty)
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
    smi = nvidia_smi()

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
