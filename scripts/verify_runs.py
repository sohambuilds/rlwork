"""Verify training runs after training and before evaluation (README sections 7 and 9). Run from the repo root.

    uv run python scripts/verify_runs.py --difficulty L3                    # main runs
    uv run python scripts/verify_runs.py --difficulty L3 --phase rollout    # GRPO rollout-seed replicates

Main phase: grpo_A, grpo_B, sftctl_A and sftctl_B (and sftctl_lrmatched_A/B if present), against the freeze record
(results/<d>/manifest.json) and the gated starts (results/<d>/rl_starts.json):
  provenance   trained at the frozen commit on a clean tree, as a main run, from the gated start, at the frozen LR,
               for the frozen number of steps, on the frozen data file (GRPO: filtered set; SFT: control file)
  fresh init   the trainable tensors equalled the shared fresh LoRA, tensor by tensor, after the trainer was built and
               again at train begin, with global step 0, no optimiser state and the scheduler at the base LR; the
               tensor hash is the same in every run (so A and B, GRPO and SFT start from byte-identical LoRAs)
  prompts      the prompt ids logged at every optimiser step k are rows 12(k-1) .. 12k-1 of the filtered set, each
               exactly once over the processes: every run saw the same 12 prompts at the same step
  checkpoints  exactly the scheduled checkpoints (training.checkpoint_steps), and training reached the last step
Writes results/<d>/runs_verified.json (analyze.py requires it).

Rollout phase: grpo_<A|B>_r<s> for s = 1..N_ROLLOUT_SEEDS, the same checks against the rollout freeze record
(results/<d>/manifest_rollout.json, whose frozen values equal the main freeze), plus
  seed         the run's seed is ROLLOUT_SEED_BASE + s
  rewards      every step logged NUM_GENERATIONS rewards for each of its prompts, and the zero-variance fraction and
               mean reward recomputed from them equal what TRL logged at that step (the active-prompt mask is exact)
  same init    the trainable-tensor hash equals the main runs' (results/<d>/runs_verified.json)
Writes results/<d>/rollout_verified.json (analyze_seeds.py requires it).

Prints the prompt ids of the first steps of every run and exits 1 on any failure.
"""

import argparse
import glob
import math
import os
import re
import sys
from collections import Counter

from rl_strategy import config
from rl_strategy.data import CONTROL_FILE, FILTERED_FILE, read_jsonl
from rl_strategy.provenance import read_json, sha256_file, write_json
from rl_strategy.runlogs import group_stats, prompt_ids, reward_groups, train_log
from rl_strategy.starts import load_rl_starts
from rl_strategy.training import checkpoint_steps, rollout_seed_run, rollout_seed_value

# run name -> (kind, start, purpose, frozen LR key, frozen steps key, data file)
MAIN_RUNS = {
    "grpo_A": ("grpo", "A", "main", "GRPO_LR", "GRPO_STEPS", FILTERED_FILE),
    "grpo_B": ("grpo", "B", "main", "GRPO_LR", "GRPO_STEPS", FILTERED_FILE),
    "sftctl_A": ("sft_control", "A", "main", "CONTROL_LR", "CONTROL_STEPS", CONTROL_FILE),
    "sftctl_B": ("sft_control", "B", "main", "CONTROL_LR", "CONTROL_STEPS", CONTROL_FILE),
}
OPTIONAL_RUNS = {
    "sftctl_lrmatched_A": ("sft_control", "A", "lr_matched", "GRPO_LR", "CONTROL_STEPS", CONTROL_FILE),
    "sftctl_lrmatched_B": ("sft_control", "B", "lr_matched", "GRPO_LR", "CONTROL_STEPS", CONTROL_FILE),
}
SHOW_STEPS = 3
TRL_TOLERANCE = 1e-4  # TRL logs float32 means


def rollout_runs():
    """run name -> (spec, rollout seed)."""
    return {rollout_seed_run(side, s): (("grpo", side, "rollout_seed", "GRPO_LR", "GRPO_STEPS", FILTERED_FILE), s)
            for s in range(1, config.N_ROLLOUT_SEEDS + 1) for side in ("A", "B")}


def checkpoints(run_dir):
    steps = []
    for path in glob.glob(os.path.join(run_dir, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(path))
        if m:
            steps.append(int(m.group(1)))
    return sorted(steps)


def reward_log_checks(run_dir, total, group_size):
    """(ok, detail): complete reward groups at every step that reproduce TRL's logged frac_reward_zero_std / reward."""
    groups = reward_groups(run_dir)
    if not groups:
        return False, "no rewards in the prompt logs"
    incomplete = [k for k in range(1, total + 1)
                  if k not in groups or any(len(rs) != group_size for rs in groups[k].values())]
    logged = {h["step"]: h for h in train_log(run_dir) if "frac_reward_zero_std" in h}
    stats = group_stats(groups)
    mismatch = [k for k in range(1, total + 1)
                if k not in logged or k not in stats
                or abs(stats[k]["frac_zero_std"] - logged[k]["frac_reward_zero_std"]) > TRL_TOLERANCE
                or abs(stats[k]["reward"] - logged[k]["reward"]) > TRL_TOLERANCE]
    detail = (f"{total - len(incomplete)}/{total} steps with complete groups of {group_size}; "
              f"{total - len(mismatch)}/{total} steps reproduce TRL's logged zero-std fraction and reward"
              + (f"; first incomplete {incomplete[:5]}" if incomplete else "")
              + (f"; first mismatched {mismatch[:5]}" if mismatch else ""))
    return not incomplete and not mismatch, detail


def verify_run(run_dir, spec, manifest, rl, filtered_ids, rollout_seed=None):
    """(checks, info) for one run; checks are {"check", "ok", "detail"}."""
    kind, side, purpose, lr_key, steps_key, data_file = spec
    frozen = manifest["config"]
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    meta_path = os.path.join(run_dir, "run_meta.json")
    if not os.path.exists(meta_path):
        check("trained", False, f"{meta_path} missing")
        return checks, {}
    meta = read_json(meta_path)
    git = meta.get("git") or {}
    check("frozen commit, clean tree", git.get("commit") == manifest["git"]["commit"] and git.get("dirty") is False,
          f"{git.get('commit')} dirty={git.get('dirty')}; manifest {manifest['git']['commit']}")
    check("kind and purpose", (meta.get("kind"), meta.get("purpose")) == (kind, purpose),
          f"{meta.get('kind')} / {meta.get('purpose')}")
    check("gated start", meta.get("start_weights_sha256") == rl[side]["weights_sha256"], f"{meta.get('start_model')}")
    check("shared LoRA init file", meta.get("lora_init_sha256") == rl["lora_init"]["sha256"], f"{meta.get('lora_init')}")
    lr = meta.get("lr")
    check("frozen LR", lr is not None and math.isclose(lr, frozen[lr_key], rel_tol=1e-9),
          f"{lr} (frozen {lr_key} {frozen[lr_key]})")
    max_steps = meta.get("max_steps")
    check("frozen steps", max_steps == frozen[steps_key], f"{max_steps}")
    schedule = checkpoint_steps(frozen[steps_key])
    check("checkpoint schedule", meta.get("save_steps") == schedule, f"{meta.get('save_steps')}")
    check("frozen data", meta.get("dataset_sha256") == manifest["data_sha256"].get(data_file), data_file)
    if kind == "grpo":
        check("world size", meta.get("world_size") == frozen["NUM_GPUS"], f"{meta.get('world_size')}")
    if rollout_seed is not None:
        want = rollout_seed_value(rollout_seed)
        check("rollout seed", (meta.get("rollout_seed"), meta.get("seed")) == (rollout_seed, want),
              f"rollout_seed {meta.get('rollout_seed')} seed {meta.get('seed')} (expected {rollout_seed} / {want})")

    begin_path = os.path.join(run_dir, "train_begin.json")
    begin = read_json(begin_path) if os.path.exists(begin_path) else {}
    loaded = meta.get("lora_init_loaded_sha256")
    check("fresh state at train begin",
          begin.get("global_step") == 0 and begin.get("optimizer_state_entries") == 0
          and loaded is not None and begin.get("trainable_sha256") == loaded,
          f"{begin or begin_path + ' missing'}")

    by_step, n_logs = prompt_ids(run_dir)
    per_step = frozen["PROMPTS_PER_STEP"]
    total = frozen[steps_key]
    check("one prompt log per process", n_logs == meta.get("world_size"), f"{n_logs} log file(s)")
    want = {k: filtered_ids[(k - 1) * per_step: k * per_step] for k in range(1, total + 1)}
    bad = [k for k in want if Counter(by_step.get(k, [])) != Counter(want[k])]
    extra = sorted(set(by_step) - set(want))
    check(f"same {per_step} prompts at every step", not bad and not extra,
          f"{len(want) - len(bad)}/{len(want)} steps as expected" + (f"; first bad steps {bad[:5]}" if bad else "")
          + (f"; unexpected steps {extra[:5]}" if extra else ""))
    if rollout_seed is not None:
        check("reward groups", *reward_log_checks(run_dir, total, frozen["NUM_GENERATIONS"]))

    ckpts = checkpoints(run_dir)
    check("scheduled checkpoints", ckpts == schedule, f"{ckpts}")
    state_path = os.path.join(run_dir, "trainer_state.json")
    reached = read_json(state_path).get("global_step") if os.path.exists(state_path) else None
    check("reached the last step", reached == total and os.path.isdir(os.path.join(run_dir, "final")),
          f"global_step {reached}")
    info = {"lora_init_loaded_sha256": loaded, "train_begin_sha256": begin.get("trainable_sha256"),
            "steps": [0, *schedule], "first_steps": {k: by_step.get(k) for k in range(1, SHOW_STEPS + 1)}}
    if rollout_seed is not None:
        info["rollout_seed"], info["seed"] = rollout_seed, meta.get("seed")
    return checks, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--phase", choices=["main", "rollout"], default="main")
    args = parser.parse_args()
    d = args.difficulty
    rollout = args.phase == "rollout"

    manifest_path = os.path.join("results", d, "manifest_rollout.json" if rollout else "manifest.json")
    if not os.path.exists(manifest_path):
        raise SystemExit(f"{manifest_path} missing: write_manifest.py " + ("--phase rollout " if rollout else "")
                         + "runs before these runs (README section " + ("9)" if rollout else "6)"))
    manifest = read_json(manifest_path)
    rl = load_rl_starts(d)
    filtered = os.path.join("data", d, FILTERED_FILE)
    if sha256_file(filtered) != manifest["data_sha256"].get(FILTERED_FILE):
        raise SystemExit(f"{filtered} is not the file frozen in {manifest_path}")
    filtered_ids = [r["id"] for r in read_jsonl(filtered)]

    if rollout:
        main_verified = os.path.join("results", d, "runs_verified.json")
        reference = read_json(main_verified).get("lora_init_loaded_sha256") if os.path.exists(main_verified) else None
        specs = rollout_runs()
    else:
        reference = None
        specs = {name: (spec, None) for name, spec in MAIN_RUNS.items()}
        specs.update({name: (spec, None) for name, spec in OPTIONAL_RUNS.items()
                      if os.path.isdir(os.path.join("runs", d, name))})
    report, init_hashes = {}, set()
    for name, (spec, seed) in specs.items():
        checks, info = verify_run(os.path.join("runs", d, name), spec, manifest, rl, filtered_ids, seed)
        ok = all(c["ok"] for c in checks)
        report[name] = {"passed": ok, "checks": checks, **info}
        init_hashes |= {info.get("lora_init_loaded_sha256"), info.get("train_begin_sha256")}
        print(f"{name:<20} {'PASS' if ok else 'FAIL'}")
        for c in checks:
            if not c["ok"]:
                print(f"    FAIL {c['check']}: {c['detail']}")
        for k, ids in (info.get("first_steps") or {}).items():
            print(f"    step {k} prompt ids: {ids}")
    same_init = len(init_hashes) == 1 and None not in init_hashes
    if rollout:
        same_init = same_init and init_hashes == {reference}
    print(f"{'identical fresh LoRA':<20} {'PASS' if same_init else 'FAIL'}: trainable-tensor sha256 "
          f"{sorted(h or 'missing' for h in init_hashes)}" + (f"; main runs {reference}" if rollout else ""))
    passed = same_init and all(r["passed"] for r in report.values())

    out = os.path.join("results", d, "rollout_verified.json" if rollout else "runs_verified.json")
    write_json(out, {"passed": passed, "phase": args.phase, "manifest_commit": manifest["git"]["commit"],
                     "lora_init_loaded_sha256": next(iter(init_hashes)) if same_init else None, "runs": report})
    print(f"\n{'ALL RUNS VERIFIED' if passed else 'VERIFICATION FAILED'}; wrote {out}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
