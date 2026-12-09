"""Evaluate base models (the hub model or merged starts) and LoRA adapters on them. Run from the repo root.

Tasks
    conflict      sampled conflict behaviour (parse / classifiable / order-conditional KITE rates)
    agree         sampled accuracy on the UNFILTERED agree_eval set (general arithmetic competence)
    logprob       teacher-forced KITE-vs-LAMP margin on conflict_eval (primary strategy readout)
                  + log p(correct) on agree_eval
    train_reward  GRPO-style reward on the frozen boundary-filtered training set (rl_train_filtered.jsonl),
                  --train-reward-samples per prompt; 16 for the launch-gate confirmation
    reward        calibration diagnostic: samples on each data/calibration/<level>.jsonl prompt

Models
    --models base A70=runs/L3/sft/A70/final B70=runs/L3/sft/B70/final
                                      (an adapter runs on the base in its adapter_config; a merged start dir
                                       such as runs/L3/starts/A is a full model)
    --starts                          -> the merged starts A and B from results/<d>/rl_starts.json
    --blend                           -> every blend in runs/<d>/blend/index.json (interpolate.py build)
    --run-dir runs/L3/grpo_A          -> step_0 (the start model + the fresh zero LoRA) + every checkpoint-N,
                                         with LoRA displacement from step_0

Existing outputs are reused only if they come from the same base and adapter (weights sha256) and cover every
requested task / level with the same settings on the same data files (hashes recorded in each output); otherwise
the model is re-evaluated. --overwrite forces it. Models are evaluated grouped by base, one base resident at a time.

Examples
    # gate the merged starts (README section 2c), then confirm the filtered set (fresh seed, two 8-sample groups)
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts \
        --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/starts
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts \
        --tasks train_reward --train-reward-samples 16 --out-dir results/L3/confirm
    # one GRPO trajectory, split over 3 GPUs (run three processes with --shard 0/1/2)
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A \
        --tasks conflict agree logprob train_reward --shard 1 --num-shards 3
"""

import argparse
import glob
import json
import os
import re
import time

from rl_strategy import config
from rl_strategy.adapters import displacement
from rl_strategy.data import FILTERED_FILE, read_jsonl
from rl_strategy.evaluation import (
    SEED_TRAIN_REWARD,
    HostPool,
    effective_sampling,
    sampling_params,
    task_agree,
    task_conflict,
    task_logprob,
    task_reward,
)
from rl_strategy.provenance import git_state, now_iso, package_versions, read_json, sha256_file, write_json
from rl_strategy.starts import adapter_base, identity, identity_matches, is_full_model, load_rl_starts

TASKS = ("conflict", "agree", "logprob", "train_reward", "reward")
# data/<d>/ files each task reads; their hashes decide whether an existing output is still valid
TASK_FILES = {
    "conflict": ("conflict_eval.jsonl",),
    "agree": ("agree_eval.jsonl",),
    "logprob": ("conflict_eval.jsonl", "agree_eval.jsonl"),
    "train_reward": (FILTERED_FILE,),
}


def model_from_path(path):
    """(base, adapter): a merged start directory is a full model; an adapter runs on its recorded base."""
    if is_full_model(path):
        return path, None
    return adapter_base(path), path


def parse_model_specs(specs):
    """[(name, base, adapter)]; `base` is the hub model itself."""
    out = []
    for spec in specs:
        if spec == "base":
            out.append(("base", config.MODEL_ID, None))
            continue
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            name, path = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec.strip("/\\")), spec
        out.append((name, *model_from_path(path)))
    return out


def is_complete(path, tasks, reward_difficulties, data_hashes, calib_hashes, settings=None, ident=None):
    """An existing output counts as done only if it covers every requested task/difficulty with the same
    settings, every data file the requested tasks read has the hash recorded in it, and (when `ident` is given,
    see starts.identity) it was produced by that exact base model and adapter."""
    if not os.path.exists(path):
        return False
    s = read_json(path)
    if ident is not None and not identity_matches(s, ident):
        return False
    for key, value in (settings or {}).items():
        if s.get("settings", {}).get(key) != value:
            return False
    have = s.get("tasks", {})
    if not set(tasks) <= set(have):
        return False
    if "reward" in tasks:
        if not set(reward_difficulties) <= set(have["reward"]):
            return False
        if s.get("calibration_sha256", {}) != calib_hashes:
            return False
    stored = s.get("data_sha256") or {}
    if data_hashes and any(stored.get(name) != h for name, h in data_hashes.items()):
        return False
    return True


def rl_start_models(difficulty):
    """The merged starts (gated or not: their gate is computed from these evaluations)."""
    rl = load_rl_starts(difficulty, require_gate=False)
    return [(side, rl[side]["model"], None) for side in ("A", "B")]


def blend_models(difficulty):
    from rl_strategy.blend import load_index

    return [(m["name"], *model_from_path(m["path"])) for m in load_index(difficulty)["models"]]


def expand_run_dir(run_dir):
    """step_0 = the start model with the run's fresh LoRA (zero update), then every checkpoint on the same base."""
    meta = read_json(os.path.join(run_dir, "run_meta.json"))
    base = meta.get("start_model") or meta.get("model_id") or config.MODEL_ID
    start = meta.get("lora_init") or meta.get("start_adapter")
    models = [("step_0", base, start)]
    ckpts = []
    for path in glob.glob(os.path.join(run_dir, "checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", os.path.basename(path))
        if m and os.path.exists(os.path.join(path, "adapter_model.safetensors")):
            ckpts.append((int(m.group(1)), path))
    for step, path in sorted(ckpts):
        if adapter_base(path) != base:
            raise SystemExit(f"{path} was trained on {adapter_base(path)}, but {run_dir}/run_meta.json says {base}")
        models.append((f"step_{step}", base, path))
    return models, start, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES))
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--starts", action="store_true", help="add the merged starts A and B (results/<d>/rl_starts.json)")
    parser.add_argument("--blend", action="store_true", help="add every blend in runs/<d>/blend/index.json")
    parser.add_argument("--run-dir")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, required=True)
    parser.add_argument("--reward-difficulties", nargs="+", default=list(config.DIFFICULTIES),
                        choices=list(config.DIFFICULTIES))
    parser.add_argument("--out-dir")
    parser.add_argument("--conflict-samples", type=int, default=config.EVAL_CONFLICT_SAMPLES)
    parser.add_argument("--agree-samples", type=int, default=config.EVAL_AGREE_SAMPLES)
    parser.add_argument("--train-reward-samples", type=int, default=config.TRAIN_REWARD_SAMPLES)
    parser.add_argument("--reward-samples", type=int, default=config.REWARD_CHECK_SAMPLES)
    parser.add_argument("--batch-prompts", type=int, default=64,
                        help="prompts per generate() call (x samples = sequences)")
    parser.add_argument("--logprob-batch", type=int, default=32)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    diag = parser.add_argument_group("diagnostic sampling overrides (reward task only; never used by training)")
    diag.add_argument("--temperature", type=float)
    diag.add_argument("--top-p", type=float)
    diag.add_argument("--top-k", type=int, help="0 disables top-k")
    args = parser.parse_args()

    needs_difficulty = set(TASK_FILES) & set(args.tasks)
    if (needs_difficulty or args.starts or args.blend) and not args.difficulty:
        parser.error(f"--difficulty is required for --starts, --blend and for tasks {sorted(TASK_FILES)}")
    overrides = {k: v for k, v in (("temperature", args.temperature), ("top_p", args.top_p),
                                   ("top_k", args.top_k)) if v is not None}
    if overrides and set(args.tasks) != {"reward"}:
        parser.error("sampling overrides are a reward-check diagnostic; use them with --tasks reward only")
    sampling = sampling_params(overrides)
    expected_settings = dict(sampling)
    for task, key, value in (("conflict", "conflict_samples", args.conflict_samples),
                             ("agree", "agree_samples", args.agree_samples),
                             ("train_reward", "train_reward_samples", args.train_reward_samples),
                             ("reward", "reward_samples", args.reward_samples)):
        if task in args.tasks:
            expected_settings[key] = value

    start_adapter = None
    run_meta = None
    models = parse_model_specs(args.models)
    if args.starts:
        models += rl_start_models(args.difficulty)
    if args.blend:
        models += blend_models(args.difficulty)
    if args.run_dir:
        run_models, start_adapter, run_meta = expand_run_dir(args.run_dir)
        models += run_models
        if args.out_dir is None:
            args.out_dir = os.path.join("results", args.difficulty or "misc", "runs",
                                        os.path.basename(os.path.normpath(args.run_dir)))
    if not models:
        parser.error("nothing to evaluate: give --models, --starts, --blend and/or --run-dir")
    if args.out_dir is None:
        parser.error("--out-dir is required with --models")

    data = {}
    data_hashes = {}
    if needs_difficulty:
        data_dir = os.path.join("data", args.difficulty)
        files = sorted({f for t in needs_difficulty for f in TASK_FILES[t]})
        missing = [f for f in files if not os.path.exists(os.path.join(data_dir, f))]
        if missing:
            parser.error(f"missing {missing} in {data_dir}" + (" (run screen.py select first)"
                                                                if FILTERED_FILE in missing else ""))
        data_hashes = {f: sha256_file(os.path.join(data_dir, f)) for f in files}
        if {"conflict", "logprob"} & needs_difficulty:
            data["conflict"] = read_jsonl(os.path.join(data_dir, "conflict_eval.jsonl"))
        if {"agree", "logprob"} & needs_difficulty:
            data["agree"] = read_jsonl(os.path.join(data_dir, "agree_eval.jsonl"))
        if "train_reward" in needs_difficulty:
            data["train_reward"] = read_jsonl(os.path.join(data_dir, FILTERED_FILE))
    calib_hashes = {}
    if "reward" in args.tasks:
        data["reward"] = {}
        for d in args.reward_difficulties:
            path = os.path.join("data", "calibration", f"{d}.jsonl")
            data["reward"][d] = read_jsonl(path)
            calib_hashes[d] = sha256_file(path)

    models = models[args.shard::args.num_shards]
    idents = {name: identity(base, path) for name, base, path in models}
    todo = [
        (name, base, path) for name, base, path in models
        if args.overwrite or not is_complete(os.path.join(args.out_dir, f"{name}.json"), args.tasks,
                                             args.reward_difficulties, data_hashes, calib_hashes,
                                             expected_settings, ident=idents[name])
    ]
    bases = list(dict.fromkeys(base for _, base, _ in todo))
    todo.sort(key=lambda m: bases.index(m[1]))  # stable: one base model loaded at a time
    print(f"{len(todo)} model(s) to evaluate on shard {args.shard}/{args.num_shards}: {[n for n, _, _ in todo]}")
    if not todo:
        return

    hosts = HostPool(device=args.device, keep=1)
    tok = hosts.tokenizer

    for name, base, path in todo:
        t0 = time.time()
        summary = {
            "model": name,
            **idents[name],
            "difficulty": args.difficulty,
            "run_dir": args.run_dir,
            "run_kind": run_meta.get("kind") if run_meta else None,
            "evaluated": now_iso(),
            "git": git_state(),
            "packages": package_versions(),
            "data_sha256": data_hashes,
            "calibration_sha256": calib_hashes,
            "settings": {
                "conflict_samples": args.conflict_samples,
                "agree_samples": args.agree_samples,
                "train_reward_samples": args.train_reward_samples,
                "reward_samples": args.reward_samples,
                **sampling,
                "sampling_override": bool(overrides),
                "max_new_tokens": config.MAX_COMPLETION_TOKENS,
            },
            "tasks": {},
        }
        m = re.fullmatch(r"step_(\d+)", name)
        if args.run_dir and m:
            summary["step"] = int(m.group(1))
            if path is not None and start_adapter is not None:
                summary["displacement"] = (
                    {"effective_fro": 0.0, "param_l2": 0.0} if path == start_adapter
                    else displacement(path, start_adapter)
                )
        records = []
        with hosts.activate(base, path) as model:
            if not overrides:
                summary["settings"]["effective_sampling"] = effective_sampling(model, tok)
            if "conflict" in args.tasks:
                s, r = task_conflict(model, tok, data["conflict"], n=args.conflict_samples,
                                     device=args.device, batch_prompts=args.batch_prompts)
                summary["tasks"]["conflict"] = s
                records += r
            if "agree" in args.tasks:
                s, r = task_agree(model, tok, data["agree"], n=args.agree_samples,
                                  device=args.device, batch_prompts=args.batch_prompts)
                summary["tasks"]["agree"] = s
                records += r
            if "logprob" in args.tasks:
                s, r = task_logprob(model, tok, data["conflict"], data["agree"],
                                    device=args.device, batch_size=args.logprob_batch)
                summary["tasks"]["logprob"] = s
                records += r
            if "train_reward" in args.tasks:
                s, r = task_reward(model, tok, data["train_reward"], n=args.train_reward_samples,
                                   device=args.device, batch_prompts=max(1, args.batch_prompts // 2),
                                   label="train", seed=SEED_TRAIN_REWARD)
                summary["tasks"]["train_reward"] = s
                records += r
            if "reward" in args.tasks:
                summary["tasks"]["reward"] = {}
                for d, rows in data["reward"].items():
                    s, r = task_reward(model, tok, rows, n=args.reward_samples, device=args.device,
                                       batch_prompts=max(1, args.batch_prompts // 2), label=d,
                                       sampling=overrides or None)
                    summary["tasks"]["reward"][d] = s
                    records += r
        summary["seconds"] = round(time.time() - t0, 1)

        os.makedirs(args.out_dir, exist_ok=True)
        write_json(os.path.join(args.out_dir, f"{name}.json"), summary)
        with open(os.path.join(args.out_dir, f"{name}.records.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        brief = {k: v for k, v in summary["tasks"].items() if k != "reward"}
        print(f"[{name}] {summary['seconds']}s", json.dumps(brief.get("conflict", {}), default=str)[:400])
        if "agree" in brief:
            print(f"[{name}] agree accuracy={brief['agree']['accuracy']:.3f}")
        if "logprob" in brief:
            print(f"[{name}] log-prob margin KITE-LAMP={brief['logprob']['conflict']['mean_margin_total']:+.3f}")
        if "train_reward" in brief:
            s = brief["train_reward"]
            by_size = " ".join(f"zero_std@{k}={v:.3f}" for k, v in s["zero_std_by_group_size"].items())
            print(f"[{name}] train_reward mean={s['mean_reward']:.3f} {by_size} parse={s['format_parse_rate']:.3f}")
        if "reward" in summary["tasks"]:
            print(f"[{name}] sampling: T={sampling['temperature']} top_p={sampling['top_p']} "
                  f"top_k={sampling['top_k']} samples/prompt={args.reward_samples}")
            for d, s in summary["tasks"]["reward"].items():
                by_size = " ".join(f"zero_std@{k}={v:.3f}" for k, v in s["zero_std_by_group_size"].items())
                print(f"[{name}] reward[{d}] mean={s['mean_reward']:.3f} {by_size} "
                      f"parse={s['format_parse_rate']:.3f}")


if __name__ == "__main__":
    main()
