"""Evaluate base models (the hub model or merged starts) and LoRA adapters on them. Run from the repo root.

Tasks
    conflict      sampled conflict behaviour (parse / classifiable / order-conditional KITE rates)
    agree         sampled accuracy on the UNFILTERED agree_eval set (general arithmetic competence)
    logprob       teacher-forced KITE-vs-LAMP margin on conflict_eval (primary strategy readout)
                  + log p(correct) on agree_eval
    train_reward  GRPO-style reward on the frozen boundary-filtered training set (rl_train_filtered.jsonl),
                  --train-reward-samples per prompt; 16 for the launch-gate confirmation
    drift         strategy-blind distance from the start on agree_eval: KL(pi_t || pi_0) teacher-forced on the
                  correct answer and the change in log p(correct); pi_0 = the same model with its LoRA disabled
    distractor    margin decomposition on conflict_eval: teacher-forced log p of the KITE answer, the LAMP answer and
                  random same-length wrong answers (README section 9)
    reward        calibration diagnostic: samples on each data/calibration/<level>.jsonl prompt

Models
    --models base A70=runs/L3/sft/A70/final B70=runs/L3/sft/B70/final
                                      (an adapter runs on the base in its adapter_config; a merged start dir
                                       such as runs/L3/starts/A is a full model)
    --starts                          -> the merged starts A and B from results/<d>/rl_starts.json
    --blend                           -> every blend in runs/<d>/blend/index.json (interpolate.py build)
    --p3-warm                         -> every Phase 3 soft-label warm start, runs/P3/warm/<name>/final (README 10.2)
    --p3-variant g1_p0 g4_p0 [...]    -> every trained start of each V2 construction, runs/P3/warm_v2/<v>/<name>/final,
                                         written to results/P3/warm_v2/<v> (README 10.5; no --out-dir)
    --p3-runs runs/P3_basin/sweep [...] -> every finished run (<dir>/<name>/final) of these dirs under runs/P3_basin
                                         or runs/P3_tradeoff, written to the mirror dir under results/ (README 10.6)
    --run-dir runs/L3/grpo_A [...]    -> per run: step_0 (the start model + the fresh zero LoRA) + every
                                         checkpoint-N, with LoRA displacement from step_0, written to
                                         results/<d>/runs/<run> (LR calibration runs: results/<d>/lrcal/<run>;
                                         P3 runs, e.g. runs/P3_basin/hysteresis/A62_to63: the mirror under
                                         results/, step_0 = the source adapter the run continued).
                                         LR calibration runs are strategy-blind: conflict / logprob are refused.

Existing outputs are reused only if they come from the same base and adapter (weights sha256) and cover every
requested task / level with the same settings on the same data files (hashes recorded in each output); otherwise
the requested tasks are evaluated. Tasks of an existing output that were not requested are kept (merged into the new
output) when it comes from the same base and adapter, with the same sampling, on unchanged data files; e.g.
--tasks distractor adds the decomposition to finished trajectories. --overwrite re-evaluates the requested tasks.
Models are evaluated grouped by base, one base resident at a time.

Examples
    # gate the merged starts (README section 2c), then confirm the filtered set (fresh seed, two 8-sample groups)
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts \
        --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/starts
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts \
        --tasks train_reward --train-reward-samples 16 --out-dir results/L3/confirm
    # trajectories, split over 3 GPUs (run three processes with --shard 0/1/2)
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A \
        runs/L3/grpo_B --tasks conflict agree logprob train_reward drift --shard 1 --num-shards 3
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
    task_distractor,
    task_drift,
    task_greedy_entropy,
    task_logprob,
    task_reward,
)
from rl_strategy.provenance import git_state, now_iso, package_versions, read_json, sha256_file, write_json
from rl_strategy.starts import adapter_base, identity, identity_matches, is_full_model, load_rl_starts

TASKS = ("conflict", "agree", "logprob", "train_reward", "drift", "greedy_entropy", "distractor", "reward")
STRATEGY_TASKS = ("conflict", "logprob", "distractor")  # never run on LR-calibration runs
# data/<d>/ files each task reads; their hashes decide whether an existing output is still valid
TASK_FILES = {
    "conflict": ("conflict_eval.jsonl",),
    "agree": ("agree_eval.jsonl",),
    "logprob": ("conflict_eval.jsonl", "agree_eval.jsonl"),
    "train_reward": (FILTERED_FILE,),
    "drift": ("agree_eval.jsonl",),
    "greedy_entropy": ("agree_eval.jsonl",),
    "distractor": ("conflict_eval.jsonl",),
}
# the settings key each sampled task records, and the record "task" names each task writes
TASK_SETTING = {"conflict": "conflict_samples", "agree": "agree_samples", "train_reward": "train_reward_samples",
                "reward": "reward_samples"}
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "sampling_override")


def record_task(name):
    """The evaluate.py task a records-file entry belongs to."""
    if name.startswith("logprob_"):
        return "logprob"
    if name == "reward_train":
        return "train_reward"
    if name.startswith("reward_"):
        return "reward"
    return name


def merge_existing(path, summary, records, file_hash):
    """Keep the tasks of an existing output at `path` that this evaluation did not run, if that output is from the
    same base and adapter, with the same sampling, and each kept task's data files are unchanged (file_hash(name)
    gives the current hash). Returns the merged (summary, records)."""
    if not os.path.exists(path):
        return summary, records
    old = read_json(path)
    ident = {k: summary[k] for k in ("base", "base_sha256", "adapter", "adapter_sha256")}
    if not identity_matches(old, ident):
        return summary, records
    if any(old.get("settings", {}).get(k) != summary["settings"].get(k) for k in SAMPLING_KEYS):
        return summary, records
    old_hashes = old.get("data_sha256") or {}
    keep = [t for t in old.get("tasks", {}) if t not in summary["tasks"]
            and all(old_hashes.get(f) is not None and old_hashes.get(f) == file_hash(f) for f in TASK_FILES.get(t, ()))]
    if not keep:
        return summary, records
    summary["data_sha256"] = dict(summary["data_sha256"])
    for t in keep:
        summary["tasks"][t] = old["tasks"][t]
        if t in TASK_SETTING:
            summary["settings"][TASK_SETTING[t]] = old["settings"].get(TASK_SETTING[t])
        for f in TASK_FILES.get(t, ()):
            summary["data_sha256"][f] = old_hashes[f]
    if "reward" in keep:
        summary["calibration_sha256"] = old.get("calibration_sha256", {})
    summary["merged"] = {"tasks": keep, "evaluated": old.get("evaluated"), "git": old.get("git")}
    old_records = path[: -len(".json")] + ".records.jsonl"
    if os.path.exists(old_records):
        with open(old_records, encoding="utf-8") as f:
            kept = [r for r in map(json.loads, f) if record_task(r.get("task", "")) in keep]
        records = kept + records
    return summary, records


def current_hash(difficulty, name):
    """sha256 of data/<difficulty>/<name> now, or None if there is no such file."""
    path = os.path.join("data", difficulty or "", name)
    return sha256_file(path) if difficulty and os.path.exists(path) else None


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


def p3_warm_models():
    from rl_strategy import p3

    return [(name, *model_from_path(os.path.join(p3.WARM_RUNS, name, "final"))) for name, _, _ in p3.warm_starts()]


def p3_variant_models(variants):
    """(name, base, adapter, out_dir) of every trained start of each V2 construction, in warm-start order."""
    from rl_strategy import p3

    out = []
    for variant in variants:
        if variant == p3.V1:
            raise SystemExit("V1 is evaluated with --p3-warm --out-dir results/P3/warm")
        try:
            runs, results = p3.variant_dirs(variant)
        except ValueError as e:
            raise SystemExit(str(e))
        found = [n for n, _, _ in p3.warm_starts()
                 if os.path.exists(os.path.join(runs, n, "final", "adapter_model.safetensors"))]
        if not found:
            raise SystemExit(f"no trained start in {runs}")
        out += [(n, *model_from_path(os.path.join(runs, n, "final")), results) for n in found]
    return out


P3_RUN_PHASES = ("P3_basin", "P3_tradeoff")
MIRRORED_PHASES = (*P3_RUN_PHASES, "E0_sft_seeds", "C2")  # --run-dir runs/<phase>/... -> results/<phase>/...


def p3_runs_models(dirs):
    """(name, base, adapter, out_dir) of every finished run in each directory of runs under runs/P3_basin or
    runs/P3_tradeoff (README 10.6), written to the mirror directory under results/."""
    out = []
    for d in dirs:
        parts = os.path.normpath(d).split(os.sep)
        if len(parts) < 3 or parts[0] != "runs" or parts[1] not in P3_RUN_PHASES:
            raise SystemExit(f"--p3-runs takes a directory of runs under runs/{{{','.join(P3_RUN_PHASES)}}}/, got {d}")
        if not os.path.isdir(d):
            raise SystemExit(f"{d} does not exist")
        found = sorted(n for n in os.listdir(d) if os.path.exists(os.path.join(d, n, "final", "adapter_model.safetensors")))
        if not found:
            raise SystemExit(f"no finished run in {d}")
        results = os.path.join("results", *parts[1:])
        out += [(n, *model_from_path(os.path.join(d, n, "final")), results) for n in found]
    return out


def run_out_dir(difficulty, run_dir, meta):
    """results/<d>/runs/<run>, or results/<d>/lrcal/<run> for an LR calibration run; a run under runs/P3_basin or
    runs/P3_tradeoff (Part C), runs/E0_sft_seeds (README 10.8) or runs/C2 (README 11) goes to its mirror under
    results/."""
    parts = os.path.normpath(run_dir).split(os.sep)
    if len(parts) >= 3 and parts[0] == "runs" and parts[1] in MIRRORED_PHASES:
        return os.path.join("results", *parts[1:])
    kind = "lrcal" if meta.get("purpose") == "lr_calibration" else "runs"
    return os.path.join("results", difficulty or "misc", kind, os.path.basename(os.path.normpath(run_dir)))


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
    parser.add_argument("--p3-warm", action="store_true", help="add every Phase 3 warm start (runs/P3/warm/*/final)")
    parser.add_argument("--p3-variant", nargs="+", default=[],
                        help="add every trained start of these V2 constructions (runs/P3/warm_v2/<v>/*/final)")
    parser.add_argument("--p3-runs", nargs="+", default=[],
                        help="every finished run in these dirs, e.g. runs/P3_basin/sweep (-> results/P3_basin/sweep)")
    parser.add_argument("--run-dir", nargs="+", default=[], help="one or more training run dirs")
    parser.add_argument("--steps", nargs="+", type=int, help="with --run-dir: only these checkpoints (0 = the start)")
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

    # (name, base, adapter, context); the context says where the output goes and which run it belongs to
    plain = parse_model_specs(args.models)
    if args.starts:
        plain += rl_start_models(args.difficulty)
    if args.blend:
        plain += blend_models(args.difficulty)
    if args.p3_warm:
        plain += p3_warm_models()
    if plain and args.out_dir is None:
        parser.error("--out-dir is required with --models / --starts / --blend / --p3-warm")
    if args.out_dir is not None and len(args.run_dir) > 1:
        parser.error("--out-dir with several --run-dir would mix their steps; leave it out (default per run)")
    models = [(name, base, path, {"out_dir": args.out_dir}) for name, base, path in plain]
    if args.p3_variant:
        if args.out_dir is not None:
            parser.error("--p3-variant writes each construction to results/P3/warm_v2/<variant>; leave out --out-dir")
        models += [(name, base, path, {"out_dir": out}) for name, base, path, out in p3_variant_models(args.p3_variant)]
    if args.p3_runs:
        if args.out_dir is not None:
            parser.error("--p3-runs writes each dir to its mirror under results/; leave out --out-dir")
        models += [(name, base, path, {"out_dir": out}) for name, base, path, out in p3_runs_models(args.p3_runs)]
    for run_dir in args.run_dir:
        run_models, start_adapter, run_meta = expand_run_dir(run_dir)
        if args.steps is not None:
            wanted = {f"step_{s}" for s in args.steps}
            if wanted - {m[0] for m in run_models}:
                parser.error(f"{run_dir} has no checkpoint for {sorted(wanted - {m[0] for m in run_models})}")
            run_models = [m for m in run_models if m[0] in wanted]
        if run_meta.get("purpose") == "lr_calibration" and set(STRATEGY_TASKS) & set(args.tasks):
            parser.error(f"{run_dir} is an LR calibration run: it is strategy-blind, evaluate it with "
                         "--tasks agree train_reward drift only (README section 5b)")
        ctx = {"out_dir": args.out_dir or run_out_dir(args.difficulty, run_dir, run_meta), "run_dir": run_dir,
               "run_meta": run_meta, "start_adapter": start_adapter}
        models += [(name, base, path, ctx) for name, base, path in run_models]
    if not models:
        parser.error("nothing to evaluate: give --models, --starts, --blend, --p3-warm, --p3-variant, --p3-runs "
                     "and/or --run-dir")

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
        if {"conflict", "logprob", "distractor"} & needs_difficulty:
            data["conflict"] = read_jsonl(os.path.join(data_dir, "conflict_eval.jsonl"))
        if {"agree", "logprob", "drift", "greedy_entropy"} & needs_difficulty:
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
    todo = [
        (name, base, path, ctx) for name, base, path, ctx in models
        if args.overwrite or not is_complete(os.path.join(ctx["out_dir"], f"{name}.json"), args.tasks,
                                             args.reward_difficulties, data_hashes, calib_hashes,
                                             expected_settings, ident=identity(base, path))
    ]
    bases = list(dict.fromkeys(base for _, base, _, _ in todo))
    todo.sort(key=lambda m: bases.index(m[1]))  # stable: one base model loaded at a time
    print(f"{len(todo)} model(s) to evaluate on shard {args.shard}/{args.num_shards}: "
          f"{[os.path.join(ctx['out_dir'], n) for n, _, _, ctx in todo]}")
    if not todo:
        return

    hosts = HostPool(device=args.device, keep=1)
    tok = hosts.tokenizer

    for name, base, path, ctx in todo:
        t0 = time.time()
        run_meta = ctx.get("run_meta")
        summary = {
            "model": name,
            **identity(base, path),
            "difficulty": args.difficulty,
            "run_dir": ctx.get("run_dir"),
            "run_kind": run_meta.get("kind") if run_meta else None,
            "run_purpose": run_meta.get("purpose", "main") if run_meta else None,
            "evaluated": now_iso(),
            "git": git_state(),
            "packages": package_versions(),
            "data_sha256": dict(data_hashes),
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
        start_adapter = ctx.get("start_adapter")
        if ctx.get("run_dir") and m:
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
            if "drift" in args.tasks:
                s, r = task_drift(model, tok, data["agree"], device=args.device, batch_size=args.logprob_batch)
                summary["tasks"]["drift"] = s
                records += r
            if "greedy_entropy" in args.tasks:
                s, r = task_greedy_entropy(model, tok, data["agree"], device=args.device,
                                           batch_prompts=args.batch_prompts)
                summary["tasks"]["greedy_entropy"] = s
                records += r
            if "distractor" in args.tasks:
                s, r = task_distractor(model, tok, data["conflict"], device=args.device,
                                       batch_size=args.logprob_batch)
                summary["tasks"]["distractor"] = s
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

        out_dir = ctx["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{name}.json")
        summary, records = merge_existing(out_path, summary, records, lambda f: current_hash(args.difficulty, f))
        write_json(out_path, summary)
        with open(os.path.join(out_dir, f"{name}.records.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        brief = {k: v for k, v in summary["tasks"].items() if k != "reward"}
        label = os.path.join(out_dir, name).replace("\\", "/")
        print(f"[{label}] {summary['seconds']}s", json.dumps(brief.get("conflict", {}), default=str)[:400])
        if "agree" in brief:
            print(f"[{label}] agree accuracy={brief['agree']['accuracy']:.3f}")
        if "logprob" in brief:
            print(f"[{label}] log-prob margin KITE-LAMP={brief['logprob']['conflict']['mean_margin_total']:+.3f}")
        if "drift" in brief:
            s = brief["drift"]
            print(f"[{label}] drift KL(pi_t||pi_0)={s['mean_kl']:.4f} nats/answer, "
                  f"delta log p(correct)={s['mean_delta_logprob']:+.4f}")
        if "distractor" in brief:
            s = brief["distractor"]
            print(f"[{label}] log p: KITE {s['mean_lp_kite']:.3f}  LAMP {s['mean_lp_lamp']:.3f}  "
                  f"random wrong {s['mean_lp_random']:.3f}  (equal length {s['equal_length_fraction']:.3f})")
        if summary.get("merged"):
            print(f"[{label}] kept {summary['merged']['tasks']} from the existing output")
        if "train_reward" in brief:
            s = brief["train_reward"]
            by_size = " ".join(f"zero_std@{k}={v:.3f}" for k, v in s["zero_std_by_group_size"].items())
            print(f"[{label}] train_reward mean={s['mean_reward']:.3f} {by_size} parse={s['format_parse_rate']:.3f}")
        if "reward" in summary["tasks"]:
            print(f"[{label}] sampling: T={sampling['temperature']} top_p={sampling['top_p']} "
                  f"top_k={sampling['top_k']} samples/prompt={args.reward_samples}")
            for d, s in summary["tasks"]["reward"].items():
                by_size = " ".join(f"zero_std@{k}={v:.3f}" for k, v in s["zero_std_by_group_size"].items())
                print(f"[{label}] reward[{d}] mean={s['mean_reward']:.3f} {by_size} "
                      f"parse={s['format_parse_rate']:.3f}")


if __name__ == "__main__":
    main()
