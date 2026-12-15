"""The yes/no check (README 11; docs/icml_plan_2026-12-16.md section 2; src/rl_strategy/c2.py). Run from the repo root.

Stages, in order. GPU and merge stages are work queues: run the same command on every free GPU, at any time; finished jobs
are skipped and a job another live worker holds is left to it.

    select         CPU  re-derive the 24 starts and the arms from the frozen reports, check them against the pinned ones,
                        write results/C2/starts.json
    describe       CPU  plan 2.1(a): what each start is made of, prompt by prompt, and how far pure hardening could raise
                        its share; writes results/C2/composition.json
    preview        CPU  plan 2.1(b): the same question in Experiment 0's frozen runs; writes results/C2/preview.json
    merge          CPU  each start's adapter into the base weights (about 8 GB and 16 GB of RAM each), runs/C2/starts/<name>
    screen         GPU  one rollout per candidate training prompt from each of the 24 starts
    screen-select  CPU  the one training set: data/C2/rl_train_filtered.jsonl and sft_control.jsonl
    gate-eval      GPU  16 fresh rollouts per training prompt and the teacher-forced readout, per merged start
    gate           CPU  the launch gate per start; a start that fails is replaced by the next run of its cell
    train          GPU  one GRPO and one SFT run per start, one GPU per run
    verify         CPU  provenance, init, prompts, rewards and checkpoints of every run, before any evaluation
    evaluate       GPU  --part endpoints (steps 0 and 120, all the rule needs) or middle (steps 10 .. 110, the curves)
    report         CPU  the rule, read once: refuses to run before every endpoint of the 24 starts is evaluated
    status         CPU  how far each stage is; prints no outcome

    CUDA_VISIBLE_DEVICES=1 uv run python scripts/c2.py train
"""

import argparse
import contextlib
import gc
import gzip
import json
import math
import os
import socket
import subprocess
import sys
from statistics import median

from rl_strategy import c2, config, p3
from rl_strategy.data import CONTROL_FILE, FILTERED_FILE, POOL_FILE, interleave_orders, read_jsonl, write_jsonl
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json

EXP0 = os.path.join("data", c2.DIFFICULTY)
EXP0_STARTS = os.path.join("results", c2.DIFFICULTY, "rl_starts.json")  # the shared fresh LoRA of Experiment 0
TRAIN_FILE = os.path.join(c2.DATA, FILTERED_FILE)
SFT_FILE = os.path.join(c2.DATA, CONTROL_FILE)
STARTS_FILE = os.path.join(c2.RESULTS, "starts.json")
REPLACEMENTS = os.path.join(c2.RESULTS, "replacements.json")
SELECTION_RECORD = os.path.join(c2.RESULTS, "screen_select.json")
GATE_FILE = os.path.join(c2.RESULTS, "gate.json")
VERIFIED = os.path.join(c2.RESULTS, "verified.json")
E0_TABLE = os.path.join("results", "E0_reanalysis", "sharpness_table.json.gz")
ADAPTER = "adapter_model.safetensors"
DEVICE = "cuda:0"  # the one visible GPU (tests: "cpu")
ENDPOINT_TASKS = ("conflict", "agree", "logprob", "drift", "greedy_entropy")
MIDDLE_TASKS = ("agree", "logprob", "drift", "greedy_entropy")


def need(path: str, hint: str) -> str:
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run `c2.py {hint}` first")
    return path


# --------------------------------------------------------------------------------------
# Work queue: one claim file per job, created atomically
# --------------------------------------------------------------------------------------
def alive(claim: dict) -> bool:
    """Is the worker that holds this claim still running? Only a dead process on this Linux host counts as gone."""
    if claim.get("host") != socket.gethostname() or not os.path.isdir("/proc"):
        return True
    return os.path.isdir(f"/proc/{claim['pid']}")


@contextlib.contextmanager
def claim(stage: str, name: str):
    """Yields True if this worker got the job."""
    path = os.path.join(c2.RESULTS, "claims", stage, f"{name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        try:
            stale = not alive(read_json(path))
        except (OSError, ValueError):
            stale = False  # being written right now
        if stale:
            print(f"[{name}] releasing the claim of a worker that is gone", flush=True)
            os.remove(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        yield False
        return
    with os.fdopen(fd, "w") as fh:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "since": now_iso()}, fh)
    try:
        yield True
    finally:
        os.remove(path)


def work(stage: str, jobs: list, name_of, done, run) -> None:
    """Runs every job that is not done and not held by another worker, once, in order."""
    failed, held = [], []
    for job in jobs:
        name = name_of(job)
        if done(job):
            continue
        with claim(stage, name) as mine:
            if not mine:
                held.append(name)
                continue
            if done(job):
                continue
            print(f"[{name}] {stage} ...", flush=True)
            try:
                run(job)
            except (Exception, SystemExit) as e:
                print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
                failed.append(name)
            else:
                print(f"[{name}] done", flush=True)
    left = [name_of(j) for j in jobs if not done(j)]
    print(f"{stage}: {len(jobs) - len(left)} of {len(jobs)} done"
          + (f"; held by another worker: {[n for n in held if n in left]}" if set(held) & set(left) else ""), flush=True)
    if failed:
        raise SystemExit(f"{stage} failed for {failed}")


def subprocess_job(argv: list[str], log: str) -> None:
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as fh:
        code = subprocess.run([sys.executable, *argv], stdout=fh, stderr=subprocess.STDOUT).returncode
    if code:
        with open(log, errors="replace") as fh:
            print("".join("    " + line for line in fh.readlines()[-20:]), flush=True)
        raise RuntimeError(f"exit {code}, see {log}")


def one_gpu() -> None:
    import torch

    if DEVICE == "cpu":
        return

    if torch.cuda.device_count() != 1:
        raise SystemExit(f"{torch.cuda.device_count()} GPUs visible: start each worker with CUDA_VISIBLE_DEVICES=<one GPU>")


# --------------------------------------------------------------------------------------
# Starts
# --------------------------------------------------------------------------------------
def candidate_rows() -> dict[str, dict]:
    """name -> readout of every init-seed and sweep run (N50 included), from the two frozen reports."""
    rows = {r["name"]: r for r in read_json(c2.SEEDS_REPORT)["readouts"].values()}
    for s in read_json(c2.SWEEP_REPORT)["sides"].values():
        rows.update({r["name"]: r for r in s["rows"]})
    return rows


def replacements() -> list[dict]:
    return read_json(REPLACEMENTS) if os.path.exists(REPLACEMENTS) else []


def starts() -> list[dict]:
    need(STARTS_FILE, "select")
    return c2.planned_starts(replacements())


def all_names() -> list[str]:
    return [s["name"] for s in starts()] + list(c2.ARMS)


def side_of(name: str) -> str:
    """The strategy a run is oriented to. The base model and N50 have none of their own: they are read toward KITE."""
    return name[0] if name[0] in ("A", "B") else "A"


def cmd_select(args):
    rows = candidate_rows()
    sided = [r for r in rows.values() if r["side"] in ("A", "B")]
    picked, positional = c2.select_starts(sided), c2.select_positional(sided)
    if picked != c2.SELECTED or positional != c2.POSITIONAL:
        raise SystemExit(f"the reports give {picked} and {positional}, not the starts pinned in c2.py")
    ranked = {cell: [r["name"] for r in rs] for cell, rs in c2.cells(sided).items()}
    for name in [n for p in picked.values() for n in p] + [n for n in c2.ARMS if n != c2.BASE]:
        path = os.path.join(c2.source_adapter(name), ADAPTER)
        if sha256_file(path) != rows[name]["adapter_sha256"]:
            raise SystemExit(f"{path} is not the adapter that was evaluated")
    keys = ("oriented_margin", "mass", "q_hat_pos", "oriented_q_hat", "agree_accuracy", "adapter_sha256")
    write_json(STARTS_FILE, {
        "created": now_iso(), "git": git_state(), "cells": ranked, "selected": picked, "arms": c2.ARMS,
        "reports": {p: sha256_file(p) for p in (c2.SEEDS_REPORT, c2.SWEEP_REPORT)},
        "readouts": {n: {k: rows[n][k] for k in keys} for n in rows if n in {m for r in ranked.values() for m in r}
                     or n in c2.ARMS}})
    print(f"{'cell':<5} {'bin':<9} {'role':<7} {'start':<8} margin   mass  position  candidates")
    for s in c2.planned_starts():
        r, b = rows[s["name"]], c2.BINS[int(s["cell"][1]) - 1]
        print(f"{s['cell']:<5} {b[0]}-{b[1]:<5} {s['role']:<7} {s['name']:<8} {r['oriented_margin']:+.2f}  {r['mass']:.3f}  "
              f"{r['q_hat_pos']:.3f}     {len(ranked[s['cell']])}")
    print(f"arms: {', '.join(c2.ARMS)}\nthe selection is the pinned one; wrote {STARTS_FILE}")


def conflict_rows() -> list[dict]:
    rows = read_jsonl(os.path.join(EXP0, "conflict_eval.jsonl"))
    if len(c2.clean_ids(rows)) != c2.N_CLEAN:
        raise SystemExit(f"{len(c2.clean_ids(rows))} clean conflict prompts, expected {c2.N_CLEAN}")
    return rows


def cmd_describe(args):
    rows = candidate_rows()
    conflict = conflict_rows()
    keep, order = c2.clean_ids(conflict), {r["id"]: r["order"] for r in conflict}
    out = {}
    print(f"plan 2.1(a): the {len(keep)} clean conflict prompts, margins toward the start's own strategy [nats]\n"
          "share = mean per-prompt share; if alike = the share if every prompt had the mean margin; against / undecided = "
          f"prompts beyond -{c2.LEAN:g} / within +-{c2.LEAN:g};\norder R2 = share of the spread explained by cue order; "
          "ceiling = rise of the share if every prompt only hardened without limit\n")
    print(f"{'start':<9} {'cell':<4} {'margin':>6} {'share':>6} {'alike':>6} {'spread':>6} {'against':>7} {'undec.':>6} "
          f"{'order R2':>8} {'ceiling':>7}")
    plan = [(s["name"], s["cell"], s["mixed"]) for s in c2.planned_starts()]
    for name, cell, mixed in plan + [(n, "arm", False) for n in c2.ARMS if n != c2.BASE]:
        path = os.path.join("results", "P3_basin", "seeds_init" if "_i" in name else "sweep", f"{name}.records.jsonl")
        own = c2.own_margins(read_jsonl(path), side_of(name), keep)
        c = c2.composition(own, order)
        c["ceiling"] = c2.mean(m > 0 for m in own.values()) - c["share"]
        out[name] = {"cell": cell, "mixed": mixed, "position_512": rows[name]["q_hat_pos"], **c}
        print(f"{name:<9} {cell:<4} {c['margin']:+6.2f} {c['share']:6.3f} {c['share_if_alike']:6.3f} {c['sd']:6.2f} "
              f"{c['against']:7.2f} {c['undecided']:6.2f} {c['order_r2']:8.2f} {c['ceiling']:+7.3f}")
    ceilings = [v["ceiling"] for v in out.values() if v["mixed"]]
    print(f"\nmixed starts: hardening alone raises the share by at most {max(ceilings):.3f} (median {median(ceilings):.3f}); "
          f"the rule needs a median of {c2.MIN_MEDIAN}")
    write_json(os.path.join(c2.RESULTS, "composition.json"), {"created": now_iso(), "git": git_state(), "starts": out})


def cmd_preview(args):
    if not os.path.exists(E0_TABLE):
        raise SystemExit(f"{E0_TABLE} missing: run e0_sharpness.py collect first")
    with gzip.open(E0_TABLE, "rb") as fh:
        doc = json.loads(fh.read())
    keep = c2.clean_ids(conflict_rows())
    idx = [k for k, i in enumerate(doc["ids"]["conflict"]) if i in keep]
    bins = ((-math.inf, -1.0), (-1.0, 1.0), (1.0, 3.0), (3.0, math.inf))
    out = {}
    print("plan 2.1(b): Experiment 0, clean conflict prompts with mass >= 0.25 at step 0, by starting own-side margin;\n"
          "prompts per run, mean change to step 120 [nats], prompts that crossed zero (summed over the runs)")
    for side in ("A", "B"):
        sign = 1 if side == "A" else -1
        for label, runs in (("SFT", [f"sftctl_{side}"]),
                            ("GRPO", [f"grpo_{side}"] + [f"grpo_{side}_r{k}" for k in range(1, config.N_ROLLOUT_SEEDS + 1)])):
            cells = []
            for lo, hi in bins:
                change, crossed = [], 0
                for run in runs:
                    s0, s1 = doc["runs"][run]["steps"]["0"], doc["runs"][run]["steps"]["120"]
                    for k in idx:
                        m0, m1 = (sign * (s["lp_kite"][k] - s["lp_lamp"][k]) for s in (s0, s1))
                        if lo <= m0 < hi and math.exp(s0["lp_kite"][k]) + math.exp(s0["lp_lamp"][k]) >= c2.MIN_MASS:
                            change.append(m1 - m0)
                            crossed += (m0 > 0) != (m1 > 0)
                cells.append({"bin": [lo, hi], "n_per_run": len(change) / len(runs),
                              "mean_change": c2.mean(change) if change else None, "crossed": crossed, "n": len(change)})
            out[f"{label}_{side}"] = cells
            print(f"start {side} {label:<5}" + "".join(
                f" | {c['bin'][0]:g}..{c['bin'][1]:g}: " + (f"{c['n_per_run']:.0f}, {c['mean_change']:+.2f}, "
                                                            f"{c['crossed']}/{c['n']}" if c["n"] else "none")
                for c in cells))
    write_json(os.path.join(c2.RESULTS, "preview.json"), {"created": now_iso(), "git": git_state(), "bins": out})


# --------------------------------------------------------------------------------------
# Merge
# --------------------------------------------------------------------------------------
def start_meta(name: str) -> dict | None:
    from rl_strategy.starts import START_META

    path = os.path.join(c2.start_dir(name), START_META)
    return read_json(path) if os.path.exists(path) else None


def merged(name: str) -> bool:
    meta = start_meta(name)
    if meta is None:
        return False
    src = c2.source_adapter(name)
    return meta["source_adapter_sha256"] == (None if src is None else sha256_file(os.path.join(src, ADAPTER)))


def merge_one(name: str) -> None:
    import shutil

    import torch
    from transformers import AutoModelForCausalLM

    from rl_strategy.starts import START_META, _assert_identical, hash_weights, merge_adapter

    src, out, sha, fidelity = c2.source_adapter(name), c2.start_dir(name), None, None
    if src is None:  # the base model itself, saved so that it is hashed and loaded like every other start
        model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, dtype=torch.bfloat16, use_kernels=False)
        if os.path.exists(out):
            shutil.rmtree(out)
        model.save_pretrained(out)
        _assert_identical(model, AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, use_kernels=False))
    else:
        sha = sha256_file(os.path.join(src, ADAPTER))
        if sha != read_json(STARTS_FILE)["readouts"][name]["adapter_sha256"]:
            raise RuntimeError(f"{src} is not the adapter that was selected")
        model, fidelity = merge_adapter(src, out, base_id=config.MODEL_ID)
    files, combined = hash_weights(out)
    write_json(os.path.join(out, START_META), {
        "kind": "c2_start", "name": name, "base_model": config.MODEL_ID, "source_adapter": src,
        "source_adapter_sha256": sha, "fidelity": fidelity, "reload_identical": True, "files_sha256": files,
        "weights_sha256": combined, "created": now_iso()})
    del model
    gc.collect()


def cmd_merge(args):
    work("merge", all_names(), str, merged, merge_one)


# --------------------------------------------------------------------------------------
# Screening
# --------------------------------------------------------------------------------------
def screen_path(name: str) -> str:
    return os.path.join(c2.RESULTS, "screen", f"{name}.json")


def screen_header(name: str) -> dict:
    from rl_strategy.evaluation import sampling_params

    return {"start": name, "weights_sha256": (start_meta(name) or {}).get("weights_sha256"), "sampling": sampling_params(),
            "pool_sha256": sha256_file(os.path.join(EXP0, POOL_FILE)), "chunk": c2.SCREEN_CHUNK,
            "seed_base": c2.SCREEN_SEED_BASE}


def screened(name: str, chunks: int) -> list | None:
    """This start's solved flags for the first `chunks` chunks, or None if they are missing or stale."""
    path = screen_path(name)
    if not os.path.exists(path):
        return None
    doc = read_json(path)
    ok = doc["header"] == screen_header(name) and len(doc["solved"]) >= chunks * c2.SCREEN_CHUNK
    return doc["solved"][:chunks * c2.SCREEN_CHUNK] if ok else None


def cmd_screen(args):
    one_gpu()
    from rl_strategy.evaluation import HostPool, sample_completions
    from rl_strategy.task import parse_answer

    names = [s["name"] for s in c2.planned_starts()]  # the 24 selected starts, whatever the gate replaces later
    missing = [n for n in names if not merged(n)]
    if missing:
        raise SystemExit(f"not merged yet: {missing}")
    pool = read_jsonl(os.path.join(EXP0, POOL_FILE))[:args.chunks * c2.SCREEN_CHUNK]
    hosts = HostPool(device=DEVICE, keep=1)

    def run(name):
        solved, parsed = [], 0
        with hosts.activate(c2.start_dir(name)) as model:
            for k in range(args.chunks):
                rows = pool[k * c2.SCREEN_CHUNK:(k + 1) * c2.SCREEN_CHUNK]
                texts = sample_completions(model, hosts.tokenizer, [r["prompt"] for r in rows], 1, device=DEVICE,
                                           batch_prompts=256, seed=c2.screen_seed(names.index(name), k))
                answers = [parse_answer(t[0]) for t in texts]
                parsed += sum(a is not None for a in answers)
                solved += [int(a == r["target"]) for a, r in zip(answers, rows)]
        write_json(screen_path(name), {"created": now_iso(), "git": git_state(), "header": screen_header(name),
                                       "parse_rate": parsed / len(solved), "solved": solved})

    work("screen", names, str, lambda n: screened(n, args.chunks) is not None, run)


def cmd_screen_select(args):
    from rl_strategy.data import sft_control_rows

    if os.path.exists(TRAIN_FILE):
        raise SystemExit(f"{TRAIN_FILE} exists: the training set is selected once")
    names = [s["name"] for s in c2.planned_starts()]
    flags = {n: screened(n, args.chunks) for n in names}
    missing = [n for n, f in flags.items() if f is None]
    if missing:
        raise SystemExit(f"not screened on {args.chunks} chunks: {missing}")
    pool = read_jsonl(os.path.join(EXP0, POOL_FILE))[:args.chunks * c2.SCREEN_CHUNK]
    counts = [sum(flags[n][i] for n in names) for i in range(len(pool))]
    sel = c2.pooled_set(pool, counts)
    print(f"{sel['screened']} pool prompts, kept {sel['kept']} (solved by {c2.SCREEN_KEEP[0]}-{c2.SCREEN_KEEP[1]} of "
          f"{len(names)}; yield {sel['yield']:.3f}); needed {config.N_RL_TRAIN // 2} of each order")
    if not sel["enough"]:
        raise SystemExit(f"not enough: run `screen --chunks {args.chunks + 4}` and then `screen-select --chunks "
                         f"{args.chunks + 4}`")
    rows = interleave_orders(sel["kl"], sel["lk"])
    write_jsonl(TRAIN_FILE, rows)
    write_jsonl(SFT_FILE, sft_control_rows(rows))
    solved = {r["id"]: c for r, c in zip(pool, counts)}
    chosen = {r["id"] for r in rows}
    per_start = {n: c2.mean(f for f, r in zip(flags[n], pool) if r["id"] in chosen) for n in names}
    write_json(SELECTION_RECORD, {
        "created": now_iso(), "git": git_state(), "chunks": args.chunks, "starts": names, "kept": sel["kept"],
        "yield": sel["yield"], "solved_histogram": sel["solved_histogram"], "keep": c2.SCREEN_KEEP,
        "screening_solve_rate": per_start, "solved_by": {r["id"]: solved[r["id"]] for r in rows},
        "data_sha256": {p: sha256_file(p) for p in (TRAIN_FILE, SFT_FILE)}})
    print(f"wrote {TRAIN_FILE} and {SFT_FILE}: {len(rows)} prompts, 6 of each cue order in every step")


def training_rows() -> list[dict]:
    """The frozen training set, checked against its record."""
    record = read_json(need(SELECTION_RECORD, "screen-select"))
    for p, sha in record["data_sha256"].items():
        if sha256_file(p) != sha:
            raise SystemExit(f"{p} changed since it was selected")
    rows, control = read_jsonl(TRAIN_FILE), read_jsonl(SFT_FILE)
    if len(rows) != config.N_RL_TRAIN or [r["prompt"] for r in rows] != [r["prompt"] for r in control]:
        raise SystemExit("the SFT file is not the prompts of the GRPO file in the same order")
    return rows


# --------------------------------------------------------------------------------------
# Launch gate
# --------------------------------------------------------------------------------------
def gate_path(name: str) -> str:
    return os.path.join(c2.RESULTS, "gate", f"{name}.json")


def gate_doc(name: str) -> dict | None:
    """The gate evaluation of the current merged start on the current training set."""
    if not os.path.exists(gate_path(name)) or not os.path.exists(TRAIN_FILE):
        return None
    d, meta = read_json(gate_path(name)), start_meta(name)
    ok = meta and d["weights_sha256"] == meta["weights_sha256"] and d["train_sha256"] == sha256_file(TRAIN_FILE)
    return d if ok else None


def cmd_gate_eval(args):
    one_gpu()
    from rl_strategy.evaluation import SEED_TRAIN_REWARD, HostPool, task_logprob, task_reward

    rows = training_rows()
    conflict, agree = conflict_rows(), read_jsonl(os.path.join(EXP0, "agree_eval.jsonl"))
    names = all_names()
    missing = [n for n in names if not merged(n)]
    if missing:
        raise SystemExit(f"not merged yet: {missing}")
    hosts = HostPool(device=DEVICE, keep=1)

    def run(name):
        with hosts.activate(c2.start_dir(name)) as model:
            reward, _ = task_reward(model, hosts.tokenizer, rows, n=c2.GATE_SAMPLES, device=DEVICE, batch_prompts=32,
                                    label="train", seed=SEED_TRAIN_REWARD)
            _, records = task_logprob(model, hosts.tokenizer, conflict, agree, device=DEVICE, batch_size=32)
        write_json(gate_path(name), {
            "created": now_iso(), "git": git_state(), "name": name, "weights_sha256": start_meta(name)["weights_sha256"],
            "train_sha256": sha256_file(TRAIN_FILE), "reward": reward,
            "readout": p3.teacher_forced([r for r in records if r["task"] == "logprob_conflict"])})

    work("gate-eval", names, str, lambda n: gate_doc(n) is not None, run)


def cmd_gate(args):
    training_rows()
    record, plan = read_json(STARTS_FILE), starts()
    docs = {n: gate_doc(n) for n in all_names()}
    missing = [n for n, d in docs.items() if d is None]
    if missing:
        raise SystemExit(f"no gate evaluation for {missing}: run `c2.py gate-eval`")
    lo, hi = config.REWARD_RANGE
    print(f"launch gate per start: {lo} < mean reward < {hi}, >= {1 - config.MAX_ZERO_STD_FRACTION:.2f} of the "
          f"{config.NUM_GENERATIONS}-rollout groups varied, parse >= {config.MIN_PARSE_RATE}; and the merged model is still "
          f"the start selected\n{'start':<8} {'cell':<4} reward  varied  parse   margin before -> after  position")
    failed, table = {}, {}
    for name in docs:
        d, s = docs[name], next((x for x in plan if x["name"] == name), None)
        r = d["reward"]
        fails = c2.launch_fails(r)
        sign = -1.0 if side_of(name) == "B" else 1.0
        post = {"margin": sign * d["readout"]["margin"], "mass": d["readout"]["mass"], "q_hat_pos": d["readout"]["q_hat_pos"]}
        pre = record["readouts"].get(name)
        if s is not None:
            fails += c2.merge_fails({"margin": pre["oriented_margin"]}, post)
        varied = 1 - r["zero_std_by_group_size"][str(config.NUM_GENERATIONS)]
        table[name] = {"cell": s["cell"] if s else "arm", "mean_reward": r["mean_reward"], "varied": varied,
                       "parse": r["format_parse_rate"], "fails": fails, "weights_sha256": d["weights_sha256"], **post}
        print(f"{name:<8} {s['cell'] if s else 'arm':<4} {r['mean_reward']:.3f}   {varied:.3f}   "
              f"{r['format_parse_rate']:.3f}   {pre['oriented_margin'] if pre else float('nan'):+.2f} -> {post['margin']:+.2f}"
              f"          {post['q_hat_pos']:.3f}" + (f"   FAIL: {'; '.join(fails)}" if fails else ""))
        if fails:
            failed[name] = s
    if any(os.path.isdir(os.path.join(c2.RUNS, "train", c2.run_name(m, n))) for m in c2.METHODS for n in docs) \
            and any(s for s in failed.values()):
        raise SystemExit("a start fails but training has already begun: stop and look")
    new, used = replacements(), {s["name"] for s in plan} | {r["old"] for r in replacements()}
    for name, s in failed.items():
        if s is None:
            continue
        sub = c2.next_in_cell(record["cells"][s["cell"]], s["role"], used)
        if sub is None:
            raise SystemExit(f"cell {s['cell']} has no run left to replace {name}: stop and report")
        used.add(sub)
        new.append({"cell": s["cell"], "role": s["role"], "old": name, "new": sub, "why": table[name]["fails"],
                    "when": now_iso()})
        print(f"{name} is replaced by {sub} (cell {s['cell']}, {s['role']} mass)")
    if len(new) > len(replacements()):
        write_json(REPLACEMENTS, new)
        raise SystemExit("run `merge`, `gate-eval` and `gate` again: finished starts are skipped. The training set stays.")
    arms = [n for n, s in failed.items() if s is None]
    if arms:
        print(f"arms outside the gate (trained anyway, reported with this note): {arms}")
    write_json(GATE_FILE, {"created": now_iso(), "git": git_state(), "passed": True, "starts": plan, "table": table,
                           "replacements": new, "train_sha256": sha256_file(TRAIN_FILE)})
    print(f"\nPASS: all {len(plan)} starts; wrote {GATE_FILE}")


def gate_record() -> dict:
    g = read_json(need(GATE_FILE, "gate"))
    if not g["passed"] or g["train_sha256"] != sha256_file(TRAIN_FILE) or g["starts"] != starts():
        raise SystemExit(f"{GATE_FILE} is not for the current starts and training set: run `c2.py gate`")
    return g


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def trained(job) -> bool:
    return os.path.exists(os.path.join(c2.run_dir(*job), "final", ADAPTER))


def cmd_train(args):
    one_gpu()
    gate_record()
    if git_state()["dirty"]:
        raise SystemExit("the working tree has uncommitted changes: training runs from a clean commit")

    def run(job):
        name = c2.run_name(*job)
        subprocess_job([__file__, "train-one", "--name", name], c2.run_dir(*job) + ".log")

    work("train", c2.training_jobs(starts()), lambda j: c2.run_name(*j), trained, run)


def cmd_train_one(args):
    from rl_strategy.training import train_grpo, train_sft_control

    method, start = c2.parse_run(args.name)
    gate = gate_record()
    if start not in gate["table"]:
        raise SystemExit(f"{start} did not go through the gate")
    rows, init = training_rows(), read_json(EXP0_STARTS)["lora_init"]
    common = dict(purpose=c2.PURPOSE, expected_start_sha256=gate["table"][start]["weights_sha256"],
                  expected_init_sha256=init["sha256"], cpu=DEVICE == "cpu")
    out = c2.run_dir(method, start)
    if method == "grpo":
        final = train_grpo(c2.start_dir(start), init["path"], TRAIN_FILE, out, max_steps=config.GRPO_STEPS,
                           lr=config.GRPO_LR, single_gpu=True, **common)
    else:
        final = train_sft_control(c2.start_dir(start), init["path"], SFT_FILE, out, row_ids=[r["id"] for r in rows],
                                  max_steps=config.CONTROL_STEPS, lr=config.CONTROL_LR, **common)
    print("saved", final)


def verify_run(job, rows: list[dict], gate: dict, init: dict) -> tuple[list[dict], dict]:
    from rl_strategy.runlogs import prompt_ids
    from rl_strategy.training import checkpoint_steps
    from verify_runs import checkpoints, reward_log_checks

    method, start = job
    d, checks = c2.run_dir(*job), []

    def check(what, ok, detail=""):
        checks.append({"check": what, "ok": bool(ok), "detail": str(detail)})

    meta_path = os.path.join(d, "run_meta.json")
    if not trained(job):
        check("trained", False, f"{d} has no final adapter")
        return checks, {}
    meta = read_json(meta_path)
    git, grpo = meta.get("git") or {}, method == "grpo"
    check("clean tree", git.get("dirty") is False, git)
    check("kind and purpose", (meta["kind"], meta["purpose"]) == ("grpo" if grpo else "sft_control", c2.PURPOSE),
          f"{meta['kind']} / {meta['purpose']}")
    check("gated start", meta["start_weights_sha256"] == gate["table"][start]["weights_sha256"], meta["start_model"])
    check("shared LoRA init", meta["lora_init_sha256"] == init["sha256"], meta["lora_init"])
    check("frozen LR", math.isclose(meta["lr"], config.GRPO_LR if grpo else config.CONTROL_LR, rel_tol=1e-9), meta["lr"])
    check("steps", meta["max_steps"] == config.GRPO_STEPS, meta["max_steps"])
    check("training set", meta["dataset_sha256"] == sha256_file(TRAIN_FILE if grpo else SFT_FILE), meta["dataset"])
    check("one process", meta["world_size"] == 1, meta["world_size"])
    if grpo:
        check("96 completions per step", meta["per_device_batch"] * meta["grad_accum"] == config.COMPLETIONS_PER_STEP
              and meta["grad_accum"] == config.GRPO_GRAD_ACCUM, f"{meta['per_device_batch']} x {meta['grad_accum']}")
        check("seed", meta["seed"] == config.SEED, meta["seed"])
        check("reward groups", *reward_log_checks(d, config.GRPO_STEPS, config.NUM_GENERATIONS))
    begin = read_json(os.path.join(d, "train_begin.json"))
    check("fresh state at train begin", begin["global_step"] == 0 and begin["optimizer_state_entries"] == 0
          and begin["trainable_sha256"] == meta["lora_init_loaded_sha256"], begin)
    ids, n = [r["id"] for r in rows], config.PROMPTS_PER_STEP
    by_step, _ = prompt_ids(d)
    bad = [s for s in range(1, config.GRPO_STEPS + 1) if by_step.get(s) != ids[(s - 1) * n:s * n]]
    check("the same 12 prompts at every step", not bad and len(by_step) == config.GRPO_STEPS, f"first bad steps {bad[:5]}")
    schedule = checkpoint_steps(config.GRPO_STEPS)
    check("scheduled checkpoints", checkpoints(d) == schedule, checkpoints(d))
    check("reached the last step", read_json(os.path.join(d, "trainer_state.json"))["global_step"] == config.GRPO_STEPS)
    adapters = {str(s): sha256_file(os.path.join(d, f"checkpoint-{s}", ADAPTER)) for s in c2.EVAL_STEPS
                if s and os.path.exists(os.path.join(d, f"checkpoint-{s}", ADAPTER))}
    return checks, {"commit": git.get("commit"), "lora_init_loaded_sha256": meta["lora_init_loaded_sha256"],
                    "adapters": {"0": init["sha256"], **adapters}}


def cmd_verify(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    rows, gate, init = training_rows(), gate_record(), read_json(EXP0_STARTS)["lora_init"]
    main = read_json(os.path.join("results", c2.DIFFICULTY, "runs_verified.json"))["lora_init_loaded_sha256"]
    report = {}
    for job in c2.training_jobs(starts()):
        checks, info = verify_run(job, rows, gate, init)
        if info:
            same = info["lora_init_loaded_sha256"] == main
            checks.append({"check": "the fresh LoRA of Experiment 0", "ok": same, "detail": info["lora_init_loaded_sha256"]})
        name, ok = c2.run_name(*job), all(c["ok"] for c in checks)
        report[name] = {"passed": ok, "checks": checks, **info}
        if not ok:
            print(f"{name:<14} FAIL")
            for c in checks:
                if not c["ok"]:
                    print(f"    {c['check']}: {c['detail']}")
    commits = {r.get("commit") for r in report.values() if r.get("commit")}
    passed = all(r["passed"] for r in report.values())
    write_json(VERIFIED, {"created": now_iso(), "git": git_state(), "passed": passed, "commits": sorted(commits),
                          "runs": report})
    print(f"{sum(r['passed'] for r in report.values())} of {len(report)} runs pass; trained at {sorted(commits)}\n"
          f"{'ALL RUNS VERIFIED' if passed else 'VERIFICATION FAILED'}; wrote {VERIFIED}")
    if not passed:
        sys.exit(1)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def part_steps(part: str, method: str) -> list[int]:
    """Step 0 is the same model in both runs of a start, so it is evaluated once, in the GRPO run."""
    if part == "middle":
        return [s for s in c2.EVAL_STEPS if s not in c2.ENDPOINTS]
    return list(c2.ENDPOINTS) if method == "grpo" else [c2.ENDPOINTS[-1]]


def evaluated(job, part: str, verified: dict) -> bool:
    tasks = ENDPOINT_TASKS if part == "endpoints" else MIDDLE_TASKS
    for s in part_steps(part, job[0]):
        path = os.path.join(c2.eval_dir(*job), f"step_{s}.json")
        if not os.path.exists(path) or not os.path.exists(path[:-5] + ".records.jsonl"):
            return False
        d = read_json(path)
        if not set(tasks) <= set(d["tasks"]) \
                or d["adapter_sha256"] != verified["runs"][c2.run_name(*job)]["adapters"][str(s)]:
            return False
    return True


def verified_record() -> dict:
    v = read_json(need(VERIFIED, "verify"))
    if not v["passed"]:
        raise SystemExit(f"{VERIFIED}: not every run is verified")
    return v


def cmd_evaluate(args):
    one_gpu()
    verified = verified_record()
    tasks = ENDPOINT_TASKS if args.part == "endpoints" else MIDDLE_TASKS

    def run(job):
        name = c2.run_name(*job)
        subprocess_job([os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"), "--difficulty",
                        c2.DIFFICULTY, "--run-dir", c2.run_dir(*job), "--steps", *map(str, part_steps(args.part, job[0])),
                        "--tasks", *tasks, "--conflict-samples", str(c2.CONFLICT_SAMPLES), "--batch-prompts", "32"],
                       os.path.join(c2.RESULTS, "logs", f"{args.part}_{name}.log"))

    work(f"evaluate-{args.part}", c2.training_jobs(starts()), lambda j: c2.run_name(*j),
         lambda j: evaluated(j, args.part, verified), run)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def load_step(job, step: int, side: str, keep: set) -> dict:
    from e0_sharpness import equal_pairs

    method, start = job
    base = os.path.join(c2.eval_dir("grpo" if step == 0 else method, start), f"step_{step}")
    summary, records = read_json(base + ".json"), read_jsonl(base + ".records.jsonl")
    agree = {}
    for r in records:
        if r["task"] == "agree":
            agree.setdefault(r["id"], []).append(r["parsed"])
    collision = c2.mean(equal_pairs(a) / (len(a) * (len(a) - 1) / 2) for a in agree.values())
    t = summary["tasks"]
    return {"step": step, **c2.teacher_forced(records, side, keep), "own": c2.own_margins(records, side, keep),
            "sampled": c2.sampled_share(records, side, keep) if "conflict" in t else None,
            "agree_accuracy": t["agree"]["accuracy"],
            "agree_p": c2.mean(math.exp(r["lp"]) for r in records if r["task"] == "logprob_agree"),
            "h2": -math.log(collision) if collision else math.inf, "greedy_entropy": t["greedy_entropy"]["mean_token_entropy"],
            "kl": t["drift"]["mean_kl"]}


def summarise(job, side: str, keep: set, steps) -> dict:
    path = [load_step(job, s, side, keep) for s in steps]
    first, last = path[0], path[-1]
    own0, own1 = first["own"], last["own"]
    s0, s1 = first["sampled"]["S"], last["sampled"]["S"]
    return {
        "name": job[1], "method": job[0], "side": side, "share_0": first["share"], "share_120": last["share"],
        "rise": last["share"] - first["share"], "ceiling": c2.mean(m > 0 for m in own0.values()) - first["share"],
        "S_0": s0, "S_120": s1, "s_rise": None if None in (s0, s1) else s1 - s0,
        "n_classifiable": [first["sampled"]["n_classifiable"], last["sampled"]["n_classifiable"]],
        "position": last["position"], "position_0": first["position"],
        **c2.regression(own0, own1), "takeover": c2.takeover(own0, own1),
        "path": [{k: v for k, v in p.items() if k != "own"} for p in path],
    }


def curves(rows: dict, names: list[str]) -> dict:
    """GRPO minus SFT change of the own-side share at matched agree-prompt sharpness, per mixed start."""
    from rl_strategy.metrics import matched_difference

    out = {}
    for x in ("h2", "greedy_entropy", "kl"):
        vals = []
        for n in names:
            paths = []
            for m in c2.METHODS:
                p = rows[m, n]["path"]
                paths.append(([q[x] for q in p], [q["share"] - p[0]["share"] for q in p]))
            res = matched_difference(*paths, config.MATCHED_ACC_LEVELS)
            if res and res["mean_difference"] is not None:
                vals.append(res["mean_difference"])
        out[x] = {"n": len(vals), "median": median(vals) if vals else None, "values": vals}
    return out


def print_runs(rows: list[dict]) -> None:
    print(f"{'run':<14} {'share 0':>7} {'120':>6} {'rise':>7} {'ceiling':>7} | {'S 0':>5} {'120':>6} {'rise':>7} | {'pos.':>5} | "
          f"{'a':>6} {'b':>5} | won / against, lost / toward | {'H2':>11} {'greedy H':>13}")
    for r in rows:
        t, p0, p1 = r["takeover"], r["path"][0], r["path"][-1]
        s = "    -      -       -" if r["s_rise"] is None else f"{r['S_0']:5.3f} {r['S_120']:6.3f} {r['s_rise']:+7.3f}"
        print(f"{c2.run_name(r['method'], r['name']):<14} {r['share_0']:7.3f} {r['share_120']:6.3f} {r['rise']:+7.3f} "
              f"{r['ceiling']:+7.3f} | {s} | {r['position']:5.3f} | {r['a']:+6.2f} {r['b']:5.2f} | "
              f"{t['won']:>3} / {t['against']:<3}, {t['lost']:>3} / {t['toward']:<3}       | "
              f"{p0['h2']:.2f} -> {p1['h2']:.2f}  {p0['greedy_entropy']:.3f} -> {p1['greedy_entropy']:.3f}")


def cmd_report(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    verified, plan, gate = verified_record(), starts(), gate_record()
    keep = c2.clean_ids(conflict_rows())
    jobs = [(m, s["name"]) for s in plan for m in c2.METHODS]
    missing = [c2.run_name(*j) for j in jobs if not evaluated(j, "endpoints", verified)]
    if missing:
        raise SystemExit(f"endpoints missing for {len(missing)} of {len(jobs)} runs: the outcome is read once, when all "
                         f"are in ({missing[:6]} ...)")
    arm_jobs = [(m, n) for n in c2.ARMS for m in c2.METHODS if evaluated((m, n), "endpoints", verified)
                and evaluated(("grpo", n), "endpoints", verified)]
    full = all(evaluated(j, "middle", verified) for j in jobs)
    steps = c2.EVAL_STEPS if full else c2.ENDPOINTS
    rows = {j: summarise(j, side_of(j[1]), keep, steps) for j in jobs}
    arms = {j: summarise(j, side_of(j[1]), keep, steps if evaluated(j, "middle", verified) else c2.ENDPOINTS)
            for j in arm_jobs}
    mixed = [s["name"] for s in plan if s["mixed"]]
    v = c2.verdict([rows["grpo", n] for n in mixed])

    print(f"THE YES/NO CHECK (README 11): own-side share on the {len(keep)} clean conflict prompts, step 120 minus step 0\n"
          f"ceiling = the most the share could rise if every prompt only hardened; a, b = per-prompt regression; won = prompts "
          f"that leaned against the start by > {c2.LEAN:g} nat and end on its side\n\nGRPO, the 12 mixed starts (the rule)")
    print_runs([rows["grpo", n] for n in mixed])
    print()
    for name, ok in v["conditions"].items():
        print(f"  {'yes' if ok else 'NO '}  {name}")
    print(f"  rising {v['rising']} of {c2.N_MIXED}; median {v['median']:+.3f}; side medians A {v['side_median']['A']:+.3f}, "
          f"B {v['side_median']['B']:+.3f}; sampled share rising {v['s_rising']}; ended positional: "
          f"{[r['name'] for r in v['runs'] if r['positional']] or 'none'}")
    print(f"\nOUTCOME (pre-specified): {v['outcome']}")
    if v["outcome"] == "GREY":
        print("  extend once: the same 12 starts to 360 steps with one more seed, the same rule at step 360")
    print("\nSFT, the same starts (not in the rule)")
    print_runs([rows["sft", n] for n in mixed])
    print("\nThe committed end (anchors, not in the rule)")
    print_runs([rows[m, s["name"]] for s in plan if not s["mixed"] for m in c2.METHODS])
    if arms:
        print("\nSecond arm (not in the rule; base and N50 are read toward KITE)")
        print_runs(list(arms.values()))
        for (m, n), r in arms.items():
            print(f"  {c2.run_name(m, n):<14} first-listed share {r['path'][0]['first_share']:.3f} -> "
                  f"{r['path'][-1]['first_share']:.3f}; position {r['position_0']:.3f} -> {r['position']:.3f}")
    drift = {s: median(rows["grpo", n]["rise"] * (1 if s == "A" else -1) for n in mixed if side_of(n) == s)
             for s in ("A", "B")}
    print(f"\ndrift toward KITE, GRPO median: A-starts {drift['A']:+.3f}, B-starts {drift['B']:+.3f} (opposite signs = each "
          "side moves toward its own strategy)")
    match = None
    if full:
        match = curves(rows, mixed)
        print("GRPO minus SFT share change at matched agree-prompt sharpness, median over the mixed starts: "
              + ", ".join(f"{x} " + (f"{m['median']:+.3f} (n {m['n']})" if m["n"] else "-") for x, m in match.items()))
    else:
        print("curves: the middle checkpoints are not all evaluated (evaluate --part middle)")
    out = os.path.join(c2.RESULTS, "report.json")
    write_json(out, {
        "created": now_iso(), "git": git_state(), "outcome": v["outcome"], "verdict": v, "commits": verified["commits"],
        "replacements": gate["replacements"], "steps": steps, "drift_toward_kite": drift, "matched": match,
        "runs": {c2.run_name(*j): r for j, r in {**rows, **arms}.items()}})
    print(f"\nwrote {out}")
    if not args.no_plots:
        for p in plot(rows, plan, full):
            print(f"wrote {p}")


def plot(rows: dict, plan: list[dict], full: bool) -> list[str]:
    sys.argv = sys.argv[:1]
    from analyze import AXIS, COLOR, INK2, method_style, plt  # house style, Agg backend

    os.makedirs(c2.PLOTS, exist_ok=True)
    style = {"grpo": "grpo", "sft": "sftctl"}
    written = []
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.plot([0.5, 1], [0.5, 1], color=AXIS, linewidth=1, linestyle=":")
    for (m, n), r in rows.items():
        ax.plot([r["share_0"]], [r["share_120"]], **{**method_style(style[m], COLOR[r["side"]], markersize=6),
                                                     "linestyle": "none"})
    ax.set_xlabel("own-side share at the start")
    ax.set_ylabel("own-side share after 120 steps")
    ax.set_title("Above the dotted line: the start's strategy gained ground", loc="left", fontsize=9)
    ax.legend(handles=[plt.Line2D([], [], **{**method_style(style[m], COLOR[s], markersize=6), "linestyle": "none"},
                                  label=f"{m.upper()}, {s}-starts") for m in c2.METHODS for s in ("A", "B")],
              loc="lower right", fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    written.append(os.path.join(c2.PLOTS, "share_start_final.png"))
    fig.savefig(written[-1])
    plt.close(fig)
    if full:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
        for ax, x, label in zip(axes, ("h2", "greedy_entropy"), (
                "agree prompts: Rényi-2 entropy of the sampled answer [nats]",
                "agree prompts: token entropy along the greedy answer [nats]")):
            for s in plan:
                if s["mixed"]:
                    for m in c2.METHODS:
                        p = rows[m, s["name"]]["path"]
                        ax.plot([q[x] for q in p], [q["share"] - p[0]["share"] for q in p], linewidth=1.2,
                                **method_style(style[m], COLOR[s["side"]], markersize=2.5))
            ax.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
            ax.invert_xaxis()
            ax.set_xlabel(label + " (sharper to the right)")
        axes[0].set_ylabel("change of the own-side share")
        axes[1].tick_params(labelleft=True)
        fig.legend(handles=[plt.Line2D([], [], **method_style(style[m], COLOR[s], markersize=3),
                                       label=f"{m.upper()}, {s}-starts") for m in c2.METHODS for s in ("A", "B")],
                   loc="upper right", ncol=4, fontsize=8, labelcolor=INK2)
        fig.suptitle("The 12 mixed starts: does the share follow sharpness?", x=0.01, ha="left", fontsize=10)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.13, top=0.87, wspace=0.1)
        written.append(os.path.join(c2.PLOTS, "share_vs_sharpness.png"))
        fig.savefig(written[-1])
        plt.close(fig)
    return written


# --------------------------------------------------------------------------------------
def cmd_status(args):
    names = all_names() if os.path.exists(STARTS_FILE) else []
    print(f"starts selected: {'yes' if names else 'no'}" + (f", replacements {len(replacements())}" if names else ""))
    if not names:
        return
    original = [s["name"] for s in c2.planned_starts()]
    print(f"merged:          {sum(start_meta(n) is not None for n in names)} of {len(names)}")
    print(f"screened:        {sum(os.path.exists(screen_path(n)) for n in original)} of {len(original)}; training set "
          f"{'selected' if os.path.exists(TRAIN_FILE) else 'not selected'}")
    print(f"gate evaluated:  {sum(os.path.exists(gate_path(n)) for n in names)} of {len(names)}; gate "
          f"{'passed' if os.path.exists(GATE_FILE) else 'not passed yet'}")
    jobs = c2.training_jobs(starts())
    print(f"trained:         GRPO {sum(trained(j) for j in jobs if j[0] == 'grpo')} and SFT "
          f"{sum(trained(j) for j in jobs if j[0] == 'sft')} of {len(names)} each; verified: "
          f"{'yes' if os.path.exists(VERIFIED) and read_json(VERIFIED)['passed'] else 'no'}")
    for part in ("endpoints", "middle"):
        have = sum(os.path.exists(os.path.join(c2.eval_dir(*j), f"step_{s}.json")) for j in jobs for s in part_steps(part, j[0]))
        print(f"{part + ' evaluated:':<17}{have} of {sum(len(part_steps(part, j[0])) for j in jobs)} checkpoints")
    for stage in sorted(os.listdir(os.path.join(c2.RESULTS, "claims"))) if os.path.isdir(
            os.path.join(c2.RESULTS, "claims")) else []:
        for f in sorted(os.listdir(os.path.join(c2.RESULTS, "claims", stage))):
            c = read_json(os.path.join(c2.RESULTS, "claims", stage, f))
            print(f"running:         {stage} {f[:-5]} on GPU {c['gpu']} since {c['since']}" + ("" if alive(c) else " (worker gone)"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("select", "describe", "preview", "merge", "gate-eval", "gate", "train", "verify", "status"):
        sub.add_parser(name)
    for name in ("screen", "screen-select"):
        sub.add_parser(name).add_argument("--chunks", type=int, default=c2.SCREEN_CHUNKS)
    sub.add_parser("train-one").add_argument("--name", required=True)
    sub.add_parser("evaluate").add_argument("--part", choices=("endpoints", "middle"), required=True)
    sub.add_parser("report").add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    {"select": cmd_select, "describe": cmd_describe, "preview": cmd_preview, "merge": cmd_merge, "screen": cmd_screen,
     "screen-select": cmd_screen_select, "gate-eval": cmd_gate_eval, "gate": cmd_gate, "train": cmd_train,
     "train-one": cmd_train_one, "verify": cmd_verify, "evaluate": cmd_evaluate, "report": cmd_report,
     "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
