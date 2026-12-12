"""Phase 3 soft-label warm starts (README section 10.2). Run from the repo root.

    data      build data/P3/soft_twins.jsonl from Experiment 0's warm data (read-only) and verify it; CPU
    train     train one start (--name A70), or every start of a shard (--shard k --num-shards n), each in its own
              process on the visible GPU, logging to runs/P3/warm/<name>.log; finished starts are skipped
    summary   the continuum table and checks from evaluate.py's outputs in results/P3/warm; CPU

    uv run python scripts/p3_warm.py data
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_warm.py train --shard 0 --num-shards 3
    uv run python scripts/evaluate.py --difficulty L3 --p3-warm --tasks conflict agree logprob --agree-samples 8 \
        --out-dir results/P3/warm
    uv run python scripts/p3_warm.py summary
"""

import argparse
import os
import subprocess
import sys

from rl_strategy import p3
from rl_strategy.data import read_jsonl
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json


def cmd_data(args):
    p3.write_twins()
    for line in p3.verify_twins():
        print("PASS", line)
    print(f"{p3.TWINS_FILE} sha256 {sha256_file(p3.TWINS_FILE)}")


def run_dir(name: str) -> str:
    return os.path.join(p3.WARM_RUNS, name)


def finished(name: str) -> bool:
    return os.path.exists(os.path.join(run_dir(name), "final", "adapter_model.safetensors"))


def cmd_train(args, parser):
    if args.name:
        if args.shard is not None:
            parser.error("--name trains one start; --shard / --num-shards train a list of them")
        from rl_strategy.soft_training import train_soft_warm

        print("saved", train_soft_warm(args.name, run_dir(args.name), max_steps=args.max_steps or p3.WARM_STEPS))
        return
    if args.shard is None or not 0 <= args.shard < args.num_shards:
        parser.error("give --name, or --shard k with 0 <= k < --num-shards")
    if args.max_steps:
        parser.error("--max-steps is for a single --name (smoke tests)")
    if not os.path.exists(p3.TWINS_FILE):
        parser.error(f"{p3.TWINS_FILE} missing: run `p3_warm.py data` first")
    names = [n for n, _, _ in p3.warm_starts()][args.shard::args.num_shards]
    os.makedirs(p3.WARM_RUNS, exist_ok=True)
    failed = []
    for name in names:
        if finished(name):
            print(f"[{name}] already trained, skipping", flush=True)
            continue
        log = os.path.join(p3.WARM_RUNS, f"{name}.log")
        print(f"[{name}] training, log {log}", flush=True)
        with open(log, "w") as f:
            code = subprocess.run([sys.executable, __file__, "train", "--name", name], stdout=f,
                                  stderr=subprocess.STDOUT).returncode
        if code:
            print(f"[{name}] FAILED (exit {code}); last lines of {log}:", flush=True)
            with open(log) as f:
                print("".join("    " + line for line in f.readlines()[-25:]), flush=True)
            failed.append(name)
        else:
            print(f"[{name}] finished", flush=True)
    if failed:
        raise SystemExit(f"failed: {failed}. Delete their run dirs ({p3.WARM_RUNS}/<name>) and re-run this shard; "
                         "finished starts are skipped.")
    print(f"shard {args.shard}/{args.num_shards} done: {names}")


def fmt(x, spec="{:.3f}"):
    return "   -  " if x is None else spec.format(x)


def cmd_summary(args):
    table, missing = {}, []
    for name, side, q in p3.warm_starts():
        path = os.path.join(p3.WARM_RESULTS, f"{name}.json")
        if not os.path.exists(path):
            missing.append(name)
            continue
        summary = read_json(path)
        want = os.path.join(run_dir(name), "final")
        if summary.get("adapter") is None or os.path.normpath(summary["adapter"]) != os.path.normpath(want) \
                or summary.get("adapter_sha256") != sha256_file(os.path.join(want, "adapter_model.safetensors")):
            raise SystemExit(f"{path} is not an evaluation of the current {want}: re-run evaluate.py --p3-warm")
        records = read_jsonl(os.path.join(p3.WARM_RESULTS, f"{name}.records.jsonl"))
        row = p3.readout(summary, records)
        row.update(side=side, q=q, target_q_hat=p3.kite_weight(side, q))
        log = os.path.join(run_dir(name), "soft_log.jsonl")
        row["train"] = p3.train_log_summary(read_jsonl(log)) if os.path.exists(log) else None
        table[name] = row
    if missing:
        raise SystemExit(f"no readout for {missing} in {p3.WARM_RESULTS}: run evaluate.py --p3-warm first")

    print("start  target  q_hat  median  q_hat_pos  margin   mass   S      P_pos  agree  parse   train q_hat (pass 1 / 2)")
    for name, r in table.items():
        tr = r["train"] or {}
        passes = " / ".join(fmt(v["q_hat"]) for _, v in sorted(tr.items(), key=lambda kv: int(kv[0])))
        print(f"{name:<6} {r['target_q_hat']:.2f}    {fmt(r['q_hat'])}  {fmt(r['q_hat_median'])}   "
              f"{fmt(r['q_hat_pos'])}     {fmt(r['margin'], '{:+.2f}')}  {fmt(r['mass'])}  {fmt(r['S'])}  "
              f"{fmt(r['P_pos'])}  {fmt(r['agree_accuracy'])}  "
              f"{fmt(min(r['conflict_parse'] or 0, r['agree_parse'] or 0))}   {passes}")
    checks = p3.continuum_checks(table)
    print()
    for key in ("monotone", "mirror", "position", "agree", "parse"):
        print(f"{'PASS' if checks[key]['pass'] else 'FAIL'} {key}")
    print("q_hat steps between adjacent levels (requested):", checks["steps"]["requested"])
    print("  A:", [round(x, 3) for x in checks["steps"]["A"]])
    print("  B:", [round(x, 3) for x in checks["steps"]["B"]])
    out = os.path.join("results", "P3", "warm_summary.json")
    write_json(out, {"created": now_iso(), "git": git_state(), "fit_levels": p3.FIT_LEVELS,
                     "holdout_levels": p3.HOLDOUT_LEVELS, "table": table, "checks": checks})
    print(f"{'continuum checks PASSED' if checks['passed'] else 'continuum checks FAILED'}; wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    t = sub.add_parser("train")
    t.add_argument("--name", help="one start, e.g. A70, B55, N50")
    t.add_argument("--shard", type=int)
    t.add_argument("--num-shards", type=int, default=1)
    t.add_argument("--max-steps", type=int, help="smoke tests only, with --name")
    sub.add_parser("summary")
    args = parser.parse_args()
    if args.cmd == "data":
        cmd_data(args)
    elif args.cmd == "train":
        cmd_train(args, t)
    else:
        cmd_summary(args)


if __name__ == "__main__":
    main()
