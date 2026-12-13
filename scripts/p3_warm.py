"""Phase 3 soft-label warm starts: V1 (README 10.2, frozen) and the V2 construction experiment (README 10.5). Run from
the repo root.

    data        build data/P3/soft_twins.jsonl from Experiment 0's warm data (read-only) and verify it; CPU
    train       V1: one start (--name A70) or a shard of all 15 (--shard k --num-shards n), into runs/P3/warm.
                V2: --gamma G [G ...] [--pos-weight P [P ...]] with --name, or with --set and --shard: every
                (variant, start) job of the shard, into runs/P3/warm_v2/g<G>_p<P>/<start>.
                Each start trains in its own process on the visible GPU and logs to <runs dir>/<start>.log; finished
                starts are skipped
    summary     V1's continuum table and checks (results/P3/warm); with --variant V --set S, the V2 acceptance checks
                of one construction over a start set (V may be v1); CPU
    compare     the starts of a set under several constructions side by side (--variants v1 g1_p0 g2_p0 ...); CPU
    grid        step 5: the gates of every (--gamma, --pos-weight) variant over a set, and the selection rule; CPU
    trajectory  training-batch q_hat / mass of some starts (--names or --set), mean over every --every steps
                (soft_log.jsonl), then the held-out probe's q_hat / mass / position (probe.jsonl, if trained with it); CPU

    uv run python scripts/p3_warm.py data
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_warm.py train --shard 0 --num-shards 3
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_warm.py train --gamma 1 2 4 --set transition --shard 0 --num-shards 3
    uv run python scripts/evaluate.py --difficulty L3 --p3-warm --tasks conflict agree logprob --agree-samples 8 \
        --out-dir results/P3/warm
    uv run python scripts/evaluate.py --difficulty L3 --p3-variant g1_p0 g2_p0 g4_p0 --tasks conflict agree logprob \
        --agree-samples 8
    uv run python scripts/p3_warm.py summary
    uv run python scripts/p3_warm.py compare --set transition --variants v1 g1_p0 g2_p0 g4_p0
    uv run python scripts/p3_warm.py trajectory --names N50 A60 A65 B60 B65 B70
    uv run python scripts/p3_warm.py grid --set transition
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


def finished(runs: str, name: str) -> bool:
    return os.path.exists(os.path.join(runs, name, "final", "adapter_model.safetensors"))


def cmd_train(args, parser):
    v2 = args.gamma is not None
    if not v2 and (args.pos_weight is not None or args.set is not None):
        parser.error("--pos-weight and --set belong to V2: give --gamma too")
    gammas, weights = args.gamma or [1.0], args.pos_weight or [0.0]
    try:
        variants = [p3.variant_name(g, w) for g in gammas for w in weights] if v2 else [p3.V1]
    except ValueError as e:
        parser.error(str(e))
    if args.name:
        if args.shard is not None or args.set is not None:
            parser.error("--name trains one start; --shard (and --set for V2) train a list of them")
        if len(variants) != 1:
            parser.error("--name trains one variant: give one --gamma and at most one --pos-weight")
        from rl_strategy.soft_training import train_soft_warm

        gamma, pos_weight = p3.parse_variant(variants[0])
        out = os.path.join(p3.variant_dirs(variants[0])[0], args.name)
        print("saved", train_soft_warm(args.name, out, max_steps=args.max_steps or p3.WARM_STEPS, gamma=gamma,
                                       pos_weight=pos_weight))
        return
    if args.shard is None or not 0 <= args.shard < args.num_shards:
        parser.error("give --name, or --shard k with 0 <= k < --num-shards")
    if args.max_steps:
        parser.error("--max-steps is for a single --name (smoke tests)")
    if not os.path.exists(p3.TWINS_FILE):
        parser.error(f"{p3.TWINS_FILE} missing: run `p3_warm.py data` first")
    if v2 and args.set is None:
        parser.error(f"V2 training needs --set ({', '.join(p3.START_SETS)})")
    names = p3.START_SETS[args.set] if v2 else [n for n, _, _ in p3.warm_starts()]
    jobs = [(v, n) for v in variants for n in names][args.shard::args.num_shards]
    failed = []
    for variant, name in jobs:
        runs = p3.variant_dirs(variant)[0]
        tag = name if variant == p3.V1 else f"{variant}/{name}"
        if finished(runs, name):
            print(f"[{tag}] already trained, skipping", flush=True)
            continue
        os.makedirs(runs, exist_ok=True)
        log = os.path.join(runs, f"{name}.log")
        cmd = [sys.executable, __file__, "train", "--name", name]
        if variant != p3.V1:
            gamma, pos_weight = p3.parse_variant(variant)
            cmd += ["--gamma", f"{gamma:g}", "--pos-weight", f"{pos_weight:g}"]
        print(f"[{tag}] training, log {log}", flush=True)
        with open(log, "w") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            print(f"[{tag}] FAILED (exit {code}); last lines of {log}:", flush=True)
            with open(log) as f:
                print("".join("    " + line for line in f.readlines()[-25:]), flush=True)
            failed.append(tag)
        else:
            print(f"[{tag}] finished", flush=True)
    if failed:
        raise SystemExit(f"failed: {failed}. Delete their run dirs and re-run this shard; finished starts are skipped.")
    print(f"shard {args.shard}/{args.num_shards} done: {[n if v == p3.V1 else f'{v}/{n}' for v, n in jobs]}")


def eval_hint(variant: str) -> str:
    return "evaluate.py --p3-warm" if variant == p3.V1 else f"evaluate.py --p3-variant {variant}"


def load_table(variant: str, names) -> dict[str, dict]:
    """start -> readout of one construction, refusing missing or stale evaluations and (V2) runs whose recorded
    objective is not the variant's."""
    runs, results = p3.variant_dirs(variant)
    gamma, pos_weight = p3.parse_variant(variant)
    table, missing = {}, []
    for name in names:
        side, q = p3.parse_warm_name(name)
        path = os.path.join(results, f"{name}.json")
        if not os.path.exists(path):
            missing.append(name)
            continue
        summary = read_json(path)
        want = os.path.join(runs, name, "final")
        if summary.get("adapter") is None or os.path.normpath(summary["adapter"]) != os.path.normpath(want) \
                or summary.get("adapter_sha256") != sha256_file(os.path.join(want, "adapter_model.safetensors")):
            raise SystemExit(f"{path} is not an evaluation of the current {want}: re-run {eval_hint(variant)}")
        commit = None
        if variant != p3.V1:
            meta = read_json(os.path.join(runs, name, "run_meta.json"))
            if (meta.get("gamma"), meta.get("pos_weight")) != (gamma, pos_weight):
                raise SystemExit(f"{runs}/{name} was trained with gamma {meta.get('gamma')}, pos_weight "
                                 f"{meta.get('pos_weight')}, not the {variant} objective")
            commit = (meta.get("git") or {}).get("commit")
        records = read_jsonl(os.path.join(results, f"{name}.records.jsonl"))
        row = p3.readout(summary, records)
        row.update(side=side, q=q, target_q_hat=p3.kite_weight(side, q), train_commit=commit)
        log = os.path.join(runs, name, "soft_log.jsonl")
        row["train"] = p3.train_log_summary(read_jsonl(log)) if os.path.exists(log) else None
        table[name] = row
    if missing:
        raise SystemExit(f"no readout for {missing} in {results}: run {eval_hint(variant)} first")
    return table


def commit_warning(variant: str, table) -> str | None:
    """Starts of one construction reused across stages must come from the same training code."""
    commits = sorted({r["train_commit"] for r in table.values() if r.get("train_commit")})
    if len(commits) > 1:
        return (f"WARNING {variant}: its starts were trained at {len(commits)} commits "
                f"({', '.join(c[:8] for c in commits)}); check that the training code did not change between them")
    return None


def fmt(x, spec="{:.3f}"):
    return "   -  " if x is None else spec.format(x)


def worst_pos(r) -> float:
    return max(r["q_hat_pos"], r["P_pos"] or 0.0)


def print_table(table):
    print("start  target  q_hat  median  q_hat_pos  margin   mass   S      P_pos  agree  parse   train q_hat (pass 1 / 2)")
    for name, r in table.items():
        tr = r["train"] or {}
        passes = " / ".join(fmt(v["q_hat"]) for _, v in sorted(tr.items(), key=lambda kv: int(kv[0])))
        print(f"{name:<6} {r['target_q_hat']:.2f}    {fmt(r['q_hat'])}  {fmt(r['q_hat_median'])}   "
              f"{fmt(r['q_hat_pos'])}     {fmt(r['margin'], '{:+.2f}')}  {fmt(r['mass'])}  {fmt(r['S'])}  "
              f"{fmt(r['P_pos'])}  {fmt(r['agree_accuracy'])}  "
              f"{fmt(min(r['conflict_parse'] or 0, r['agree_parse'] or 0))}   {passes}")


def rounded(xs, nd=2):
    return [None if x is None else round(x, nd) for x in xs]


def check_lines(checks) -> list[str]:
    """One line per V2 acceptance check, with the numbers it was decided on."""
    word = {True: "PASS", False: "FAIL"}
    c = checks
    worst = max(c["position"]["worst"].items(), key=lambda kv: kv[1])
    low = min(c["mass"]["mass"].items(), key=lambda kv: kv[1])
    return [
        f"{word[c['monotone']['pass']]} monotone  margin A {rounded(c['monotone']['margin_A'])}  "
        f"B {rounded(c['monotone']['margin_B'])}",
        f"{word[c['holes']['pass']]} holes     margin steps A {rounded(c['holes']['step_A'])}  "
        f"B {rounded(c['holes']['step_B'])}  (requested logit steps {rounded(c['holes']['requested_logit_step'])}, "
        f"allowed excess {c['holes']['max_excess']})",
        f"{word[c['mirror']['pass']]} mirror    m_A + m_B "
        + "  ".join(f"{k}: {v['sum']:+.2f} (tol {v['tolerance']:.2f})" for k, v in c["mirror"]["by_level"].items()),
        f"{word[c['position']['pass']]} position  worst {worst[0]} {worst[1]:.3f} (max {c['position']['max']})",
        f"{word[c['agree']['pass']]} agree     A - B "
        + "  ".join(f"{k}: {fmt(v, '{:+.3f}')}" for k, v in c["agree"]["gap_A_minus_B"].items())
        + f"  (max {c['agree']['max']})",
        f"{word[c['parse']['pass']]} parse",
        f"{word[c['mass']['pass']]} mass      lowest {low[0]} {low[1]:.3f} (floor {c['mass']['floor']})",
    ]


def cmd_summary(args, parser):
    if args.variant is None:
        if args.set is not None:
            parser.error("--set goes with --variant")
        table = load_table(p3.V1, [n for n, _, _ in p3.warm_starts()])
        print_table(table)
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
        return
    if args.set is None:
        parser.error(f"--variant needs --set ({', '.join(p3.START_SETS)})")
    names = p3.START_SETS[args.set]
    table = load_table(args.variant, names)
    gamma, pos_weight = p3.parse_variant(args.variant)
    print(f"{args.variant}: gamma {gamma:g}, pos_weight {pos_weight:g}, set {args.set}")
    print_table(table)
    checks = p3.v2_checks(table, names)
    print()
    for line in check_lines(checks):
        print(line)
    warning = commit_warning(args.variant, table)
    if warning:
        print(warning)
    out = os.path.join(p3.V2_SUMMARIES, f"{args.variant}_{args.set}.json")
    write_json(out, {"created": now_iso(), "git": git_state(), "variant": args.variant, "gamma": gamma,
                     "pos_weight": pos_weight, "set": args.set, "table": table, "checks": checks})
    print(f"{'V2 acceptance PASSED' if checks['passed'] else 'V2 acceptance FAILED'}; wrote {out}")


def cmd_compare(args, parser):
    names = p3.START_SETS[args.set]
    tables = {v: load_table(v, names) for v in args.variants}
    width = max(len(v) for v in args.variants)
    print(f"start  {'variant':<{width}}  target  q_hat  margin   mass   pos    agree  (pos = max(teacher-forced, sampled))")
    for name in names:
        for i, v in enumerate(args.variants):
            r = tables[v][name]
            print(f"{name if i == 0 else '':<6} {v:<{width}}  {r['target_q_hat']:.2f}    {fmt(r['q_hat'])}  "
                  f"{fmt(r['margin'], '{:+.2f}')}   {fmt(r['mass'])}  {fmt(worst_pos(r))}  {fmt(r['agree_accuracy'])}")
    checks = {v: p3.v2_checks(tables[v], names) for v in args.variants}
    for v in args.variants:
        print()
        print(f"{v}: V2 acceptance {'PASSED' if checks[v]['passed'] else 'FAILED'}")
        for line in check_lines(checks[v]):
            print("  " + line)
        warning = commit_warning(v, tables[v])
        if warning:
            print("  " + warning)
    out = os.path.join(p3.V2_SUMMARIES, f"compare_{args.set}.json")
    write_json(out, {"created": now_iso(), "git": git_state(), "set": args.set, "variants": args.variants,
                     "tables": tables, "checks": checks})
    print(f"\nwrote {out}")


def cmd_grid(args, parser):
    """Step 5 (advisor 2026-12-13): every (gamma, pos_weight) variant's gates side by side, then the selection rule."""
    names = p3.START_SETS[args.set]
    try:
        variants = [p3.variant_name(g, w) for g in args.gamma for w in args.pos_weight]
    except ValueError as e:
        parser.error(str(e))
    tables = {v: load_table(v, names) for v in variants}
    checks = {v: p3.v2_checks(tables[v], names) for v in variants}
    pick = p3.select_construction(checks)
    width = max(len("variant"), *(len(v) for v in variants))
    print(f"set {args.set}: {len(variants)} variants. Gates as in README 10.5; numbers are the worst start "
          "(* = fails its gate)")
    print(f"{'variant':<{width}}  monotone  holes  mirror  position  agree|A-B|  parse  mass   failed")
    for v in variants:
        c = checks[v]

        def cell(key, value, spec):
            return spec.format(value) + (" " if c[key]["pass"] else "*")

        word = {True: "pass ", False: "FAIL*"}
        gaps = [abs(g) for g in c["agree"]["gap_A_minus_B"].values() if g is not None]
        print(f"{v:<{width}}  {word[c['monotone']['pass']]:<8}  {word[c['holes']['pass']]:<5}  "
              f"{word[c['mirror']['pass']]:<6}  {cell('position', max(c['position']['worst'].values()), '{:.3f}'):<8}  "
              f"{cell('agree', max(gaps) if gaps else float('nan'), '{:.3f}'):<10}  "
              f"{cell('parse', min(c['parse']['min'].values()), '{:.3f}'):<5}  "
              f"{cell('mass', min(c['mass']['mass'].values()), '{:.3f}'):<6} {len(pick['failed'][v])}")
        warning = commit_warning(v, tables[v])
        if warning:
            print("  " + warning)
    print()
    print(f"rule: {pick['rule']}")
    print(f"passing every gate: {pick['passing'] or 'none'}")
    print(f"chosen: {pick['chosen'] or 'none'}")
    print(f"exploratory backups (every gate but mass, lowest mass >= {p3.V2_BACKUP_MIN_MASS}): "
          f"{pick['backups'] or 'none'}" + (f"; backup if nothing passes: {pick['backup']}" if pick["backup"] else ""))
    print("near-passing (one gate fails; inspect their trajectories): "
          + (", ".join(f"{v} ({pick['failed'][v][0]})" for v in pick["near_passing"]) or "none"))
    out = os.path.join(p3.V2_SUMMARIES, f"grid_{args.set}.json")
    write_json(out, {"created": now_iso(), "git": git_state(), "set": args.set, "gammas": args.gamma,
                     "pos_weights": args.pos_weight, "selection": pick, "checks": checks, "tables": tables})
    print(f"wrote {out}")


def cmd_trajectory(args, parser):
    if (args.names is None) == (args.set is None):
        parser.error("give --names or --set")
    names = list(args.names or p3.START_SETS[args.set])
    runs = p3.variant_dirs(args.variant)[0]
    series, probes = {}, {}
    for name in names:
        p3.parse_warm_name(name)
        log = os.path.join(runs, name, "soft_log.jsonl")
        if not os.path.exists(log):
            raise SystemExit(f"{log} missing")
        series[name] = {r["step"]: r for r in p3.trajectory(read_jsonl(log), args.every)}
        probe = os.path.join(runs, name, "probe.jsonl")
        probes[name] = {r["step"]: r for r in read_jsonl(probe)} if os.path.exists(probe) else {}
    print(f"{args.variant}: training-batch q_hat / mass, mean over each {args.every}-step window "
          "(each pass is 128 steps)")
    print("step " + "".join(f"{n:>13}" for n in names))
    for step in sorted({s for v in series.values() for s in v}):
        cells = []
        for n in names:
            r = series[n].get(step)
            cells.append("-" if r is None or r["q_hat"] is None else f"{r['q_hat']:.2f}/{r['mass']:.2f}")
        print(f"{step:<5}" + "".join(f"{c:>13}" for c in cells))
    if not any(probes.values()):
        print("no probe.jsonl (trained before the probe existed)")
        return
    n_probe = next(iter(next(p for p in probes.values() if p).values()))["n"]
    print()
    print(f"{args.variant}: held-out probe ({n_probe} conflict_eval prompts, eval mode, teacher-forced) "
          "q_hat / mass / position, every probe step ('-' = no probe log)")
    print("step " + "".join(f"{n:>16}" for n in names))
    for step in sorted({s for p in probes.values() for s in p}):
        cells = []
        for n in names:
            r = probes[n].get(step)
            cells.append("-" if r is None else f"{r['q_hat']:.2f}/{r['mass']:.2f}/{r['q_hat_pos']:.2f}")
        print(f"{step:<5}" + "".join(f"{c:>16}" for c in cells))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    t = sub.add_parser("train")
    t.add_argument("--name", help="one start, e.g. A70, B55, N50")
    t.add_argument("--shard", type=int)
    t.add_argument("--num-shards", type=int, default=1)
    t.add_argument("--max-steps", type=int, help="smoke tests only, with --name")
    t.add_argument("--gamma", type=float, nargs="+", help="V2: calibration weight(s); omit for V1")
    t.add_argument("--pos-weight", type=float, nargs="+", help="V2: order-invariance penalty weight(s); default 0")
    t.add_argument("--set", choices=list(p3.START_SETS), help="V2: the starts to train")
    s = sub.add_parser("summary")
    s.add_argument("--variant", help=f"{p3.V1} or a V2 variant such as g4_p0; omit for V1's original checks")
    s.add_argument("--set", choices=list(p3.START_SETS))
    c = sub.add_parser("compare")
    c.add_argument("--set", choices=list(p3.START_SETS), required=True)
    c.add_argument("--variants", nargs="+", required=True, help=f"e.g. {p3.V1} g1_p0 g2_p0 g4_p0")
    j = sub.add_parser("trajectory")
    j.add_argument("--variant", default=p3.V1)
    j.add_argument("--names", nargs="+")
    j.add_argument("--set", choices=list(p3.START_SETS), help="all starts of a set, instead of --names")
    j.add_argument("--every", type=int, default=16)
    g = sub.add_parser("grid")
    g.add_argument("--set", choices=list(p3.START_SETS), required=True)
    g.add_argument("--gamma", type=float, nargs="+", default=list(p3.STEP5_GAMMAS))
    g.add_argument("--pos-weight", type=float, nargs="+", default=list(p3.STEP5_POS_WEIGHTS))
    args = parser.parse_args()
    if args.cmd == "data":
        cmd_data(args)
    elif args.cmd == "train":
        cmd_train(args, t)
    elif args.cmd == "summary":
        cmd_summary(args, s)
    elif args.cmd == "compare":
        cmd_compare(args, c)
    elif args.cmd == "grid":
        cmd_grid(args, g)
    else:
        cmd_trajectory(args, j)


if __name__ == "__main__":
    main()
