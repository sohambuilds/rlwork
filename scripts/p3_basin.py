"""P3_basin Parts A, B and C, P3_tradeoff Part D (README 10.6; src/rl_strategy/basin.py). Run from the repo root.

    train           every job of a shard, each in its own process on the visible GPU (logs to <runs dir>/<name>.log;
                    finished runs are skipped):
                      --experiment sweep        Part A: N50 and A/B at q = 0.58 ... 0.72, the V1 objective and setup,
                                                into runs/P3_basin/sweep/<name>
                      --experiment tradeoff     Part D: --w (default 0.4 0.6 0.67 0.75 0.8) x --names (default
                                                A60 A63 A65 A67 B60 B63 B65 B67), into runs/P3_tradeoff/w<w>/<name>;
                                                w = 0.5 is V1, so its runs are the sweep's
                      --experiment seeds-init   Part B1: --names (default A/B 62 ... 66) x --seeds (default 1 ... 20),
                                                the sweep's setup with LoRA init seed k, data in file order, into
                                                runs/P3_basin/seeds_init/<start>_i<k>
                      --experiment seeds-order  Part B2: the same with data-order seed k and V1's LoRA init, into
                                                runs/P3_basin/seeds_order/<start>_o<k>
                      --experiment hysteresis   Part C: the runs of basin.HYST_DESIGN (fixed after Part B), each
                                                source's final adapter continued for 1024 steps at its side's common
                                                q, into runs/P3_basin/hysteresis/<source>_to<q>; evaluate each with
                                                evaluate.py --run-dir (step 0 = the source, checkpoints 256 512 1024)
    train-one       one run (what `train` launches); with --max-steps, a smoke test into --out (Part C: any
                    <source>_to<q>, before the design is fixed too)
    report-sweep    Part A: endpoint table per side, the largest margin step, tipping and boundary crossings under the
                    frozen commitment rule (and the strong one), V1 reproduction, plots in plots/P3_basin; writes
                    results/P3_basin/sweep_report.json; CPU
    report-tradeoff Part D: oriented margin / mass / q_hat / position / agree by w and start, and plots; writes
                    results/P3_tradeoff/tradeoff_report.json; CPU
    report-seeds    Part B: per start, the distribution of final oriented margins, P(commit | q) with 95% Wilson
                    intervals (frozen and strong rule), trajectory classes and crossings, tipping steps, and mass /
                    position / agree conditional on the outcome; plots; writes
                    results/P3_basin/seeds_<kind>_report.json; --partial reports whatever is evaluated so far; CPU
    report-hysteresis Part C: per side, both continuations at step 0 / 1x / 2x / 4x (margin, mass, position, agree,
                    commitment, distance moved from the source), the probe's trajectory class, and the committed-minus-
                    mixed gap with the distance between the two adapters; plots; writes
                    results/P3_basin/hysteresis_report.json; CPU

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_basin.py train --experiment sweep --shard 0 --num-shards 3
    uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/sweep --tasks conflict agree logprob \
        --agree-samples 8
    uv run python scripts/p3_basin.py report-sweep
"""

import argparse
import os
import random
import statistics
import subprocess
import sys

from rl_strategy import basin, p3
from rl_strategy.data import read_jsonl
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json

SWEEP_RUNS = os.path.join(basin.BASIN_RUNS, "sweep")
SWEEP_RESULTS = os.path.join(basin.BASIN_RESULTS, "sweep")
HYST_RUNS = os.path.join(basin.BASIN_RUNS, "hysteresis")
HYST_RESULTS = os.path.join(basin.BASIN_RESULTS, "hysteresis")


def tradeoff_dirs(w: float) -> tuple[str, str]:
    """(runs, results) of one w; w = 0.5 is V1, i.e. the Part A sweep."""
    if w == basin.V1_W:
        return SWEEP_RUNS, SWEEP_RESULTS
    return os.path.join(basin.TRADEOFF_RUNS, basin.w_name(w)), os.path.join(basin.TRADEOFF_RESULTS, basin.w_name(w))


def seeds_dirs(kind: str) -> tuple[str, str]:
    """(runs, results) of Part B1 (kind 'init') or B2 ('order')."""
    if kind not in basin.SEED_KINDS:
        raise ValueError(f"no seed kind {kind!r}")
    return os.path.join(basin.BASIN_RUNS, f"seeds_{kind}"), os.path.join(basin.BASIN_RESULTS, f"seeds_{kind}")


def setup(w: float | None = None, init_seed: int = p3.WARM_INIT_SEED, order_seed: int | None = None) -> dict:
    """The run_meta values an experiment's run must have: V1's setup, except for w (Part D) or one seed (Part B)."""
    return {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": w, "init_seed": init_seed, "order_seed": order_seed,
            "max_steps": p3.WARM_STEPS}


def seed_kind(experiment: str) -> str | None:
    return experiment[len("seeds-"):] if experiment.startswith("seeds-") else None


def finished(runs: str, name: str) -> bool:
    return os.path.exists(os.path.join(runs, name, "final", "adapter_model.safetensors"))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def seed_starts(names, parser) -> list[str]:
    names = names or list(basin.SEED_STARTS)
    for n in names:
        side, q = basin.parse_start(n)
        if side == "N" or q not in basin.SWEEP_Q:
            parser.error(f"{n}: Part B starts are A/B at sweep levels (their k = 0 run is the sweep's)")
    return names


def seed_list(seeds, parser) -> list[int]:
    seeds = seeds or list(range(1, basin.N_SEEDS + 1))
    if any(not 1 <= k <= 99 for k in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds are distinct integers in 1 .. 99 (k = 0 is V1's setup: the sweep's run)")
    return seeds


def jobs_of(args, parser) -> list[tuple[str, str, list[str]]]:
    """(tag, runs dir, train-one argv) of every job, before sharding."""
    if args.experiment == "hysteresis":
        if args.w or args.names or args.seeds:
            parser.error("--w, --names and --seeds do not apply to hysteresis: its runs are basin.HYST_DESIGN")
        try:
            planned = basin.hyst_runs()
        except ValueError as e:
            parser.error(f"{e}. Only a smoke test runs before that: train-one --experiment hysteresis --name "
                         "<source>_to<q> --max-steps 16 --out runs/P3_basin/smoke/<name>")
        return [(f"hysteresis/{r['name']}", HYST_RUNS, ["--experiment", "hysteresis", "--name", r["name"]])
                for r in planned]
    kind = seed_kind(args.experiment)
    if args.seeds and kind is None:
        parser.error("--seeds belongs to --experiment seeds-init / seeds-order")
    if args.experiment == "sweep":
        if args.w or args.names:
            parser.error("--w and --names belong to --experiment tradeoff (the sweep is fixed)")
        return [(f"sweep/{n}", SWEEP_RUNS, ["--experiment", "sweep", "--name", n]) for n in basin.sweep_starts()]
    if kind is not None:
        if args.w:
            parser.error("--w belongs to --experiment tradeoff")
        runs = seeds_dirs(kind)[0]
        names, seeds = seed_starts(args.names, parser), seed_list(args.seeds, parser)
        # seed by seed, so that every start gets its first seeds early and a partial report is balanced
        return [(f"seeds_{kind}/{r}", runs, ["--experiment", args.experiment, "--name", r])
                for k in seeds for r in (basin.seed_run_name(n, kind, k) for n in names)]
    ws = args.w or list(basin.TRADEOFF_W)
    if basin.V1_W in ws:
        parser.error("w = 0.5 is V1: its runs are Part A's sweep (runs/P3_basin/sweep); leave it out")
    names = args.names or list(basin.TRADEOFF_STARTS)
    for n in names:
        side, q = basin.parse_start(n)
        if side == "N" or q not in basin.SWEEP_Q:
            parser.error(f"{n}: tradeoff starts are A/B at sweep levels (their w = 0.5 run is the sweep's)")
    jobs = []
    for w in ws:
        runs = tradeoff_dirs(w)[0]
        jobs += [(f"{basin.w_name(w)}/{n}", runs, ["--experiment", "tradeoff", "--w", f"{w:g}", "--name", n])
                 for n in names]
    return jobs


def cmd_train(args, parser):
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= --shard < --num-shards")
    if not os.path.exists(p3.TWINS_FILE):
        parser.error(f"{p3.TWINS_FILE} missing")
    jobs = jobs_of(args, parser)[args.shard::args.num_shards]
    failed = []
    for tag, runs, argv in jobs:
        name = argv[-1]
        if finished(runs, name):
            print(f"[{tag}] already trained, skipping", flush=True)
            continue
        os.makedirs(runs, exist_ok=True)
        log = os.path.join(runs, f"{name}.log")
        print(f"[{tag}] training, log {log}", flush=True)
        with open(log, "w") as f:
            code = subprocess.run([sys.executable, __file__, "train-one", *argv], stdout=f,
                                  stderr=subprocess.STDOUT).returncode
        if code:
            print(f"[{tag}] FAILED (exit {code}); last lines of {log}:", flush=True)
            with open(log) as f:
                print("".join("    " + line for line in f.readlines()[-25:]), flush=True)
            failed.append(tag)
        else:
            print(f"[{tag}] finished", flush=True)
    if failed:
        raise SystemExit(f"failed: {failed}. Delete their run dirs and re-run this shard; finished runs are skipped.")
    print(f"shard {args.shard}/{args.num_shards} done: {[t for t, _, _ in jobs]}")


def source_dir(source: str) -> str:
    """The run dir of a Part C source: runs/P3_basin/sweep/A62, or runs/P3_basin/seeds_<kind>/A63_i05."""
    basin.source_start(source)
    if "_" in source:
        return os.path.join(seeds_dirs(basin.parse_seed_run(source)[1])[0], source)
    return os.path.join(SWEEP_RUNS, source)


def hysteresis_job(args, parser, smoke: bool) -> tuple[str, float, dict]:
    """(side, q, train_soft arguments) of a Part C run. Only runs of basin.HYST_DESIGN train into the experiment's
    dir; any valid name can be a smoke test."""
    try:
        source, side, q = basin.parse_hyst_run(args.name)
    except ValueError as e:
        parser.error(str(e))
    if not smoke:
        try:
            planned = [r["name"] for r in basin.hyst_runs()]
        except ValueError as e:
            parser.error(f"{e}. Only a smoke test (--max-steps with --out) runs before that.")
        if args.name not in planned:
            parser.error(f"{args.name} is not one of Part C's runs: {planned}")
    src = source_dir(source)
    if not finished(os.path.dirname(src), source):
        parser.error(f"the source {src} has no final adapter")
    meta = read_json(os.path.join(src, "run_meta.json"))
    objective = {k: meta.get(k) for k in ("gamma", "pos_weight", "mass_cal_w")}
    if objective != {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": None}:
        parser.error(f"the source {src} was not trained with V1's objective: {objective}")
    return side, q, {"init_adapter": os.path.join(src, "final"), "probe_sample_every": None}


def cmd_train_one(args, parser):
    kind = seed_kind(args.experiment)
    if args.w is not None and args.experiment != "tradeoff":
        parser.error("--w belongs to --experiment tradeoff")
    smoke = args.max_steps is not None
    kwargs = {"mass_cal_w": None, "probe_sample_every": basin.PROBE_SAMPLE_EVERY}
    if args.experiment == "hysteresis":
        side, q, extra = hysteresis_job(args, parser, smoke)
        runs = HYST_RUNS
        kwargs.update(extra)
    elif kind is not None:
        try:
            start, name_kind, k = basin.parse_seed_run(args.name)
        except ValueError as e:
            parser.error(str(e))
        if name_kind != kind:
            parser.error(f"{args.name} is a seeds-{name_kind} run, not seeds-{kind}")
        seed_starts([start], parser)
        side, q = basin.parse_start(start)
        runs = seeds_dirs(kind)[0]
        kwargs.update(basin.seed_kwargs(kind, k), probe_sample_every=basin.PROBE_SAMPLE_EVERY_SEEDS)
    elif args.experiment == "sweep":
        side, q = basin.parse_start(args.name)
        runs = SWEEP_RUNS
    else:
        if args.w is None or len(args.w) != 1 or args.w[0] == basin.V1_W:
            parser.error("--experiment tradeoff trains one --w other than 0.5")
        side, q = basin.parse_start(args.name)
        runs = tradeoff_dirs(args.w[0])[0]
        kwargs["mass_cal_w"] = args.w[0]
    out = os.path.join(runs, args.name)
    if smoke:
        if args.out is None or os.path.normpath(args.out) == os.path.normpath(out):
            parser.error("--max-steps is a smoke test: give --out somewhere other than the experiment's run dir")
        out = args.out
    elif args.out is not None:
        parser.error("--out is for smoke tests (with --max-steps)")
    if args.experiment == "hysteresis":
        kwargs["max_steps"] = args.max_steps or basin.HYST_STEPS
        kwargs["save_steps"] = sorted({s for s in basin.HYST_SAVE_STEPS if s < kwargs["max_steps"]}
                                      | {kwargs["max_steps"]})
    else:
        kwargs["max_steps"] = args.max_steps or p3.WARM_STEPS
    from rl_strategy.soft_training import train_soft

    print("saved", train_soft(side, q, out, name=args.name, probe="basin", **kwargs))


# --------------------------------------------------------------------------------------
# Reports (CPU)
# --------------------------------------------------------------------------------------
def load_run(runs: str, results: str, name: str, expect: dict, start: str | None = None) -> dict | None:
    """Readout, probe rows and tipping of one finished, evaluated run (start: its start, if the name is not one);
    None if it has no evaluation yet. Refuses stale evaluations and runs whose recorded setup is not `expect`."""
    side, q = basin.parse_start(start or name)
    path = os.path.join(results, f"{name}.json")
    if not os.path.exists(path):
        return None
    summary = read_json(path)
    want = os.path.join(runs, name, "final")
    if os.path.normpath(summary.get("adapter") or "") != os.path.normpath(want) \
            or summary.get("adapter_sha256") != sha256_file(os.path.join(want, "adapter_model.safetensors")):
        raise SystemExit(f"{path} is not an evaluation of the current {want}: re-run evaluate.py --p3-runs {runs}")
    meta = read_json(os.path.join(runs, name, "run_meta.json"))
    wrong = {k: meta.get(k) for k, v in expect.items() if meta.get(k) != v}
    if wrong:
        raise SystemExit(f"{runs}/{name} was not trained with this experiment's setup: {wrong} (expected {expect})")
    probe_path = os.path.join(runs, name, "probe.jsonl")
    probe = read_jsonl(probe_path) if os.path.exists(probe_path) else []
    row = p3.readout(summary, read_jsonl(os.path.join(results, f"{name}.records.jsonl")))
    row.update(name=name, start=start or name, side=side, q=q, target=p3.kite_weight(side, q),
               oriented_margin=basin.orient(side, row["margin"]),
               oriented_q_hat=row["q_hat"] if side != "B" else 1.0 - row["q_hat"],
               committed=basin.committed(side, row),
               committed_strong=basin.committed(side, row, basin.STRONG_COMMIT_MIN_MASS),
               init_seed=meta.get("init_seed"), order_seed=meta.get("order_seed"),
               commit=(meta.get("git") or {}).get("commit"), adapter_sha256=summary["adapter_sha256"])
    row["tipping"] = basin.tipping(side, probe) if probe else None
    row["tipping_strong"] = basin.tipping(side, probe, basin.STRONG_COMMIT_MIN_MASS) if probe else None
    return {"readout": row, "probe": probe}


def load_all(items, partial: bool = False):
    """items: [(runs, results, name, expect, start)] -> ({name: run}, [missing]); unless partial, exits listing the
    runs still to evaluate."""
    out, missing = {}, []
    for runs, results, name, expect, start in items:
        run = load_run(runs, results, name, expect, start)
        if run is None:
            missing.append(f"{runs}/{name}")
        else:
            out[name] = run
    if missing and not partial:
        raise SystemExit(f"no evaluation for {missing}: train them, then run evaluate.py --p3-runs <their dir>")
    return out, missing


def f(x, spec="{:.3f}"):
    return "  -  " if x is None else spec.format(x)


def rule_text() -> str:
    state = "frozen" if basin.COMMIT_RULE_FROZEN else "provisional (may be adjusted once from Part A, then frozen)"
    return (f"committed = oriented margin >= {basin.COMMIT_MIN_MARGIN} and mass >= {basin.COMMIT_MIN_MASS} and "
            f"teacher-forced position <= {basin.COMMIT_MAX_POSITION} ({state}); strong = the same with mass >= "
            f"{basin.STRONG_COMMIT_MIN_MASS} (sensitivity analysis)")


def traj_text(t: dict | None) -> str:
    """'stayed', 'escaped x3', ...: the trajectory class and, when not 0 or 1, the number of crossings."""
    if not t:
        return "-"
    return t["trajectory"] + (f" x{t['crossings']}" if t["crossings"] > 1 else "")


def v1_reproduction(name: str, sha: str) -> str:
    v1 = os.path.join(p3.WARM_RUNS, name, "final", "adapter_model.safetensors")
    if not os.path.exists(v1):
        return "-"
    return "same" if sha256_file(v1) == sha else "DIFFERENT"


def cmd_report_sweep(args, parser):
    runs, _ = load_all([(SWEEP_RUNS, SWEEP_RESULTS, n, setup(), None) for n in basin.sweep_starts()])
    neutral = runs[basin.start_name("N", p3.NEUTRAL_Q)]["readout"]
    print(rule_text())
    print("margin and q_hat oriented (B: -margin, 1 - q_hat); pos_tf = teacher-forced position; P_pos sampled; "
          "commit / strong at the endpoint; tip = first / stable committed probe step and traj = the probe "
          "trajectory (frozen rule; x<n> = boundary crossings); peak = largest oriented probe margin (step)")
    report = {"created": now_iso(), "git": git_state(), "rule": rule_text(), "sides": {}}
    for side in ("A", "B"):
        names = [basin.start_name(side, q) for q in basin.SWEEP_Q]
        print(f"\nside {side}" + (" (w_K = q)" if side == "A" else " (w_K = 1 - q)"))
        print("q     margin  q_hat  mass   pos_tf  P_pos  agree  parse  commit strong  tip first/stable  "
              "traj            peak          V1")
        rows = []
        for n in [neutral["name"], *names]:
            r = runs[n]["readout"]
            t = r["tipping"] or {}
            margin = r["margin"] if side == "A" else -r["margin"]  # N50 too: its margin in this side's direction
            q_hat = r["q_hat"] if side == "A" else 1.0 - r["q_hat"]
            parse = min(r["conflict_parse"] or 0.0, r["agree_parse"] or 0.0)
            v1 = v1_reproduction(n, r["adapter_sha256"])
            print(f"{r['q']:.2f}  {margin:+6.2f}  {q_hat:.3f}  {r['mass']:.3f}  {r['q_hat_pos']:.3f}   "
                  f"{f(r['P_pos'])}  {f(r['agree_accuracy'])}  {parse:.3f}  {'yes' if r['committed'] else 'no':<6} "
                  f"{'yes' if r['committed_strong'] else 'no':<6}  "
                  f"{str(t.get('first_commit_step', '-')):>5} / {str(t.get('stable_commit_step', '-')):<5}    "
                  f"{traj_text(r['tipping']):<15} "
                  f"{t.get('peak_margin', float('nan')):+5.2f} ({t.get('peak_step', '-')})  {v1}")
            rows.append({**r, "side_view": side, "margin_view": margin, "q_hat_view": q_hat, "v1": v1})
        jump = basin.largest_jump([r["q"] for r in rows], [r["margin_view"] for r in rows])
        print(f"largest margin step: {jump['from']:.2f} -> {jump['to']:.2f}, {jump['margin_step']:+.2f} nats "
              f"(requested logit step {jump['requested_logit_step']:+.3f})")
        base = {(r["tipping"] or {}).get("base_committed") for r in rows if r["side"] == side}
        print(f"base model (the step 0 probe, not counted above) committed in side {side}'s direction: "
              f"{'/'.join(str(b) for b in sorted(base, key=str))}")
        report["sides"][side] = {"rows": rows, "largest_jump": jump}
    report["probe"] = {n: run["probe"] for n, run in runs.items()}
    different = [r["name"] for s in report["sides"].values() for r in s["rows"] if r["v1"] == "DIFFERENT"]
    print("\nV1 reproduction (bit-identical final adapter where V1 trained the same start): "
          + ("FAIL for " + ", ".join(sorted(set(different))) if different else "every shared start is the same"))
    out = os.path.join(basin.BASIN_RESULTS, "sweep_report.json")
    write_json(out, report)
    print(f"wrote {out}")
    if not args.no_plots:
        for path in plot_sweep(report):
            print(f"wrote {path}")


def cmd_report_tradeoff(args, parser):
    ws = sorted(set(args.w or basin.TRADEOFF_W) | {basin.V1_W})
    names = args.names or list(basin.TRADEOFF_STARTS)
    table = {}
    for w in ws:
        runs, results = tradeoff_dirs(w)
        expect = setup(None if w == basin.V1_W else w)
        table[w] = load_all([(runs, results, n, expect, None) for n in names])[0]
    print("P3_tradeoff: L_w = 2 [(1 - w)(-log M) + w CE(w_K, q_hat)]; w = 0.5 is V1 (the Part A sweep runs). "
          "Cells: oriented margin / mass")
    print("start " + "".join(f"{basin.w_name(w):>14}" for w in ws))
    for n in names:
        cells = [f"{table[w][n]['readout']['oriented_margin']:+.2f}/{table[w][n]['readout']['mass']:.3f}" for w in ws]
        print(f"{n:<6}" + "".join(f"{c:>14}" for c in cells))
    print("\nagree accuracy / teacher-forced position")
    for n in names:
        cells = [f"{f(table[w][n]['readout']['agree_accuracy'])}/{table[w][n]['readout']['q_hat_pos']:.3f}"
                 for w in ws]
        print(f"{n:<6}" + "".join(f"{c:>14}" for c in cells))
    print("\n" + rule_text())
    print("committed at the end, frozen rule / strong rule")
    for n in names:
        cells = ["/".join("yes" if table[w][n]["readout"][k] else "no" for k in ("committed", "committed_strong"))
                 for w in ws]
        print(f"{n:<6}" + "".join(f"{c:>14}" for c in cells))
    report = {"created": now_iso(), "git": git_state(), "ws": ws, "names": names, "rule": rule_text(),
              "readouts": {basin.w_name(w): {n: table[w][n]["readout"] for n in names} for w in ws},
              "probe": {basin.w_name(w): {n: table[w][n]["probe"] for n in names} for w in ws}}
    out = os.path.join(basin.TRADEOFF_RESULTS, "tradeoff_report.json")
    write_json(out, report)
    print(f"wrote {out}")
    if not args.no_plots:
        for path in plot_tradeoff(report):
            print(f"wrote {path}")


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def seed_summary(rows: list[dict]) -> dict:
    """One start's Part B runs (readout rows, with tipping) -> its distribution summary. P(commit) and the margins
    are endpoint values; trajectories, crossings and tipping steps come from the probe."""
    n = len(rows)
    if not n:
        raise ValueError("no runs")
    out = {"n": n}
    for key, flag in (("commit", "committed"), ("strong", "committed_strong")):
        x = sum(1 for r in rows if r[flag])
        out[key] = {"x": x, "p": x / n, "ci95": list(basin.wilson(x, n))}
    out["margins"] = sorted(r["oriented_margin"] for r in rows)
    tips = [r["tipping"] for r in rows if r["tipping"]]
    out["trajectory"] = {c: sum(1 for t in tips if t["trajectory"] == c) for c in basin.TRAJECTORY_CLASSES}
    out["crossings_mean"] = statistics.mean(t["crossings"] for t in tips) if tips else None
    out["first_commit_median"] = _median([t["first_commit_step"] for t in tips])
    out["stable_commit_median"] = _median([t["stable_commit_step"] for t in tips])
    out["peak_margin_median"] = _median([t["peak_margin"] for t in tips])
    out["probe_endpoint_disagree"] = sum(1 for r in rows if r["tipping"]
                                         and r["tipping"]["committed_at_end"] != r["committed"])
    for label, flag in (("committed", True), ("uncommitted", False)):
        g = [r for r in rows if r["committed"] == flag]
        out[label] = {"n": len(g), "margin": _median([r["oriented_margin"] for r in g]),
                      "q_hat": _median([r["oriented_q_hat"] for r in g]), "mass": _median([r["mass"] for r in g]),
                      "position": _median([r["q_hat_pos"] for r in g]),
                      "agree": _median([r["agree_accuracy"] for r in g])}
    return out


def cmd_report_seeds(args, parser):
    kind = args.experiment
    runs_dir, results_dir = seeds_dirs(kind)
    names = sorted(seed_starts(args.names, parser), key=basin.parse_start)  # side A by level, then side B
    seeds = seed_list(args.seeds, parser)
    items = [(runs_dir, results_dir, basin.seed_run_name(n, kind, k), setup(**basin.seed_kwargs(kind, k)), n)
             for n in names for k in seeds]
    runs, missing = load_all(items, partial=args.partial)
    if not runs:
        raise SystemExit(f"nothing evaluated yet in {results_dir}")
    reference = {n: load_run(SWEEP_RUNS, SWEEP_RESULTS, n, setup()) for n in names}  # k = 0: the Part A run
    what = ("LoRA init seed k (INIT_SEED_BASE + k), the twin file's order" if kind == "init" else
            "data-order seed k (ORDER_SEED_BASE + k, twin pairs shuffled as units), V1's LoRA init")
    print(f"Part B{'1' if kind == 'init' else '2'} ({kind}): {what}; seeds {min(seeds)} .. {max(seeds)}; "
          f"everything else is the sweep's setup")
    print(rule_text())
    print("commit / strong, the margins and the outcome split are endpoint values (full eval sets); traj, cross, "
          "first / stable are the probe's (every 8 steps); disagree = runs whose last probe and endpoint differ "
          "(frozen rule); Part A = the sweep's deterministic run (k = 0)")
    if missing:
        print(f"PARTIAL: {len(runs)} of {len(items)} runs evaluated ({len(missing)} missing)")
    summaries = {}
    print("\nstart   n  commit  95% CI      strong  margin min / median / max  never stayed escaped recomm  "
          "cross  first stable  disagree  Part A")
    for n in names:
        rows = [runs[r]["readout"] for r in (basin.seed_run_name(n, kind, k) for k in seeds) if r in runs]
        if not rows:
            print(f"{n:<6}  0")
            continue
        s = summaries[n] = seed_summary(rows)
        ref = reference[n]["readout"] if reference[n] else None
        tr = s["trajectory"]
        print(f"{n:<6} {s['n']:>2}  {s['commit']['x']:>2}/{s['n']:<3} {s['commit']['ci95'][0]:.2f}-"
              f"{s['commit']['ci95'][1]:.2f}   {s['strong']['x']:>2}/{s['n']:<3}  "
              f"{s['margins'][0]:+6.2f} / {_median(s['margins']):+6.2f} / {s['margins'][-1]:+6.2f}     "
              f"{tr['never']:>5} {tr['stayed']:>6} {tr['escaped']:>7} {tr['recommitted']:>6}  "
              f"{f(s['crossings_mean'], '{:.1f}'):>5}  {f(s['first_commit_median'], '{:.0f}'):>5} "
              f"{f(s['stable_commit_median'], '{:.0f}'):>6}  {s['probe_endpoint_disagree']:>8}  "
              + (f"{ref['oriented_margin']:+.2f} {'yes' if ref['committed'] else 'no'} {traj_text(ref['tipping'])}"
                 if ref else "-"))
    print("\nfinal oriented margins, sorted (* = committed at the endpoint)")
    for n, s in summaries.items():
        flags = sorted(((runs[r]["readout"]["oriented_margin"], runs[r]["readout"]["committed"])
                        for r in (basin.seed_run_name(n, kind, k) for k in seeds) if r in runs))
        print(f"{n:<6} " + " ".join(f"{m:+.2f}{'*' if c else ' '}" for m, c in flags))
    print("\nby endpoint outcome (medians): n, oriented margin, oriented q_hat, mass, position, agree")
    print("start   committed                                  uncommitted")
    for n, s in summaries.items():
        cells = []
        for label in ("committed", "uncommitted"):
            g = s[label]
            cells.append(f"{g['n']:>2} " + (f"{g['margin']:+5.2f} {g['q_hat']:.3f} {g['mass']:.3f} "
                                             f"{g['position']:.3f} {f(g['agree'])}" if g["n"] else " " * 29))
        print(f"{n:<6}  " + "   |   ".join(cells))
    humps = {n: basin.two_humps([runs[r]["readout"] for r in (basin.seed_run_name(n, kind, k) for k in seeds)
                                 if r in runs]) for n in summaries}
    verdicts = {side: basin.hump_verdict({n: h for n, h in humps.items() if n[0] == side}) for side in ("A", "B")}
    print(f"\ntwo-hump rule (README 10.6): a gap >= {basin.HUMP_MIN_GAP:g} nat with >= {basin.HUMP_MIN_SIDE} runs on "
          f"each side, at >= {basin.HUMP_MIN_LEVELS} levels of a side"
          + ("; PARTIAL, not a verdict" if missing else ""))
    print("start   widest gap   below / above   below: mixed / positional   meets it")
    for n, h in humps.items():
        if h["gap"] is None:
            print(f"{n:<6}  too few runs")
            continue
        print(f"{n:<6}  {h['gap']:>10.2f}   {h['lower']['n']:>5} / {h['upper']['n']:<5}   "
              f"{h['lower']['mixed']:>11} / {h['lower']['positional']:<10}   {'yes' if h['two_humps'] else 'no'}")
    for side, v in verdicts.items():
        print(f"side {side}: " + (f"TWO HUMPS at {v['lower_kinds']}" if v["shown"] else
                                  f"two humps NOT SHOWN (levels that meet it: {v['levels'] or 'none'})"))
    report = {"created": now_iso(), "git": git_state(), "kind": kind, "seeds": seeds, "names": names,
              "rule": rule_text(), "missing": missing, "summaries": summaries, "humps": humps,
              "hump_verdicts": verdicts,
              "reference": {n: (r["readout"] if r else None) for n, r in reference.items()},
              "readouts": {r: run["readout"] for r, run in runs.items()},
              "probe": {r: run["probe"] for r, run in runs.items()}}
    out = os.path.join(basin.BASIN_RESULTS, f"seeds_{kind}_report.json")
    write_json(out, report)
    print(f"wrote {out}")
    if not args.no_plots:
        for path in plot_seeds(report):
            print(f"wrote {path}")


HYST_READOUTS = (0, *basin.HYST_SAVE_STEPS)  # step 0 = the source itself


def load_hyst(r: dict) -> dict | None:
    """One Part C run of the design (r from basin.hyst_runs): readouts at step 0 (the source adapter) and every saved
    checkpoint, the probe and its tipping. None until it is trained and every readout is evaluated. Refuses stale
    evaluations and runs not trained as this design's run."""
    name, side = r["name"], r["side"]
    run = os.path.join(HYST_RUNS, name)
    if not finished(HYST_RUNS, name):
        return None
    src_final = os.path.join(source_dir(r["source"]), "final")
    meta = read_json(os.path.join(run, "run_meta.json"))
    expect = {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": None, "order_seed": None, "max_steps": basin.HYST_STEPS,
              "side": side, "q": r["q"]}
    wrong = {k: meta.get(k) for k, v in expect.items() if meta.get(k) != v}
    if os.path.normpath(meta.get("start_adapter") or "") != os.path.normpath(src_final):
        wrong["start_adapter"] = meta.get("start_adapter")
    if wrong:
        raise SystemExit(f"{run} was not trained as Part C's {name}: {wrong} (expected {expect}, from {src_final})")
    results = os.path.join(HYST_RESULTS, name)
    rows, paths = {}, {}
    for step in HYST_READOUTS:
        path = os.path.join(results, f"step_{step}.json")
        if not os.path.exists(path):
            return None
        summary = read_json(path)
        want = src_final if step == 0 else os.path.join(run, f"checkpoint-{step}")
        if os.path.normpath(summary.get("adapter") or "") != os.path.normpath(want) \
                or summary.get("adapter_sha256") != sha256_file(os.path.join(want, "adapter_model.safetensors")):
            raise SystemExit(f"{path} is not an evaluation of the current {want}: re-run evaluate.py --run-dir {run}")
        row = p3.readout(summary, read_jsonl(os.path.join(results, f"step_{step}.records.jsonl")))
        row.update(step=step, oriented_margin=basin.orient(side, row["margin"]),
                   oriented_q_hat=row["q_hat"] if side != "B" else 1.0 - row["q_hat"],
                   committed=basin.committed(side, row),
                   committed_strong=basin.committed(side, row, basin.STRONG_COMMIT_MIN_MASS),
                   moved=(summary.get("displacement") or {}).get("effective_fro"))
        rows[str(step)], paths[str(step)] = row, want
    probe = read_jsonl(os.path.join(run, "probe.jsonl"))
    return {**r, "rows": rows, "adapters": paths, "probe": probe,
            "tipping": basin.tipping(side, probe) if probe else None}


def cmd_report_hysteresis(args, parser):
    from rl_strategy import adapters

    try:
        planned = basin.hyst_runs()
    except ValueError as e:
        parser.error(str(e))
    runs = {r["name"]: load_hyst(r) for r in planned}
    missing = [n for n, got in runs.items() if got is None]
    if missing and not args.partial:
        raise SystemExit(f"not trained or not fully evaluated: {missing}. Train them, then evaluate each with "
                         f"evaluate.py --run-dir {HYST_RUNS}/<name>")
    if len(missing) == len(runs):
        raise SystemExit("nothing evaluated yet")
    print(f"Part C (hysteresis): each source continues from its final adapter with V1's objective at its side's common "
          f"q, {basin.HYST_STEPS} steps, the twin file's order, a fresh optimiser. Readouts: step 0 (the source) and "
          f"{', '.join(map(str, basin.HYST_SAVE_STEPS))} (1x, 2x, 4x the original {p3.WARM_STEPS} steps)")
    print(rule_text())
    print("moved = effective-weight distance (Frobenius) of the adapter from its source")
    if missing:
        print(f"PARTIAL: {len(runs) - len(missing)} of {len(runs)} runs ({missing} missing)")
    gaps = {}
    for side in sorted({r["side"] for r in planned}):
        mine = {r["role"]: runs[r["name"]] for r in planned if r["side"] == side}
        q = next(r["q"] for r in planned if r["side"] == side)
        print(f"\nside {side}, common q = {q:.2f}")
        print("role       source        step  margin  q_hat  mass   pos_tf  agree  commit strong   moved")
        for role in basin.HYST_ROLES:
            got = mine[role]
            source = next(r["source"] for r in planned if r["side"] == side and r["role"] == role)
            if got is None:
                print(f"{role:<10} {source:<12}  not trained / evaluated yet")
                continue
            for step, row in got["rows"].items():
                print(f"{role:<10} {source:<12} {step:>5}  {row['oriented_margin']:+6.2f}  {row['oriented_q_hat']:.3f}"
                      f"  {row['mass']:.3f}  {row['q_hat_pos']:.3f}  {f(row['agree_accuracy'])}  "
                      f"{'yes' if row['committed'] else 'no':<6} {'yes' if row['committed_strong'] else 'no':<6} "
                      f"{f(row['moved'], '{:7.3f}')}")
            t = got["tipping"]
            if t:
                print(f"{'':<10} probe over the continuation: {traj_text(t)}, first / stable commit "
                      f"{t['first_commit_step']} / {t['stable_commit_step']}; the source at the step 0 probe: "
                      f"{'committed' if t['base_committed'] else 'not committed'}")
        if any(mine[role] is None for role in basin.HYST_ROLES):
            continue
        print("committed source minus mixed source: step, oriented margin, mass, same status, adapter distance")
        gaps[side] = []
        for step in mine["mixed"]["rows"]:
            a, b = mine["committed"]["rows"][step], mine["mixed"]["rows"][step]
            dist = adapters.displacement(mine["committed"]["adapters"][step],
                                         mine["mixed"]["adapters"][step])["effective_fro"]
            g = {"step": int(step), "margin": a["oriented_margin"] - b["oriented_margin"],
                 "mass": a["mass"] - b["mass"], "same_status": a["committed"] == b["committed"],
                 "adapter_distance": dist}
            gaps[side].append(g)
            print(f"{'':<10} {step:>5}  {g['margin']:+6.2f}  {g['mass']:+.3f}  {'yes' if g['same_status'] else 'no':<4}"
                  f"  {dist:.3f}")
    report = {"created": now_iso(), "git": git_state(), "design": basin.HYST_DESIGN, "rule": rule_text(),
              "steps": basin.HYST_STEPS, "readout_steps": list(HYST_READOUTS), "missing": missing,
              "runs": {n: got for n, got in runs.items() if got is not None}, "gaps": gaps}
    out = os.path.join(basin.BASIN_RESULTS, "hysteresis_report.json")
    write_json(out, report)
    print(f"wrote {out}")
    if not args.no_plots:
        for path in plot_hysteresis(report):
            print(f"wrote {path}")


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
SIDE_COLOR = {"A": "#2a6fb0", "B": "#d07a1f"}
SIDE_CMAP = {"A": "Blues", "B": "Oranges"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _shade(side: str, frac: float):
    import matplotlib

    return matplotlib.colormaps[SIDE_CMAP[side]](0.35 + 0.65 * frac)


def plot_sweep(report: dict) -> list[str]:
    plt = _plt()
    os.makedirs(basin.PLOTS, exist_ok=True)
    paths = []
    # 1a. endpoints, raw, against the requested P(y_K): one curve through B, N50 and A
    allrows = {r["name"]: r for s in report["sides"].values() for r in s["rows"]}
    rows = sorted(allrows.values(), key=lambda r: r["target"])
    panels = [("margin", "margin (nats)"), ("q_hat", "q_hat"), ("mass", "mass P_K + P_L"),
              ("q_hat_pos", "position (teacher-forced)"), ("agree_accuracy", "agree accuracy")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4), constrained_layout=True)
    for ax, (key, label) in zip(axes, panels):
        xs = [r["target"] for r in rows]
        ax.plot(xs, [r[key] for r in rows], color="#555555", lw=1, zorder=1)
        for r in rows:
            ax.scatter(r["target"], r[key], s=18, zorder=2,
                       color=SIDE_COLOR.get(r["side"], "#555555"), edgecolor="white", linewidth=0.5)
        ax.set_xlabel("requested P(y_K)")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.25)
    path = os.path.join(basin.PLOTS, "sweep_endpoints_raw.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    # 1b. endpoints oriented: A and B (oriented) against the level q
    panels = [("margin_view", "oriented margin (nats)"), ("q_hat_view", "oriented q_hat"), ("mass", "mass"),
              ("q_hat_pos", "position (teacher-forced)"), ("P_pos", "P_pos (sampled)"),
              ("agree_accuracy", "agree accuracy")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.4), constrained_layout=True)
    for ax, (key, label) in zip(axes, panels):
        for side, s in report["sides"].items():
            pts = [(r["q"], r[key]) for r in s["rows"] if r[key] is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3.5, lw=1.5,
                    color=SIDE_COLOR[side], label=side)
        ax.set_xlabel("level q")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    path = os.path.join(basin.PLOTS, "sweep_endpoints_oriented.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    # 2. training trajectories from the probe, per side, one line per level
    for side, s in report["sides"].items():
        panels = [("margin", "oriented margin"), ("mass", "mass"), ("q_hat", "oriented q_hat"),
                  ("q_hat_pos", "position (teacher-forced)")]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), constrained_layout=True)
        levels = [r for r in s["rows"] if r["side"] == side]
        for i, r in enumerate(levels):
            probe = sorted(report["probe"][r["name"]], key=lambda p: p["step"])
            steps = [p["step"] for p in probe]
            series = {"margin": [basin.orient(side, p["margin"]) for p in probe], "mass": [p["mass"] for p in probe],
                      "q_hat": [p["q_hat"] if side == "A" else 1 - p["q_hat"] for p in probe],
                      "q_hat_pos": [p["q_hat_pos"] for p in probe]}
            for ax, (key, _) in zip(axes, panels):
                ax.plot(steps, series[key], lw=1.2, color=_shade(side, i / max(1, len(levels) - 1)),
                        label=f"{r['q']:.2f}" if key == "margin" else None)
        for ax, (_, label) in zip(axes, panels):
            ax.set_xlabel("optimizer step")
            ax.set_title(label, fontsize=10)
            ax.grid(alpha=0.25)
        axes[0].axhline(basin.COMMIT_MIN_MARGIN, color="#999999", lw=0.8, ls="--")
        axes[1].axhline(basin.COMMIT_MIN_MASS, color="#999999", lw=0.8, ls="--")
        axes[0].legend(title="q", fontsize=7, ncol=2, frameon=False)
        path = os.path.join(basin.PLOTS, f"sweep_trajectories_{side}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    # 3. oriented margin against mass at the endpoint, coloured by level
    fig, ax = plt.subplots(figsize=(5.2, 4.2), constrained_layout=True)
    for side, s in report["sides"].items():
        levels = [r for r in s["rows"] if r["side"] == side]
        for i, r in enumerate(levels):
            ax.scatter(r["mass"], abs(r["margin_view"]), s=30, marker="o" if side == "A" else "^",
                       color=_shade(side, i / max(1, len(levels) - 1)), edgecolor="white", linewidth=0.5,
                       label=side if i == len(levels) - 1 else None)
            ax.annotate(f"{r['q']:.2f}", (r["mass"], abs(r["margin_view"])), fontsize=6, xytext=(3, 2),
                        textcoords="offset points", color="#444444")
    ax.set_xlabel("mass P_K + P_L")
    ax.set_ylabel("|oriented margin| (nats)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    path = os.path.join(basin.PLOTS, "sweep_margin_vs_mass.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def plot_tradeoff(report: dict) -> list[str]:
    plt = _plt()
    os.makedirs(basin.PLOTS, exist_ok=True)
    ws, names = report["ws"], report["names"]
    panels = [("oriented_margin", "oriented margin (nats)"), ("mass", "mass"), ("oriented_q_hat", "oriented q_hat"),
              ("q_hat_pos", "position (teacher-forced)"), ("agree_accuracy", "agree accuracy")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4), constrained_layout=True)
    for side in ("A", "B"):
        mine = [n for n in names if n.startswith(side)]
        for i, n in enumerate(mine):
            color = _shade(side, i / max(1, len(mine) - 1))
            for ax, (key, _) in zip(axes, panels):
                ax.plot(ws, [report["readouts"][basin.w_name(w)][n][key] for w in ws], marker="o", ms=3.5, lw=1.3,
                        color=color, ls="-" if side == "A" else "--", label=n if key == "oriented_margin" else None)
    for ax, (_, label) in zip(axes, panels):
        ax.axvline(basin.V1_W, color="#999999", lw=0.8, ls=":")
        ax.set_xlabel("w (calibration weight)")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    path = os.path.join(basin.PLOTS, "tradeoff_endpoints.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def plot_seeds(report: dict) -> list[str]:
    plt = _plt()
    os.makedirs(basin.PLOTS, exist_ok=True)
    kind, paths = report["kind"], []
    readouts = list(report["readouts"].values())
    levels = sorted({r["q"] for r in readouts})
    sides = [s for s in ("A", "B") if any(r["side"] == s for r in readouts)]
    ref = {n: r for n, r in report["reference"].items() if r}
    jitter = random.Random(0)
    # 1. every endpoint's oriented margin against q, one panel per side; the Part A run (k = 0) as a black cross
    fig, axes = plt.subplots(1, len(sides), figsize=(5.2 * len(sides), 4.0), constrained_layout=True, squeeze=False)
    for ax, side in zip(axes[0], sides):
        for r in (r for r in readouts if r["side"] == side):
            ax.scatter(r["q"] + jitter.uniform(-0.0025, 0.0025), r["oriented_margin"], s=16,
                       color=SIDE_COLOR[side] if r["committed"] else "#bbbbbb", edgecolor="white", linewidth=0.4)
        for r in (r for r in ref.values() if r["side"] == side):
            ax.scatter(r["q"], r["oriented_margin"], marker="x", s=40, color="black", zorder=3)
        ax.axhline(basin.COMMIT_MIN_MARGIN, color="#999999", lw=0.8, ls="--")
        ax.set_xticks(levels)
        ax.set_xlabel("level q")
        ax.set_ylabel("final oriented margin (nats)")
        ax.set_title(f"side {side}: coloured = committed, x = Part A run", fontsize=10)
        ax.grid(alpha=0.25)
    path = os.path.join(basin.PLOTS, f"seeds_{kind}_margins.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    # 2. P(commit | q) with 95% Wilson intervals, frozen rule (solid) and strong rule (dashed)
    fig, ax = plt.subplots(figsize=(5.6, 4.0), constrained_layout=True)
    for side in sides:
        for key, ls, label in (("commit", "-", "frozen rule"), ("strong", "--", "strong rule")):
            pts = sorted((basin.parse_start(n)[1], s[key]) for n, s in report["summaries"].items()
                         if basin.parse_start(n)[0] == side)
            xs = [q + (0.001 if side == "B" else -0.001) for q, _ in pts]
            ys = [c["p"] for _, c in pts]
            err = [[y - c["ci95"][0] for y, (_, c) in zip(ys, pts)], [c["ci95"][1] - y for y, (_, c) in zip(ys, pts)]]
            ax.errorbar(xs, ys, yerr=err, marker="o", ms=4, lw=1.4, ls=ls, capsize=2, color=SIDE_COLOR[side],
                        label=f"{side}, {label}")
    ax.set_xticks(levels)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("level q")
    ax.set_ylabel("P(commit at the endpoint)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    path = os.path.join(basin.PLOTS, f"seeds_{kind}_pcommit.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    # 3. probe trajectories of the oriented margin, one panel per start; grey = uncommitted at the endpoint
    fig, axes = plt.subplots(len(sides), len(levels), figsize=(3.4 * len(levels), 2.9 * len(sides)),
                             constrained_layout=True, squeeze=False, sharey=True)
    for i, side in enumerate(sides):
        for j, q in enumerate(levels):
            ax = axes[i][j]
            for name, r in report["readouts"].items():
                if r["side"] != side or r["q"] != q:
                    continue
                probe = sorted(report["probe"][name], key=lambda p: p["step"])
                ax.plot([p["step"] for p in probe], [basin.orient(side, p["margin"]) for p in probe], lw=0.8,
                        alpha=0.8, color=SIDE_COLOR[side] if r["committed"] else "#aaaaaa")
            ax.axhline(basin.COMMIT_MIN_MARGIN, color="#999999", lw=0.8, ls="--")
            ax.set_title(basin.start_name(side, q), fontsize=10)
            ax.grid(alpha=0.25)
            if i == len(sides) - 1:
                ax.set_xlabel("optimizer step")
            if j == 0:
                ax.set_ylabel("oriented margin")
    path = os.path.join(basin.PLOTS, f"seeds_{kind}_trajectories.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    # 4. endpoint mass against oriented margin, coloured by level: are there two clusters?
    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    for side in sides:
        for r in (r for r in readouts if r["side"] == side):
            ax.scatter(r["mass"], r["oriented_margin"], s=16, marker="o" if side == "A" else "^",
                       color=_shade(side, levels.index(r["q"]) / max(1, len(levels) - 1)), edgecolor="white",
                       linewidth=0.4)
    ax.axhline(basin.COMMIT_MIN_MARGIN, color="#999999", lw=0.8, ls="--")
    ax.axvline(basin.COMMIT_MIN_MASS, color="#999999", lw=0.8, ls="--")
    ax.axvline(basin.STRONG_COMMIT_MIN_MASS, color="#cccccc", lw=0.8, ls=":")
    ax.set_xlabel("mass P_K + P_L")
    ax.set_ylabel("final oriented margin (nats)")
    ax.set_title("A circles, B triangles; darker = higher q", fontsize=10)
    ax.grid(alpha=0.25)
    path = os.path.join(basin.PLOTS, f"seeds_{kind}_mass_margin.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


HYST_ROLE_STYLE = {"mixed": ("#8a8a8a", "--"), "committed": (None, "-")}  # committed: the side's colour


def plot_hysteresis(report: dict) -> list[str]:
    """Per side: the probe's oriented margin, mass and position over the continuation for both sources, with the
    endpoint readouts (step 0 = the source, 1x, 2x, 4x) as markers."""
    plt = _plt()
    os.makedirs(basin.PLOTS, exist_ok=True)
    panels = [("oriented_margin", "oriented margin (nats)", basin.COMMIT_MIN_MARGIN),
              ("mass", "mass", basin.COMMIT_MIN_MASS),
              ("q_hat_pos", "position (teacher-forced)", basin.COMMIT_MAX_POSITION)]
    paths = []
    for side in sorted({r["side"] for r in report["runs"].values()}):
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.4), constrained_layout=True)
        for run in (r for r in report["runs"].values() if r["side"] == side):
            color, ls = HYST_ROLE_STYLE[run["role"]]
            color = color or SIDE_COLOR[side]
            probe = sorted(run["probe"], key=lambda p: p["step"])
            for ax, (key, _, _) in zip(axes, panels):
                ys = [basin.orient(side, p["margin"]) if key == "oriented_margin" else p[key] for p in probe]
                ax.plot([p["step"] for p in probe], ys, lw=1.0, ls=ls, color=color,
                        label=f"{run['role']} ({run['source']})" if key == "oriented_margin" else None)
                ax.scatter([int(s) for s in run["rows"]], [row[key] for row in run["rows"].values()], s=22,
                           color=color, edgecolor="black", linewidth=0.5, zorder=3)
        for ax, (_, label, line) in zip(axes, panels):
            ax.axhline(line, color="#999999", lw=0.8, ls=":")
            for s in basin.HYST_SAVE_STEPS:
                ax.axvline(s, color="#dddddd", lw=0.6)
            ax.set_xlabel("optimizer step of the continuation")
            ax.set_title(label, fontsize=10)
            ax.grid(alpha=0.25)
        q = next(r["q"] for r in report["runs"].values() if r["side"] == side)
        axes[0].legend(fontsize=7, frameon=False, title=f"side {side}, q = {q:.2f}", title_fontsize=8)
        path = os.path.join(basin.PLOTS, f"hysteresis_{side}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    experiments = ["sweep", "tradeoff", "seeds-init", "seeds-order", "hysteresis"]
    t = sub.add_parser("train")
    t.add_argument("--experiment", choices=experiments, required=True)
    t.add_argument("--w", type=float, nargs="+", help="tradeoff: calibration weights (not 0.5)")
    t.add_argument("--names", nargs="+", help="tradeoff / seeds: starts at sweep levels")
    t.add_argument("--seeds", type=int, nargs="+", help="seeds-*: seed numbers k (default 1 .. 20)")
    t.add_argument("--shard", type=int, required=True)
    t.add_argument("--num-shards", type=int, default=1)
    o = sub.add_parser("train-one")
    o.add_argument("--experiment", choices=experiments, required=True)
    o.add_argument("--name", required=True,
                   help="a start (sweep, tradeoff), a Part B run (A62_i01) or a Part C run (A62_to63)")
    o.add_argument("--w", type=float, nargs="+")
    o.add_argument("--max-steps", type=int, help="smoke tests only, with --out")
    o.add_argument("--out")
    r = sub.add_parser("report-sweep")
    r.add_argument("--no-plots", action="store_true")
    d = sub.add_parser("report-tradeoff")
    d.add_argument("--w", type=float, nargs="+", help="besides 0.5 (default: all of Part D's)")
    d.add_argument("--names", nargs="+")
    d.add_argument("--no-plots", action="store_true")
    b = sub.add_parser("report-seeds")
    b.add_argument("--experiment", choices=list(basin.SEED_KINDS), required=True, help="init (B1) or order (B2)")
    b.add_argument("--names", nargs="+")
    b.add_argument("--seeds", type=int, nargs="+")
    b.add_argument("--partial", action="store_true", help="report the runs evaluated so far")
    b.add_argument("--no-plots", action="store_true")
    h = sub.add_parser("report-hysteresis")
    h.add_argument("--partial", action="store_true", help="report the runs evaluated so far")
    h.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args, t)
    elif args.cmd == "train-one":
        cmd_train_one(args, o)
    elif args.cmd == "report-sweep":
        cmd_report_sweep(args, r)
    elif args.cmd == "report-tradeoff":
        cmd_report_tradeoff(args, d)
    elif args.cmd == "report-seeds":
        cmd_report_seeds(args, b)
    else:
        cmd_report_hysteresis(args, h)


if __name__ == "__main__":
    main()
