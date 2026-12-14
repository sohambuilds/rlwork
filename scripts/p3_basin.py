"""P3_basin Part A and P3_tradeoff Part D (README 10.6; src/rl_strategy/basin.py). Run from the repo root.

    train           every job of a shard, each in its own process on the visible GPU (logs to <runs dir>/<name>.log;
                    finished runs are skipped):
                      --experiment sweep      Part A: N50 and A/B at q = 0.58 ... 0.72, the V1 objective and setup,
                                              into runs/P3_basin/sweep/<name>
                      --experiment tradeoff   Part D: --w (default 0.4 0.6 0.67 0.75 0.8) x --names (default
                                              A60 A63 A65 A67 B60 B63 B65 B67), into runs/P3_tradeoff/w<w>/<name>;
                                              w = 0.5 is V1, so its runs are the sweep's
    train-one       one run (what `train` launches); with --max-steps, a smoke test into --out
    report-sweep    Part A: endpoint table per side, the largest margin step, tipping steps under the provisional
                    commitment rule, V1 reproduction, plots in plots/P3_basin; writes
                    results/P3_basin/sweep_report.json; CPU
    report-tradeoff Part D: oriented margin / mass / q_hat / position / agree by w and start, and plots; writes
                    results/P3_tradeoff/tradeoff_report.json; CPU

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_basin.py train --experiment sweep --shard 0 --num-shards 3
    uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/sweep --tasks conflict agree logprob \
        --agree-samples 8
    uv run python scripts/p3_basin.py report-sweep
"""

import argparse
import os
import subprocess
import sys

from rl_strategy import basin, p3
from rl_strategy.data import read_jsonl
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json

SWEEP_RUNS = os.path.join(basin.BASIN_RUNS, "sweep")
SWEEP_RESULTS = os.path.join(basin.BASIN_RESULTS, "sweep")


def tradeoff_dirs(w: float) -> tuple[str, str]:
    """(runs, results) of one w; w = 0.5 is V1, i.e. the Part A sweep."""
    if w == basin.V1_W:
        return SWEEP_RUNS, SWEEP_RESULTS
    return os.path.join(basin.TRADEOFF_RUNS, basin.w_name(w)), os.path.join(basin.TRADEOFF_RESULTS, basin.w_name(w))


def finished(runs: str, name: str) -> bool:
    return os.path.exists(os.path.join(runs, name, "final", "adapter_model.safetensors"))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def jobs_of(args, parser) -> list[tuple[str, str, list[str]]]:
    """(tag, runs dir, train-one argv) of every job, before sharding."""
    if args.experiment == "sweep":
        if args.w or args.names:
            parser.error("--w and --names belong to --experiment tradeoff (the sweep is fixed)")
        return [(f"sweep/{n}", SWEEP_RUNS, ["--experiment", "sweep", "--name", n]) for n in basin.sweep_starts()]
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


def cmd_train_one(args, parser):
    side, q = basin.parse_start(args.name)
    if args.experiment == "sweep":
        if args.w is not None:
            parser.error("--w belongs to --experiment tradeoff")
        runs, w = SWEEP_RUNS, None
    else:
        if args.w is None or len(args.w) != 1 or args.w[0] == basin.V1_W:
            parser.error("--experiment tradeoff trains one --w other than 0.5")
        w = args.w[0]
        runs = tradeoff_dirs(w)[0]
    out = os.path.join(runs, args.name)
    if args.max_steps is not None:
        if args.out is None or os.path.normpath(args.out) == os.path.normpath(out):
            parser.error("--max-steps is a smoke test: give --out somewhere other than the experiment's run dir")
        out = args.out
    elif args.out is not None:
        parser.error("--out is for smoke tests (with --max-steps)")
    from rl_strategy.soft_training import train_soft

    print("saved", train_soft(side, q, out, name=args.name, mass_cal_w=w, probe="basin",
                              max_steps=args.max_steps or p3.WARM_STEPS))


# --------------------------------------------------------------------------------------
# Reports (CPU)
# --------------------------------------------------------------------------------------
def load_run(runs: str, results: str, name: str, w: float | None) -> dict | None:
    """Readout, probe rows and tipping of one finished, evaluated run; None if it has no evaluation yet. Refuses
    stale evaluations and runs whose recorded setup is not the experiment's."""
    side, q = basin.parse_start(name)
    path = os.path.join(results, f"{name}.json")
    if not os.path.exists(path):
        return None
    summary = read_json(path)
    want = os.path.join(runs, name, "final")
    if os.path.normpath(summary.get("adapter") or "") != os.path.normpath(want) \
            or summary.get("adapter_sha256") != sha256_file(os.path.join(want, "adapter_model.safetensors")):
        raise SystemExit(f"{path} is not an evaluation of the current {want}: re-run evaluate.py --p3-runs {runs}")
    meta = read_json(os.path.join(runs, name, "run_meta.json"))
    expect = {"gamma": 1.0, "pos_weight": 0.0, "mass_cal_w": w, "init_seed": p3.WARM_INIT_SEED,
              "order_seed": None, "max_steps": p3.WARM_STEPS}
    wrong = {k: meta.get(k) for k, v in expect.items() if meta.get(k) != v}
    if wrong:
        raise SystemExit(f"{runs}/{name} was not trained with this experiment's setup: {wrong} (expected {expect})")
    probe_path = os.path.join(runs, name, "probe.jsonl")
    probe = read_jsonl(probe_path) if os.path.exists(probe_path) else []
    row = p3.readout(summary, read_jsonl(os.path.join(results, f"{name}.records.jsonl")))
    row.update(name=name, side=side, q=q, target=p3.kite_weight(side, q),
               oriented_margin=basin.orient(side, row["margin"]),
               oriented_q_hat=row["q_hat"] if side != "B" else 1.0 - row["q_hat"],
               committed=basin.committed(side, row), commit=(meta.get("git") or {}).get("commit"),
               adapter_sha256=summary["adapter_sha256"])
    row["tipping"] = basin.tipping(side, probe) if probe else None
    return {"readout": row, "probe": probe}


def load_all(pairs, w):
    """pairs: [(runs, results, name)] -> {name: run}; exits listing the runs still to evaluate."""
    out, missing = {}, []
    for runs, results, name in pairs:
        run = load_run(runs, results, name, w)
        if run is None:
            missing.append(f"{runs}/{name}")
        else:
            out[name] = run
    if missing:
        raise SystemExit(f"no evaluation for {missing}: train them, then run evaluate.py --p3-runs <their dir>")
    return out


def f(x, spec="{:.3f}"):
    return "  -  " if x is None else spec.format(x)


def rule_text() -> str:
    state = "FROZEN" if basin.COMMIT_RULE_FROZEN else "provisional (may be adjusted once from Part A, then frozen)"
    return (f"committed = oriented margin >= {basin.COMMIT_MIN_MARGIN} and mass >= {basin.COMMIT_MIN_MASS} and "
            f"teacher-forced position <= {basin.COMMIT_MAX_POSITION}; {state}")


def v1_reproduction(name: str, sha: str) -> str:
    v1 = os.path.join(p3.WARM_RUNS, name, "final", "adapter_model.safetensors")
    if not os.path.exists(v1):
        return "-"
    return "same" if sha256_file(v1) == sha else "DIFFERENT"


def cmd_report_sweep(args, parser):
    runs = load_all([(SWEEP_RUNS, SWEEP_RESULTS, n) for n in basin.sweep_starts()], None)
    neutral = runs[basin.start_name("N", p3.NEUTRAL_Q)]["readout"]
    print(rule_text())
    print("margin and q_hat oriented (B: -margin, 1 - q_hat); pos_tf = teacher-forced position; P_pos sampled; "
          "tip = first / stable committed probe step; peak = largest oriented probe margin (step)")
    report = {"created": now_iso(), "git": git_state(), "rule": rule_text(), "sides": {}}
    for side in ("A", "B"):
        names = [basin.start_name(side, q) for q in basin.SWEEP_Q]
        print(f"\nside {side}" + (" (w_K = q)" if side == "A" else " (w_K = 1 - q)"))
        print("q     margin  q_hat  mass   pos_tf  P_pos  agree  parse  commit  tip first/stable  peak          V1")
        rows = []
        for n in [neutral["name"], *names]:
            r = runs[n]["readout"]
            t = r["tipping"] or {}
            margin = r["margin"] if side == "A" else -r["margin"]  # N50 too: its margin in this side's direction
            q_hat = r["q_hat"] if side == "A" else 1.0 - r["q_hat"]
            parse = min(r["conflict_parse"] or 0.0, r["agree_parse"] or 0.0)
            v1 = v1_reproduction(n, r["adapter_sha256"])
            print(f"{r['q']:.2f}  {margin:+6.2f}  {q_hat:.3f}  {r['mass']:.3f}  {r['q_hat_pos']:.3f}   "
                  f"{f(r['P_pos'])}  {f(r['agree_accuracy'])}  {parse:.3f}  {'yes' if r['committed'] else 'no ':<6}  "
                  f"{str(t.get('first_commit_step', '-')):>5} / {str(t.get('stable_commit_step', '-')):<5}    "
                  f"{t.get('peak_margin', float('nan')):+5.2f} ({t.get('peak_step', '-')})  {v1}")
            rows.append({**r, "side_view": side, "margin_view": margin, "q_hat_view": q_hat, "v1": v1})
        jump = basin.largest_jump([r["q"] for r in rows], [r["margin_view"] for r in rows])
        print(f"largest margin step: {jump['from']:.2f} -> {jump['to']:.2f}, {jump['margin_step']:+.2f} nats "
              f"(requested logit step {jump['requested_logit_step']:+.3f})")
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
        table[w] = load_all([(runs, results, n) for n in names], None if w == basin.V1_W else w)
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
    print("committed at the end (yes / no)")
    for n in names:
        print(f"{n:<6}" + "".join(f"{'yes' if table[w][n]['readout']['committed'] else 'no':>14}" for w in ws))
    report = {"created": now_iso(), "git": git_state(), "ws": ws, "names": names, "rule": rule_text(),
              "readouts": {basin.w_name(w): {n: table[w][n]["readout"] for n in names} for w in ws},
              "probe": {basin.w_name(w): {n: table[w][n]["probe"] for n in names} for w in ws}}
    out = os.path.join(basin.TRADEOFF_RESULTS, "tradeoff_report.json")
    write_json(out, report)
    print(f"wrote {out}")
    if not args.no_plots:
        for path in plot_tradeoff(report):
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


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--experiment", choices=["sweep", "tradeoff"], required=True)
    t.add_argument("--w", type=float, nargs="+", help="tradeoff: calibration weights (not 0.5)")
    t.add_argument("--names", nargs="+", help="tradeoff: starts at sweep levels")
    t.add_argument("--shard", type=int, required=True)
    t.add_argument("--num-shards", type=int, default=1)
    o = sub.add_parser("train-one")
    o.add_argument("--experiment", choices=["sweep", "tradeoff"], required=True)
    o.add_argument("--name", required=True)
    o.add_argument("--w", type=float, nargs="+")
    o.add_argument("--max-steps", type=int, help="smoke tests only, with --out")
    o.add_argument("--out")
    r = sub.add_parser("report-sweep")
    r.add_argument("--no-plots", action="store_true")
    d = sub.add_parser("report-tradeoff")
    d.add_argument("--w", type=float, nargs="+", help="besides 0.5 (default: all of Part D's)")
    d.add_argument("--names", nargs="+")
    d.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args, t)
    elif args.cmd == "train-one":
        cmd_train_one(args, o)
    elif args.cmd == "report-sweep":
        cmd_report_sweep(args, r)
    else:
        cmd_report_tradeoff(args, d)


if __name__ == "__main__":
    main()
