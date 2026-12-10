"""Rollout-seed replication of the late GRPO > SFT divergence (README section 9; the statistic is fixed in config.py and
recorded in results/<d>/manifest_rollout.json before any seed run).

    uv run python scripts/analyze_seeds.py --difficulty L3
    uv run python scripts/analyze_seeds.py --difficulty L3 --partial   # while seeds are still running: no decision

Inputs   results/<d>/runs/grpo_{A,B}_r<s>/step_*.json   (evaluate.py --tasks logprob agree distractor drift)
         results/<d>/runs/{sftctl,grpo}_{A,B}/step_*.json (main runs; the SFT control is the deterministic reference)
         results/<d>/rollout_verified.json, runs_verified.json, manifest.json
         runs/<d>/grpo_{A,B}_r<s>/trainer_state.json     (training logs: zero-variance group fraction)
Outputs  plots/<d>/seeds_divergence.png, results/<d>/rollout_analysis.json

For rollout seed s:  D_s(t) = amp_m(GRPO s, t) - amp_m(SFT control, t),  Delta_m = m_A - m_B (teacher-forced log-prob
margin), each run's amplification relative to its own step 0: amp_m(t) = Delta_m(t) - Delta_m(0).
  PRIMARY    L_s = (1/80) * integral of D_s(t) dt over 40 <= optimizer_step <= 120 (config.ROLLOUT_LATE): the
             normalised trapezoidal AUC over the saved checkpoints, so every unit of training time weighs the same
  CRITERION  the direction replicates iff L_s > 0 for all config.N_ROLLOUT_SEEDS independently sampled rollout seeds;
             under a symmetric independent-sign null that is a one-sided sign-test probability of 0.5^N (1/32). No
             magnitude threshold: L_1..L_N are reported with their mean, median, min and max
  secondary  time-averages of D_s over config.ROLLOUT_EARLY and the whole run; OLS slope of D_s over the late
             checkpoints; per start, the late time-average of the change of the start's own margin (m_A, -m_B),
             GRPO s minus SFT; mean GRPO-SFT amplification at matched agree accuracy and at matched LoRA displacement
The main GRPO runs generated the hypothesis: their values are printed for reference and are not counted.
"""

import argparse
import os
import sys
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import (  # noqa: E402  (analyze sets the matplotlib backend and the house style)
    AXIS,
    GRID,
    INK,
    INK2,
    RING,
    _path,
    load_trajectory,
    method_style,
    place_end_labels,
    plt,
    rolling,
)

from rl_strategy import config  # noqa: E402
from rl_strategy.metrics import matched_difference, ols_slope, time_average  # noqa: E402
from rl_strategy.provenance import read_json, write_json  # noqa: E402
from rl_strategy.runlogs import train_log  # noqa: E402
from rl_strategy.training import rollout_seed_run, rollout_seed_value  # noqa: E402

SEED_FILES = ("conflict_eval.jsonl", "agree_eval.jsonl")  # what the seed evaluations read (no train_reward task)
SHOW = (10, 20, 30, 40, 60, 80, 100, 120)
STEP0_TOL = 1e-3  # nats: step 0 is the same model in every run


def amp_path(ta, tb):
    """{step: amplification of Delta_m = m_A - m_B since step 0}."""
    d0 = ta[0]["margin"] - tb[0]["margin"]
    return {t: (ta[t]["margin"] - tb[t]["margin"]) - d0 for t in sorted(ta)}


def own_change(tr, start):
    """{step: change of the start's own margin since step 0}: m_A for A, -m_B for B."""
    sign = 1.0 if start == "A" else -1.0
    return {t: sign * (v["margin"] - tr[0]["margin"]) for t, v in sorted(tr.items())}


def late_avg(path):
    steps = sorted(path)
    return time_average(steps, [path[t] for t in steps], *config.ROLLOUT_LATE)


def matched(grpo, sft, key):
    """Mean GRPO-SFT amplification at matched x, x = the mean over A and B of `key` (acc or disp)."""
    paths = []
    for ta, tb in (grpo, sft):
        amp = amp_path(ta, tb)
        steps = sorted(ta)
        xs = [None if None in (ta[t][key], tb[t][key]) else (ta[t][key] + tb[t][key]) / 2 for t in steps]
        paths.append(_path(zip(xs, [amp[t] for t in steps])))
    res = matched_difference(*paths, config.MATCHED_ACC_LEVELS)
    return None if res is None else res["mean_difference"]


def seed_stats(grpo, sft):
    """grpo, sft: (trajectory A, trajectory B). The pre-specified statistics of one GRPO run against the SFT control."""
    g, s = amp_path(*grpo), amp_path(*sft)
    steps = sorted(set(g) & set(s))
    D = {t: g[t] - s[t] for t in steps}
    vals = [D[t] for t in steps]
    lo, hi = config.ROLLOUT_LATE
    late_pts = [(t, D[t]) for t in steps if lo <= t <= hi]
    slope = ols_slope([t for t, _ in late_pts], [v for _, v in late_pts])
    per_start = {}
    for i, start in enumerate(("A", "B")):
        go, so = own_change(grpo[i], start), own_change(sft[i], start)
        per_start[start] = late_avg({t: go[t] - so[t] for t in steps})
    return {
        "D": D,
        "late": time_average(steps, vals, lo, hi),
        "early": time_average(steps, vals, *config.ROLLOUT_EARLY),
        "whole": time_average(steps, vals, steps[0], steps[-1]),
        "late_slope_per_100_steps": None if slope is None else 100 * slope,
        "own_margin_late": per_start,
        "matched_accuracy": matched(grpo, sft, "acc"),
        "matched_displacement": matched(grpo, sft, "disp"),
    }


def fmt(x, nd=3):
    return "-" if x is None else f"{x:+.{nd}f}"


def fig_seeds(results, main, sft_amp, zero_std, path):
    fig, (ax_d, ax_amp, ax_zs) = plt.subplots(1, 3, figsize=(14.5, 4.4))
    lo, hi = config.ROLLOUT_LATE
    for ax in (ax_d, ax_amp, ax_zs):
        ax.axvspan(lo, hi, color=GRID, alpha=0.45, linewidth=0)
    ax_d.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
    labels = []
    for name, r in results.items():
        steps = sorted(r["D"])
        ax_d.plot(steps, [r["D"][t] for t in steps], color=INK, linewidth=1.4, marker="o", markersize=2.5,
                  path_effects=RING)
        labels.append((steps[-1], r["D"][steps[-1]], name))
        g = r["amp_grpo"]
        ax_amp.plot(sorted(g), [g[t] for t in sorted(g)], color=INK, linewidth=1.4, path_effects=RING)
    if main:
        steps = sorted(main["D"])
        ax_d.plot(steps, [main["D"][t] for t in steps], color=INK2, linewidth=1.6, linestyle=(0, (4, 2)))
        labels.append((steps[-1], main["D"][steps[-1]], "main"))
        g = main["amp_grpo"]
        ax_amp.plot(sorted(g), [g[t] for t in sorted(g)], color=INK2, linewidth=1.6, linestyle=(0, (4, 2)))
    ax_amp.plot(sorted(sft_amp), [sft_amp[t] for t in sorted(sft_amp)],
                **method_style("sftctl", INK, markersize=3.5), path_effects=RING)
    for name, zs in zero_std.items():
        pts = [(h["step"], h["frac_reward_zero_std"]) for h in zs if "frac_reward_zero_std" in h]
        if pts:
            xs, ys = zip(*pts)
            style = dict(color=INK2, linewidth=1.6, linestyle=(0, (4, 2))) if name == "main" \
                else dict(color=INK, linewidth=1.2)
            ax_zs.plot(xs, rolling(list(ys)), **style)
    ax_d.margins(y=0.1)
    place_end_labels(ax_d, labels, min_gap_frac=0.05)
    ax_d.set_title("D_s = amplification of Δm, GRPO seed s − SFT", loc="left", fontsize=9)
    ax_d.set_ylabel("nats")
    ax_amp.set_title("amplification of Δm = m_A − m_B since step 0", loc="left", fontsize=9)
    ax_amp.set_ylabel("nats")
    ax_zs.set_title("GRPO groups with zero reward variance (10-step mean)", loc="left", fontsize=9)
    ax_zs.set_ylim(0, 1)
    for ax in (ax_d, ax_amp, ax_zs):
        ax.set_xlabel("optimizer step")
    handles = [plt.Line2D([], [], color=INK, linewidth=1.4, label="GRPO rollout seeds (each line one seed)"),
               plt.Line2D([], [], color=INK2, linewidth=1.6, linestyle=(0, (4, 2)),
                          label="GRPO main run (hypothesis-generating, not counted)"),
               plt.Line2D([], [], **method_style("sftctl", INK, markersize=3.5), label="SFT control (reference)"),
               plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.45, label=f"pre-specified late window {lo}-{hi}")]
    fig.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0.01, 1.0), labelcolor=INK2, fontsize=8)
    fig.subplots_adjust(left=0.05, right=0.97, bottom=0.13, top=0.82, wspace=0.32)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", required=True)
    parser.add_argument("--partial", action="store_true",
                        help="use the seed runs verified so far; prints no decision unless all seeds are in")
    args = parser.parse_args()
    d = args.difficulty
    results_dir = os.path.join("results", d)

    main_verified = read_json(os.path.join(results_dir, "runs_verified.json"))
    if not main_verified.get("passed"):
        raise SystemExit("the main runs are not verified (verify_runs.py)")
    rv_path = os.path.join(results_dir, "rollout_verified.json")
    if not os.path.exists(rv_path):
        raise SystemExit(f"{rv_path} missing: run verify_runs.py --phase rollout first (README section 9)")
    rollout_verified = read_json(rv_path)
    if not rollout_verified.get("passed") and not args.partial:
        raise SystemExit(f"{rv_path}: not every seed run is verified; finish them (or use --partial to look early)")
    frozen_data = read_json(os.path.join(results_dir, "manifest.json"))["data_sha256"]

    def load(run, verified, required):
        tr = load_trajectory(d, run, frozen_data, required=required)
        expected = verified["runs"][run]["steps"]
        if sorted(tr) != expected:
            raise SystemExit(f"{run}: evaluated steps {sorted(tr)}, scheduled {expected}; evaluate the missing ones")
        if any(v["margin"] is None for v in tr.values()):
            raise SystemExit(f"{run}: the log-prob margin is missing; evaluate with --tasks logprob agree "
                             "distractor drift")
        return tr

    sft = (load("sftctl_A", main_verified, SEED_FILES), load("sftctl_B", main_verified, SEED_FILES))
    grpo_main = (load("grpo_A", main_verified, SEED_FILES), load("grpo_B", main_verified, SEED_FILES))

    results, warnings = {}, []
    for s in range(1, config.N_ROLLOUT_SEEDS + 1):
        names = [rollout_seed_run(side, s) for side in ("A", "B")]
        if not all(rollout_verified["runs"].get(n, {}).get("passed") for n in names):
            continue
        if not all(os.path.isdir(os.path.join(results_dir, "runs", n)) for n in names):
            if args.partial:
                continue
            raise SystemExit(f"{names}: not evaluated (evaluate.py --run-dir, README section 9)")
        pair = tuple(load(n, rollout_verified, SEED_FILES) for n in names)
        for tr, ref, n in zip(pair, sft, names):
            if abs(tr[0]["margin"] - ref[0]["margin"]) > STEP0_TOL:
                warnings.append(f"{n} step 0 margin {tr[0]['margin']:.4f} differs from the SFT control's "
                                f"{ref[0]['margin']:.4f} (the same model)")
        stats = seed_stats(pair, sft)
        stats["amp_grpo"] = amp_path(*pair)
        stats["rollout_seed"], stats["seed"] = s, rollout_seed_value(s)
        results[f"r{s}"] = stats
    if not results:
        raise SystemExit("no verified and evaluated seed pair (A and B) yet")
    main_stats = seed_stats(grpo_main, sft)
    main_stats["amp_grpo"] = amp_path(*grpo_main)
    sft_amp = amp_path(*sft)

    lo, hi = config.ROLLOUT_LATE
    n_all = config.N_ROLLOUT_SEEDS
    print(f"ROLLOUT-SEED REPLICATION (README section 9, pre-specified): D_s(t) = amp_m(GRPO seed s, t) - "
          f"amp_m(SFT control, t); PRIMARY L_s = time-average of D_s over steps {lo}-{hi} [nats]")
    for w in warnings:
        print(f"WARNING: {w}")
    head = (f"{'':<6} {'seed':>9} {'L_s late':>9} {'early':>8} {'whole':>8} {'slope/100':>9} {'own m_A':>8} "
            f"{'own -m_B':>8} {'match acc':>9} {'match disp':>10}")
    print(head)

    def row(name, r, seed):
        print(f"{name:<6} {seed:>9} {fmt(r['late']):>9} {fmt(r['early']):>8} {fmt(r['whole']):>8} "
              f"{fmt(r['late_slope_per_100_steps']):>9} {fmt(r['own_margin_late']['A']):>8} "
              f"{fmt(r['own_margin_late']['B']):>8} {fmt(r['matched_accuracy']):>9} "
              f"{fmt(r['matched_displacement']):>10}")

    for name, r in results.items():
        row(name, r, r["seed"])
    row("main", main_stats, config.SEED)
    print("  (main = the hypothesis-generating run, not counted; own m_A / own -m_B: late time-average of the change "
          "of that start's own margin, GRPO minus SFT)")

    print(f"\nD_s(t) at selected steps [nats]\n{'step':>5} " + " ".join(f"{n:>8}" for n in [*results, "main"]))
    for t in SHOW:
        vals = [r["D"].get(t) for r in results.values()] + [main_stats["D"].get(t)]
        print(f"{t:>5} " + " ".join(f"{fmt(v):>8}" for v in vals))

    lates = [r["late"] for r in results.values()]
    positive = sum(v is not None and v > 0 for v in lates)
    complete = len(results) == n_all
    replicated = complete and positive == n_all
    summary = {"L": {name: r["late"] for name, r in results.items()}, "mean": sum(lates) / len(lates),
               "median": median(lates), "min": min(lates), "max": max(lates)}
    print(f"\nPRIMARY L_s = (1/{hi - lo}) x trapezoidal AUC of D_s over {lo} <= step <= {hi} [nats]: "
          + "  ".join(f"{name} {fmt(v)}" for name, v in summary["L"].items()))
    print(f"  mean {fmt(summary['mean'])}  median {fmt(summary['median'])}  min {fmt(summary['min'])}  "
          f"max {fmt(summary['max'])};  L_s > 0 for {positive} of {len(results)} seed(s)"
          + (f" ({n_all} pre-specified)" if not complete else ""))
    if not complete:
        decision = f"INCOMPLETE ({len(results)} of {n_all} seeds): no decision"
    elif replicated:
        decision = (f"REPLICATED (direction): L_s > 0 for all {n_all} independently sampled GRPO rollout seeds; under "
                    f"a symmetric independent-sign null, a one-sided sign-test probability of {0.5 ** n_all:.5f} "
                    f"(1/{2 ** n_all}). Magnitude: see the L_s summary above")
    else:
        decision = f"NOT REPLICATED: L_s > 0 for {positive} of {n_all} seeds (the criterion needs all {n_all})"
    print(f"DECISION: {decision}")

    zero_std = {name: train_log(os.path.join("runs", d, rollout_seed_run("A", r["rollout_seed"])))
                + train_log(os.path.join("runs", d, rollout_seed_run("B", r["rollout_seed"])))
                for name, r in results.items()}
    zero_std["main"] = train_log(os.path.join("runs", d, "grpo_A")) + train_log(os.path.join("runs", d, "grpo_B"))
    zero_std = {k: _mean_by_step(v) for k, v in zero_std.items()}
    out_dir = os.path.join("plots", d)
    os.makedirs(out_dir, exist_ok=True)
    fig_seeds(results, main_stats, sft_amp, zero_std, os.path.join(out_dir, "seeds_divergence.png"))

    def jsonable(r):
        return {k: ({str(t): v for t, v in val.items()} if k in ("D", "amp_grpo") else val) for k, val in r.items()}

    write_json(os.path.join(results_dir, "rollout_analysis.json"), {
        "difficulty": d, "late_window": [lo, hi], "early_window": list(config.ROLLOUT_EARLY),
        "n_seeds_prespecified": n_all, "complete": complete, "decision": decision,
        "positive": positive, "primary_summary": summary, "seeds": {k: jsonable(v) for k, v in results.items()},
        "main_run_not_counted": jsonable(main_stats), "sft_amplification": {str(t): v for t, v in sft_amp.items()},
        "warnings": warnings,
    })
    print(f"\nwrote plots/{d}/seeds_divergence.png and results/{d}/rollout_analysis.json")


def _mean_by_step(entries):
    """Training-log entries of the A and B runs of one seed -> [{step, frac_reward_zero_std: mean over A and B}]."""
    by = {}
    for h in entries:
        if "frac_reward_zero_std" in h:
            by.setdefault(h["step"], []).append(h["frac_reward_zero_std"])
    return [{"step": k, "frac_reward_zero_std": sum(v) / len(v)} for k, v in sorted(by.items())]


if __name__ == "__main__":
    main()
