"""Apply the pilot's gates. Prints a table and a recommendation; a human confirms.

Warm starts (weakest mirrored mixture that passes every gate):
    uv run python scripts/choose.py starts --difficulty L3

Launch gate (frozen boundary-filtered set, fresh samples from evaluate.py --tasks train_reward):
    uv run python scripts/choose.py launch --difficulty L3

Calibration diagnostic (reward variance of random prompts per level; historical, the level is fixed):
    uv run python scripts/choose.py difficulty results/reward_check/base.json
"""

import argparse
import os
import sys

from rl_strategy import config
from rl_strategy.provenance import read_json, write_json


def fmt(x, nd=3):
    return "  -  " if x is None else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------------------
def zero_std_at(s, group_size):
    """Fraction of all-identical groups at the given GRPO group size (first k samples of each group)."""
    by_size = s.get("zero_std_by_group_size", {})
    if str(group_size) in by_size:
        return by_size[str(group_size)]
    if s.get("group_size") == group_size:
        return s["zero_std_fraction"]
    raise SystemExit(f"results lack group size {group_size}; re-run evaluate.py with --reward-samples >= {group_size}")


def select_difficulty(paths, group_size):
    models = [(read_json(p)["model"], read_json(p)["tasks"]["reward"]) for p in paths]
    lo, hi = config.REWARD_RANGE
    print(f"gate: {lo} <= mean reward <= {hi} and zero_std (groups of {group_size}) <= "
          f"{config.MAX_ZERO_STD_FRACTION} for EVERY model\n")
    print(f"{'difficulty':<10} {'model':<18} {'reward':>7} {'zero_std':>9} {'parse':>7}  ok")
    eligible = {}
    for d in config.DIFFICULTIES:
        oks, devs = [], []
        for name, rew in models:
            if d not in rew:
                continue
            s = rew[d]
            zs = zero_std_at(s, group_size)
            ok = lo <= s["mean_reward"] <= hi and zs <= config.MAX_ZERO_STD_FRACTION
            warn = "" if s["format_parse_rate"] >= config.MIN_PARSE_RATE else "  (parse rate low: reward mixes format and arithmetic)"
            print(f"{d:<10} {name:<18} {fmt(s['mean_reward']):>7} {fmt(zs):>9} "
                  f"{fmt(s['format_parse_rate']):>7}  {'yes' if ok else 'NO'}{warn}")
            oks.append(ok)
            devs.append(abs(s["mean_reward"] - 0.5))
        if oks and all(oks) and len(oks) == len(models):
            eligible[d] = max(devs)
        if len(models) > 1 and all(d in rew for _, rew in models):
            means = [rew[d]["mean_reward"] for _, rew in models]
            gap = max(means) - min(means)
            if gap > config.MAX_AGREE_ACC_GAP:
                print(f"{'':<10} WARNING: reward gap between models is {gap:.3f} at {d}")
    print()
    if not eligible:
        print("NO common difficulty passes. Do not run RL. Add or adjust a difficulty preset.")
        sys.exit(1)
    chosen = min(eligible, key=eligible.get)
    print(f"SELECTED common difficulty: {chosen}  (worst-case |reward - 0.5| = {eligible[chosen]:.3f})")


# ----------------------------------------------------------------------------------------
def start_row(summary):
    t = summary["tasks"]
    c, a = t["conflict"], t["agree"]
    lp = t.get("logprob", {}).get("conflict", {})
    return {
        "S": c["S"], "P_pos": c["P_pos"], "r_kf": c["r_kite_first"], "r_lf": c["r_lamp_first"],
        "parse": c["format_parse_rate"], "classifiable": c["strategy_classifiable_rate"],
        "acc": a["accuracy"], "agree_parse": a["format_parse_rate"],
        "margin": lp.get("mean_margin_total"), "q": lp.get("mean_q"),
    }


def gate_pair(ra, rb):
    fails, notes = [], []
    if ra["S"] is None or rb["S"] is None:
        return ["no classifiable samples"], notes
    if min(ra["parse"], rb["parse"], ra["agree_parse"], rb["agree_parse"]) < config.MIN_PARSE_RATE:
        fails.append(f"format parse rate < {config.MIN_PARSE_RATE}")
    if ra["S"] < config.START_A_MIN:
        fails.append(f"S_A={ra['S']:.3f} < {config.START_A_MIN}")
    if rb["S"] > config.START_B_MAX:
        fails.append(f"S_B={rb['S']:.3f} > {config.START_B_MAX}")
    worst_pos = max(ra["P_pos"], rb["P_pos"])
    if worst_pos > config.P_POS_TOLERATED:
        fails.append(f"P_pos={worst_pos:.3f} > {config.P_POS_TOLERATED}")
    elif worst_pos > config.P_POS_PREFERRED:
        notes.append(f"P_pos={worst_pos:.3f} above preferred {config.P_POS_PREFERRED} (tolerated)")
    gap = abs(ra["acc"] - rb["acc"])
    if gap > config.MAX_AGREE_ACC_GAP:
        fails.append(f"|acc_A - acc_B|={gap:.3f} > {config.MAX_AGREE_ACC_GAP}")
    if ra["margin"] is None or rb["margin"] is None:
        fails.append("log-prob margin missing (evaluate with --tasks logprob)")
    elif not (ra["margin"] > 0 and rb["margin"] < 0):
        fails.append(f"log-prob margin signs wrong (A {ra['margin']:+.3f}, B {rb['margin']:+.3f})")
    return fails, notes


def select_starts(difficulty, grid_dir):
    base_path = os.path.join("results", difficulty, "base.json")
    print(f"{'model':<8} {'S':>6} {'P_pos':>6} {'r_KF':>6} {'r_LF':>6} {'parse':>6} {'class':>6} "
          f"{'acc':>6} {'margin':>8} {'q':>6}")
    if os.path.exists(base_path):
        r = start_row(read_json(base_path))
        print(f"{'base':<8} {fmt(r['S']):>6} {fmt(r['P_pos']):>6} {fmt(r['r_kf']):>6} {fmt(r['r_lf']):>6} "
              f"{fmt(r['parse']):>6} {fmt(r['classifiable']):>6} {fmt(r['acc']):>6} {fmt(r['margin']):>8} "
              f"{fmt(r['q']):>6}")
    results = {}
    for m in sorted(config.MIXTURES):
        pa, pb = (os.path.join(grid_dir, f"{s}{m}.json") for s in ("A", "B"))
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        ra, rb = start_row(read_json(pa)), start_row(read_json(pb))
        for name, r in ((f"A{m}", ra), (f"B{m}", rb)):
            print(f"{name:<8} {fmt(r['S']):>6} {fmt(r['P_pos']):>6} {fmt(r['r_kf']):>6} {fmt(r['r_lf']):>6} "
                  f"{fmt(r['parse']):>6} {fmt(r['classifiable']):>6} {fmt(r['acc']):>6} {fmt(r['margin']):>8} "
                  f"{fmt(r['q']):>6}")
        results[m] = (ra, rb, *gate_pair(ra, rb))
    if not results:
        print(f"no A/B pairs found in {grid_dir}")
        sys.exit(1)

    print()
    chosen = None
    for m, (ra, rb, fails, notes) in results.items():
        verdict = "PASS" if not fails else "fail"
        print(f"{m}/{100 - m}: {verdict}  delta_0={ra['S'] - rb['S']:+.3f}  " + "; ".join(fails + notes))
        if not fails and chosen is None:
            chosen = m
    print()
    if chosen is None:
        print("No mixture passes. If B never gets below the threshold, add 90/10 (already generated). "
              "Do not break the mirrored construction and do not change the step budget.")
        sys.exit(1)

    ra, rb, _, notes = results[chosen]
    out = {
        "difficulty": difficulty,
        "mixture": chosen,
        "A_START": os.path.join("runs", difficulty, "sft", f"A{chosen}", "final").replace(os.sep, "/"),
        "B_START": os.path.join("runs", difficulty, "sft", f"B{chosen}", "final").replace(os.sep, "/"),
        "A": ra, "B": rb, "delta_0": ra["S"] - rb["S"], "notes": notes,
    }
    write_json(os.path.join("results", difficulty, "selected_starts.json"), out)
    print(f"SELECTED weakest passing mixture: {chosen}/{100 - chosen}")
    print(f"  export A_START={out['A_START']}")
    print(f"  export B_START={out['B_START']}")
    print(f"  written results/{difficulty}/selected_starts.json")


# ----------------------------------------------------------------------------------------
def launch_checks(ra, rb, group_size=config.NUM_GENERATIONS):
    """Launch gate on the frozen filtered set, for each start: reward in range, enough reward-varying
    groups, parse rate; and similar competence across starts. Returns (fails, per-start rows, gap)."""
    lo, hi = config.REWARD_RANGE
    fails, rows = [], {}
    for side, r in (("A", ra), ("B", rb)):
        zs = zero_std_at(r, group_size)
        rows[side] = {"mean_reward": r["mean_reward"], "signal_fraction": 1 - zs, "zero_std": zs,
                      "parse": r["format_parse_rate"], "n_groups": r["n_groups"]}
        if not lo < r["mean_reward"] < hi:
            fails.append(f"{side}: mean reward {r['mean_reward']:.3f} outside ({lo}, {hi})")
        if zs > config.MAX_ZERO_STD_FRACTION:
            fails.append(f"{side}: only {1 - zs:.3f} of {group_size}-sample groups vary "
                         f"(need >= {1 - config.MAX_ZERO_STD_FRACTION:.2f})")
        if r["format_parse_rate"] < config.MIN_PARSE_RATE:
            fails.append(f"{side}: parse rate {r['format_parse_rate']:.3f} < {config.MIN_PARSE_RATE}")
    gap = abs(ra["mean_reward"] - rb["mean_reward"])
    if gap > config.MAX_START_REWARD_GAP:
        fails.append(f"|reward A - reward B| = {gap:.3f} > {config.MAX_START_REWARD_GAP}")
    return fails, rows, gap


def launch_gate(difficulty, confirm_dir):
    from rl_strategy.data import FILTERED_FILE
    from rl_strategy.provenance import sha256_file

    filtered = os.path.join("data", difficulty, FILTERED_FILE)
    sel = read_json(os.path.join("results", difficulty, "selected_starts.json"))
    current = sha256_file(filtered)
    outs = {}
    for side in ("A", "B"):
        path = os.path.join(confirm_dir, f"{side}.json")
        if not os.path.exists(path):
            raise SystemExit(f"{path} missing: run evaluate.py --starts --tasks train_reward first")
        s = read_json(path)
        if s.get("adapter") != sel[f"{side}_START"]:
            raise SystemExit(f"{path} is for {s.get('adapter')}, not the selected {side} start")
        if (s.get("data_sha256") or {}).get(FILTERED_FILE) != current:
            raise SystemExit(f"{path} was not computed on the current {filtered}")
        if s["settings"].get("train_reward_samples", 0) < 2 * config.NUM_GENERATIONS:
            raise SystemExit(f"{path}: confirm with --train-reward-samples {config.CONFIRM_SAMPLES}")
        outs[side] = s["tasks"]["train_reward"]
    fails, rows, gap = launch_checks(outs["A"], outs["B"])
    lo, hi = config.REWARD_RANGE
    print(f"launch gate on {filtered} ({outs['A']['n_groups']} prompts, fresh seed), per start: "
          f"{lo} < reward < {hi}, >= {1 - config.MAX_ZERO_STD_FRACTION:.2f} of {config.NUM_GENERATIONS}-sample "
          f"groups vary, parse >= {config.MIN_PARSE_RATE}; and |reward A - reward B| <= {config.MAX_START_REWARD_GAP}\n")
    print(f"{'start':<6} {'reward':>7} {'signal':>7} {'parse':>7}")
    for side, r in rows.items():
        print(f"{side:<6} {r['mean_reward']:>7.3f} {r['signal_fraction']:>7.3f} {r['parse']:>7.3f}")
    print(f"reward gap {gap:.3f}\n")
    write_json(os.path.join("results", difficulty, "launch_gate.json"), {
        "difficulty": difficulty, "passed": not fails, "fails": fails, "starts": rows, "reward_gap": gap,
        "filtered_sha256": current, "group_size": config.NUM_GENERATIONS,
        "thresholds": {"reward_range": list(config.REWARD_RANGE),
                       "max_zero_std_fraction": config.MAX_ZERO_STD_FRACTION,
                       "max_start_reward_gap": config.MAX_START_REWARD_GAP, "min_parse_rate": config.MIN_PARSE_RATE},
    })
    if fails:
        print("LAUNCH GATE FAILED: " + "; ".join(fails))
        print("Do not run RL. Do not re-filter individual prompts on these samples.")
        sys.exit(1)
    print(f"LAUNCH GATE PASSED. written results/{difficulty}/launch_gate.json")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("difficulty")
    p1.add_argument("results", nargs="+", help="evaluate.py outputs containing the 'reward' task")
    p1.add_argument("--group-size", type=int, default=config.NUM_GENERATIONS,
                    help="GRPO group size to judge zero-signal groups at (default: num_generations)")
    p2 = sub.add_parser("starts")
    p2.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    p2.add_argument("--grid-dir")
    p3 = sub.add_parser("launch")
    p3.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    p3.add_argument("--confirm-dir")
    args = parser.parse_args()
    if args.cmd == "difficulty":
        select_difficulty(args.results, args.group_size)
    elif args.cmd == "starts":
        select_starts(args.difficulty, args.grid_dir or os.path.join("results", args.difficulty, "sft_grid"))
    else:
        launch_gate(args.difficulty, args.confirm_dir or os.path.join("results", args.difficulty, "confirm"))


if __name__ == "__main__":
    main()
