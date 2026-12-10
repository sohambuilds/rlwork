"""Apply the pilot's gates. Prints a table and a recommendation; a human confirms.

Warm starts (weakest mirrored mixture that passes every gate):
    uv run python scripts/choose.py starts --difficulty L3

Blended starts (weakest exact A/B weight-space blend inside the S window; after interpolate.py build):
    uv run python scripts/choose.py blend --difficulty L3

Merged starts (re-gate the bf16 models written by merge_starts.py, after evaluate.py --starts):
    uv run python scripts/choose.py merged --difficulty L3

Launch gate (frozen boundary-filtered set, fresh samples from evaluate.py --tasks train_reward):
    uv run python scripts/choose.py launch --difficulty L3

LR calibration (strategy-blind short runs, after evaluate.py --run-dir runs/<d>/lrcal/* --tasks agree train_reward
drift; README section 5b): per method the smallest LR of config.LR_CAL_GRID with clear, stable learning:
    uv run python scripts/choose.py lr --difficulty L3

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


def shared_fails(ra, rb):
    """Gates every start pair must pass whatever its S: format, position, matched competence, margin sign."""
    fails, notes = [], []
    if min(ra["parse"], rb["parse"], ra["agree_parse"], rb["agree_parse"]) < config.MIN_PARSE_RATE:
        fails.append(f"format parse rate < {config.MIN_PARSE_RATE}")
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


def gate_pair(ra, rb):
    """Grid gates: separated at least to S_A >= 0.60, S_B <= 0.40."""
    if ra["S"] is None or rb["S"] is None:
        return ["no classifiable samples"], []
    fails = []
    if ra["S"] < config.START_A_MIN:
        fails.append(f"S_A={ra['S']:.3f} < {config.START_A_MIN}")
    if rb["S"] > config.START_B_MAX:
        fails.append(f"S_B={rb['S']:.3f} > {config.START_B_MAX}")
    more, notes = shared_fails(ra, rb)
    return fails + more, notes


def blend_checks(ra, rb):
    """Blend gates: clearly separated but unsaturated (S inside the window), plus the shared gates."""
    if ra["S"] is None or rb["S"] is None:
        return ["no classifiable samples"], []
    fails = []
    for side, r, (lo, hi) in (("A", ra, config.BLEND_S_A_RANGE), ("B", rb, config.BLEND_S_B_RANGE)):
        if not lo <= r["S"] <= hi:
            fails.append(f"S_{side}={r['S']:.3f} outside [{lo}, {hi}]")
    more, notes = shared_fails(ra, rb)
    return fails + more, notes


def blend_state(ra, rb):
    """Which way a blended pair misses the window (to read the sweep at a glance)."""
    if ra["S"] is None or rb["S"] is None:
        return "unclassifiable"
    if max(ra["P_pos"], rb["P_pos"]) > config.P_POS_TOLERATED:
        return "positional"
    (lo_a, hi_a), (lo_b, hi_b) = config.BLEND_S_A_RANGE, config.BLEND_S_B_RANGE
    a = "weak" if ra["S"] < lo_a else "saturated" if ra["S"] > hi_a else "in window"
    b = "weak" if rb["S"] > hi_b else "saturated" if rb["S"] < lo_b else "in window"
    return a if a == b else f"A {a}, B {b}"


ROW_HEADER = (f"{'model':<8} {'S':>6} {'P_pos':>6} {'r_KF':>6} {'r_LF':>6} {'parse':>6} {'class':>6} "
              f"{'acc':>6} {'margin':>8} {'q':>6}")


def row_line(name, r):
    return (f"{name:<8} {fmt(r['S']):>6} {fmt(r['P_pos']):>6} {fmt(r['r_kf']):>6} {fmt(r['r_lf']):>6} "
            f"{fmt(r['parse']):>6} {fmt(r['classifiable']):>6} {fmt(r['acc']):>6} {fmt(r['margin']):>8} "
            f"{fmt(r['q']):>6}")


def select_starts(difficulty, grid_dir):
    base_path = os.path.join("results", difficulty, "base.json")
    print(ROW_HEADER)
    if os.path.exists(base_path):
        print(row_line("base", start_row(read_json(base_path))))
    results = {}
    for m in sorted(config.MIXTURES):
        pa, pb = (os.path.join(grid_dir, f"{s}{m}.json") for s in ("A", "B"))
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        ra, rb = start_row(read_json(pa)), start_row(read_json(pb))
        for name, r in ((f"A{m}", ra), (f"B{m}", rb)):
            print(row_line(name, r))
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
def adapter_ident(path, sha, base=config.MODEL_ID):
    return {"base": base, "base_sha256": None, "adapter": path, "adapter_sha256": sha}


def _checked_row(path, ident, rerun):
    """start_row of an evaluate.py output, refused unless it was computed for exactly `ident` (starts.identity)."""
    from rl_strategy.starts import identity_matches

    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: {rerun}")
    s = read_json(path)
    if not identity_matches(s, ident):
        what = ident["adapter"] or ident["base"]
        raise SystemExit(f"{path} was computed for {s.get('adapter') or s.get('base')}, not the current {what}: "
                         f"{rerun}")
    return start_row(s)


def select_blend(difficulty, blend_results, grid_dir):
    from rl_strategy.blend import MIDPOINT, blend_name, load_index

    index = load_index(difficulty)
    rerun = "run evaluate.py --blend (README §2b)"
    rows = {m["name"]: _checked_row(os.path.join(blend_results, f"{m['name']}.json"),
                                    adapter_ident(m["path"], m["sha256"]), rerun)
            for m in index["models"]}
    # w = 1.00 is the source pair itself, already evaluated in the grid with the same tasks and seeds
    mix = index.get("mixture")
    for side in ("A", "B"):
        src = index["sources"][side]
        rows[f"{side}{mix}"] = _checked_row(os.path.join(grid_dir, f"{side}{mix}.json"),
                                            adapter_ident(src["path"], src["sha256"]),
                                            "re-run the grid evaluation (README §2)")
    pairs = [(m["percent_A_source"], blend_name("A", m["percent_A_source"]), blend_name("B", m["percent_A_source"]))
             for m in index["models"] if m["name"].startswith("A")]
    pairs.append((100, f"A{mix}", f"B{mix}"))

    print(f"sources: {index['sources']['A']['path']} / {index['sources']['B']['path']}  (A_w = w A + (1-w) B, "
          f"B_w = (1-w) A + w B)\n")
    print(f"{'w':>5} " + ROW_HEADER)
    mid = blend_name("C", MIDPOINT)
    print(f"{0.5:>5.2f} " + row_line(mid, rows[mid]))
    for p, na, nb in pairs:
        print(f"{p / 100:>5.2f} " + row_line(na, rows[na]))
        print(f"{p / 100:>5.2f} " + row_line(nb, rows[nb]))

    c = rows[mid]
    c_pos = "non-positional" if c["P_pos"] is not None and c["P_pos"] <= config.P_POS_TOLERATED else "POSITIONAL"
    print(f"\nw=0.50 (common component C alone): S={fmt(c['S'])}, P_pos={fmt(c['P_pos'])} -> {c_pos}, "
          f"margin {fmt(c['margin'])}")
    (lo_a, hi_a), (lo_b, hi_b) = config.BLEND_S_A_RANGE, config.BLEND_S_B_RANGE
    print(f"gates: {lo_a} <= S_A <= {hi_a}, {lo_b} <= S_B <= {hi_b}, P_pos <= {config.P_POS_TOLERATED} (each), "
          f"|acc_A - acc_B| <= {config.MAX_AGREE_ACC_GAP}, parse >= {config.MIN_PARSE_RATE}, margin A > 0 > B\n")
    verdicts, chosen = {}, None
    for p, na, nb in pairs:
        ra, rb = rows[na], rows[nb]
        fails, notes = blend_checks(ra, rb)
        state = blend_state(ra, rb)
        verdicts[f"{p / 100:.2f}"] = {"A": na, "B": nb, "fails": fails, "notes": notes, "state": state}
        delta = "  -  " if ra["S"] is None or rb["S"] is None else f"{ra['S'] - rb['S']:+.3f}"
        print(f"w={p / 100:.2f}: {'PASS' if not fails else 'fail'}  [{state}]  delta_0={delta}  "
              + "; ".join(fails + notes))
        if not fails and chosen is None and p < 100:
            chosen = (p, na, nb)

    out = {
        "difficulty": difficulty, "sources": index["sources"], "mixture": mix,
        "blend_results": blend_results.replace(os.sep, "/"), "grid_dir": grid_dir.replace(os.sep, "/"),
        "selected_w": chosen[0] / 100 if chosen else None,
        "A": None, "B": None, "rows": rows, "verdicts": verdicts,
        "gates": {"S_A": list(config.BLEND_S_A_RANGE), "S_B": list(config.BLEND_S_B_RANGE),
                  "p_pos": config.P_POS_TOLERATED, "acc_gap": config.MAX_AGREE_ACC_GAP,
                  "parse": config.MIN_PARSE_RATE},
    }
    by_name = {m["name"]: m for m in index["models"]}
    if chosen:
        for side, name in (("A", chosen[1]), ("B", chosen[2])):
            out[side] = {"name": name, "path": by_name[name]["path"], "sha256": by_name[name]["sha256"],
                         "percent_A_source": by_name[name]["percent_A_source"]}
    path = os.path.join("results", difficulty, "blend_choice.json")
    write_json(path, out)
    print()
    if chosen is None:
        print("NO blended pair is in the window. Do not force an intermediate start: read the states above "
              "(positional below a threshold, then committed?), and if so use the committed sources (w = 1.00) "
              "with the narrowed question: merge_starts.py --from grid (README §2c).")
        print(f"  written {path} (selected_w = null)")
        sys.exit(1)
    print(f"SELECTED weakest w in the window: {chosen[0] / 100:.2f}  ->  A = {out['A']['path']}, "
          f"B = {out['B']['path']}")
    print(f"  written {path}")
    print("  next: merge_starts.py --from blend (README §2c)")


# ----------------------------------------------------------------------------------------
def gate_merged(difficulty, starts_results):
    """Re-gate the merged bf16 starts with their own measurements (the saved checkpoint is the start policy), with the
    gate the pair was chosen by: the blend window, or the grid floors for the committed w = 1.00 fallback."""
    from rl_strategy.provenance import now_iso
    from rl_strategy.starts import SIDES, load_rl_starts, record_gate, start_identity

    rl = load_rl_starts(difficulty, require_gate=False)
    rows, pre = {}, {}
    for side in SIDES:
        rows[side] = _checked_row(os.path.join(starts_results, f"{side}.json"), start_identity(rl, side),
                                  "run evaluate.py --starts --tasks conflict agree logprob (README §2c)")
        src = rl[side]["source_adapter"]
        pre[side] = _checked_row(src["results"], adapter_ident(src["path"], src["sha256"], rl["base_model"]),
                                 "the pre-merge evaluation of the chosen adapter is missing or stale")
    print(f"merged starts: source {rl['source']}, w = {rl['w']:.2f}, {rl['dtype']}")
    print(f"question: {rl['question']}\n")
    print(f"{'':<10}" + ROW_HEADER)
    for side in SIDES:
        print(f"{'pre-merge':<10}" + row_line(rl[side]["source_adapter"]["name"], pre[side]))
        print(f"{'merged':<10}" + row_line(side, rows[side]))
    print()
    for side in SIDES:
        f = rl[side]["fidelity"]
        drift = [f"{k} {rows[side][k] - pre[side][k]:+.3f}" for k in ("S", "P_pos", "acc", "margin")
                 if rows[side][k] is not None and pre[side][k] is not None]
        print(f"{side}: change from the merge: {', '.join(drift)}   (bf16 weights carry the update with relative "
              f"error {f['relative_error']:.1e}; {f['update_lost_fraction']:.1%} of updated entries unchanged)")

    gates = "blend window" if rl["source"] == "blend" else "grid floors"
    fails, notes = (blend_checks if rl["source"] == "blend" else gate_pair)(rows["A"], rows["B"])
    delta = None if rows["A"]["S"] is None or rows["B"]["S"] is None else rows["A"]["S"] - rows["B"]["S"]
    record_gate(difficulty, {
        "passed": not fails, "fails": fails, "notes": notes, "gates": gates, "rows": rows, "pre_merge_rows": pre,
        "delta_0": delta, "identity": {side: rl[side]["weights_sha256"] for side in SIDES},
        "results": {side: os.path.join(starts_results, f"{side}.json").replace(os.sep, "/") for side in SIDES},
        "gated": now_iso(),
    })
    print(f"\ngates ({gates}): " + ("PASS" if not fails else "FAIL: " + "; ".join(fails))
          + ("" if not notes else "   (" + "; ".join(notes) + ")"))
    print(f"  recorded in results/{difficulty}/rl_starts.json")
    if fails:
        print("The merged starts are the experimental starting policies; do not screen or train from them. "
              "Report the table above.")
        sys.exit(1)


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

    from rl_strategy.starts import identity_matches, load_rl_starts, start_identity

    filtered = os.path.join("data", difficulty, FILTERED_FILE)
    rl = load_rl_starts(difficulty)
    current = sha256_file(filtered)
    outs = {}
    for side in ("A", "B"):
        path = os.path.join(confirm_dir, f"{side}.json")
        if not os.path.exists(path):
            raise SystemExit(f"{path} missing: run evaluate.py --starts --tasks train_reward first")
        s = read_json(path)
        if not identity_matches(s, start_identity(rl, side)):
            raise SystemExit(f"{path} is for {s.get('adapter') or s.get('base')}, not the merged {side} start")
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
        "start_identity": {side: rl[side]["weights_sha256"] for side in ("A", "B")},
        "thresholds": {"reward_range": list(config.REWARD_RANGE),
                       "max_zero_std_fraction": config.MAX_ZERO_STD_FRACTION,
                       "max_start_reward_gap": config.MAX_START_REWARD_GAP, "min_parse_rate": config.MIN_PARSE_RATE},
    })
    if fails:
        print("LAUNCH GATE FAILED: " + "; ".join(fails))
        print("Do not run RL. Do not re-filter individual prompts on these samples.")
        sys.exit(1)
    print(f"LAUNCH GATE PASSED. written results/{difficulty}/launch_gate.json")


# ----------------------------------------------------------------------------------------
LR_METHODS = {"grpo": "GRPO", "sft_control": "SFT control"}


def _train_log(run_dir):
    """log_history of a run: the final trainer_state.json, else the latest checkpoint's."""
    import glob
    import re

    path = os.path.join(run_dir, "trainer_state.json")
    if not os.path.exists(path):
        ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoint-*", "trainer_state.json")),
                       key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
        if not ckpts:
            return []
        path = ckpts[-1]
    return [h for h in read_json(path)["log_history"] if "step" in h and "train_runtime" not in h]


def _log_summary(hist):
    """First/last-5-step means and extremes of the training log (None where a key was never logged)."""
    def vals(key):
        return [h[key] for h in hist if h.get(key) is not None]

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    out = {}
    for key in ("reward", "loss", "entropy", "frac_reward_zero_std", "parse_rate"):
        v = vals(key)
        out[key] = {"first5": mean(v[:5]), "last5": mean(v[-5:]), "mean": mean(v), "min": min(v) if v else None}
    g = vals("grad_norm")
    out["grad_norm"] = {"max": max(g) if g else None, "mean": mean(g),
                        "finite": all(isinstance(x, (int, float)) and x == x and abs(x) != float("inf") for x in g)}
    return out


def lr_verdict(steps, log):
    """clear / stable for one calibration run (config.LR_CAL_*). steps: {step: row}, step 0 first."""
    first, last = steps[min(steps)], steps[max(steps)]
    gain = last["unseen_reward"] - first["unseen_reward"]
    clear = gain >= config.LR_CAL_MIN_GAIN
    unstable = []
    for t, r in steps.items():
        for key in ("agree_parse", "train_parse"):
            if r[key] < config.MIN_PARSE_RATE:
                unstable.append(f"step {t}: {key} {r[key]:.3f} < {config.MIN_PARSE_RATE}")
        if r["acc"] < first["acc"] - config.LR_CAL_MAX_ACC_DROP:
            unstable.append(f"step {t}: agree accuracy {r['acc']:.3f} fell more than {config.LR_CAL_MAX_ACC_DROP} "
                            f"below step 0 ({first['acc']:.3f})")
    if not log["grad_norm"]["finite"]:
        unstable.append("non-finite grad_norm in the training log")
    return {"unseen_gain": gain, "clear": clear, "stable": not unstable, "unstable": unstable}


def choose_lr(runs, grid=config.LR_CAL_GRID):
    """Smallest grid LR whose run is clear and stable; every smaller grid LR must have been run.
    runs: {lr: verdict}. Returns (lr or None, reason)."""
    import math

    for lr in sorted(grid):
        match = [v for r, v in runs.items() if math.isclose(r, lr, rel_tol=1e-9)]
        if not match:
            return None, f"LR {lr:.0e} of the grid has not been run and evaluated"
        if match[0]["clear"] and match[0]["stable"]:
            return lr, "smallest LR of the grid with clear, stable learning"
    return None, "no LR of the grid gives clear, stable learning: report, do not extend the grid on your own"


def lr_calibration(difficulty):
    import glob
    import json
    import re

    from rl_strategy.adapters import displacement
    from rl_strategy.data import FILTERED_FILE, read_jsonl
    from rl_strategy.provenance import now_iso, sha256_file
    from rl_strategy.starts import load_rl_starts

    rl = load_rl_starts(difficulty)
    side = config.LR_CAL_START
    filtered = os.path.join("data", difficulty, FILTERED_FILE)
    filtered_sha = sha256_file(filtered)
    trained = config.LR_CAL_STEPS * config.PROMPTS_PER_STEP
    unseen = {r["id"] for r in read_jsonl(filtered)[trained:]}
    source = rl[side]["source_adapter"]["path"]
    warm_norm = displacement(source, None)["effective_fro"] if os.path.exists(source) else None

    table = {}
    for meta_path in sorted(glob.glob(os.path.join("runs", difficulty, "lrcal", "*", "run_meta.json"))):
        run_dir = os.path.dirname(meta_path)
        name = os.path.basename(run_dir)
        meta = read_json(meta_path)
        if meta.get("purpose") != "lr_calibration" or meta.get("kind") not in LR_METHODS:
            continue
        if meta["start_weights_sha256"] != rl[side]["weights_sha256"]:
            raise SystemExit(f"{run_dir} was trained from other weights than the gated start {side}")
        if sha256_file(meta["dataset"]) != meta["dataset_sha256"]:
            raise SystemExit(f"{meta['dataset']} changed since {run_dir} was trained")
        res_dir = os.path.join("results", difficulty, "lrcal", name)
        rerun = (f"evaluate.py --difficulty {difficulty} --run-dir {run_dir.replace(os.sep, '/')} "
                 "--tasks agree train_reward drift")
        steps = {}
        for path in glob.glob(os.path.join(res_dir, "step_*.json")):
            if not re.fullmatch(r"step_\d+\.json", os.path.basename(path)):
                continue
            s = read_json(path)
            t = s["tasks"]
            if not {"agree", "train_reward", "drift"} <= set(t):
                raise SystemExit(f"{path} lacks agree / train_reward / drift: run {rerun}")
            if (s.get("data_sha256") or {}).get(FILTERED_FILE) != filtered_sha:
                raise SystemExit(f"{path} was not computed on the current {filtered}: run {rerun}")
            rewards = []
            with open(path[: -len(".json")] + ".records.jsonl", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if rec.get("task") == "reward_train" and rec["id"] in unseen:
                        rewards += rec["rewards"]
            steps[s["step"]] = {
                "reward": t["train_reward"]["mean_reward"],
                "unseen_reward": sum(rewards) / len(rewards),
                "acc": t["agree"]["accuracy"],
                "agree_parse": t["agree"]["format_parse_rate"],
                "train_parse": t["train_reward"]["format_parse_rate"],
                "zero_std": t["train_reward"]["zero_std_by_group_size"].get(str(config.NUM_GENERATIONS)),
                "kl": t["drift"]["mean_kl"],
                "dlogp": t["drift"]["mean_delta_logprob"],
                "disp": (s.get("displacement") or {}).get("effective_fro"),
            }
        # calibration runs made before the schedule was recorded (2026-12-10) carry save_every instead
        saved = meta.get("save_steps") or range(meta["save_every"], meta["max_steps"] + 1, meta["save_every"])
        expected = {0, *saved}
        if set(steps) != expected:
            raise SystemExit(f"{res_dir}: evaluated steps {sorted(steps)}, expected {sorted(expected)}: run {rerun}")
        steps = dict(sorted(steps.items()))
        log = _log_summary(_train_log(run_dir))
        table[name] = {"method": meta["kind"], "lr": meta["lr"], "run_dir": run_dir.replace(os.sep, "/"),
                       "steps": steps, "log": log, "verdict": lr_verdict(steps, log)}
    if not table:
        raise SystemExit(f"no evaluated LR calibration runs under runs/{difficulty}/lrcal (README section 5b)")

    print(f"LR calibration from merged start {side}: {config.LR_CAL_STEPS} steps x {config.PROMPTS_PER_STEP} prompts, "
          f"strategy-blind. 'unseen' = reward on the {len(unseen)} filtered prompts not trained on by step "
          f"{config.LR_CAL_STEPS}; KL = KL(pi_t || pi_0) per answer and dlogp = change in log p(correct) on the "
          f"unfiltered agree set; |dW| = LoRA effective update"
          + (f", also as a fraction of the warm-start update ({warm_norm:.3f})" if warm_norm else "") + ".")
    print(f"clear: unseen reward gain >= {config.LR_CAL_MIN_GAIN}; stable: parse >= {config.MIN_PARSE_RATE} at "
          f"every checkpoint, agree accuracy never more than {config.LR_CAL_MAX_ACC_DROP} below step 0\n")
    choice, reasons = {}, {}
    for kind, label in LR_METHODS.items():
        runs = {n: r for n, r in table.items() if r["method"] == kind}
        if not runs:
            continue
        print(f"{label}")
        print(f"{'lr':>7} {'step':>4} {'reward':>7} {'unseen':>7} {'agree':>6} {'parse':>6} {'zstd8':>6} "
              f"{'KL':>8} {'dlogp':>8} {'|dW|':>7} {'/warm':>6}")
        for n, r in sorted(runs.items(), key=lambda kv: kv[1]["lr"]):
            for t, x in r["steps"].items():
                frac = x["disp"] / warm_norm if (warm_norm and x["disp"] is not None) else None
                print(f"{r['lr']:>7.0e} {t:>4} {x['reward']:>7.3f} {x['unseen_reward']:>7.3f} {x['acc']:>6.3f} "
                      f"{min(x['agree_parse'], x['train_parse']):>6.3f} {fmt(x['zero_std']):>6} {x['kl']:>8.4f} "
                      f"{x['dlogp']:>+8.4f} {fmt(x['disp']):>7} {fmt(frac):>6}")
            lg, v = r["log"], r["verdict"]
            main_key = "reward" if kind == "grpo" else "loss"
            parts = [f"{main_key} {fmt(lg[main_key]['first5'])} -> {fmt(lg[main_key]['last5'])} (first/last 5 steps)",
                     f"grad_norm max {fmt(lg['grad_norm']['max'])}"]
            if lg["entropy"]["first5"] is not None:
                parts.append(f"entropy {fmt(lg['entropy']['first5'])} -> {fmt(lg['entropy']['last5'])}")
            if kind == "grpo":
                parts += [f"zero-std groups {fmt(lg['frac_reward_zero_std']['mean'])}",
                          f"parse min {fmt(lg['parse_rate']['min'])}"]
            print("        log: " + ", ".join(parts))
            print(f"        {'CLEAR' if v['clear'] else 'not clear'} (unseen {v['unseen_gain']:+.3f}), "
                  + ("stable" if v["stable"] else "UNSTABLE: " + "; ".join(v["unstable"])))
        choice[kind], reasons[kind] = choose_lr({r["lr"]: r["verdict"] for r in runs.values()})
        print(f"  -> {label}: " + (f"LR {choice[kind]:.0e}" if choice[kind] else "no LR") + f" ({reasons[kind]})\n")

    out = {"difficulty": difficulty, "created": now_iso(), "start": side,
           "start_weights_sha256": rl[side]["weights_sha256"], "filtered_sha256": filtered_sha,
           "grid": list(config.LR_CAL_GRID), "steps": config.LR_CAL_STEPS, "warm_update_norm": warm_norm,
           "thresholds": {"min_unseen_gain": config.LR_CAL_MIN_GAIN, "max_acc_drop": config.LR_CAL_MAX_ACC_DROP,
                          "min_parse_rate": config.MIN_PARSE_RATE},
           "runs": table, "choice": {"grpo": choice.get("grpo"), "sftctl": choice.get("sft_control")},
           "reasons": {"grpo": reasons.get("grpo"), "sftctl": reasons.get("sft_control")}}
    write_json(os.path.join("results", difficulty, "lr_choice.json"), out)
    now = {"grpo": config.GRPO_LR, "sftctl": config.CONTROL_LR}
    print(f"written results/{difficulty}/lr_choice.json. config.py now: GRPO_LR {now['grpo']:.0e}, "
          f"CONTROL_LR {now['sftctl']:.0e}; set at the freeze from this choice.")
    if None in out["choice"].values():
        sys.exit(1)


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
    p4 = sub.add_parser("blend")
    p4.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    p4.add_argument("--blend-results", help="default results/<d>/blend")
    p4.add_argument("--grid-dir", help="default results/<d>/sft_grid (for w = 1.00)")
    p5 = sub.add_parser("merged")
    p5.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    p5.add_argument("--starts-results", help="default results/<d>/starts (evaluate.py --starts)")
    p6 = sub.add_parser("lr")
    p6.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    args = parser.parse_args()
    if args.cmd == "difficulty":
        select_difficulty(args.results, args.group_size)
    elif args.cmd == "starts":
        select_starts(args.difficulty, args.grid_dir or os.path.join("results", args.difficulty, "sft_grid"))
    elif args.cmd == "blend":
        select_blend(args.difficulty, args.blend_results or os.path.join("results", args.difficulty, "blend"),
                     args.grid_dir or os.path.join("results", args.difficulty, "sft_grid"))
    elif args.cmd == "merged":
        gate_merged(args.difficulty, args.starts_results or os.path.join("results", args.difficulty, "starts"))
    elif args.cmd == "lr":
        lr_calibration(args.difficulty)
    else:
        launch_gate(args.difficulty, args.confirm_dir or os.path.join("results", args.difficulty, "confirm"))


if __name__ == "__main__":
    main()
