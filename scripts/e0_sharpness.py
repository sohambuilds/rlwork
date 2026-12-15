"""Experiment 0 re-analysis: is the conflict margin only sharpness? (faculty review 2026-12-14, item 1; CPU only)

    uv run python scripts/e0_sharpness.py collect     # -> results/E0_reanalysis/sharpness_table.json.gz
    uv run python scripts/e0_sharpness.py report      # -> results/E0_reanalysis/sharpness.json, plots/E0_reanalysis/

Reads only Experiment 0's frozen evaluations (results/L3/runs/<run>/step_*.json and .records.jsonl) of the 14 runs:
SFT control and main GRPO from each start, and the 5 GRPO rollout seeds. Every file read is hashed and must match the
frozen manifest results/freeze/exp0.json, whose own sha256 must equal freeze.FROZEN_MANIFEST_SHA256["exp0"]. The
checkpoints must be exactly the verified ones (runs_verified.json, rollout_verified.json). Nothing under the frozen
roots is written.

Question (faculty review). GRPO's extra entrenchment is generic: the alternative falls like any wrong answer. Then the
conflict margin may only measure how sharp the model has become. If GRPO and SFT trace one curve of margin against
sharpness, GRPO is only further along the same path.

Per checkpoint, the table holds, per prompt:
  agree prompts (512, never screened):   teacher-forced log p(correct answer string); 4 sampled answers -> correct
                                         count and the number of equal pairs among them (of 6)
  conflict prompts (512):                teacher-forced log p of the KITE answer, the LAMP answer and 4 random wrong
                                         answers with the same digit count (the distractor task)

Sharpness measures (x), all on the run's own checkpoints:
  agree_p         mean p(correct answer string) on the agree prompts: competence at the top of the distribution
  agree_lp        mean log p(correct) on the agree prompts (the faculty's "log-probability of the correct answer");
                  not monotone in training (it falls late, as the prompts the model misses become confidently
                  wrong), so first-crossing matching only reads its early, rising part
  agree_h2        Renyi-2 entropy of the sampled answer on the agree prompts, -log(mean collision probability); the
                  collision probability sum_y p(y)^2 is estimated per prompt without bias by the share of equal pairs
                  among the 4 samples (the faculty's "entropy" option; sampled, so it sees the top of the distribution,
                  not the tail)
  kl              mean KL(pi_t || pi_0) on the agree prompts, teacher-forced along the correct answer (drift task)
  tail            mean log p of the random wrong answers on the conflict prompts: tail suppression, measured on the
                  conflict prompts themselves (the decomposition's d_rand; a shared curve here restates "generic")
  disp            LoRA effective-update norm (displacement), as in analyze_seeds.py
Readout (y): the start's own margin m_A or -m_B (teacher-forced, conflict prompts), and its change since step 0.

The report gives, per start and per GRPO run (main and r1-r5) against the SFT control:
  * GRPO - SFT own-margin change at matched x: config.MATCHED_ACC_LEVELS equal bins of the x range both runs visit,
    linear interpolation between checkpoints, first crossing if x is not monotone (metrics.matched_difference, the
    convention of the pre-specified comparison);
  * how far each run goes along x (its last checkpoint) and how much of GRPO's final margin change is reached at x
    beyond the furthest x the SFT control visits ("further along");
  * the alternative and preferred answers in probability units: geometric mean over prompts, arithmetic mean, and the
    expected number of samples of the alternative answer per 1,000 rollouts (1000 * mean p);
  * where the alternative keeps its probability: its mean p and share of the total by the distance between the two
    readings |x_K - x_L| (data/L3/conflict_eval.jsonl, frozen), and by how many digits the two answers differ.
Exploratory and descriptive (added after the results it re-reads): no test, no decision rule.
"""

import argparse
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from freeze import FROZEN_MANIFEST_SHA256, manifest_path  # noqa: E402

from rl_strategy import config  # noqa: E402
from rl_strategy.metrics import matched_difference, time_average  # noqa: E402
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json  # noqa: E402

DIFFICULTY = "L3"
STARTS = ("A", "B")
PREF = {"A": "lp_kite", "B": "lp_lamp"}
ALT = {"A": "lp_lamp", "B": "lp_kite"}
DATA_FILES = ("conflict_eval.jsonl", "agree_eval.jsonl")  # what every one of the 14 runs' evaluations read
OUT_DIR = os.path.join("results", "E0_reanalysis")
PLOT_DIR = os.path.join("plots", "E0_reanalysis")
TABLE = os.path.join(OUT_DIR, "sharpness_table.json.gz")
ND = 5  # decimals kept for log-probs in the table
X_KEYS = ("agree_p", "agree_lp", "agree_h2", "kl", "tail", "disp")
X_LABEL = {
    "agree_p": "agree prompts: mean p(correct answer)",
    "agree_lp": "agree prompts: mean log p(correct answer) [nats]",
    "agree_h2": "agree prompts: Rényi-2 entropy of the sampled answer [nats]",
    "kl": "agree prompts: KL(π_t ‖ π_0) along the correct answer [nats]",
    "tail": "conflict prompts: mean log p(random wrong answer) [nats]",
    "disp": "LoRA effective update ‖ΔW‖",
}
# x grows with training for agree_lp, kl and disp; entropy and the tail fall. "Further along" is measured in the
# direction training moves x.
X_SIGN = {"agree_p": 1.0, "agree_lp": 1.0, "agree_h2": -1.0, "kl": 1.0, "tail": -1.0, "disp": 1.0}
DX_BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 100))  # |x_K - x_L| of a conflict prompt


def runs():
    """The 14 runs: (run, method, start, seed)."""
    out = []
    for s in STARTS:
        out.append((f"sftctl_{s}", "sftctl", s, None))
        out.append((f"grpo_{s}", "grpo", s, "main"))
        out += [(f"grpo_{s}_r{k}", "grpo", s, f"r{k}") for k in range(1, config.N_ROLLOUT_SEEDS + 1)]
    return out


# ----------------------------------------------------------------------------------------
# collect
class FrozenInputs:
    """Every file read must be in the frozen Experiment 0 manifest with the same sha256."""

    def __init__(self):
        path = manifest_path("exp0")
        actual = sha256_file(path)
        if actual != FROZEN_MANIFEST_SHA256["exp0"]:
            raise SystemExit(f"{path}: sha256 {actual}, the committed value is {FROZEN_MANIFEST_SHA256['exp0']}")
        self.manifest_sha256 = actual
        self.files = read_json(path)["files"]
        self.n_checked = 0

    def path(self, p):
        p = p.replace("\\", "/")
        entry = self.files.get(p)
        if entry is None:
            raise SystemExit(f"{p} is not in the frozen Experiment 0 manifest")
        if sha256_file(p) != entry["sha256"]:
            raise SystemExit(f"{p} differs from the frozen Experiment 0 manifest (run freeze.py check exp0)")
        self.n_checked += 1
        return p


def id_key(i):
    return int(re.search(r"(\d+)$", i).group(1))


def equal_pairs(answers):
    """Number of equal pairs among the parsed sampled answers (an unparsed answer equals nothing)."""
    n = 0
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            n += answers[i] is not None and answers[i] == answers[j]
    return n


def read_records(path):
    agree_lp, conflict, samples = {}, {}, defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["task"]
            if t == "logprob_agree":
                agree_lp[r["id"]] = r["lp"]
            elif t == "distractor":
                conflict[r["id"]] = r
            elif t == "agree":
                samples[r["id"]].append((r["sample"], r["parsed"], bool(r["correct"])))
    return agree_lp, conflict, samples


def summary(s):
    """The per-checkpoint aggregates of one step_N.json."""
    t = s["tasks"]
    c, a, lp, dr = t.get("conflict", {}), t.get("agree", {}), t.get("logprob", {}), t.get("drift", {})
    return {
        "margin": lp["conflict"]["mean_margin_total"],
        "agree_acc": a.get("accuracy"),
        "agree_lp_summary": lp["agree"]["mean_logprob_total"],
        "kl": dr.get("mean_kl"),
        "disp": (s.get("displacement") or {}).get("effective_fro"),
        "S": c.get("S"), "P_pos": c.get("P_pos"),
    }


def collect_run(run, steps, frozen, frozen_data, ids, root=os.path.join("results", DIFFICULTY, "runs")):
    """The table rows of one run's evaluations under root; frozen.path checks every file before it is read. ids: the
    prompts every run must have been evaluated on (filled from the first checkpoint read)."""
    out = {}
    for step in steps:
        base = os.path.join(root, run, f"step_{step}")
        s = read_json(frozen.path(base + ".json"))
        if s["step"] != step:
            raise SystemExit(f"{base}.json records step {s['step']}")
        used = s.get("data_sha256") or {}
        stale = [f for f in DATA_FILES if used.get(f) != frozen_data.get(f)]
        if stale:
            raise SystemExit(f"{base}.json was not evaluated on the frozen {stale}")
        agree_lp, conflict, samples = read_records(frozen.path(base + ".records.jsonl"))
        a_ids = sorted(agree_lp, key=id_key)
        c_ids = sorted(conflict, key=id_key)
        if ids.setdefault("agree", a_ids) != a_ids or sorted(samples, key=id_key) != a_ids:
            raise SystemExit(f"{base}: the agree prompts differ from the first checkpoint read")
        if ids.setdefault("conflict", c_ids) != c_ids:
            raise SystemExit(f"{base}: the conflict prompts differ from the first checkpoint read")
        ids.setdefault("conflict_order", [conflict[i]["order"] for i in c_ids])
        if any(len(samples[i]) != 4 for i in a_ids):
            raise SystemExit(f"{base}: expected 4 sampled agree answers per prompt")
        if any(len(conflict[i]["lp_random"]) != config.DISTRACTOR_SAMPLES for i in c_ids):
            raise SystemExit(f"{base}: expected {config.DISTRACTOR_SAMPLES} random answers per conflict prompt")
        answers = {i: [p for _, p, _ in sorted(samples[i])] for i in a_ids}
        out[str(step)] = {
            **summary(s),
            "agree_lp": [round(agree_lp[i], ND) for i in a_ids],
            "agree_correct": [sum(c for _, _, c in samples[i]) for i in a_ids],
            "agree_pairs": [equal_pairs(answers[i]) for i in a_ids],
            "lp_kite": [round(conflict[i]["lp_kite"], ND) for i in c_ids],
            "lp_lamp": [round(conflict[i]["lp_lamp"], ND) for i in c_ids],
            "lp_random": [[round(x, ND) for x in conflict[i]["lp_random"]] for i in c_ids],
        }
    return out


def cmd_collect(args):
    frozen = FrozenInputs()
    d = os.path.join("results", DIFFICULTY)
    frozen_data = read_json(frozen.path(os.path.join(d, "manifest.json")))["data_sha256"]
    verified = {}
    for name in ("runs_verified", "rollout_verified"):
        v = read_json(frozen.path(os.path.join(d, f"{name}.json")))
        if not v.get("passed"):
            raise SystemExit(f"{d}/{name}.json did not pass")
        verified.update(v["runs"])
    conflict_rows = {}
    with open(frozen.path(os.path.join("data", DIFFICULTY, "conflict_eval.jsonl")), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            conflict_rows[r["id"]] = {k: r[k] for k in ("kite", "lamp", "a", "b", "order", "answer_kite",
                                                        "answer_lamp")}
    ids, table = {}, {}
    for run, method, start, seed in runs():
        steps = verified.get(run, {}).get("steps")
        if not steps:
            raise SystemExit(f"{run}: not among the verified runs")
        table[run] = {"method": method, "start": start, "seed": seed,
                      "steps": collect_run(run, steps, frozen, frozen_data, ids)}
        print(f"{run}: {len(steps)} checkpoints", file=sys.stderr)
    meta = [conflict_rows[i] for i in ids["conflict"]]
    if [m["order"] for m in meta] != ids["conflict_order"]:
        raise SystemExit("the evaluated conflict prompts' order differs from data/L3/conflict_eval.jsonl")
    ids["conflict_meta"] = meta
    doc = {
        "created": now_iso(), "git": git_state(), "difficulty": DIFFICULTY,
        "frozen_manifest_sha256": frozen.manifest_sha256, "files_checked": frozen.n_checked,
        "ids": ids, "runs": table,
    }
    blob = gzip.compress(json.dumps(doc).encode("utf-8"), mtime=0)
    if args.out == "-":
        sys.stdout.buffer.write(blob)
    else:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "wb") as f:
            f.write(blob)
        print(f"wrote {args.out}: {len(table)} runs, {frozen.n_checked} frozen files checked "
              f"(manifest {frozen.manifest_sha256[:12]}...)", file=sys.stderr)


# ----------------------------------------------------------------------------------------
# report: measures
def mean(xs):
    return sum(xs) / len(xs)


def logmeanexp(xs):
    m = max(xs)
    return m + math.log(mean([math.exp(x - m) for x in xs]))


def measures(v, start):
    """Per-checkpoint scalars from one table row."""
    pref, alt = v[PREF[start]], v[ALT[start]]
    rand = [x for r in v["lp_random"] for x in r]
    coll = mean([p / 6 for p in v["agree_pairs"]])  # unbiased per prompt; averaged over prompts
    p_alt = [math.exp(x) for x in alt]
    return {
        "own_margin": mean(pref) - mean(alt),
        "lp_pref": mean(pref), "lp_alt": mean(alt), "lp_rand": mean(rand),
        "p_alt_mean": mean(p_alt), "p_alt_median": sorted(p_alt)[len(p_alt) // 2],
        "p_pref_mean": mean([math.exp(x) for x in pref]),
        "alt_per_1000": 1000 * mean(p_alt),
        "frac_alt_above_1e-3": mean([p > 1e-3 for p in p_alt]),
        "agree_lp": mean(v["agree_lp"]), "agree_p": mean([math.exp(x) for x in v["agree_lp"]]),
        "agree_acc_sampled": mean(v["agree_correct"]) / 4,
        "agree_collision": coll, "agree_h2": -math.log(coll) if coll > 0 else None,
        "kl": v["kl"], "tail": mean(rand), "disp": v["disp"],
        "S": v.get("S"), "margin_check": v["margin"],
    }


def trajectories(doc):
    """{run: {"method", "start", "seed", "rows": [measures + step, ascending]}}."""
    out = {}
    for run, r in doc["runs"].items():
        rows = []
        for step, v in sorted(r["steps"].items(), key=lambda kv: int(kv[0])):
            m = measures(v, r["start"])
            m["step"] = int(step)
            rows.append(m)
        m0 = rows[0]
        for m in rows:
            m["own_change"] = m["own_margin"] - m0["own_margin"]
            m["d_pref"] = m["lp_pref"] - m0["lp_pref"]
            m["d_alt"] = m["lp_alt"] - m0["lp_alt"]
            m["d_rand"] = m["lp_rand"] - m0["lp_rand"]
        out[run] = {**{k: r[k] for k in ("method", "start", "seed")}, "rows": rows}
    return out


def path_xy(rows, x, y="own_change"):
    pts = [(r[x], r[y]) for r in rows if r[x] is not None and r[y] is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def further_along(grpo_rows, sft_rows, x):
    """Where each run ends along x (in the direction training moves it), and the share of GRPO's final own-margin
    change reached beyond the furthest x the SFT control visits."""
    sign = X_SIGN[x]
    g = [(sign * r[x], r["own_change"]) for r in grpo_rows if r[x] is not None]
    s = [sign * r[x] for r in sft_rows if r[x] is not None]
    s_max = max(s)
    g_final = g[-1][1]
    inside = [c for xv, c in g if xv <= s_max]
    reached_inside = max(inside) if inside else 0.0
    return {
        "x_end_grpo": sign * g[-1][0], "x_end_sft": sign * s[-1], "x_furthest_sft": sign * s_max,
        "grpo_beyond_sft_range": g[-1][0] > s_max,
        "grpo_final_change": g_final,
        "grpo_change_within_sft_range": reached_inside,
        "share_beyond": None if g_final <= 0 else max(0.0, (g_final - reached_inside) / g_final),
    }


def compare(trajs):
    """Per start, per GRPO run: matched-x GRPO - SFT own-margin change, for every x; plus 'further along'."""
    out = {}
    for start in STARTS:
        sft = trajs[f"sftctl_{start}"]["rows"]
        per = {}
        for run, t in trajs.items():
            if t["method"] != "grpo" or t["start"] != start:
                continue
            rows = t["rows"]
            late = (time_average([r["step"] for r in rows], [r["own_change"] for r in rows], *config.ROLLOUT_LATE)
                    - time_average([r["step"] for r in sft], [r["own_change"] for r in sft], *config.ROLLOUT_LATE))
            per[t["seed"]] = {}
            for x in X_KEYS:
                res = matched_difference(path_xy(rows, x), path_xy(sft, x), config.MATCHED_ACC_LEVELS)
                per[t["seed"]][x] = {
                    "matched": res,
                    "matched_mean": None if res is None else res["mean_difference"],
                    "late_step_matched": late,
                    **further_along(rows, sft, x),
                }
        out[start] = per
    return out


def digits_differ(u, v):
    su, sv = str(u), str(v)
    return None if len(su) != len(sv) else sum(a != b for a, b in zip(su, sv))


def survival(doc):
    """Where the alternative keeps its probability: per run, at step 0 and 120, its mean p and share of the total by
    |x_K - x_L| and by the number of digits in which the two answers differ."""
    meta = doc["ids"]["conflict_meta"]
    dx = [abs(m["kite"] - m["lamp"]) for m in meta]
    nd = [digits_differ(m["answer_kite"], m["answer_lamp"]) for m in meta]
    groups = {f"|dx| {lo}-{hi}": [k for k, d in enumerate(dx) if lo <= d <= hi] for lo, hi in DX_BINS}
    for n in sorted({x for x in nd if x is not None}):
        groups[f"{n} digit(s) differ"] = [k for k, x in enumerate(nd) if x == n]
    groups = {g: ks for g, ks in groups.items() if ks}
    out = {"groups": {g: len(ks) for g, ks in groups.items()}, "runs": {}}
    for run, r in doc["runs"].items():
        start = r["start"]
        out["runs"][run] = {}
        for step in ("0", "120"):
            v = r["steps"][step]
            p_alt = [math.exp(x) for x in v[ALT[start]]]
            p_pref = [math.exp(x) for x in v[PREF[start]]]
            total = sum(p_alt)
            out["runs"][run][step] = {
                g: {"n": len(ks), "share": sum(p_alt[k] for k in ks) / total,
                    "p_alt_mean": mean([p_alt[k] for k in ks]), "p_pref_mean": mean([p_pref[k] for k in ks])}
                for g, ks in groups.items()}
    return out


def probability_table(trajs):
    """Step 0 and step 120 of every run, in probability units."""
    keys = ("own_margin", "lp_pref", "lp_alt", "lp_rand", "p_pref_mean", "p_alt_mean", "p_alt_median",
            "alt_per_1000", "frac_alt_above_1e-3", "agree_p", "agree_acc_sampled", "agree_h2", "S")
    out = {}
    for run, t in trajs.items():
        rows = {r["step"]: r for r in t["rows"]}
        out[run] = {str(s): {k: rows[s][k] for k in keys} for s in (0, 120)}
    return out


# ----------------------------------------------------------------------------------------
# report: printing and plots
def f(x, nd=2, signed=False):
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def one_in(lp):
    """exp(-lp) as '1 in N' for a mean log-probability."""
    return f"1 in {math.exp(-lp):,.0f}"


def print_survival(surv):
    print("\n4. WHERE THE ALTERNATIVE KEEPS ITS PROBABILITY (conflict prompts): mean p(alternative) and its share")
    print("   of the total, by the distance between the two readings and by how many digits the two answers differ")
    groups = list(surv["groups"])
    print(f"{'run':<10} {'step':>4} " + " ".join(f"{g + ' (n=' + str(surv['groups'][g]) + ')':>22}" for g in groups))
    for run in ("sftctl_A", "grpo_A", "sftctl_B", "grpo_B"):
        for step in ("0", "120"):
            if step == "0" and run.startswith("grpo"):
                continue
            cells = surv["runs"][run][step]
            label = ("start " + run[-1]) if step == "0" else run
            print(f"{label:<10} {step:>4} " + " ".join(
                f"{cells[g]['p_alt_mean']:>9.1e} ({cells[g]['share']:.2f})    " for g in groups))


def print_report(trajs, comp, prob):
    lo, hi = config.ROLLOUT_LATE
    print("E0 RE-ANALYSIS: IS THE CONFLICT MARGIN ONLY SHARPNESS? (exploratory, CPU; Experiment 0's frozen "
          "evaluations)")
    check = max(abs(r["own_margin"] - (r["margin_check"] if t["start"] == "A" else -r["margin_check"]))
                for t in trajs.values() for r in t["rows"])
    print("  own margin re-computed from the distractor records vs the logprob task: max |difference| "
          f"{check:.4f} nats")

    print("\n1. THE ANSWERS IN PROBABILITY UNITS (conflict prompts; 'geo' = exp(mean log p), the typical prompt;")
    print("   'mean' = arithmetic mean over prompts, what sampling sees; per 1,000 = expected samples of the")
    print("   alternative answer in 1,000 rollouts at T = 1). GRPO seeds: the range over r1-r5.")
    print(f"{'run':<14} {'step':>4} {'own m':>6} {'preferred geo':>15} {'alternative geo':>17} {'alt mean':>9} "
          f"{'alt / 1,000':>11} {'alt > 1e-3':>10} {'random geo':>17} {'agree p(corr)':>13}")
    for start in STARTS:
        names = [f"sftctl_{start}", f"grpo_{start}"]
        for run in names:
            for s in ("0", "120"):
                if s == "0" and run != names[0]:
                    continue
                v = prob[run][s]
                label = "start " + start if s == "0" else run
                print(f"{label:<14} {s:>4} {f(v['own_margin']):>6} {one_in(v['lp_pref']):>15} "
                      f"{one_in(v['lp_alt']):>17} {v['p_alt_mean']:>9.2e} {v['alt_per_1000']:>11.3f} "
                      f"{v['frac_alt_above_1e-3']:>10.3f} {one_in(v['lp_rand']):>17} {v['agree_p']:>13.3f}")
        seeds = [prob[f"grpo_{start}_r{k}"]["120"] for k in range(1, config.N_ROLLOUT_SEEDS + 1)]
        lo_alt, hi_alt = min(v["lp_alt"] for v in seeds), max(v["lp_alt"] for v in seeds)
        print(f"{'GRPO r1-r5 ' + start:<14} {120:>4} "
              f"{f(min(v['own_margin'] for v in seeds))}–{f(max(v['own_margin'] for v in seeds))}  alternative geo "
              f"{one_in(hi_alt)} to {one_in(lo_alt)}; alt / 1,000 "
              f"{min(v['alt_per_1000'] for v in seeds):.4f}–{max(v['alt_per_1000'] for v in seeds):.4f}")
    print("   change since step 0 [nats]:  d_pref (own answer)   d_alt (alternative)")
    for run in ("sftctl_A", "grpo_A", "sftctl_B", "grpo_B"):
        r = trajs[run]["rows"][-1]
        print(f"   {run:<12} {f(r['d_pref'], signed=True):>18} {f(r['d_alt'], signed=True):>20}")

    print(f"\n2. GRPO - SFT CHANGE OF THE START'S OWN MARGIN AT MATCHED SHARPNESS [nats] (mean over "
          f"{config.MATCHED_ACC_LEVELS} matched levels of x;")
    print(f"   0 = one shared curve). For reference, the step-matched late ({lo}-{hi}) time-average of the same "
          "difference.")
    head = f"{'x':<10} {'start':<5} {'main':>7} " + " ".join(f"{'r' + str(k):>7}" for k in
                                                           range(1, config.N_ROLLOUT_SEEDS + 1))
    print(head + f" {'step-matched late (main)':>25} {'x monotone (GRPO / SFT)':>24}")
    for x in X_KEYS:
        for start in STARTS:
            per = comp[start]
            seeds = ["main"] + [f"r{k}" for k in range(1, config.N_ROLLOUT_SEEDS + 1)]
            mono = (per["main"][x]["matched"] or {}).get("monotone") or [None, None]
            print(f"{x:<10} {start:<5} " + " ".join(f"{f(per[s][x]['matched_mean'], signed=True):>7}" for s in seeds)
                  + f" {f(per['main'][x]['late_step_matched'], signed=True):>25}"
                  + f" {str(mono[0]).lower() + ' / ' + str(mono[1]).lower():>24}")

    print("\n3. FURTHER ALONG? Where each run ends along x, and the share of GRPO's final own-margin change reached")
    print("   at x beyond the furthest x the SFT control visits (main run; seeds' share range in brackets)")
    print(f"{'x':<10} {'start':<5} {'SFT end':>9} {'GRPO end':>9} {'GRPO change':>12} {'reached in SFT range':>21} "
          f"{'share beyond':>13}")
    for x in X_KEYS:
        for start in STARTS:
            m = comp[start]["main"][x]
            shares = [comp[start][f"r{k}"][x]["share_beyond"] for k in range(1, config.N_ROLLOUT_SEEDS + 1)]
            shares = [s for s in shares if s is not None]
            rng = f" [{min(shares):.2f}–{max(shares):.2f}]" if shares else ""
            print(f"{x:<10} {start:<5} {f(m['x_end_sft'], 3):>9} {f(m['x_end_grpo'], 3):>9} "
                  f"{f(m['grpo_final_change'], signed=True):>12} "
                  f"{f(m['grpo_change_within_sft_range'], signed=True):>21} "
                  f"{f(m['share_beyond']):>13}{rng}")


def plot(trajs, surv, plot_dir):
    sys.argv = sys.argv[:1]
    from analyze import AXIS, COLOR, INK2, RING, method_style, plt  # noqa: E402 (house style, Agg backend)

    os.makedirs(plot_dir, exist_ok=True)
    seed_color = "#9aa0a6"
    written = []
    for x in X_KEYS:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
        for ax, start in zip(axes, STARTS):
            c = COLOR[start]
            for run, t in trajs.items():
                if t["start"] != start or t["seed"] in (None, "main"):
                    continue
                xs, ys = path_xy(t["rows"], x)
                ax.plot(xs, ys, color=seed_color, linewidth=1.0, alpha=0.8, zorder=1)
            for method, run in (("grpo", f"grpo_{start}"), ("sftctl", f"sftctl_{start}")):
                rows = trajs[run]["rows"]
                xs, ys = path_xy(rows, x)
                ax.plot(xs, ys, **method_style(method, c, markersize=3.5), path_effects=RING, zorder=3)
                for r in rows:
                    if r["step"] in (40, 120) and r[x] is not None:
                        ax.annotate(f"{r['step']}", (r[x], r["own_change"]), xytext=(4, 4 if method == "grpo" else -10),
                                    textcoords="offset points", fontsize=7, color=INK2)
            ax.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
            ax.set_title(f"{start}-start", loc="left", fontsize=9)
            ax.set_xlabel(X_LABEL[x])
        axes[0].set_ylabel("change of the start's own conflict margin [nats]")
        axes[1].tick_params(labelleft=True)
        handles = [plt.Line2D([], [], **method_style("grpo", INK2, markersize=3.5), label="GRPO (main)"),
                   plt.Line2D([], [], **method_style("sftctl", INK2, markersize=3.5), label="SFT control"),
                   plt.Line2D([], [], color=seed_color, linewidth=1.0, label="GRPO rollout seeds r1–r5")]
        fig.legend(handles=handles, loc="upper right", ncol=3, labelcolor=INK2, fontsize=8)
        fig.suptitle("Conflict margin against sharpness: one shared curve would mean GRPO is only further along",
                     x=0.01, ha="left", fontsize=10)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.13, top=0.84, wspace=0.12)
        path = os.path.join(plot_dir, f"sharpness_{x}.png")
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, start in zip(axes, STARTS):
        c = COLOR[start]
        for key, label, color in (("d_pref", "own answer", c), ("d_alt", "alternative", INK2),
                                  ("d_rand", "random wrong", seed_color)):
            for method in ("grpo", "sftctl"):
                rows = trajs[f"{method}_{start}"]["rows"]
                ax.plot([r["step"] for r in rows], [r[key] / math.log(10) for r in rows],
                        **method_style(method, color, markersize=3), path_effects=RING)
        ax.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
        ax.set_title(f"{start}-start", loc="left", fontsize=9)
        ax.set_xlabel("optimizer step")
    axes[0].set_ylabel("change of log10 p since step 0 (−1 = ten times less likely)")
    axes[1].tick_params(labelleft=True)
    handles = [plt.Line2D([], [], color=INK2, linewidth=2, label="alternative"),
               plt.Line2D([], [], color=seed_color, linewidth=2, label="random wrong answer (same length)"),
               plt.Line2D([], [], color=COLOR["A"], linewidth=2, label="own answer (A: KITE, B: LAMP colour)"),
               plt.Line2D([], [], **method_style("grpo", INK2, markersize=3), label="GRPO"),
               plt.Line2D([], [], **method_style("sftctl", INK2, markersize=3), label="SFT control")]
    fig.legend(handles=handles, loc="upper right", ncol=5, labelcolor=INK2, fontsize=8)
    fig.suptitle("The margin grows because the alternative falls, like every wrong answer", x=0.01, ha="left",
                 fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.84, wspace=0.12)
    path = os.path.join(plot_dir, "probability_units.png")
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    groups = [g for g in surv["groups"] if g.startswith("|dx|")]
    labels = [g.replace("|dx| ", "") for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, start in zip(axes, STARTS):
        c = COLOR[start]
        lines = ((f"sftctl_{start}", "0", "step 0", INK2, "sftctl"),
                 (f"sftctl_{start}", "120", "SFT control, step 120", c, "sftctl"),
                 (f"grpo_{start}", "120", "GRPO, step 120", c, "grpo"))
        for run, step, label, color, method in lines:
            ys = [surv["runs"][run][step][g]["p_alt_mean"] for g in groups]
            ax.plot(range(len(groups)), ys, **method_style(method, color, markersize=4), path_effects=RING,
                    label=label)
        for k in range(1, config.N_ROLLOUT_SEEDS + 1):
            ys = [surv["runs"][f"grpo_{start}_r{k}"]["120"][g]["p_alt_mean"] for g in groups]
            ax.plot(range(len(groups)), ys, color=seed_color, linewidth=1.0, zorder=1,
                    label="GRPO seeds r1–r5, step 120" if k == 1 else None)
        ax.set_yscale("log")
        ax.set_xticks(range(len(groups)), [f"{lb}\n(n={surv['groups'][g]})" for lb, g in zip(labels, groups)])
        ax.set_xlabel("distance between the two readings |x_KITE − x_LAMP|")
        ax.set_title(f"{start}-start", loc="left", fontsize=9)
        ax.legend(loc="lower left", fontsize=7, labelcolor=INK2)
    axes[0].set_ylabel("mean p(alternative answer) over the prompts")
    axes[1].tick_params(labelleft=True)
    fig.suptitle("Where the alternative keeps its probability: by the distance between the two readings", x=0.01,
                 ha="left", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.88, wspace=0.08)
    path = os.path.join(plot_dir, "alternative_by_distance.png")
    fig.savefig(path)
    plt.close(fig)
    written.append(path)
    return written


def cmd_report(args):
    with gzip.open(args.table, "rb") as fh:
        doc = json.loads(fh.read().decode("utf-8"))
    trajs = trajectories(doc)
    comp = compare(trajs)
    prob = probability_table(trajs)
    surv = survival(doc)
    print_report(trajs, comp, prob)
    print_survival(surv)
    if args.no_write:
        return
    out = {
        "created": now_iso(), "git": git_state(), "exploratory": "faculty review 2026-12-14, item 1; descriptive",
        "table": args.table, "table_sha256": sha256_file(args.table),
        "frozen_manifest_sha256": doc["frozen_manifest_sha256"],
        "definitions": {"x": X_LABEL, "y": "change of the start's own margin (m_A or -m_B) since step 0, conflict "
                                            "prompts, teacher-forced",
                        "matched": f"metrics.matched_difference, {config.MATCHED_ACC_LEVELS} levels, first crossing",
                        "share_beyond": "1 - (largest GRPO own-margin change at x within the SFT control's range) / "
                                        "(GRPO's final change)"},
        "comparison": comp, "probability_units": prob, "alternative_survival": surv,
        "trajectories": {run: {k: t[k] for k in ("method", "start", "seed")} | {"rows": t["rows"]}
                         for run, t in trajs.items()},
    }
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "sharpness.json")
    write_json(path, out)
    written = [] if args.no_plots else plot(trajs, surv, args.plot_dir)
    print(f"\nwrote {path}" + "".join(f"\nwrote {p}" for p in written))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="read and verify the frozen evaluations; write the per-prompt table")
    c.add_argument("--out", default=TABLE, help="table path; '-' writes the gzip to stdout and nothing to disk")
    r = sub.add_parser("report", help="the comparisons, printed; sharpness.json and the plots")
    r.add_argument("--table", default=TABLE)
    r.add_argument("--out-dir", default=OUT_DIR)
    r.add_argument("--plot-dir", default=PLOT_DIR)
    r.add_argument("--no-write", action="store_true", help="print only")
    r.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    {"collect": cmd_collect, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
