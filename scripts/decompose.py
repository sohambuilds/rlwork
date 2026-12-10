"""Margin decomposition and GRPO training signal on the main runs' existing checkpoints (README section 9, step 1).

    uv run python scripts/decompose.py --difficulty L3

Inputs   results/<d>/runs/{grpo,sftctl}_{A,B}/step_*.json, with the distractor task (evaluate.py --tasks distractor)
         runs/<d>/grpo_{A,B}/trainer_state.json (training logs)
         results/<d>/runs_verified.json, results/<d>/manifest.json
Outputs  plots/<d>/margin_decomposition.png, plots/<d>/grpo_signal.png, results/<d>/decomposition.json

Margin decomposition. For each start the preferred answer is its committed strategy's (A: KITE, B: LAMP) and the
alternative is the other one; "random" is the mean log p of config.DISTRACTOR_SAMPLES random wrong answers with the
same number of digits. All three are teacher-forced log p of a full answer string "<answer>N</answer>", so the shared
format tokens cancel in every difference below. With d_X(t) = log p_X(t) - log p_X(0):

    entrenchment(t) = d_pref - d_alt              the change of the start's own margin (m_A, or -m_B)
                    = [d_pref - d_rand]   +   [d_rand - d_alt]
                      generic: preferred      specific: alternative
                      gains on a random       loses beyond a random
                      wrong answer            wrong answer

If the alternative lost probability only as one more wrong answer (generic sharpening), d_alt ~ d_rand and the
specific term is ~0; strategy-specific suppression of the alternative makes it positive.

GRPO training signal. From GRPO's per-step training log: the fraction of the step's prompt groups with zero reward
variance (no gradient) and the mean token entropy of the sampled completions, averaged over each checkpoint interval;
and, at every checkpoint, the evaluation-time zero-variance fraction on the whole filtered set (train_reward task,
16 samples read as two groups of 8, both methods). Shown against the step and against the start's entrenched margin.

Descriptive: one seed, no test.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import (  # noqa: E402  (analyze sets the matplotlib backend and the house style)
    AXIS,
    COLOR,
    INK,
    INK2,
    METHOD_LABEL,
    RING,
    load_trajectory,
    method_style,
    plt,
    rolling,
    run_name,
)

from rl_strategy import config  # noqa: E402
from rl_strategy.metrics import time_average  # noqa: E402
from rl_strategy.provenance import read_json, write_json  # noqa: E402
from rl_strategy.runlogs import train_log  # noqa: E402

METHODS = ("grpo", "sftctl")
STARTS = ("A", "B")
PREF = {"A": "lp_kite", "B": "lp_lamp"}
ALT = {"A": "lp_lamp", "B": "lp_kite"}
NAME = {"lp_kite": "KITE", "lp_lamp": "LAMP"}
TERMS = ("entrenchment", "generic", "specific", "d_pref", "d_alt", "d_rand")
RAW = (("d_pref", "preferred", COLOR["A"]), ("d_alt", "alternative", COLOR["B"]),
       ("d_rand", "random wrong (same length)", INK2))
PARTS = (("entrenchment", "entrenchment = generic + specific", INK),
         ("generic", "generic: preferred gains on random", COLOR["A"]),
         ("specific", "specific: alternative loses beyond random", COLOR["B"]))
SHOW = (0, 10, 20, 30, 40, 60, 80, 100, 120)
CONSISTENCY_TOL = 0.05  # nats: the distractor pass re-scores KITE / LAMP; batching may shift bf16 sums slightly


def decomposition(traj, start):
    t0 = traj[0]
    rows = []
    for step, v in traj.items():
        d_pref = v[PREF[start]] - t0[PREF[start]]
        d_alt = v[ALT[start]] - t0[ALT[start]]
        d_rand = v["lp_random"] - t0["lp_random"]
        rows.append({"step": step, "d_pref": d_pref, "d_alt": d_alt, "d_rand": d_rand,
                     "entrenchment": d_pref - d_alt, "generic": d_pref - d_rand, "specific": d_rand - d_alt,
                     "own_margin": v["margin"] if start == "A" else -v["margin"]})
    return rows


def late_averages(rows):
    steps = [r["step"] for r in rows]
    return {k: time_average(steps, [r[k] for r in rows], *config.ROLLOUT_LATE) for k in TERMS}


def interval_means(log, steps, key):
    """{checkpoint t: mean of the logged `key` over the training steps since the previous checkpoint, (prev, t]}."""
    by_step = {h["step"]: h[key] for h in log if key in h}
    out = {}
    for prev, t in zip(steps, steps[1:]):
        vals = [by_step[k] for k in range(prev + 1, t + 1) if k in by_step]
        out[t] = sum(vals) / len(vals) if vals else None
    return out


def fmt(x, nd=3, signed=True):
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------------------
def fig_decomposition(decomp, path):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharey="row")
    for row, terms in enumerate((RAW, PARTS)):
        for col, start in enumerate(STARTS):
            ax = axes[row][col]
            ax.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
            for key, _, color in terms:
                for method in METHODS:
                    rows = decomp[(method, start)]
                    ax.plot([r["step"] for r in rows], [r[key] for r in rows],
                            **method_style(method, color, markersize=3.5), path_effects=RING)
            title = (f"{start}-start: each answer (preferred {NAME[PREF[start]]}, alternative {NAME[ALT[start]]})"
                     if row == 0 else f"{start}-start: entrenchment, decomposed")
            ax.set_title(title, loc="left", fontsize=9)
            ax.set_xlabel("optimizer step")
            ax.margins(x=0.02)
        axes[row][0].set_ylabel("change since step 0 [nats]")
        axes[row][1].tick_params(labelleft=True)
        handles = [plt.Line2D([], [], color=c, linewidth=2, label=label) for _, label, c in terms]
        axes[row][1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), labelcolor=INK2,
                            fontsize=8)
    handles = [plt.Line2D([], [], **method_style(m, INK, markersize=3.5), label=METHOD_LABEL[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper right", ncol=2, labelcolor=INK2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Where the margin change comes from: preferred up, alternative down, or every wrong answer down",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.72, bottom=0.08, top=0.9, hspace=0.38, wspace=0.12)
    fig.savefig(path)
    plt.close(fig)


def fig_signal(logs, trajs, signal, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    (zs_step, ent_step), (zs_m, ent_m) = axes
    for start in STARTS:
        c = COLOR[start]
        log = logs[start]
        for ax, key in ((zs_step, "frac_reward_zero_std"), (ent_step, "entropy")):
            pts = [(h["step"], h[key]) for h in log if key in h]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=c, linewidth=0.8, alpha=0.3)
                ax.plot(xs, rolling(list(ys)), color=c, linewidth=2, path_effects=RING)
        for method in METHODS:
            tr = trajs[(method, start)]
            xs = [t for t, v in tr.items() if v.get("zero_std") is not None]
            zs_step.plot(xs, [tr[t]["zero_std"] for t in xs],
                         **{**method_style(method, c, markersize=4.5), "linestyle": "none"}, path_effects=RING)
        rows = [r for r in signal[start] if r["own_margin_grpo"] is not None]
        for ax, key in ((zs_m, "zero_std_train"), (ent_m, "entropy_train")):
            pts = [(r["own_margin_grpo"], r[key], r["step"]) for r in rows if r[key] is not None]
            if pts:
                xs, ys, steps = zip(*pts)
                ax.plot(xs, ys, color=c, marker="o", markersize=3.5, path_effects=RING)
                for i in (0, -1):  # A labelled below its points, B above, so the two paths' labels never meet
                    ax.annotate(f"t={steps[i]}", (xs[i], ys[i]), xytext=(5, -11 if start == "A" else 5),
                                textcoords="offset points", color=c, fontsize=7)
    zs_step.set_ylim(0, 1)
    zs_m.set_ylim(0, 1)
    zs_step.set_title("prompt groups with zero reward variance (no gradient)", loc="left", fontsize=9)
    ent_step.set_title("GRPO sampled-completion token entropy (training log)", loc="left", fontsize=9)
    zs_m.set_title("GRPO zero-variance fraction vs entrenchment", loc="left", fontsize=9)
    ent_m.set_title("GRPO entropy vs entrenchment", loc="left", fontsize=9)
    for ax in (zs_step, ent_step):
        ax.set_xlabel("optimizer step")
    for ax in (zs_m, ent_m):
        ax.set_xlabel("start's own margin at the checkpoint (m_A, or −m_B) [nats]")
    zs_step.set_ylabel("fraction of groups")
    zs_m.set_ylabel("mean over the checkpoint interval")
    ent_step.set_ylabel("nats per token")
    ent_m.set_ylabel("mean over the checkpoint interval")
    handles = [plt.Line2D([], [], color=COLOR[s], linewidth=2, label=f"{s}-start") for s in STARTS] + [
        plt.Line2D([], [], color=INK2, linewidth=2, label="GRPO training log (10-step mean)"),
        plt.Line2D([], [], **{**method_style("grpo", INK2, markersize=4.5), "linestyle": "none"},
                   label="eval on the filtered set, GRPO"),
        plt.Line2D([], [], **{**method_style("sftctl", INK2, markersize=4.5), "linestyle": "none"},
                   label="eval on the filtered set, SFT control"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=5, bbox_to_anchor=(0.01, 1.0), labelcolor=INK2, fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.9, hspace=0.38, wspace=0.2)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", required=True)
    args = parser.parse_args()
    d = args.difficulty

    verified_path = os.path.join("results", d, "runs_verified.json")
    verified = read_json(verified_path) if os.path.exists(verified_path) else {}
    if not verified.get("passed"):
        raise SystemExit(f"{verified_path}: the runs are not verified; run verify_runs.py first (README section 7)")
    frozen_data = read_json(os.path.join("results", d, "manifest.json"))["data_sha256"]

    trajs = {}
    for method, start in [(m, s) for m in METHODS for s in STARTS]:
        run = run_name(method, start)
        tr = load_trajectory(d, run, frozen_data)
        expected = verified["runs"].get(run, {}).get("steps")
        if sorted(tr) != expected:
            raise SystemExit(f"{run}: evaluated steps {sorted(tr)}, scheduled {expected}")
        missing = [t for t, v in tr.items() if v["lp_random"] is None]
        if missing:
            raise SystemExit(f"{run}: no distractor evaluation at steps {missing[:5]}...; run evaluate.py --run-dir "
                             f"runs/{d}/{run} --tasks distractor (README section 9)")
        trajs[(method, start)] = tr

    consistency = max(abs((v["lp_kite"] - v["lp_lamp"]) - v["margin"]) for tr in trajs.values() for v in tr.values())
    decomp = {(m, s): decomposition(trajs[(m, s)], s) for m, s in trajs}
    late = {(m, s): late_averages(rows) for (m, s), rows in decomp.items()}
    lo, hi = config.ROLLOUT_LATE

    print("MARGIN DECOMPOSITION (README section 9): change since step 0 of teacher-forced log p [nats];")
    print("  entrenchment = d_pref - d_alt = generic (d_pref - d_rand) + specific (d_rand - d_alt)")
    print(f"  distractor re-scoring vs the logprob task: max |margin difference| {consistency:.4f} nats"
          + ("" if consistency <= CONSISTENCY_TOL else f"  WARNING: above {CONSISTENCY_TOL}"))
    for (method, start), rows in decomp.items():
        print(f"\n{METHOD_LABEL[method]}, {start}-start (preferred {NAME[PREF[start]]}, alternative "
              f"{NAME[ALT[start]]})")
        print(f"{'step':>5} {'d_pref':>8} {'d_alt':>8} {'d_rand':>8} {'entrench':>9} {'generic':>8} {'specific':>9}")
        for r in rows:
            if r["step"] in SHOW:
                print(f"{r['step']:>5} {fmt(r['d_pref']):>8} {fmt(r['d_alt']):>8} {fmt(r['d_rand']):>8} "
                      f"{fmt(r['entrenchment']):>9} {fmt(r['generic']):>8} {fmt(r['specific']):>9}")

    print(f"\nTime-average over steps {lo}-{hi} [nats]")
    print(f"{'':<22} {'entrench':>9} {'generic':>8} {'specific':>9} {'d_pref':>8} {'d_alt':>8} {'d_rand':>8}")
    diff_late = {}
    for start in STARTS:
        g, s = late[("grpo", start)], late[("sftctl", start)]
        diff_late[start] = {k: g[k] - s[k] for k in TERMS}
        for label, vals in ((f"GRPO {start}", g), (f"SFT control {start}", s), (f"GRPO - SFT {start}", diff_late[start])):
            print(f"{label:<22} " + " ".join(f"{fmt(vals[k]):>{w}}" for k, w in
                                             zip(TERMS, (9, 8, 9, 8, 8, 8))))
    print("  specific ~ 0: the alternative lost probability like any wrong answer (generic sharpening);")
    print("  specific > 0: the alternative strategy itself was suppressed beyond a random wrong answer.")

    logs = {start: train_log(os.path.join("runs", d, run_name("grpo", start))) for start in STARTS}
    signal = {}
    print("\nGRPO TRAINING SIGNAL per checkpoint interval (previous checkpoint, t]: training-log zero-variance group "
          "fraction and\nsampled-completion entropy (interval means); eval zero_std@8 on the whole filtered set at t")
    print(f"{'start':<5} {'step':>5} {'own m GRPO':>10} {'own m SFT':>10} {'GRPO-SFT':>9} {'zero_std':>9} "
          f"{'entropy':>8} {'eval zs GRPO':>12} {'eval zs SFT':>11}")
    for start in STARTS:
        steps = sorted(trajs[("grpo", start)])
        zs = interval_means(logs[start], steps, "frac_reward_zero_std")
        ent = interval_means(logs[start], steps, "entropy")
        g, s = trajs[("grpo", start)], trajs[("sftctl", start)]
        rows = []
        for t in steps:
            own = [None if tr[t]["margin"] is None else (tr[t]["margin"] if start == "A" else -tr[t]["margin"])
                   for tr in (g, s)]
            rows.append({"step": t, "own_margin_grpo": own[0], "own_margin_sft": own[1],
                         "grpo_minus_sft": None if None in own else own[0] - own[1],
                         "zero_std_train": zs.get(t), "entropy_train": ent.get(t),
                         "zero_std_eval_grpo": g[t]["zero_std"], "zero_std_eval_sft": s[t]["zero_std"]})
        signal[start] = rows
        for r in rows:
            if r["step"] in SHOW:
                print(f"{start:<5} {r['step']:>5} {fmt(r['own_margin_grpo']):>10} {fmt(r['own_margin_sft']):>10} "
                      f"{fmt(r['grpo_minus_sft']):>9} {fmt(r['zero_std_train'], signed=False):>9} "
                      f"{fmt(r['entropy_train'], signed=False):>8} {fmt(r['zero_std_eval_grpo'], signed=False):>12} "
                      f"{fmt(r['zero_std_eval_sft'], signed=False):>11}")
    if not any(logs.values()):
        print("  (no GRPO training logs found under runs/<d>/grpo_*: the training-log columns are empty)")

    out_dir = os.path.join("plots", d)
    os.makedirs(out_dir, exist_ok=True)
    fig_decomposition(decomp, os.path.join(out_dir, "margin_decomposition.png"))
    fig_signal(logs, trajs, signal, os.path.join(out_dir, "grpo_signal.png"))
    write_json(os.path.join("results", d, "decomposition.json"), {
        "difficulty": d,
        "definitions": {"entrenchment": "d_pref - d_alt", "generic": "d_pref - d_rand", "specific": "d_rand - d_alt",
                        "d_X": "log p_X(t) - log p_X(0), teacher-forced full answer string",
                        "preferred": {s: NAME[PREF[s]] for s in STARTS},
                        "distractors_per_prompt": config.DISTRACTOR_SAMPLES},
        "consistency_max_abs_margin_difference": consistency,
        "runs": {run_name(m, s): rows for (m, s), rows in decomp.items()},
        "late_window": [lo, hi],
        "late_averages": {run_name(m, s): v for (m, s), v in late.items()},
        "grpo_minus_sft_late": diff_late,
        "training_signal": signal,
    })
    print(f"\nwrote plots/{d}/margin_decomposition.png, plots/{d}/grpo_signal.png and results/{d}/decomposition.json")


if __name__ == "__main__":
    main()
