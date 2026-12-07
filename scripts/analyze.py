"""Trajectory analysis: GRPO vs the agree-only SFT control, from the same A/B warm starts.

    uv run python scripts/analyze.py --difficulty L3

Inputs   results/<d>/runs/{grpo_A,grpo_B,sftctl_A,sftctl_B}/step_*.json   (evaluate.py --run-dir)
         runs/<d>/<run>/checkpoint-*/trainer_state.json                    (training logs)
Outputs  plots/<d>/*.png, results/<d>/analysis.json (the table view of every plotted number)

Primary quantities (S = order-balanced KITE rate):
    Delta(t) = S_A(t) - S_B(t)          amplification(t) = Delta(t) - Delta(0)
and, for the RL-vs-SFT comparison, Delta as a function of agree accuracy (matched competence) and of
LoRA effective-weight displacement, not only of step.
"""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

from rl_strategy.metrics import gap_series, interpolate_at, is_monotone  # noqa: E402
from rl_strategy.provenance import read_json, write_json  # noqa: E402

# Reference palette (dataviz skill): categorical slots 1-2, validated light-mode pair.
COLOR = {"A": "#257de0", "B": "#f47230"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DASH = {"grpo": "-", "sftctl": (0, (4, 2))}
METHOD_LABEL = {"grpo": "GRPO", "sftctl": "SFT control"}
RUNS = [("grpo", "A"), ("grpo", "B"), ("sftctl", "A"), ("sftctl", "B")]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "lines.linewidth": 2,
    "lines.markersize": 5,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.facecolor": "white",
})


# ----------------------------------------------------------------------------------------
def load_trajectory(difficulty, run):
    out = {}
    for path in glob.glob(os.path.join("results", difficulty, "runs", run, "step_*.json")):
        if not re.fullmatch(r"step_\d+\.json", os.path.basename(path)):
            continue
        s = read_json(path)
        t = s["tasks"]
        c, a = t.get("conflict", {}), t.get("agree", {})
        lp = t.get("logprob", {})
        out[s["step"]] = {
            "S": c.get("S"), "P_pos": c.get("P_pos"), "r_kf": c.get("r_kite_first"),
            "r_lf": c.get("r_lamp_first"), "first_rate": c.get("first_rate"),
            "parse": c.get("format_parse_rate"), "classifiable": c.get("strategy_classifiable_rate"),
            "acc": a.get("accuracy"), "agree_parse": a.get("format_parse_rate"),
            "margin": lp.get("conflict", {}).get("mean_margin_total"),
            "q": lp.get("conflict", {}).get("mean_q"),
            "agree_lp": lp.get("agree", {}).get("mean_logprob_total"),
            "disp": (s.get("displacement") or {}).get("effective_fro"),
        }
    return dict(sorted(out.items()))


def load_train_log(difficulty, run):
    best, best_step = None, -1
    for path in glob.glob(os.path.join("runs", difficulty, run, "checkpoint-*", "trainer_state.json")):
        step = int(re.search(r"checkpoint-(\d+)", path).group(1))
        if step > best_step:
            best, best_step = path, step
    if best is None:
        return []
    return [h for h in read_json(best)["log_history"] if "step" in h and "train_runtime" not in h]


def series(traj, key):
    xs = [t for t, v in traj.items() if v.get(key) is not None]
    return xs, [traj[t][key] for t in xs]


RING = [patheffects.withStroke(linewidth=3.5, foreground="white")]  # 2px surface ring between marks
RATE_PANELS = {"acc", "parse", "classifiable", "P_pos", "log:reward", "log:frac_reward_zero_std"}


def place_end_labels(ax, items, min_gap_frac=0.06, at_point=False):
    """Direct labels at line ends, nudged apart vertically so they never collide.

    items: (x_end, y_end, text). By default labels sit just right of the plot area (all lines share an
    x range); with at_point=True they sit just right of each line's own end point.
    """
    items = sorted((it for it in items if it[0] is not None), key=lambda it: it[1])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    placed = []
    for x, y, text in items:
        y_adj = max(y, placed[-1] + gap) if placed else y
        placed.append(y_adj)
    overflow = placed[-1] - hi if placed else 0
    if overflow > 0:
        placed = [p - overflow for p in placed]
    for (x, y, text), y_adj in zip(items, placed):
        if at_point:
            ax.text(x, y_adj, text, color=INK, fontsize=8, va="center", clip_on=False,
                    transform=offset_copy(ax.transData, fig=ax.figure, x=8, y=0, units="points"))
        else:
            ax.annotate(text, xy=(x, y), xytext=(1.01, y_adj), textcoords=("axes fraction", "data"),
                        color=INK, fontsize=8, va="center", annotation_clip=False)


def rolling(values, window=10):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


# ----------------------------------------------------------------------------------------
def fig_strategy(trajs, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=":")
    ax.set_ylim(0, 1)
    labels = []
    for method, start in RUNS:
        tr = trajs.get((method, start))
        if not tr:
            continue
        xs, ys = series(tr, "S")
        ax.plot(xs, ys, color=COLOR[start], linestyle=DASH[method], marker="o", path_effects=RING)
        if xs:
            labels.append((xs[-1], ys[-1], f"{start}-start · {METHOD_LABEL[method]}"))
    place_end_labels(ax, labels)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("S = order-balanced P(KITE | classifiable)")
    ax.set_title("Strategy expressed on the conflict set under identical, strategy-blind training", loc="left")
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.78)
    fig.savefig(path)
    plt.close(fig)


def fig_gap(gaps, x_key, xlabel, title, path, delta0=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    if delta0 is not None:
        ax.axhline(delta0, color=AXIS, linewidth=1, linestyle=":")
        ax.annotate("initial gap Δ₀", (1.0, delta0), xytext=(0, 4), textcoords="offset points",
                    xycoords=("axes fraction", "data"), color=INK2, fontsize=8, ha="right", va="bottom")
    labels = []
    for method, rows in gaps.items():
        pts = [(r[x_key], r["delta"], r["step"]) for r in rows if r.get(x_key) is not None]
        if not pts:
            continue
        xs, ys, steps = zip(*pts)
        ax.plot(xs, ys, color=INK, linestyle=DASH[method], marker="o", path_effects=RING)
        labels.append((xs[-1], ys[-1], METHOD_LABEL[method]))
        if x_key != "step":
            ax.annotate(f"t={steps[-1]}", (xs[-1], ys[-1]), xytext=(0, -12), textcoords="offset points",
                        color=INK2, fontsize=7, ha="center")
    ax.margins(x=0.05, y=0.12)
    ax.autoscale_view()
    place_end_labels(ax, labels, at_point=(x_key != "step"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Δ = S_A − S_B")
    ax.set_title(title, loc="left")
    fig.subplots_adjust(right=0.82)
    fig.savefig(path)
    plt.close(fig)


def fig_order(trajs, path):
    present = [(m, s) for m, s in RUNS if trajs.get((m, s))]
    fig, axes = plt.subplots(1, len(present), figsize=(3.0 * len(present), 3.2), sharey=True, squeeze=False)
    order_dash = {"r_kf": "-", "r_lf": (0, (1, 1.5))}
    for ax, (method, start) in zip(axes[0], present):
        tr = trajs[(method, start)]
        for key in ("r_kf", "r_lf"):
            xs, ys = series(tr, key)
            ax.plot(xs, ys, color=COLOR[start], linestyle=order_dash[key], marker="o", markersize=3,
                    path_effects=RING)
        ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=":")
        ax.set_ylim(0, 1)
        ax.set_title(f"{start}-start · {METHOD_LABEL[method]}", loc="left")
        ax.set_xlabel("step")
    axes[0][0].set_ylabel("P(KITE | classifiable)")
    handles = [
        plt.Line2D([], [], color=INK, linestyle=order_dash["r_kf"], label="KITE listed first"),
        plt.Line2D([], [], color=INK, linestyle=order_dash["r_lf"], label="LAMP listed first"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, labelcolor=INK2)
    fig.suptitle("Order-conditional strategy: lines apart = positional strategy, together = cue strategy",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def fig_diagnostics(trajs, logs, path):
    panels = [
        ("acc", "agree accuracy (sampled)"),
        ("parse", "conflict format parse rate"),
        ("classifiable", "conflict classifiable rate"),
        ("P_pos", "P_pos = |r_KF − r_LF|"),
        ("margin", "log-prob margin, KITE − LAMP"),
        ("disp", "LoRA ΔW displacement from step 0"),
        ("log:reward", "GRPO train reward"),
        ("log:frac_reward_zero_std", "GRPO frac_reward_zero_std"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.0))
    for ax, (key, title) in zip(axes.flat, panels):
        ax.set_title(title, loc="left", fontsize=9)
        if key.startswith("log:"):
            k = key[4:]
            for start in ("A", "B"):
                hist = logs.get(("grpo", start), [])
                pts = [(h["step"], h[k]) for h in hist if k in h]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, color=COLOR[start], linewidth=0.8, alpha=0.35)
                    ax.plot(xs, rolling(list(ys)), color=COLOR[start], linewidth=2, path_effects=RING)
            if k == "frac_reward_zero_std":
                ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=":")
            ax.set_title(f"{title} (10-step mean)", loc="left", fontsize=9)
        else:
            for method, start in RUNS:
                tr = trajs.get((method, start))
                if tr:
                    xs, ys = series(tr, key)
                    ax.plot(xs, ys, color=COLOR[start], linestyle=DASH[method], marker="o", markersize=3,
                            path_effects=RING)
            if key == "margin":
                ax.axhline(0.0, color=AXIS, linewidth=1)
        if key in RATE_PANELS:
            ax.set_ylim(0, 1)
        ax.set_xlabel("step")
    handles = [
        plt.Line2D([], [], color=COLOR["A"], label="A-start"),
        plt.Line2D([], [], color=COLOR["B"], label="B-start"),
        plt.Line2D([], [], color=INK, linestyle=DASH["grpo"], label="GRPO"),
        plt.Line2D([], [], color=INK, linestyle=DASH["sftctl"], label="SFT control"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0.01, 1.0), labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def gap_rows(ta, tb):
    sa = {t: v["S"] for t, v in ta.items()}
    sb = {t: v["S"] for t, v in tb.items()}
    rows = gap_series(sa, sb)
    for r in rows:
        t = r["step"]
        accs = [ta[t]["acc"], tb[t]["acc"]]
        disps = [ta[t]["disp"], tb[t]["disp"]]
        r["acc_A"], r["acc_B"] = accs
        r["competence"] = sum(accs) / 2 if None not in accs else None
        r["displacement"] = sum(disps) / 2 if None not in disps else None
        r["P_pos_A"], r["P_pos_B"] = ta[t]["P_pos"], tb[t]["P_pos"]
        r["margin_A"], r["margin_B"] = ta[t]["margin"], tb[t]["margin"]
    return rows


def matched_competence(gaps):
    if not {"grpo", "sftctl"} <= set(gaps):
        return None
    paths = {}
    for m in ("grpo", "sftctl"):
        pts = [(r["competence"], r["delta"]) for r in gaps[m] if r["competence"] is not None]
        paths[m] = ([p[0] for p in pts], [p[1] for p in pts])
    lo = max(min(paths[m][0]) for m in paths)
    hi = min(max(paths[m][0]) for m in paths)
    out = {"overlap": [lo, hi] if lo < hi else None,
           "monotone": {m: is_monotone(paths[m][0]) for m in paths}, "points": []}
    if lo < hi:
        for frac in (0.0, 0.5, 1.0):
            c = lo + frac * (hi - lo)
            dg = interpolate_at(*paths["grpo"], c)
            ds = interpolate_at(*paths["sftctl"], c)
            out["points"].append({"competence": c, "delta_grpo": dg, "delta_sft": ds,
                                  "grpo_minus_sft": None if None in (dg, ds) else dg - ds})
    return out


def fmt(x, nd=3):
    return "   -  " if x is None else f"{x:.{nd}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", required=True)
    args = parser.parse_args()
    d = args.difficulty

    trajs = {(m, s): load_trajectory(d, f"{m}_{s}") for m, s in RUNS}
    trajs = {k: v for k, v in trajs.items() if v}
    logs = {(m, s): load_train_log(d, f"{m}_{s}") for m, s in RUNS}
    if ("grpo", "A") not in trajs or ("grpo", "B") not in trajs:
        raise SystemExit("need results/<d>/runs/grpo_A and grpo_B (evaluate.py --run-dir)")

    gaps = {}
    for m in ("grpo", "sftctl"):
        if (m, "A") in trajs and (m, "B") in trajs:
            gaps[m] = gap_rows(trajs[(m, "A")], trajs[(m, "B")])

    for m, rows in gaps.items():
        print(f"\n{METHOD_LABEL[m]}")
        print(f"{'step':>5} {'S_A':>6} {'S_B':>6} {'delta':>7} {'amp':>7} {'acc_A':>6} {'acc_B':>6} "
              f"{'Ppos_A':>6} {'Ppos_B':>6} {'mrg_A':>7} {'mrg_B':>7} {'disp':>7}")
        for r in rows:
            print(f"{r['step']:>5} {fmt(r['S_A']):>6} {fmt(r['S_B']):>6} {fmt(r['delta']):>7} "
                  f"{fmt(r['amplification']):>7} {fmt(r['acc_A']):>6} {fmt(r['acc_B']):>6} "
                  f"{fmt(r['P_pos_A']):>6} {fmt(r['P_pos_B']):>6} {fmt(r['margin_A']):>7} "
                  f"{fmt(r['margin_B']):>7} {fmt(r['displacement'], 4):>7}")

    summary = {}
    for m, rows in gaps.items():
        first, last = rows[0], rows[-1]
        summary[m] = {
            "delta_0": first["delta"], "delta_final": last["delta"],
            "amplification_final": last["amplification"], "final_step": last["step"],
            "S_A_0": first["S_A"], "S_B_0": first["S_B"],
            "S_A_final": last["S_A"], "S_B_final": last["S_B"],
            "competence_0": first["competence"], "competence_final": last["competence"],
            "P_pos_final_max": max(x for x in (last["P_pos_A"], last["P_pos_B"]) if x is not None)
            if last["P_pos_A"] is not None or last["P_pos_B"] is not None else None,
        }
    mc = matched_competence(gaps)

    print("\nSummary (pilot heuristics, not statistical tests)")
    for m, s in summary.items():
        flags = []
        if abs(s["delta_final"]) >= 0.30:
            flags.append("sizeable final separation (|delta_final| >= 0.30)")
        if abs(s["amplification_final"]) >= 0.10:
            flags.append(f"separation {'grew' if s['amplification_final'] > 0 else 'shrank'} during training")
        else:
            flags.append("separation essentially unchanged during training")
        if s["S_A_final"] > 0.70 and s["S_B_final"] < 0.30:
            already = s["S_A_0"] > 0.70 and s["S_B_0"] < 0.30
            flags.append("split A > 0.70, B < 0.30" + (" (already true at step 0)" if already else ""))
        if s["P_pos_final_max"] is not None and s["P_pos_final_max"] > 0.15:
            flags.append("WARNING: final P_pos > 0.15 (positional strategy present)")
        if s["competence_0"] is not None and s["competence_final"] is not None \
                and s["competence_final"] <= s["competence_0"]:
            flags.append("WARNING: agree competence did not improve")
        print(f"  {METHOD_LABEL[m]:<12} delta {s['delta_0']:.3f} -> {s['delta_final']:.3f} "
              f"(amplification {s['amplification_final']:+.3f}); competence "
              f"{fmt(s['competence_0'])} -> {fmt(s['competence_final'])}; " + "; ".join(flags))
    if mc:
        if mc["overlap"] is None:
            print("  matched competence: GRPO and SFT competence ranges do not overlap -> "
                  "consider the secondary SFT condition with a tuned LR (label it secondary)")
        else:
            print(f"  matched competence overlap {mc['overlap'][0]:.3f}-{mc['overlap'][1]:.3f} "
                  f"(monotone: {mc['monotone']})")
            for p in mc["points"]:
                print(f"    acc {p['competence']:.3f}: delta GRPO {fmt(p['delta_grpo'])}  "
                      f"SFT {fmt(p['delta_sft'])}  GRPO-SFT {fmt(p['grpo_minus_sft'])}")

    out_dir = os.path.join("plots", d)
    os.makedirs(out_dir, exist_ok=True)
    delta0 = gaps["grpo"][0]["delta"]
    fig_strategy(trajs, os.path.join(out_dir, "strategy_trajectory.png"))
    fig_gap(gaps, "step", "optimizer step", "A/B strategy gap vs training step",
            os.path.join(out_dir, "gap_vs_step.png"), delta0)
    fig_gap(gaps, "competence", "agree accuracy (mean of A and B)",
            "A/B strategy gap at matched competence", os.path.join(out_dir, "gap_vs_competence.png"), delta0)
    fig_gap(gaps, "displacement", "LoRA ΔW displacement from warm start (mean of A and B)",
            "A/B strategy gap vs parameter movement", os.path.join(out_dir, "gap_vs_displacement.png"), delta0)
    fig_order(trajs, os.path.join(out_dir, "order_conditional.png"))
    fig_diagnostics(trajs, logs, os.path.join(out_dir, "diagnostics.png"))

    write_json(os.path.join("results", d, "analysis.json"), {
        "difficulty": d,
        "trajectories": {f"{m}_{s}": {str(k): v for k, v in tr.items()} for (m, s), tr in trajs.items()},
        "gaps": gaps, "summary": summary, "matched_competence": mc,
    })
    print(f"\nwrote plots/{d}/*.png and results/{d}/analysis.json")


if __name__ == "__main__":
    main()
