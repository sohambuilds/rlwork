"""Trajectory analysis: GRPO vs the agree-only SFT control, from the same merged A/B starts.

    uv run python scripts/analyze.py --difficulty L3

Inputs   results/<d>/runs/{grpo_A,grpo_B,sftctl_A,sftctl_B}/step_*.json   (evaluate.py --run-dir)
         optional results/<d>/runs/sftctl_lrmatched_{A,B}                  (SFT control at GRPO's LR)
         runs/<d>/<run>/checkpoint-*/trainer_state.json                    (training logs)
         results/<d>/runs_verified.json (verify_runs.py), results/<d>/manifest.json (frozen data hashes)
Outputs  plots/<d>/*.png, results/<d>/analysis.json (the table view of every plotted number)

Refuses runs that failed verify_runs.py, evaluations on other data files than the frozen ones, and a run with any
scheduled checkpoint not evaluated: every checkpoint is analysed, none is selected.

Strategy readouts on the fixed conflict set:
    primary    m = mean log p(KITE answer) - log p(LAMP answer), teacher-forced (low-noise, continuous; does not
               depend on the model getting the arithmetic right on a sampled answer)
    secondary  S = order-balanced sampled P(KITE | classifiable) (behavioural), always shown with the two
               order-conditional rates r_KF, r_LF and P_pos, so a positional strategy cannot pass as S ~ 0.5
For each readout X:  Delta_X(t) = X_A(t) - X_B(t),  amplification_X(t) = Delta_X(t) - Delta_X(0).

Official step-0 values: the step_0 evaluation of each run, i.e. the merged start reloaded from disk (weights sha256
checked) with the zero fresh LoRA. The step-0 models of GRPO and SFT from the same start are identical; a difference
between their step-0 evaluations is flagged.

PRE-SPECIFIED PRIMARY COMPARISON (README section 8, fixed 2026-12-10 before any main-run trajectory existed):
amplification of the A/B margin gap, GRPO minus SFT control, at matched competence = the mean of the A- and B-start
UNFILTERED agree accuracies at the same step; restricted to the competence range both methods reach; read at the
midpoints of config.MATCHED_ACC_LEVELS equal bins of that range by linear interpolation between adjacent checkpoints
(first crossing if competence is not monotone); statistic = the mean GRPO-minus-SFT difference over the levels.
Secondary: the same for S, and per start (the change of X_A and of X_B since step 0 at matched accuracy of that
start). Step-matched curves (including step 120) and displacement-matched curves are descriptive. Single seed per
run: no significance test. The optional SFT control at GRPO's LR is optimisation-matched and reported separately.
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

from rl_strategy import config  # noqa: E402
from rl_strategy.data import FILTERED_FILE  # noqa: E402
from rl_strategy.metrics import gap_series, matched_difference  # noqa: E402
from rl_strategy.provenance import read_json, write_json  # noqa: E402

EVAL_FILES = ("conflict_eval.jsonl", "agree_eval.jsonl", FILTERED_FILE)  # must be the frozen ones (manifest)

# Reference palette (dataviz skill): categorical slots 1-2, validated light-mode pair.
COLOR = {"A": "#257de0", "B": "#f47230"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DASH = {"grpo": "-", "sftctl": (0, (4, 2)), "sftlr": (0, (1, 1.5))}
MARKER = {"grpo": "o", "sftctl": "o", "sftlr": "^"}
HOLLOW = {"grpo": False, "sftctl": True, "sftlr": True}  # SFT markers open, so the methods differ where points crowd
METHOD_LABEL = {"grpo": "GRPO", "sftctl": "SFT control", "sftlr": "SFT at GRPO's LR"}


def method_style(method, color, markersize=5):
    return dict(color=color, linestyle=DASH[method], marker=MARKER[method], markersize=markersize,
                markeredgecolor=color, markeredgewidth=1.2, markerfacecolor="white" if HOLLOW[method] else color)


METHODS = ("grpo", "sftctl", "sftlr")
RUNS = [(m, s) for m in METHODS for s in ("A", "B")]


def run_name(method, start):
    return f"sftctl_lrmatched_{start}" if method == "sftlr" else f"{method}_{start}"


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
def load_trajectory(difficulty, run, frozen_data, required=EVAL_FILES):
    """{step: readouts}; every evaluation must have read the `required` frozen data files (manifest data hashes),
    and any other data file it recorded must be the frozen one too."""
    out = {}
    for path in glob.glob(os.path.join("results", difficulty, "runs", run, "step_*.json")):
        if not re.fullmatch(r"step_\d+\.json", os.path.basename(path)):
            continue
        s = read_json(path)
        used = s.get("data_sha256") or {}
        stale = [f for f in sorted(set(required) | (set(used) & set(EVAL_FILES)))
                 if used.get(f) != frozen_data.get(f)]
        if stale:
            raise SystemExit(f"{path} was not evaluated on the frozen {stale} (results/{difficulty}/manifest.json); "
                             "re-evaluate it (README sections 7 and 9 give the tasks)")
        t = s["tasks"]
        c, a = t.get("conflict", {}), t.get("agree", {})
        lp, dis = t.get("logprob", {}), t.get("distractor", {})
        out[s["step"]] = {
            "S": c.get("S"), "P_pos": c.get("P_pos"), "r_kf": c.get("r_kite_first"),
            "r_lf": c.get("r_lamp_first"), "first_rate": c.get("first_rate"),
            "parse": c.get("format_parse_rate"), "classifiable": c.get("strategy_classifiable_rate"),
            "acc": a.get("accuracy"), "agree_parse": a.get("format_parse_rate"),
            "margin": lp.get("conflict", {}).get("mean_margin_total"),
            "q": lp.get("conflict", {}).get("mean_q"),
            "agree_lp": lp.get("agree", {}).get("mean_logprob_total"),
            "train_reward": t.get("train_reward", {}).get("mean_reward"),
            "zero_std": t.get("train_reward", {}).get("zero_std_by_group_size", {}).get(str(config.NUM_GENERATIONS)),
            "kl": t.get("drift", {}).get("mean_kl"),
            "disp": (s.get("displacement") or {}).get("effective_fro"),
            "lp_kite": dis.get("mean_lp_kite"), "lp_lamp": dis.get("mean_lp_lamp"),
            "lp_random": dis.get("mean_lp_random"), "distractor_equal_length": dis.get("equal_length_fraction"),
        }
    return dict(sorted(out.items()))


# Strategy readouts: (trajectory key, short name, axis label). The first is primary.
READOUTS = [
    ("margin", "m", "log-prob margin m = log p(KITE) − log p(LAMP)"),
    ("S", "S", "S = order-balanced P(KITE | classifiable)"),
]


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
RATE_PANELS = {"acc", "parse", "classifiable", "P_pos", "train_reward", "log:reward", "log:frac_reward_zero_std"}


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
def fig_strategy(trajs, key, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if key == "S":
        ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=":")
        ax.set_ylim(0, 1)
    else:
        ax.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
    labels = []
    for method, start in RUNS:
        tr = trajs.get((method, start))
        if not tr:
            continue
        xs, ys = series(tr, key)
        ax.plot(xs, ys, **method_style(method, COLOR[start]), path_effects=RING)
        if xs:
            labels.append((xs[-1], ys[-1], f"{start}-start · {METHOD_LABEL[method]}"))
    if key != "S":
        ax.margins(y=0.1)
        ax.autoscale_view()
    place_end_labels(ax, labels)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.78)
    fig.savefig(path)
    plt.close(fig)


def fig_gap(gaps, x_key, xlabel, title, path):
    """Two panels: Δm (primary) and ΔS (secondary) against x_key. ΔS keeps its full [0, 1] (or [-1, 1]) scale, so
    sampling noise in a saturated S is not drawn as a trend."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    present = []
    for ax, (key, short, _) in zip(axes, READOUTS):
        rows_by_method = gaps.get(key, {})
        if "grpo" in rows_by_method:
            delta0 = rows_by_method["grpo"][0]["delta"]
            ax.axhline(delta0, color=AXIS, linewidth=1, linestyle=":")
            ax.annotate("initial gap Δ₀", (1.0, delta0), xytext=(-2, -4), textcoords="offset points",
                        xycoords=("axes fraction", "data"), color=INK2, fontsize=8, ha="right", va="top")
        labels, lowest = [], 0.0
        for method, rows in rows_by_method.items():
            pts = [(r[x_key], r["delta"], r["step"]) for r in rows if r.get(x_key) is not None]
            if not pts:
                continue
            xs, ys, steps = zip(*pts)
            ax.plot(xs, ys, **method_style(method, INK, markersize=4.5), path_effects=RING)
            labels.append((xs[-1], ys[-1], METHOD_LABEL[method] + ("" if x_key == "step" else f" (t={steps[-1]})")))
            lowest = min(lowest, *ys)
            if method not in present:
                present.append(method)
        ax.margins(x=0.04)
        if key == "S":
            ax.set_ylim(-1.05 if lowest < 0 else -0.05, 1.05)
        else:
            ax.margins(y=0.12)
            ax.autoscale_view()
        place_end_labels(ax, labels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"Δ{short} = {short}_A − {short}_B")
        ax.set_title(("primary: " if key == READOUTS[0][0] else "secondary: ") + f"Δ{short}", loc="left")
    handles = [plt.Line2D([], [], **method_style(m, INK, markersize=4.5), label=METHOD_LABEL[m]) for m in present]
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), labelcolor=INK2, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.86, bottom=0.14, top=0.83, wspace=0.42)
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
        ("acc", "agree accuracy, unfiltered eval set"),
        ("train_reward", "reward on the filtered train set"),
        ("parse", "conflict format parse rate"),
        ("classifiable", "conflict classifiable rate"),
        ("P_pos", "P_pos = |r_KF − r_LF|"),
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
                    ax.plot(xs, ys, **method_style(method, COLOR[start], markersize=3), path_effects=RING)
            if key == "margin":
                ax.axhline(0.0, color=AXIS, linewidth=1)
        if key in RATE_PANELS:
            ax.set_ylim(0, 1)
        ax.set_xlabel("step")
    handles = [
        plt.Line2D([], [], color=COLOR["A"], label="A-start"),
        plt.Line2D([], [], color=COLOR["B"], label="B-start"),
    ] + [plt.Line2D([], [], **method_style(m, INK, markersize=3), label=METHOD_LABEL[m])
         for m in METHODS if any(method == m for method, _ in trajs)]
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), bbox_to_anchor=(0.01, 1.0), labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def gap_rows(ta, tb, key):
    """Delta / amplification of one readout (key) between the A- and B-start runs, with covariates."""
    va = {t: v[key] for t, v in ta.items()}
    vb = {t: v[key] for t, v in tb.items()}
    rows = gap_series(va, vb)
    for r in rows:
        t = r["step"]
        r["A"], r["B"] = r.pop("S_A"), r.pop("S_B")
        accs = [ta[t]["acc"], tb[t]["acc"]]
        disps = [ta[t]["disp"], tb[t]["disp"]]
        r["acc_A"], r["acc_B"] = accs
        r["competence"] = sum(accs) / 2 if None not in accs else None
        r["displacement"] = sum(disps) / 2 if None not in disps else None
        r["train_reward_A"], r["train_reward_B"] = ta[t]["train_reward"], tb[t]["train_reward"]
        r["P_pos_A"], r["P_pos_B"] = ta[t]["P_pos"], tb[t]["P_pos"]
    return rows


def _path(points):
    pts = [(x, y) for x, y in points if x is not None and y is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def _relabel(res, other):
    """metrics.matched_difference output with GRPO / SFT names."""
    if res is None:
        return None
    return {"overlap": res["overlap"], "monotone": {"grpo": res["monotone"][0], other: res["monotone"][1]},
            "levels": [{"competence": lv["x"], "change_grpo": lv["a"], "change_sft": lv["b"],
                        "grpo_minus_sft": lv["difference"]} for lv in res["levels"]],
            "mean_grpo_minus_sft": res["mean_difference"]}


def matched_competence(gaps, other="sftctl"):
    """The pre-specified comparison (module docstring): amplification of the A/B gap, GRPO vs `other`, at matched
    competence. Decisive for other = sftctl."""
    if not {"grpo", other} <= set(gaps):
        return None
    paths = [_path((r["competence"], r["amplification"]) for r in gaps[m]) for m in ("grpo", other)]
    return _relabel(matched_difference(*paths, config.MATCHED_ACC_LEVELS), other)


def per_start_matched(trajs, key, other="sftctl"):
    """Secondary: for each start, the change of the readout since step 0, GRPO vs `other`, at matched agree accuracy
    of that start."""
    out = {}
    for start in ("A", "B"):
        g, o = trajs.get(("grpo", start)), trajs.get((other, start))
        if not g or not o or g[0][key] is None or o[0][key] is None:
            continue
        paths = [_path((v["acc"], None if v[key] is None else v[key] - tr[0][key]) for v in tr.values())
                 for tr in (g, o)]
        out[start] = _relabel(matched_difference(*paths, config.MATCHED_ACC_LEVELS), other)
    return out


STEP0_KEYS = (("S", "S"), ("P_pos", "P_pos"), ("r_kf", "r_KF"), ("r_lf", "r_LF"), ("margin", "m"),
              ("acc", "agree_acc"), ("agree_parse", "agree_parse"), ("parse", "conflict_parse"),
              ("train_reward", "train_reward"), ("zero_std", "zero_std@8"))


def step0_values(trajs):
    """The official step-0 values per start (from GRPO's step_0) and any run whose step 0 differs from them."""
    values, differ = {}, []
    for start in ("A", "B"):
        ref = trajs[("grpo", start)][0]
        values[start] = {name: ref.get(key) for key, name in STEP0_KEYS}
        for m in METHODS[1:]:
            tr = trajs.get((m, start))
            if not tr:
                continue
            bad = [name for key, name in STEP0_KEYS
                   if (tr[0].get(key) is None) != (ref.get(key) is None)
                   or (ref.get(key) is not None and abs(tr[0][key] - ref[key]) > 1e-9)]
            if bad:
                differ.append(f"{run_name(m, start)} vs grpo_{start}: {bad}")
    return values, differ


def fmt(x, nd=3):
    return "   -  " if x is None else f"{x:.{nd}f}"


def sgn(x):
    return "   -  " if x is None else f"{x:+.3f}"


def summarize(rows):
    first, last = rows[0], rows[-1]
    pos = [x for x in (last["P_pos_A"], last["P_pos_B"]) if x is not None]
    return {
        "delta_0": first["delta"], "delta_final": last["delta"],
        "amplification_final": last["amplification"], "final_step": last["step"],
        "A_0": first["A"], "B_0": first["B"], "A_final": last["A"], "B_final": last["B"],
        "competence_0": first["competence"], "competence_final": last["competence"],
        "P_pos_final_max": max(pos) if pos else None,
    }


def flags_for(key, s):
    flags = []
    if key == "margin":
        if s["delta_0"]:
            flags.append(f"gap x{s['delta_final'] / s['delta_0']:.2f} of its initial value")
        flags.append("A/B gap " + ("grew" if s["amplification_final"] > 0 else "shrank or held"))
        return flags
    if abs(s["delta_final"]) >= 0.30:
        flags.append("sizeable final separation (|delta_final| >= 0.30)")
    if abs(s["amplification_final"]) >= 0.10:
        flags.append(f"separation {'grew' if s['amplification_final'] > 0 else 'shrank'} during training")
    else:
        flags.append("separation essentially unchanged during training")
    if s["A_final"] > 0.70 and s["B_final"] < 0.30:
        already = s["A_0"] > 0.70 and s["B_0"] < 0.30
        flags.append("split A > 0.70, B < 0.30" + (" (already true at step 0)" if already else ""))
    if s["P_pos_final_max"] is not None and s["P_pos_final_max"] > 0.15:
        flags.append("WARNING: final P_pos > 0.15 (positional strategy present)")
    if s["competence_0"] is not None and s["competence_final"] is not None \
            and s["competence_final"] <= s["competence_0"]:
        flags.append("WARNING: agree competence did not improve")
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", required=True)
    args = parser.parse_args()
    d = args.difficulty

    verified_path = os.path.join("results", d, "runs_verified.json")
    verified = read_json(verified_path) if os.path.exists(verified_path) else {}
    if not verified.get("passed"):
        raise SystemExit(f"{verified_path}: the runs are not verified; run verify_runs.py first (README section 7)")
    manifest_path = os.path.join("results", d, "manifest.json")
    if not os.path.exists(manifest_path):
        raise SystemExit(f"{manifest_path} missing (write_manifest.py, README section 6)")
    frozen_data = read_json(manifest_path)["data_sha256"]

    trajs = {(m, s): load_trajectory(d, run_name(m, s), frozen_data) for m, s in RUNS}
    trajs = {k: v for k, v in trajs.items() if v}
    logs = {(m, s): load_train_log(d, run_name(m, s)) for m, s in RUNS}
    if ("grpo", "A") not in trajs or ("grpo", "B") not in trajs:
        raise SystemExit("need results/<d>/runs/grpo_A and grpo_B (evaluate.py --run-dir)")
    for (m, s), tr in trajs.items():
        run = run_name(m, s)
        if run not in verified["runs"]:
            raise SystemExit(f"{run} is not among the runs verify_runs.py checked; rerun it")
        expected = verified["runs"][run]["steps"]
        if sorted(tr) != expected:
            raise SystemExit(f"{run}: evaluated steps {sorted(tr)}, scheduled {expected}. Every scheduled checkpoint "
                             "is analysed (none is selected): evaluate the missing ones")
        # The margin is teacher-forced and always defined; S can be undefined later (nothing classifiable).
        if any(v["margin"] is None for v in tr.values()) or tr[0]["S"] is None:
            raise SystemExit(f"{run}: the step-0 S or the log-prob margin is missing; "
                             "evaluate with --tasks conflict agree logprob train_reward drift")

    step0, step0_differ = step0_values(trajs)
    print("Official step-0 values: the merged starts reloaded from disk with the zero fresh LoRA (step_0 of GRPO)")
    print("start " + " ".join(f"{name:>14}" for _, name in STEP0_KEYS))
    for start, vals in step0.items():
        print(f"{start:<5} " + " ".join(f"{fmt(vals[name]):>14}" for _, name in STEP0_KEYS))
    for line in step0_differ:
        print(f"WARNING: step 0 differs between methods from the same start (identical models): {line}")

    gaps = {key: {} for key, _, _ in READOUTS}
    for key, _, _ in READOUTS:
        for m in METHODS:
            if (m, "A") in trajs and (m, "B") in trajs:
                gaps[key][m] = gap_rows(trajs[(m, "A")], trajs[(m, "B")], key)

    for m in METHODS:
        if m not in gaps["margin"]:
            continue
        by_step_s = {r["step"]: r for r in gaps["S"].get(m, [])}
        print(f"\n{METHOD_LABEL[m]}   (m = teacher-forced log-prob margin, primary; S = sampled, secondary)")
        print(f"{'step':>5} {'m_A':>7} {'m_B':>7} {'dm':>7} {'amp_m':>7} {'S_A':>6} {'S_B':>6} {'dS':>7} "
              f"{'amp_S':>7} {'acc_A':>6} {'acc_B':>6} {'trR_A':>6} {'trR_B':>6} {'Ppos_A':>6} {'Ppos_B':>6} "
              f"{'disp':>7}")
        for r in gaps["margin"][m]:
            rs = by_step_s.get(r["step"], {})
            print(f"{r['step']:>5} {fmt(r['A']):>7} {fmt(r['B']):>7} {fmt(r['delta']):>7} "
                  f"{fmt(r['amplification']):>7} {fmt(rs.get('A')):>6} {fmt(rs.get('B')):>6} "
                  f"{fmt(rs.get('delta')):>7} {fmt(rs.get('amplification')):>7} {fmt(r['acc_A']):>6} "
                  f"{fmt(r['acc_B']):>6} {fmt(r['train_reward_A']):>6} {fmt(r['train_reward_B']):>6} "
                  f"{fmt(r['P_pos_A']):>6} {fmt(r['P_pos_B']):>6} {fmt(r['displacement'], 4):>7}")

    summary = {key: {m: summarize(rows) for m, rows in gaps[key].items()} for key, _, _ in READOUTS}
    mc = {key: matched_competence(gaps[key]) for key, _, _ in READOUTS}
    mc_lr = {key: matched_competence(gaps[key], "sftlr") for key, _, _ in READOUTS}
    per_start = {key: per_start_matched(trajs, key) for key, _, _ in READOUTS}

    print(f"\nPRE-SPECIFIED COMPARISON (README section 8): strategy change at matched agree accuracy, read at "
          f"{config.MATCHED_ACC_LEVELS} accuracy levels across the overlap of the two methods; single seed, no test")
    for key, short, _ in READOUTS:
        role = "PRIMARY" if key == READOUTS[0][0] else "secondary"
        for other, c, what in (("sftctl", mc[key], "decisive"), ("sftlr", mc_lr[key], "optimisation-matched")):
            if c is None:
                continue
            vs = f"{role} delta{short} amplification, GRPO vs {METHOD_LABEL[other]} ({what})"
            if c["overlap"] is None:
                print(f"  {vs}: the agree-accuracy ranges do not overlap, so there is no matched comparison; "
                      "only the descriptive step and displacement views remain")
                continue
            print(f"  {vs}: mean GRPO-SFT {sgn(c['mean_grpo_minus_sft'])} over accuracy "
                  f"{c['overlap'][0]:.3f}-{c['overlap'][1]:.3f} (monotone: {c['monotone']})")
            for lv in c["levels"]:
                print(f"      acc {lv['competence']:.3f}: GRPO {sgn(lv['change_grpo'])}  SFT {sgn(lv['change_sft'])}"
                      f"  GRPO-SFT {sgn(lv['grpo_minus_sft'])}")
    print("  secondary, per start: change since step 0 at matched agree accuracy of that start, mean GRPO-SFT")
    for key, short, _ in READOUTS:
        for start, c in per_start[key].items():
            span = ("no overlap" if c["overlap"] is None
                    else f"{sgn(c['mean_grpo_minus_sft'])} over accuracy {c['overlap'][0]:.3f}-{c['overlap'][1]:.3f}")
            print(f"    {short}_{start}: {span}")

    print("\nStep-matched view (descriptive; step 120 is not the headline)")
    for key, short, _ in READOUTS:
        print(f"  {'primary' if key == READOUTS[0][0] else 'secondary'} readout: delta{short} = {short}_A - {short}_B")
        for m, s in summary[key].items():
            print(f"    {METHOD_LABEL[m]:<12} delta{short} {s['delta_0']:+.3f} -> {s['delta_final']:+.3f} "
                  f"(amplification {s['amplification_final']:+.3f}); agree accuracy "
                  f"{fmt(s['competence_0'])} -> {fmt(s['competence_final'])}; " + "; ".join(flags_for(key, s)))

    out_dir = os.path.join("plots", d)
    os.makedirs(out_dir, exist_ok=True)
    fig_strategy(trajs, "margin", READOUTS[0][2] + "  [nats]",
                 "Primary: teacher-forced strategy preference on the conflict set",
                 os.path.join(out_dir, "margin_trajectory.png"))
    fig_strategy(trajs, "S", READOUTS[1][2],
                 "Secondary: sampled strategy on the conflict set (classifiable answers only)",
                 os.path.join(out_dir, "strategy_trajectory.png"))
    fig_gap(gaps, "step", "optimizer step", "A/B strategy gap vs training step",
            os.path.join(out_dir, "gap_vs_step.png"))
    fig_gap(gaps, "competence", "agree accuracy, unfiltered set (mean of A and B)",
            "A/B strategy gap at matched competence (decisive GRPO vs SFT comparison)",
            os.path.join(out_dir, "gap_vs_competence.png"))
    fig_gap(gaps, "displacement", "LoRA ΔW displacement from the start (mean of A and B)",
            "A/B strategy gap vs parameter movement", os.path.join(out_dir, "gap_vs_displacement.png"))
    fig_order(trajs, os.path.join(out_dir, "order_conditional.png"))
    fig_diagnostics(trajs, logs, os.path.join(out_dir, "diagnostics.png"))

    write_json(os.path.join("results", d, "analysis.json"), {
        "difficulty": d,
        "primary_readout": READOUTS[0][0],
        "trajectories": {f"{m}_{s}": {str(k): v for k, v in tr.items()} for (m, s), tr in trajs.items()},
        "step0": step0, "step0_differ": step0_differ,
        "prespecified": {"matched_acc_levels": config.MATCHED_ACC_LEVELS, "primary": "margin gap amplification, "
                         "GRPO minus SFT control, mean over matched competence levels"},
        "matched_competence": mc, "matched_competence_per_start": per_start,
        "matched_competence_lr_matched": mc_lr, "gaps": gaps, "summary": summary,
    })
    print(f"\nwrote plots/{d}/*.png and results/{d}/analysis.json")


if __name__ == "__main__":
    main()
