"""Phase 1 back-test (advisor, 2026-12-12): the transfer law written by p1_analyze.py, completely unchanged, applied
to Experiment 0's own starts. For every run: predicted vs actual late-window (40-120) movement of the decision-token
margin

    m = log p(preferred digit) - log p(alternative digit)   at the first digit where y_K and y_L differ.

Read-only: no refit, no change to bins or model form. The prediction is p1.predict_margins on the step-0 log-probs,
exactly as Phase 3 would have used it, under the pooled law and under the run's own start's law. Reads
results/P1/transfer.json + transfer_draws.npz and the p1_extract outputs; writes only results/P1/backtest.json.
CPU, after p1_analyze.py:

    uv run python scripts/p1_backtest.py
"""

import argparse
import os

import numpy as np

from rl_strategy import p1
from rl_strategy.data import read_jsonl
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json

CONFLICT = os.path.join("data", p1.EXP0_DIFFICULTY, "conflict_eval.jsonl")
OUT = os.path.join(p1.OUT_DIR, "backtest.json")


def decision_logps(run: str, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """[T, P] log p of the preferred and of the alternative digit at the decision token, at every checkpoint."""
    base = os.path.join(p1.OUT_DIR, "runs", run)
    v_ids = read_json(os.path.join(base, "step_0.json"))["v_ids"]
    pref, alt = [], []
    for t in p1.CHECKPOINTS:
        with np.load(os.path.join(base, f"step_{t}.npz")) as z:
            lk, ll = p1.decision_token_logps({"kl_ids": z["kl_ids"], "kl_v": z["kl_v"]}, rows, v_ids)
        pref.append(lk if p1.run_side(run) == "A" else ll)
        alt.append(ll if p1.run_side(run) == "A" else lk)
    return np.asarray(pref), np.asarray(alt)


def ci(draws) -> dict:
    return {"point": float(draws[0]), "ci95": p1.interval(draws)}


def minus(entry: dict, by: float) -> dict:
    return {"point": entry["point"] - by, "ci95": [v - by for v in entry["ci95"]]}


def main():
    argparse.ArgumentParser(description="Back-test of the frozen Phase 1 transfer law on Experiment 0").parse_args()
    rows = read_jsonl(CONFLICT)
    W = p1.bootstrap_weights(len(rows))
    laws = {(m, s): p1.load_law(m, s, allow_unfrozen=True) for m in ("GRPO", "SFT") for s in ("pooled", *p1.SIDES)}
    results, moved_draws = {}, {}
    for run in p1.RUNS:
        method, side = ("GRPO" if run.startswith("grpo") else "SFT"), p1.run_side(run)
        pref, alt = decision_logps(run, rows)
        m = pref - alt                                    # [T, P]
        m0, late = m[0], p1.late_window(m.T)              # [P], [P]
        moved_draws[run] = (W @ (late - m0)) / W.sum(1)
        entry = {"method": method, "start": side, "m0_mean": float(m0.mean()),
                 "l0_preferred_mean": float(pref[0].mean()), "l0_alternative_mean": float(alt[0].mean()),
                 "actual": {"late_margin": ci((W @ late) / W.sum(1)), "movement": ci(moved_draws[run]),
                            "trajectory": m.mean(1).tolist()},
                 "predicted": {}}
        for scope in ("pooled", side):
            law = laws[(method, scope)]
            pred = p1.predict_margins(law, pref[0], alt[0])
            pw = law["piecewise"][0][:, None, :]          # point estimate [T, 1, K]
            entry["predicted"]["pooled" if scope == "pooled" else "own_start"] = {
                "linear_movement": minus(pred["linear"]["all"], float(m0.mean())),
                "piecewise_movement": minus(pred["piecewise"]["all"], float(m0.mean())),
                "support_label": pred["support_label"], "supported_fraction": pred["supported_fraction"],
                "model_dependence_d": pred["model_dependence_d"],
                "linear_trajectory": ((1 + law["beta"][0]) * m0.mean()).tolist(),
                "piecewise_trajectory": (m0 + p1.piecewise_value(pw, pref[0])
                                         - p1.piecewise_value(pw, alt[0])).mean(1).tolist()}
        results[run] = entry
    for side in p1.SIDES:  # the five GRPO seeds share the start, so they share m0 and the prediction
        seeds = [p1.seed_run(side, s) for s in range(1, p1.N_SEEDS + 1)]
        results[f"grpo_{side}_seed_mean"] = {"actual_movement": ci(np.mean([moved_draws[r] for r in seeds], axis=0)),
                                             "predicted": results[seeds[0]]["predicted"]}

    tr = p1.TRANSFER_PATH
    write_json(OUT, {"created": now_iso(), "git": git_state(), "steps": list(p1.CHECKPOINTS), "late": list(p1.LATE),
                     "transfer_sha256": sha256_file(tr), "draws_sha256": read_json(tr)["draws_sha256"],
                     "runs": results})

    print("Decision-token margin m = log p(preferred) - log p(alternative); movement = late-window (40-120) m - m0.")
    print("Prediction: the frozen law, unchanged (p1.predict_margins). Points; 95% intervals in backtest.json.\n")
    print(f"{'run':20s} {'m0':>6s} {'actual':>22s}   {'linear':>7s} {'piecewise':>9s}   {'linear':>7s} "
          f"{'piecewise':>9s}   {'actual/linear':>13s}  support")
    print(f"{'':20s} {'':6s} {'movement [95%]':>22s}   {'pooled law':>17s}   {'own-start law':>17s}")
    for run, e in results.items():
        if run.endswith("seed_mean"):
            a, m0 = e["actual_movement"], results[p1.seed_run(run.split("_")[1], 1)]["m0_mean"]
        else:
            a, m0 = e["actual"]["movement"], e["m0_mean"]
        po, own = e["predicted"]["pooled"], e["predicted"]["own_start"]
        lin = po["linear_movement"]["point"]
        ratio = f"{a['point'] / lin:13.1f}" if abs(lin) > 1e-6 else f"{'-':>13s}"
        print(f"{run:20s} {m0:+6.2f} {a['point']:+7.2f} [{a['ci95'][0]:+.2f}, {a['ci95'][1]:+.2f}]   "
              f"{lin:+7.2f} {po['piecewise_movement']['point']:+9.2f}   {own['linear_movement']['point']:+7.2f} "
              f"{own['piecewise_movement']['point']:+9.2f}   {ratio}  {po['support_label']} "
              f"({po['supported_fraction']:.0%} of prompts)")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
