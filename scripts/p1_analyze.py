"""Phase 1 analysis (docs/P1_spec.md): response curves, the alternative's residual, the transport check, the frozen
transfer law for Phase 3, and the descriptive training-signal tables. CPU only; run from the repo root after
p1_extract.py and p1_errors.py:

    uv run python scripts/p1_analyze.py

Refuses to run unless every run x checkpoint of the spec was extracted under this spec (same sha256), from adapters
whose hashes match the Experiment 0 freeze manifest, and the extracted KITE / LAMP log-probs reproduce Experiment 0's
own `logprob` records. Writes results/P1/response.json, results/P1/transfer.json + transfer_draws.npz and
results/P1/b1_prompts.jsonl.
"""

import argparse
import collections
import glob
import json
import os

import numpy as np

from rl_strategy import config, p1
from rl_strategy.data import FILTERED_FILE, read_jsonl, write_jsonl
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json
from rl_strategy.runlogs import reward_groups

CONFLICT = os.path.join("data", p1.EXP0_DIFFICULTY, "conflict_eval.jsonl")
REPRO_TOLERANCE = 0.05  # nats, |mean log p difference| vs Experiment 0's records (as decompose.CONSISTENCY_TOL)
T = len(p1.CHECKPOINTS)


# ----------------------------------------------------------------------------------------------------------------
# Loading and input checks
# ----------------------------------------------------------------------------------------------------------------
def load_run(run: str, out_dir: str = p1.OUT_DIR) -> tuple[dict, dict]:
    arrays, metas = {}, {}
    for t in p1.CHECKPOINTS:
        base = os.path.join(out_dir, "runs", run, f"step_{t}")
        if not os.path.exists(base + ".json"):
            raise SystemExit(f"{base}.json missing: run p1_extract.py for every run and checkpoint first")
        metas[t] = read_json(base + ".json")
        with np.load(base + ".npz") as z:
            arrays[t] = {k: z[k] for k in z.files}
    return arrays, metas


def check_inputs(metas: dict, spec_sha: str, manifest: dict | None) -> list[str]:
    """Problems with the extracted inputs (empty = fine)."""
    problems = []
    cand = {m["candidates_sha256"] for ms in metas.values() for m in ms.values()}
    if len(cand) != 1:
        problems.append(f"candidate sets differ between steps: {sorted(cand)}")
    for run, ms in metas.items():
        for t, m in ms.items():
            if m.get("spec_sha256") != spec_sha:
                problems.append(f"{run} step {t}: extracted under another spec version")
            if manifest is not None:
                key = os.path.normpath(os.path.join(m["adapter"], "adapter_model.safetensors")).replace("\\", "/")
                rec = manifest["files"].get(key)
                if rec is None or rec["sha256"] != m["adapter_sha256"]:
                    problems.append(f"{run} step {t}: adapter {key} not in the freeze manifest or changed")
    return problems


def exp0_reproduction(run: str, arrays: dict, rows: list[dict]) -> dict:
    """{step: {"max_mean_diff": max over KITE / LAMP of |mean P1 log p - mean Experiment 0 log p|, "median_abs_diff":
    median per-prompt |difference|}}, or None where the step's records are missing or do not cover every prompt.
    The checked statistic is the one decompose.py used against its own re-scoring (CONSISTENCY_TOL there); per-prompt
    differences do not cancel bf16 batch-shape noise and are reported only."""
    out = {}
    for t, arr in arrays.items():
        path = os.path.join(p1.EXP0_RESULTS_DIR, "runs", run, f"step_{t}.records.jsonl")
        if not os.path.exists(path):
            out[t] = None
            continue
        with open(path, encoding="utf-8") as f:
            recs = {r["id"]: r for r in map(json.loads, f) if r.get("task") == "logprob_conflict"}
        if any(r["id"] not in recs for r in rows):
            out[t] = None
            continue
        lk, ll = np.nansum(arr["kl_tok"][:, 0], 1), np.nansum(arr["kl_tok"][:, 1], 1)
        dk = lk - np.asarray([recs[r["id"]]["lp_kite"] for r in rows])
        dl = ll - np.asarray([recs[r["id"]]["lp_lamp"] for r in rows])
        out[t] = {"max_mean_diff": float(max(abs(dk.mean()), abs(dl.mean()))),
                  "median_abs_diff": float(np.median(np.abs(np.concatenate([dk, dl]))))}
    return out


# ----------------------------------------------------------------------------------------------------------------
# P1-A: decision-point items
# ----------------------------------------------------------------------------------------------------------------
def path_of(side: str) -> int:
    return 0 if side == "A" else 1


def preferred_alt(row: dict, side: str) -> tuple[int, int]:
    return (row["answer_kite"], row["answer_lamp"]) if side == "A" else (row["answer_lamp"], row["answer_kite"])


def decision_structure(arr0: dict, rows: list[dict], side: str, v_ids: list[int]) -> dict:
    """Items of P1-A along y*: prompt, context, position in the completion, token (index into V), group, is_alt."""
    path = path_of(side)
    cols = collections.defaultdict(list)
    for x, row in enumerate(rows):
        ids = arr0["kl_ids"][x, path]
        n_prefix, n_dig = p1.answer_layout(ids[ids >= 0], v_ids)
        ystar, yalt = preferred_alt(row, side)
        digits = [int(c) for c in str(ystar)]
        if len(digits) != n_dig:
            raise SystemExit(f"prompt {row['id']}: tokenised digits do not match {ystar}")
        j_alt = p1.decision_position(ystar, yalt)
        alt_tok = int(str(yalt)[j_alt])
        for k in range(n_dig + 1):
            pref = digits[k] if k < n_dig else p1.CLOSE
            for v in range(len(p1.V_TOKENS)):
                if v == pref:
                    continue
                alt = k == j_alt and v == alt_tok
                cols["x"].append(x)
                cols["ctx"].append(x * 32 + k)
                cols["pos"].append(n_prefix + k)
                cols["v"].append(v)
                cols["alt"].append(alt)
                cols["group"].append("alternative" if alt else p1.decision_group(k, n_dig, v, pref))
    return {k: np.asarray(v) for k, v in cols.items()} | {"path": path}


def decision_lp(arr: dict, s: dict) -> np.ndarray:
    return arr["kl_v"][s["x"], s["path"], s["pos"], s["v"]].astype(float)


# ----------------------------------------------------------------------------------------------------------------
# P1-A2: full-sequence candidates
# ----------------------------------------------------------------------------------------------------------------
POS_LABELS = ("1", "2", "c")  # divergence-position dummies (first digit "0" is the reference)


def candidate_structure(arr0: dict, rows: list[dict], side: str, v_ids: list[int]) -> dict:
    """Per candidate: prompt, category, group, divergence index / label vs y*, digit-count flag; plus the alternative
    answer y' of every prompt (from the KITE/LAMP arrays)."""
    path = path_of(side)
    cols = collections.defaultdict(list)
    layouts = []
    for x, row in enumerate(rows):
        ids = arr0["kl_ids"][x, path]
        layouts.append((ids[ids >= 0], *p1.answer_layout(ids[ids >= 0], v_ids)))
    for i, (x, value) in enumerate(zip(arr0["cand_prompt"], arr0["cand_value"])):
        x, value = int(x), int(value)
        cat = p1.categorize(value, rows[x], side)
        if cat == 1:
            raise SystemExit(f"candidate {value} of prompt {rows[x]['id']} is the alternative answer")
        ref, n_prefix, n_dig = layouts[x]
        ids = arr0["cand_ids"][i]
        ids = ids[ids >= 0]
        m = min(len(ids), len(ref))
        idx = next((q for q in range(m) if ids[q] != ref[q]), None)
        if idx is None or idx < n_prefix:
            raise SystemExit(f"candidate {value} of prompt {rows[x]['id']}: no divergence after the answer prefix")
        j = idx - n_prefix
        cols["x"].append(x)
        cols["i"].append(i)
        cols["cat"].append(cat)
        cols["group"].append(p1.GROUP_OF[cat])
        cols["idx"].append(idx)
        cols["ntok"].append(len(ids))
        cols["label"].append("c" if j == n_dig else str(j))
        cols["lenflag"].append(len(str(value)) != n_dig)
    alt = collections.defaultdict(list)
    for x, row in enumerate(rows):
        ystar, yalt = preferred_alt(row, side)
        ref, n_prefix, n_dig = layouts[x]
        j = p1.decision_position(ystar, yalt)
        alt["idx"].append(n_prefix + j)
        alt["label"].append(str(j))
        ids = arr0["kl_ids"][x, 1 - path]
        alt["ntok"].append(int((ids >= 0).sum()))
    return ({k: np.asarray(v) for k, v in cols.items()} | {"path": path},
            {k: np.asarray(v) for k, v in alt.items()})


def pdc(tok: np.ndarray, idx: np.ndarray, ntok: np.ndarray) -> np.ndarray:
    """[n, 3]: prefix (before idx), divergence (at idx), continuation (after idx) sums of per-token log p."""
    n, L = tok.shape
    pos = np.arange(L)[None, :]
    t = np.nan_to_num(tok.astype(float))
    before = (pos < idx[:, None]).astype(float)
    at = (pos == idx[:, None]).astype(float)
    after = ((pos > idx[:, None]) & (pos < ntok[:, None])).astype(float)
    return np.stack([(t * before).sum(1), (t * at).sum(1), (t * after).sum(1)], 1)


def a2_columns(l0, label, lenflag, groups=None) -> np.ndarray:
    cols = [np.asarray(l0, float)] if groups is None else list(p1.group_columns(l0, groups, p1.CANDIDATE_GROUPS).T)
    cols += [(np.asarray(label) == p).astype(float) for p in POS_LABELS]
    cols.append(np.asarray(lenflag, float))
    return np.stack(cols, 1)


def usable_columns(X: np.ndarray, fe: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Columns that vary within some FE group among the fit items (others are absorbed or absent)."""
    keep = []
    for j in range(X.shape[1]):
        col, g = X[fit, j], fe[fit]
        _, inv = np.unique(g, return_inverse=True)
        means = np.bincount(inv, col) / np.bincount(inv)
        keep.append(np.abs(col - means[inv]).max(initial=0.0) > 1e-12)
    return np.asarray(keep)


# ----------------------------------------------------------------------------------------------------------------
# Per-run fits over all checkpoints
# ----------------------------------------------------------------------------------------------------------------
def fit_run_decision(arrays: dict, s: dict, n_prompts: int, W: np.ndarray) -> dict:
    """Every P1-A statistic of one run: [D, T] draws (piecewise / group laws: [D, T, k])."""
    l0 = decision_lp(arrays[0], s)
    ordinary = ~s["alt"]
    out = collections.defaultdict(list)
    ranges = {"main": p1.FIT_RANGE, **p1.SENSITIVITY_RANGES}
    main_fit = ordinary & (l0 >= p1.FIT_RANGE[0]) & (l0 <= p1.FIT_RANGE[1])
    X_pw = p1.piecewise_columns(l0)
    keep_pw = usable_columns(X_pw, s["ctx"], main_fit)  # a knot with no items beyond it: that hinge is dropped
    X_g = p1.group_columns(l0, s["group"], p1.DECISION_GROUPS)
    keep_g = usable_columns(X_g, s["ctx"], main_fit)
    n_groups = len(p1.DECISION_GROUPS)
    for t in p1.CHECKPOINTS:
        dl = decision_lp(arrays[t], s) - l0
        for name, (lo, hi) in ranges.items():
            inr = (l0 >= lo) & (l0 <= hi)
            fit = ordinary & inr
            f = p1.FEFit(dl, l0, s["ctx"], s["x"], fit, n_prompts)
            th = f.theta(W)
            r, g = f.evaluate(f.target(s["alt"] & inr), th, W)
            out[f"{name}_beta"].append(th[:, 0])
            out[f"{name}_R"].append(r)
            out[f"{name}_G"].append(g)
            if name == "main":
                for grp in p1.DECISION_GROUPS:
                    rg, gg = f.evaluate(f.target(fit & (s["group"] == grp)), th, W)
                    out[f"group_R_{grp}"].append(rg)
                    out[f"group_G_{grp}"].append(gg)
                pw = np.zeros((W.shape[0], X_pw.shape[1]))
                pw[:, keep_pw] = p1.FEFit(dl, X_pw[:, keep_pw], s["ctx"], s["x"], fit, n_prompts).theta(W)
                out["piecewise"].append(pw)
                th_g = p1.FEFit(dl, X_g[:, keep_g], s["ctx"], s["x"], fit, n_prompts).theta(W)
                slopes = np.full((W.shape[0], n_groups), np.nan)
                slopes[:, keep_g[:n_groups]] = th_g[:, :keep_g[:n_groups].sum()]
                out["group_slopes"].append(slopes)
        out["n_alt_in_range"].append(int((s["alt"] & (l0 >= p1.FIT_RANGE[0])).sum()))
    res = {k: np.stack(v, axis=1) for k, v in out.items() if k != "n_alt_in_range"}
    res["n_alt_in_range"] = out["n_alt_in_range"][0]
    res["n_alt"] = int(s["alt"].sum())
    res["l0_ordinary"] = l0[ordinary]
    res["l0_alt"] = l0[s["alt"]]
    return res


def fit_run_candidates(arrays: dict, c: dict, alt: dict, n_prompts: int, W: np.ndarray) -> dict:
    """Every P1-A2 statistic of one run: [D, T] draws."""
    path = c["path"]
    alt_path = 1 - path
    a0 = arrays[0]
    l0_c = np.nansum(a0["cand_tok"][c["i"]].astype(float), 1)
    l0_a = np.nansum(a0["kl_tok"][:, alt_path].astype(float), 1)
    pdc0_c = pdc(a0["cand_tok"][c["i"]], c["idx"], c["ntok"])
    pdc0_a = pdc(a0["kl_tok"][:, alt_path], alt["idx"], alt["ntok"])
    n_c = len(l0_c)
    xs = np.concatenate([c["x"], np.arange(n_prompts)])
    label = np.concatenate([c["label"], alt["label"]])
    lenflag = np.concatenate([c["lenflag"], np.zeros(n_prompts, bool)])
    groups = np.concatenate([c["group"], np.full(n_prompts, "alternative")])
    l0 = np.concatenate([l0_c, l0_a])
    is_alt = np.arange(n_c + n_prompts) >= n_c
    fit = ~is_alt & (l0 >= p1.FULLSEQ_FLOOR)
    X = a2_columns(l0, label, lenflag)
    keep = usable_columns(X, xs, fit)
    if not keep[0]:
        raise SystemExit("P1-A2: the l0 column does not vary")
    Xg = a2_columns(l0, label, lenflag, groups)
    keep_g = usable_columns(Xg, xs, fit)
    same_j = np.zeros(n_c, bool)
    same_j[:] = c["label"] == alt["label"][c["x"]]
    out = collections.defaultdict(list)
    for t in p1.CHECKPOINTS:
        at = arrays[t]
        lt = np.concatenate([np.nansum(at["cand_tok"][c["i"]].astype(float), 1),
                             np.nansum(at["kl_tok"][:, alt_path].astype(float), 1)])
        dl = lt - l0
        f = p1.FEFit(dl, X[:, keep], xs, xs, fit, n_prompts)
        th = f.theta(W)
        r, g = f.evaluate(f.target(is_alt & (l0 >= p1.FULLSEQ_FLOOR)), th, W)
        out["beta"].append(th[:, 0])
        out["R"].append(r)
        out["G"].append(g)
        for grp in p1.CANDIDATE_GROUPS:
            rg, gg = f.evaluate(f.target(fit & (groups == grp)), th, W)
            out[f"group_R_{grp}"].append(rg)
            out[f"group_G_{grp}"].append(gg)
        fg = p1.FEFit(dl, Xg[:, keep_g], xs, xs, fit, n_prompts)
        slopes = np.full((W.shape[0], len(p1.CANDIDATE_GROUPS)), np.nan)
        kept_slopes = keep_g[:len(p1.CANDIDATE_GROUPS)]
        slopes[:, kept_slopes] = fg.theta(W)[:, :kept_slopes.sum()]
        out["group_slopes"].append(slopes)
        # prefix / divergence / continuation changes: the alternative vs ordinary candidates diverging at its position
        d_alt = pdc(at["kl_tok"][:, alt_path], alt["idx"], alt["ntok"]) - pdc0_a  # [P, 3]
        d_c = pdc(at["cand_tok"][c["i"]], c["idx"], c["ntok"]) - pdc0_c
        sel = same_j & fit[:n_c]
        cnt = np.bincount(c["x"][sel], minlength=n_prompts)
        mean_c = np.stack([np.bincount(c["x"][sel], d_c[sel, q], minlength=n_prompts) for q in range(3)], 1)
        has = cnt > 0
        mean_c[has] /= cnt[has, None]
        Wh = W * has[None, :]
        out["pdc_alt"].append((Wh @ d_alt) / Wh.sum(1, keepdims=True))
        out["pdc_same_j"].append((Wh @ mean_c) / Wh.sum(1, keepdims=True))
    return {k: np.stack(v, axis=1) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------------------------------------------
def late(x: np.ndarray) -> np.ndarray:
    """Late window along the T axis (axis 1) of a [D, T, ...] array -> [D, ...]."""
    return p1.late_window(np.moveaxis(x, 1, -1))


def ci(draws) -> dict:
    return {"point": float(draws[0]), "ci95": p1.interval(draws)}


def contrasts(fits: dict, key_r: str, key_g: str) -> dict:
    """Within-run and GRPO - SFT readings of one residual statistic, per start and for the A/B mean."""
    out = {}
    per_side = {}
    for side in p1.SIDES:
        sft_r, sft_g = late(fits[p1.sft_run(side)][key_r]), late(fits[p1.sft_run(side)][key_g])
        seeds_r = [late(fits[p1.seed_run(side, s)][key_r]) for s in range(1, p1.N_SEEDS + 1)]
        seeds_g = [late(fits[p1.seed_run(side, s)][key_g]) for s in range(1, p1.N_SEEDS + 1)]
        main_r, main_g = late(fits[p1.main_grpo_run(side)][key_r]), late(fits[p1.main_grpo_run(side)][key_g])
        per_side[side] = dict(sft_r=sft_r, sft_g=sft_g, seeds_r=seeds_r, seeds_g=seeds_g, main_r=main_r,
                              main_g=main_g)
    scopes = {s: per_side[s] for s in p1.SIDES}
    scopes["mean_AB"] = {k: (np.mean([per_side[s][k] for s in p1.SIDES], axis=0) if not k.startswith("seeds")
                             else [np.mean([per_side[s][k][i] for s in p1.SIDES], axis=0)
                                   for i in range(p1.N_SEEDS)])
                         for k in per_side["A"]}
    for scope, v in scopes.items():
        seed_mean_r, seed_mean_g = np.mean(v["seeds_r"], axis=0), np.mean(v["seeds_g"], axis=0)
        d_r = [r - v["sft_r"] for r in v["seeds_r"]]
        d_g = [g - v["sft_g"] for g in v["seeds_g"]]
        out[scope] = {
            "within_sft": p1.equivalence_label(v["sft_r"], float(v["sft_g"][0])) | {"generic": ci(v["sft_g"])},
            "within_grpo_seed_mean": p1.equivalence_label(seed_mean_r, float(seed_mean_g[0]),
                                                          [float(r[0]) for r in v["seeds_r"]])
            | {"generic": ci(seed_mean_g)},
            "within_grpo_main": p1.equivalence_label(v["main_r"], float(v["main_g"][0])) | {"generic": ci(v["main_g"])},
            "grpo_minus_sft_seed_mean": p1.equivalence_label(np.mean(d_r, axis=0), float(np.mean(d_g, axis=0)[0]),
                                                             [float(r[0]) for r in d_r])
            | {"generic": ci(np.mean(d_g, axis=0))},
            "grpo_main_minus_sft": p1.equivalence_label(v["main_r"] - v["sft_r"],
                                                        float((v["main_g"] - v["sft_g"])[0]))
            | {"generic": ci(v["main_g"] - v["sft_g"])},
        }
    return out


def method_law(fits: dict, key: str, method: str, scope: str) -> np.ndarray:
    """GRPO: mean over the 5 seed runs (and both starts when pooled); SFT: the control (mean of starts if pooled)."""
    sides = p1.SIDES if scope == "pooled" else (scope,)
    if method == "GRPO":
        runs = [p1.seed_run(side, s) for side in sides for s in range(1, p1.N_SEEDS + 1)]
    else:
        runs = [p1.sft_run(side) for side in sides]
    return np.mean([fits[r][key] for r in runs], axis=0)


def transport(fits_a: dict, fits_a2: dict) -> dict:
    out = {"decision": {}, "candidates": {}}
    for level, fits, names in (("decision", fits_a, p1.DECISION_GROUPS), ("candidates", fits_a2, p1.CANDIDATE_GROUPS)):
        for method in ("GRPO", "SFT"):
            out[level][method] = {}
            for g in names:
                r = late(method_law(fits, f"group_R_{g}", method, "pooled"))
                gen = late(method_law(fits, f"group_G_{g}", method, "pooled"))
                lab = p1.equivalence_label(r, float(gen[0]))
                out[level][method][g] = lab | {"on_curve": lab["label"] == "ordinary", "generic": ci(gen)}
            slopes = late(method_law(fits, "group_slopes", method, "pooled"))
            out[level][method]["group_slopes_late"] = {g: ci(slopes[:, i]) for i, g in enumerate(names)}
    on = [v["on_curve"] for m in ("GRPO", "SFT") for g, v in out["decision"][m].items() if g in p1.DECISION_GROUPS]
    out["reading"] = "transport supported" if all(on) else "category-dependent"
    return out


def b1_table(rows_filtered: list[dict]) -> dict:
    """Active fraction of GRPO groups by screening difficulty x training stage, per start (seeds pooled, per seed,
    main run). Runs trained before reward logging existed contribute nothing and are listed."""
    counts = {}
    for path in sorted(glob.glob(os.path.join(p1.EXP0_RESULTS_DIR, "screen", "chunk_*.json"))):
        payload = read_json(path)
        strict = payload["results"]["strict"]
        for j, pid in enumerate(payload["survivors"]):
            counts[pid] = {"A": strict["A"]["correct"][j], "B": strict["B"]["correct"][j]}
    edges = p1.B1_DIFFICULTY_EDGES
    n_strict = config.SCREEN_STRICT_SAMPLES
    logs = {run: reward_groups(os.path.join(p1.EXP0_RUNS_DIR, run)) for run in p1.RUNS if not run.startswith("sft")}

    def table(runs, side):
        acc = collections.defaultdict(lambda: [0, 0])
        for run in runs:
            for step, groups in logs[run].items():
                stage = next(f"{a}-{b}" for a, b in p1.B1_STAGES if a <= step <= b)
                for pid, rs in groups.items():
                    if pid not in counts:
                        continue
                    dist = abs(counts[pid][side] / n_strict - 0.5)
                    b = next(f"[{edges[i]:.2f},{edges[i + 1]:.2f})" for i in range(len(edges) - 1)
                             if edges[i] <= dist < edges[i + 1])
                    acc[(stage, b)][0] += len(set(rs)) > 1
                    acc[(stage, b)][1] += 1
        return {f"{s} | {b}": {"active_fraction": a / n if n else None, "groups": n} for (s, b), (a, n) in
                sorted(acc.items())}

    out = {}
    for side in p1.SIDES:
        seeds = [p1.seed_run(side, s) for s in range(1, p1.N_SEEDS + 1)]
        out[side] = {"seeds_pooled": table(seeds, side), "main": table([p1.main_grpo_run(side)], side),
                     "per_seed": {r: table([r], side) for r in seeds}}
    out["screen_counts_found"] = [sum(r["id"] in counts for r in rows_filtered), len(rows_filtered)]
    out["runs_without_reward_logs"] = sorted(run for run, g in logs.items() if not g)
    prompts = [{"run": run, "step": step, "id": pid, "rewards": rs, "active": len(set(rs)) > 1,
                "strict_correct": counts.get(pid)}
               for run, g in logs.items() for step, groups in sorted(g.items()) for pid, rs in groups.items()]
    return out, prompts


def b2_table(out_dir: str = p1.OUT_DIR) -> dict:
    out = {}
    for run in p1.RUNS:
        out[run] = {}
        for t in p1.B2_CHECKPOINTS:
            path = os.path.join(out_dir, "errors", run, f"step_{t}.json")
            if not os.path.exists(path):
                out[run][t] = None
                continue
            recs = read_json(path)["records"]
            entry = {}
            for name, keep in (("all", lambda r: True), ("seen", lambda r: r["trained_at_step"] <= t),
                               ("unseen", lambda r: r["trained_at_step"] > t)):
                c = collections.Counter(lab for r in recs if keep(r) for lab in r["labels"])
                total = sum(c.values())
                entry[name] = {k: v / total for k, v in sorted(c.items())} if total else {}
            out[run][t] = entry
    return out


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------
def fmt(entry: dict) -> str:
    lo, hi = entry["ci95"]
    return f"{entry['point']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=p1.N_BOOT, help="smoke tests only")
    args = parser.parse_args()

    spec_sha = sha256_file(p1.SPEC_PATH)
    rows = read_jsonl(CONFLICT)
    n_prompts = len(rows)
    data, metas = {}, {}
    for run in p1.RUNS:
        data[run], metas[run] = load_run(run)
    manifest = read_json(p1.FREEZE_MANIFEST) if os.path.exists(p1.FREEZE_MANIFEST) else None
    if manifest is None:
        raise SystemExit(f"{p1.FREEZE_MANIFEST} missing: freeze Experiment 0 first (README section 10.0)")
    problems = check_inputs(metas, spec_sha, manifest)
    repro = {run: exp0_reproduction(run, data[run], rows) for run in p1.RUNS}
    worst = max((v["max_mean_diff"] for r in repro.values() for v in r.values() if v is not None), default=None)
    median = max((v["median_abs_diff"] for r in repro.values() for v in r.values() if v is not None), default=None)
    missing_repro = [(r, t) for r, v in repro.items() for t, x in v.items() if x is None]
    if worst is None or worst > REPRO_TOLERANCE or missing_repro:
        problems.append(f"Experiment 0 logprob reproduction: worst |mean difference| {worst} nats "
                        f"(tolerance {REPRO_TOLERANCE}); steps without complete records {missing_repro[:5]}")
    if problems:
        raise SystemExit("refusing to analyse:\n  " + "\n  ".join(problems))
    print(f"inputs OK: {len(p1.RUNS)} runs x {T} checkpoints, freeze manifest matched, Experiment 0 log p reproduced "
          f"(worst |mean difference| {worst:.4f} nats; largest median per-prompt |difference| {median:.4f})")

    v_ids = metas[p1.RUNS[0]][0]["v_ids"]
    W = p1.bootstrap_weights(n_prompts, args.n_boot)
    fits_a, fits_a2, struct = {}, {}, {}
    for side in p1.SIDES:
        a0 = data[p1.main_grpo_run(side)][0]
        struct[side] = (decision_structure(a0, rows, side, v_ids), *candidate_structure(a0, rows, side, v_ids))
    for run in p1.RUNS:
        s, c, alt = struct[p1.run_side(run)]
        fits_a[run] = fit_run_decision(data[run], s, n_prompts, W)
        fits_a2[run] = fit_run_candidates(data[run], c, alt, n_prompts, W)
        print(f"  fitted {run}: late beta {late(fits_a[run]['main_beta'])[0]:+.3f}, "
              f"alternative residual {late(fits_a[run]['main_R'])[0]:+.3f} nats", flush=True)

    # coverage, from the step-0 models (all ordinary decision items)
    counts = {side: p1.bin_counts(fits_a[p1.main_grpo_run(side)]["l0_ordinary"]) for side in p1.SIDES}
    support = np.all([counts[s] >= p1.BIN_MIN_ITEMS for s in p1.SIDES], axis=0)

    response = {"spec_sha256": spec_sha, "git": git_state(), "created": now_iso(), "n_boot": args.n_boot,
                "exp0_reproduction": repro,
                "decision": {"alternative": contrasts(fits_a, "main_R", "main_G"),
                             "sensitivity": {n: contrasts(fits_a, f"{n}_R", f"{n}_G") for n in p1.SENSITIVITY_RANGES},
                             "slopes_late": {run: ci(late(f["main_beta"])) for run, f in fits_a.items()},
                             "alternatives_in_fit_range": {run: [f["n_alt_in_range"], f["n_alt"]]
                                                           for run, f in fits_a.items()}},
                "candidates": {"alternative": contrasts(fits_a2, "R", "G"),
                               "slopes_late": {run: ci(late(f["beta"])) for run, f in fits_a2.items()}},
                "transport": transport(fits_a, fits_a2), "bin_counts": {s: counts[s].tolist() for s in p1.SIDES},
                "support": support.tolist()}
    # beta contrasts and the prefix / divergence / continuation split, GRPO seed mean - SFT, per start
    for side in p1.SIDES:
        sft = fits_a[p1.sft_run(side)]
        seeds = [fits_a[p1.seed_run(side, s)] for s in range(1, p1.N_SEEDS + 1)]
        d_beta = np.mean([late(f["main_beta"]) for f in seeds], axis=0) - late(sft["main_beta"])
        sft2 = fits_a2[p1.sft_run(side)]
        seeds2 = [fits_a2[p1.seed_run(side, s)] for s in range(1, p1.N_SEEDS + 1)]
        split = {}
        for key in ("pdc_alt", "pdc_same_j"):
            d = np.mean([late(f[key]) for f in seeds2], axis=0) - late(sft2[key])  # [D, 3]
            split[key] = {part: ci(d[:, q]) for q, part in enumerate(("prefix", "divergence", "continuation"))}
        response["decision"].setdefault("beta_grpo_minus_sft", {})[side] = ci(d_beta)
        response["candidates"].setdefault("pdc_grpo_minus_sft", {})[side] = split

    # the frozen transfer law
    draws, laws = {}, {}
    for method in ("GRPO", "SFT"):
        laws[method] = {}
        for scope in ("pooled", *p1.SIDES):
            beta = method_law(fits_a, "main_beta", method, scope)
            pw = method_law(fits_a, "piecewise", method, scope)
            gs = method_law(fits_a, "group_slopes", method, scope)
            draws[f"{method}_{scope}_beta"] = beta
            draws[f"{method}_{scope}_piecewise"] = pw
            for i, g in enumerate(p1.DECISION_GROUPS):
                draws[f"{method}_{scope}_group_{g}"] = gs[:, :, i]
            laws[method][scope] = {"beta_point": beta[0].tolist(), "piecewise_point": pw[0].tolist(),
                                   "beta_late": ci(late(beta))}
    os.makedirs(p1.OUT_DIR, exist_ok=True)
    # once the law is frozen (its sha256 committed) it is never rewritten: a re-run writes *.rerun.* beside it
    frozen = p1.FROZEN_TRANSFER_SHA256 is not None
    suffix = ".rerun" if frozen else ""
    draws_path = os.path.join(p1.OUT_DIR, f"transfer_draws{suffix}.npz")
    transfer_path = os.path.join(p1.OUT_DIR, f"transfer{suffix}.json")
    np.savez(draws_path, **draws)
    mech_dep = response["transport"]["reading"] != "transport supported"
    illustration = {}
    for method in ("GRPO", "SFT"):
        law = p1.load_law(method, "pooled", draws_path=draws_path, support=support)
        illustration[method] = {f"{q:.2f}": p1.predict_margins(law, [np.log(q)], [np.log(1 - q)]) for q in p1.TARGETS}
    transfer = {"spec_sha256": spec_sha, "git": git_state(), "created": now_iso(), "steps": list(p1.CHECKPOINTS),
                "knots": list(p1.KNOTS), "late": list(p1.LATE), "support": support.tolist(),
                "bin_counts": {s: counts[s].tolist() for s in p1.SIDES}, "laws": laws,
                "groups": list(p1.DECISION_GROUPS), "transport_reading": response["transport"]["reading"],
                "mechanism_dependent": mech_dep, "draws_file": draws_path, "draws_sha256": sha256_file(draws_path),
                "illustration": illustration}
    write_json(transfer_path, transfer)
    rerun_note = None
    if frozen:
        old = {m: p1.load_law(m)["beta"] for m in ("GRPO", "SFT")}
        rerun_note = max(float(np.nanmax(np.abs(old[m] - draws[f"{m}_pooled_beta"]))) for m in old)
    response["illustration"] = illustration
    write_json(os.path.join(p1.OUT_DIR, "response.json"), response)
    response["b1"], b1_prompts = b1_table(read_jsonl(os.path.join("data", p1.EXP0_DIFFICULTY, FILTERED_FILE)))
    write_jsonl(os.path.join(p1.OUT_DIR, "b1_prompts.jsonl"), b1_prompts)
    response["b2"] = b2_table()
    write_json(os.path.join(p1.OUT_DIR, "response.json"), response)

    # ------------------------------------------------------------------ printed summary
    print("\nP1-A  decision point: the alternative's residual (late 40-120, nats; 95% prompt-bootstrap interval)")
    for scope, v in response["decision"]["alternative"].items():
        for key in ("within_sft", "within_grpo_seed_mean", "grpo_minus_sft_seed_mean"):
            e = v[key]
            print(f"  {scope:7s} {key:26s} {fmt(e)}  tau {e['tau']:.3f}  -> {e['label']}"
                  f"   (generic {e['generic']['point']:+.3f})")
    print("\nP1-A  late slope beta (a = 1 + beta), GRPO seed mean - SFT:")
    for side, e in response["decision"]["beta_grpo_minus_sft"].items():
        print(f"  {side}: {fmt(e)}")
    print("\nP1-A2 full sequence: the alternative's residual")
    for scope, v in response["candidates"]["alternative"].items():
        e = v["grpo_minus_sft_seed_mean"]
        print(f"  {scope:7s} GRPO - SFT {fmt(e)}  tau {e['tau']:.3f}  -> {e['label']}")
    print("\nP1-A2 where GRPO's extra change sits (GRPO seed mean - SFT, late):")
    for side, split in response["candidates"]["pdc_grpo_minus_sft"].items():
        for key, parts in split.items():
            print(f"  {side} {key:10s} " + "  ".join(f"{p} {fmt(e)}" for p, e in parts.items()))
    print(f"\nTransport check: {response['transport']['reading']}")
    for level in ("decision", "candidates"):
        for method in ("GRPO", "SFT"):
            groups = response["transport"][level][method]
            print(f"  {level:10s} {method:4s} " + "  ".join(
                f"{g} {groups[g]['point']:+.3f} ({'on' if groups[g]['on_curve'] else 'OFF'})"
                for g in (p1.DECISION_GROUPS if level == "decision" else p1.CANDIDATE_GROUPS)))
    n_sup = int(support.sum())
    print(f"\nCoverage: {n_sup} of {p1.N_BINS} bins supported (>= {p1.BIN_MIN_ITEMS} ordinary items per start)")
    print("Transfer illustration (late-window decision-token margin; m0 = log q/(1-q)):")
    for method, rows_q in illustration.items():
        for q, pred in rows_q.items():
            print(f"  {method:4s} q={q}  m0 {pred['m0_mean']:+.3f}  linear {fmt(pred['linear']['all'])}  "
                  f"piecewise {fmt(pred['piecewise']['all'])}  {pred['support_label']}"
                  f"{'  MODEL-DEPENDENT' if pred['model_dependent'] else ''}"
                  f"{'  MECHANISM-DEPENDENT' if mech_dep else ''}")
    b1 = response["b1"]
    print(f"\nB1 (descriptive): screening counts found for {b1['screen_counts_found'][0]} of "
          f"{b1['screen_counts_found'][1]} training prompts; runs without reward logs: "
          f"{', '.join(b1['runs_without_reward_logs']) or 'none'}")
    for side in p1.SIDES:
        for cell, v in b1[side]["seeds_pooled"].items():
            print(f"  {side} seeds  {cell:22s} active {v['active_fraction']:.3f}  ({v['groups']} groups)")
    print("B2 (descriptive): correct share of sampled answers and the commonest error class, all 240 prompts")

    def b2_cell(e):
        if not e:
            return "missing"
        errs = {k: v for k, v in e["all"].items() if k != "correct"}
        top = max(errs, key=errs.get) if errs else "-"
        return f"{e['all'].get('correct', 0):.3f} ({top} {errs.get(top, 0):.3f})"

    for run, steps in response["b2"].items():
        print(f"  {run:16s} " + "  ".join(f"t{t} {b2_cell(e)}" for t, e in steps.items()))
    if frozen:
        print(f"\nwrote {p1.OUT_DIR}/response.json and b1_prompts.jsonl. The frozen law is untouched; this run's law "
              f"is in {transfer_path} (largest |beta difference| from the frozen one: {rerun_note:.2e})")
    else:
        print(f"\nwrote {p1.OUT_DIR}/response.json, b1_prompts.jsonl, transfer.json, transfer_draws.npz")
        print(f"transfer.json sha256 {sha256_file(transfer_path)}  -> FROZEN_TRANSFER_SHA256 in src/rl_strategy/p1.py")


if __name__ == "__main__":
    main()
