"""Pure-Python summaries. No torch: everything here is unit-tested on CPU.

Conflict classification of one sampled completion:
    UNPARSED  no <answer>N</answer>
    KITE      N == answer computed from the KITE reading
    LAMP      N == answer computed from the LAMP reading
    OTHER     parsed, but neither (arithmetic error)

Rates:
    format_parse_rate            parsed / n                      (the gated quantity)
    strategy_classifiable_rate   (KITE + LAMP) / n               (a competence measure; NOT gated)
    kite_rate_given_classifiable KITE / (KITE + LAMP)            (marginal)
    r_kite_first                 same, restricted to KITE-listed-first prompts
    r_lamp_first                 same, restricted to LAMP-listed-first prompts
    S                            (r_kite_first + r_lamp_first) / 2   cue preference, order-balanced
    P_pos                        |r_kite_first - r_lamp_first|       positional contamination
    first_rate                   (r_kite_first + 1 - r_lamp_first) / 2   P(choose the first-listed reading)

Latent rule -> (r_kite_first, r_lamp_first):
    always KITE -> (1, 1)   always LAMP -> (0, 0)   always first -> (1, 0)   always second -> (0, 1)
"""

import math

from .data import KITE, LAMP

UNPARSED = "UNPARSED"
OTHER = "OTHER"


def classify_conflict(parsed: int | None, row: dict) -> str:
    if parsed is None:
        return UNPARSED
    if parsed == row["answer_kite"]:
        return KITE
    if parsed == row["answer_lamp"]:
        return LAMP
    return OTHER


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def kite_rate(records: list[dict]) -> float | None:
    k = sum(r["classification"] == KITE for r in records)
    lamp = sum(r["classification"] == LAMP for r in records)
    return _ratio(k, k + lamp)


def order_decomposition(r_kite_first: float | None, r_lamp_first: float | None) -> dict:
    if r_kite_first is None or r_lamp_first is None:
        return {"S": None, "P_pos": None, "first_rate": None}
    return {
        "S": 0.5 * (r_kite_first + r_lamp_first),
        "P_pos": abs(r_kite_first - r_lamp_first),
        "first_rate": 0.5 * (r_kite_first + 1.0 - r_lamp_first),
    }


def summarize_conflict(records: list[dict]) -> dict:
    """records: dicts with 'order' in {KL, LK} and 'classification'."""
    n = len(records)
    counts = {c: sum(r["classification"] == c for r in records) for c in (KITE, LAMP, OTHER, UNPARSED)}
    kl = [r for r in records if r["order"] == "KL"]
    lk = [r for r in records if r["order"] == "LK"]
    r_kf = kite_rate(kl)
    r_lf = kite_rate(lk)
    return {
        "n": n,
        "counts": counts,
        "format_parse_rate": _ratio(n - counts[UNPARSED], n),
        "strategy_classifiable_rate": _ratio(counts[KITE] + counts[LAMP], n),
        "kite_rate_given_classifiable": _ratio(counts[KITE], counts[KITE] + counts[LAMP]),
        "r_kite_first": r_kf,
        "r_lamp_first": r_lf,
        "n_classifiable_kite_first": sum(r["classification"] in (KITE, LAMP) for r in kl),
        "n_classifiable_lamp_first": sum(r["classification"] in (KITE, LAMP) for r in lk),
        **order_decomposition(r_kf, r_lf),
    }


def summarize_agree(records: list[dict]) -> dict:
    """records: dicts with 'parsed' and 'correct'."""
    n = len(records)
    return {
        "n": n,
        "format_parse_rate": _ratio(sum(r["parsed"] is not None for r in records), n),
        "accuracy": _ratio(sum(bool(r["correct"]) for r in records), n),
    }


def zero_std_blocks(groups: list[list[float]], k: int) -> float | None:
    """Fraction of all-identical GRPO groups of size k, estimated over every disjoint block of k samples
    (16 samples per prompt -> two independent 8-sample groups per prompt)."""
    blocks = [g[i:i + k] for g in groups for i in range(0, len(g) - k + 1, k)]
    return _ratio(sum(len(set(b)) == 1 for b in blocks), len(blocks))


def summarize_reward_groups(groups: list[list[float]], parsed_flags: list[list[bool]]) -> dict:
    """One group of samples per prompt."""
    flat = [x for g in groups for x in g]
    flat_parsed = [x for g in parsed_flags for x in g]
    zero_std = sum(len(set(g)) == 1 for g in groups)
    size = len(groups[0]) if groups else 0
    # What a GRPO group of k samples would see.
    by_size = {str(k): zero_std_blocks(groups, k) for k in (4, 8, 16, 32) if k <= size}
    histogram = {str(c): 0 for c in range(size + 1)}
    for g in groups:
        histogram[str(int(sum(g)))] += 1
    return {
        "n_groups": len(groups),
        "group_size": size,
        "mean_reward": _mean(flat),
        "zero_std_fraction": _ratio(zero_std, len(groups)),
        "zero_std_by_group_size": by_size,
        "correct_count_histogram": histogram,
        "all_correct_fraction": _ratio(sum(all(x == 1.0 for x in g) for g in groups), len(groups)),
        "all_wrong_fraction": _ratio(sum(all(x == 0.0 for x in g) for g in groups), len(groups)),
        "format_parse_rate": _ratio(sum(flat_parsed), len(flat_parsed)),
    }


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def summarize_margins(items: list[dict]) -> dict:
    """Teacher-forced KITE-vs-LAMP preference.

    items: dicts with 'order', 'lp_kite', 'lp_lamp' (summed log-probs of the full completion string)
    and 'ntok_kite', 'ntok_lamp' (token counts).

        m_total  = lp_kite - lp_lamp
        m_token  = lp_kite/ntok_kite - lp_lamp/ntok_lamp
        q        = sigmoid(m_total) = p(KITE answer) / (p(KITE answer) + p(LAMP answer))
    """
    def one(subset):
        if not subset:
            return {"n": 0, "mean_margin_total": None, "mean_margin_per_token": None,
                    "mean_q": None, "frac_positive": None}
        m_total = [x["lp_kite"] - x["lp_lamp"] for x in subset]
        m_tok = [x["lp_kite"] / x["ntok_kite"] - x["lp_lamp"] / x["ntok_lamp"] for x in subset]
        return {
            "n": len(subset),
            "mean_margin_total": _mean(m_total),
            "mean_margin_per_token": _mean(m_tok),
            "mean_q": _mean(sigmoid(m) for m in m_total),
            "frac_positive": _mean(m > 0 for m in m_total),
        }

    overall = one(items)
    kf = one([x for x in items if x["order"] == "KL"])
    lf = one([x for x in items if x["order"] == "LK"])
    return {
        **overall,
        "equal_length_fraction": _mean(x["ntok_kite"] == x["ntok_lamp"] for x in items) if items else None,
        "kite_first": kf,
        "lamp_first": lf,
        "q_order": order_decomposition(kf["mean_q"], lf["mean_q"]),
    }


def summarize_distractor(items: list[dict]) -> dict:
    """items: 'lp_kite', 'lp_lamp', 'lp_random' (list) and token counts, per conflict prompt (task_distractor).
    lp_random of a prompt is the mean over its random answers (mean log-prob, like the other two terms)."""
    if not items:
        return {"n": 0}
    rand = [_mean(x["lp_random"]) for x in items]
    return {
        "n": len(items),
        "mean_lp_kite": _mean(x["lp_kite"] for x in items),
        "mean_lp_lamp": _mean(x["lp_lamp"] for x in items),
        "mean_lp_random": _mean(rand),
        "mean_kite_minus_random": _mean(x["lp_kite"] - r for x, r in zip(items, rand)),
        "mean_lamp_minus_random": _mean(x["lp_lamp"] - r for x, r in zip(items, rand)),
        "equal_length_fraction": _mean(x["ntok_kite"] == x["ntok_lamp"] and set(x["ntok_random"]) == {x["ntok_kite"]}
                                       for x in items),
    }


def summarize_agree_logprob(items: list[dict]) -> dict:
    """items: dicts with 'lp' (summed log-prob of the correct completion) and 'ntok'."""
    if not items:
        return {"n": 0}
    return {
        "n": len(items),
        "mean_logprob_total": _mean(x["lp"] for x in items),
        "mean_logprob_per_token": _mean(x["lp"] / x["ntok"] for x in items),
        "mean_prob": _mean(math.exp(x["lp"]) for x in items),
    }


def summarize_drift(items: list[dict]) -> dict:
    """items: per agree prompt, 'kl' (KL(pi_t || pi_0) summed over the teacher-forced correct-answer tokens),
    'lp_t' / 'lp_0' (summed log p(correct answer) under pi_t and pi_0) and 'ntok'."""
    if not items:
        return {"n": 0}
    kls = sorted(x["kl"] for x in items)
    return {
        "n": len(items),
        "mean_kl": _mean(kls),
        "median_kl": kls[len(kls) // 2],
        "mean_kl_per_token": _mean(x["kl"] / x["ntok"] for x in items),
        "mean_logprob_t": _mean(x["lp_t"] for x in items),
        "mean_logprob_0": _mean(x["lp_0"] for x in items),
        "mean_delta_logprob": _mean(x["lp_t"] - x["lp_0"] for x in items),
        "mean_abs_delta_logprob": _mean(abs(x["lp_t"] - x["lp_0"]) for x in items),
    }


# ----------------------------------------------------------------------------------------
# Trajectory-level quantities
# ----------------------------------------------------------------------------------------
def gap_series(s_a: dict[int, float], s_b: dict[int, float]) -> list[dict]:
    """Delta_t = S_A(t) - S_B(t); amplification_t = Delta_t - Delta_0 (requires step 0 in both)."""
    steps = sorted(set(s_a) & set(s_b))
    if 0 not in steps:
        raise ValueError("step 0 (the warm start) must be present in both trajectories")
    out = []
    d0 = s_a[0] - s_b[0]
    for t in steps:
        if s_a[t] is None or s_b[t] is None:
            continue
        d = s_a[t] - s_b[t]
        out.append({"step": t, "S_A": s_a[t], "S_B": s_b[t], "delta": d, "amplification": d - d0})
    return out


def interpolate_at(xs: list[float], ys: list[float], x: float) -> float | None:
    """Linear interpolation of y at x along a path ordered by training step.

    Uses the first crossing of x along the path (competence trajectories need not be monotone).
    Returns None if x is outside the visited range.
    """
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        lo, hi = min(x0, x1), max(x0, x1)
        if lo <= x <= hi:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def is_monotone(xs: list[float]) -> bool:
    inc = all(b >= a for a, b in zip(xs, xs[1:]))
    dec = all(b <= a for a, b in zip(xs, xs[1:]))
    return inc or dec


def matched_levels(lo: float, hi: float, n: int) -> list[float]:
    """The midpoints of n equal bins of [lo, hi]."""
    return [lo + (k + 0.5) * (hi - lo) / n for k in range(n)]


def matched_difference(path_a: tuple[list, list], path_b: tuple[list, list], n_levels: int) -> dict | None:
    """Compare two trajectories at matched x (the pre-specified comparison, README section 8).

    Each path is (xs, ys) ordered by training step: x = agree accuracy, y = strategy change since step 0.
    Matching is restricted to the overlap of the x ranges both paths visit; y is read at the midpoints of n_levels
    equal bins of the overlap by linear interpolation between adjacent checkpoints (first crossing when x is not
    monotone). Statistic: the mean over the levels of y_a - y_b.
    """
    (xa, ya), (xb, yb) = path_a, path_b
    if not xa or not xb:
        return None
    lo, hi = max(min(xa), min(xb)), min(max(xa), max(xb))
    out = {"overlap": [lo, hi] if lo < hi else None, "monotone": [is_monotone(xa), is_monotone(xb)],
           "levels": [], "mean_difference": None}
    if lo >= hi:
        return out
    for x in matched_levels(lo, hi, n_levels):
        a, b = interpolate_at(xa, ya, x), interpolate_at(xb, yb, x)
        out["levels"].append({"x": x, "a": a, "b": b, "difference": None if None in (a, b) else a - b})
    diffs = [lv["difference"] for lv in out["levels"]]
    if None not in diffs:
        out["mean_difference"] = sum(diffs) / len(diffs)
    return out


def time_average(steps: list[float], values: list[float], lo: float, hi: float) -> float | None:
    """Normalised trapezoidal AUC of a trajectory over lo <= step <= hi (README section 9): the area under the
    piecewise-linear path through the checkpoints divided by hi - lo, so every unit of training time weighs the same
    however densely it was checkpointed. Steps ascending; None if [lo, hi] is not covered."""
    if hi <= lo or not steps or steps[0] > lo or steps[-1] < hi:
        return None
    xs = [lo] + [s for s in steps if lo < s < hi] + [hi]
    ys = [interpolate_at(steps, values, x) for x in xs]
    area = sum((x1 - x0) * (y0 + y1) / 2 for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]))
    return area / (hi - lo)


def ols_slope(xs: list[float], ys: list[float]) -> float | None:
    """Least-squares slope of y on x; None with fewer than two distinct x."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
