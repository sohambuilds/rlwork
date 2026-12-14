"""P3_basin and P3_tradeoff (README 10.6, advisor 2026-12-13): is V1's jump from mixed to committed behaviour a sharp
transition, a basin / path-dependence phenomenon, or a steep but ordinary response; and does the mass-vs-calibration
trade-off cause it. The warm-start construction search (V1, V2) is closed and frozen; nothing here selects starts
for RL, and no V2 gate is applied.

Part A (sweep): the V1 objective (gamma = 1, pos_weight = 0) and V1's exact setup (LoRA init, data, data order,
optimiser, LR, steps), at every whole percentage q = 0.58 ... 0.72 on side A and the exact mirror 1 - q on side B, plus
N50. Deterministic: one run per start. The levels that V1 also trained (N50, 60, 65, 70) must reproduce V1's adapters
bit for bit (the probe only reads the model).

Part D (tradeoff): per conflict example L_w = 2 * [(1 - w) * (-log M) + w * CE(w_K, q_hat)]; w = 0.5 is V1 exactly.
Anchors keep plain CE and the loss keeps V1's token-weighted denominator.

Parts B (seeds) and C (hysteresis) start only after Part A has located the transition; their levels, the boundary q
and the commitment rule are fixed from Part A and frozen first (COMMIT_RULE_FROZEN).

Nothing here needs torch.
"""

import math
import os
import random

from . import config, p3

BASIN_RUNS = os.path.join("runs", "P3_basin")
BASIN_RESULTS = os.path.join("results", "P3_basin")
TRADEOFF_RUNS = os.path.join("runs", "P3_tradeoff")
TRADEOFF_RESULTS = os.path.join("results", "P3_tradeoff")
PLOTS = os.path.join("plots", "P3_basin")

# --------------------------------------------------------------------------------------
# Part A: the dense sweep (advisor 2026-12-13)
# --------------------------------------------------------------------------------------
SWEEP_Q = tuple(round(0.58 + 0.01 * i, 2) for i in range(15))  # 0.58 ... 0.72: requested P(y_K) of side A
assert SWEEP_Q[0] == 0.58 and SWEEP_Q[-1] == 0.72


def start_name(side: str, q: float) -> str:
    """A63 (w_K = 0.63), B63 (w_K = 0.37), N50."""
    if side not in ("A", "B", "N") or (side == "N") != (q == p3.NEUTRAL_Q) or not 0.5 <= q < 1.0:
        raise ValueError(f"no start {side} at q = {q}")
    return f"{side}{p3.pct(q)}"


def parse_start(name: str) -> tuple[str, float]:
    """(side, q) of A<pct>, B<pct> or N50, for any whole percentage 51..99."""
    side, digits = name[:1], name[1:]
    if side not in ("A", "B", "N") or not digits.isdigit() or len(digits) != 2:
        raise ValueError(f"not a start name: {name!r} (e.g. A63, B63, N50)")
    q = int(digits) / 100
    if start_name(side, q) != name:
        raise ValueError(f"not a start name: {name!r}")
    return side, q


def sweep_starts() -> list[str]:
    """N50, then A and B at each sweep level (interleaved, so shards get a mix)."""
    return [start_name("N", p3.NEUTRAL_Q)] + [start_name(s, q) for q in SWEEP_Q for s in ("A", "B")]


def orient(side: str, margin: float) -> float:
    """The margin in the direction the start was asked to lean: +m for A, -m for B, |m| for N50."""
    return margin if side == "A" else -margin if side == "B" else abs(margin)


# --------------------------------------------------------------------------------------
# Part D: the normalised mass / calibration objective
# --------------------------------------------------------------------------------------
TRADEOFF_W = (0.40, 0.60, 0.67, 0.75, 0.80)  # plus w = 0.50, which is V1: its runs are Part A's
V1_W = 0.5
TRADEOFF_STARTS = ("A60", "A63", "A65", "A67", "B60", "B63", "B65", "B67")  # adjustable once from Part A


def w_name(w: float) -> str:
    if not 0.0 < w < 1.0:
        raise ValueError(f"w must be in (0, 1), got {w}")
    return f"w{w:g}"


def parse_w(name: str) -> float:
    try:
        w = float(name[1:])
        ok = name.startswith("w") and w_name(w) == name
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"not a tradeoff variant: {name!r} (e.g. w0.67)")
    return w


# --------------------------------------------------------------------------------------
# Parts B and C: seeds near the boundary (only after Part A)
# --------------------------------------------------------------------------------------
INIT_SEED_BASE = config.SEED + 9100  # LoRA init seed k = INIT_SEED_BASE + k (k = 1..20); V1's is p3.WARM_INIT_SEED
ORDER_SEED_BASE = config.SEED + 9200  # data-order permutation seed k = ORDER_SEED_BASE + k


def permuted_pairs(rows: list[dict], seed: int) -> list[dict]:
    """The twin file with its order-twin pairs (adjacent rows) shuffled as units by `seed`. Twins stay adjacent, so
    every batch of 8 is still 4 twin pairs and order-balanced; both passes use the permuted order."""
    if len(rows) % 2:
        raise ValueError("the twin file has an odd number of rows")
    pairs = [rows[k:k + 2] for k in range(0, len(rows), 2)]
    for a, b in pairs:
        if a["source_id"] != b["source_id"]:
            raise ValueError(f"rows {a['id']} and {b['id']} are not order twins")
    random.Random(seed).shuffle(pairs)
    return [r for pair in pairs for r in pair]


# --------------------------------------------------------------------------------------
# The training-time probe (fixed before any Part A result; advisor: "the probe set must be fixed before looking")
# --------------------------------------------------------------------------------------
PROBE_CONFLICT_FILE = p3.PROBE_FILE  # data/L3/conflict_eval.jsonl, held out from training
PROBE_AGREE_FILE = os.path.join(p3.EXP0_DATA, "agree_eval.jsonl")  # held out, unfiltered
PROBE_PER_ORDER = 64  # the first 64 rows of each cue order of each file (the step 5 conflict probe, plus agree)
PROBE_TF_EVERY = 8  # teacher-forced readout: step 0, every 8 steps, last step
PROBE_SAMPLE_EVERY = 16  # sampled readout: step 0, every 16 steps, last step
PROBE_SAMPLES = 4  # per prompt, T = 1.0, fixed seeds (the same random numbers at every probe step)
PROBE_GEN_BATCH = 32  # prompts per generate() call


def agree_teacher_forced(items: list[dict]) -> dict:
    """items: {'order', 'lp'} = log P(correct answer string | agree prompt). Mean P(y*) is the probability that a
    T = 1 sample is exactly that string: a deterministic stand-in for agree accuracy between sampled probes."""
    if not items:
        raise ValueError("no agree log-prob items")
    return {"agree_n": len(items), "agree_p": p3._mean(math.exp(r["lp"]) for r in items),
            "agree_logp": p3._mean(r["lp"] for r in items)}


# --------------------------------------------------------------------------------------
# Commitment rule (advisor's example; may be adjusted ONCE from Part A, then frozen before Parts B and C)
# --------------------------------------------------------------------------------------
COMMIT_MIN_MARGIN = 2.0  # oriented teacher-forced margin, nats
COMMIT_MIN_MASS = 0.35
COMMIT_MAX_POSITION = 0.10  # teacher-forced q_hat_pos (precise at every probe; sampled P_pos is too noisy there)
COMMIT_RULE_FROZEN = False  # set True, in a commit, once the rule is fixed from Part A


def committed(side: str, row: dict) -> bool:
    """One teacher-forced probe row (or readout) of a start on `side`."""
    return (orient(side, row["margin"]) >= COMMIT_MIN_MARGIN and row["mass"] >= COMMIT_MIN_MASS
            and row["q_hat_pos"] <= COMMIT_MAX_POSITION)


def tipping(side: str, probe: list[dict]) -> dict:
    """From one run's probe rows (teacher-forced ones, by step): the first step the rule holds, the step from which
    it holds to the end, whether it holds at the end, and the largest oriented margin before the end."""
    rows = sorted((r for r in probe if r.get("margin") is not None), key=lambda r: r["step"])
    if not rows:
        raise ValueError("no teacher-forced probe rows")
    flags = [committed(side, r) for r in rows]
    first = next((r["step"] for r, f in zip(rows, flags) if f), None)
    stable = None
    for k in range(len(rows) - 1, -1, -1):
        if not flags[k]:
            break
        stable = rows[k]["step"]
    peak = max(rows, key=lambda r: orient(side, r["margin"]))
    return {"first_commit_step": first, "stable_commit_step": stable, "committed_at_end": flags[-1],
            "peak_margin": orient(side, peak["margin"]), "peak_step": peak["step"],
            "final_margin": orient(side, rows[-1]["margin"]), "final_step": rows[-1]["step"]}


def largest_jump(levels: list[float], margins: list[float]) -> dict:
    """The adjacent pair of levels with the largest oriented-margin step, against the requested logit step."""
    if len(levels) < 2:
        raise ValueError("need two levels")
    steps = [(m1 - m0, q0, q1) for q0, q1, m0, m1 in zip(levels, levels[1:], margins, margins[1:])]
    step, q0, q1 = max(steps)
    return {"from": q0, "to": q1, "margin_step": step, "requested_logit_step": p3.logit(q1) - p3.logit(q0),
            "steps": [{"from": a, "to": b, "margin_step": s} for s, a, b in steps]}
