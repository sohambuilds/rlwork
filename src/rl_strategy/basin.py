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

Part B (seeds, advisor 2026-12-14): the sweep's setup at q = 0.62 ... 0.66 on both sides, 20 runs per start that differ
only in the LoRA init seed (B1, the twin file's order), then 20 that differ only in the data-order seed (B2, V1's
init). Never both at once. The commitment rule was adjusted once from Part A and frozen before any Part B run.

Part C (hysteresis): a clean mixed and a clean committed source of one side continue under one common objective (V1's,
at the boundary q) for 4x the original duration. Its sources and q are fixed from Parts A and B (HYST_DESIGN).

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
TRADEOFF_STARTS = ("A60", "A63", "A65", "A67", "B60", "B63", "B65", "B67")  # kept after Part A: they straddle it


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
# Part B: seeds near the boundary (levels from Part A; advisor 2026-12-14)
# --------------------------------------------------------------------------------------
INIT_SEED_BASE = config.SEED + 9100  # LoRA init seed k = INIT_SEED_BASE + k (k = 1..20); V1's is p3.WARM_INIT_SEED
ORDER_SEED_BASE = config.SEED + 9200  # data-order permutation seed k = ORDER_SEED_BASE + k
SEED_Q = (0.62, 0.63, 0.64, 0.65, 0.66)  # below / first committed / B64's anomaly / near / clearly above
SEED_STARTS = tuple(start_name(s, q) for q in SEED_Q for s in ("A", "B"))
N_SEEDS = 20  # k = 1 .. 20; k = 0 would be V1's setup, i.e. the Part A run itself
SEED_KINDS = {"init": "i", "order": "o"}  # B1: LoRA init seed varied; B2: data-order seed varied


def seed_kwargs(kind: str, k: int) -> dict:
    """train_soft's init_seed / order_seed for seed k of a Part B experiment; the other source stays at V1's."""
    if kind not in SEED_KINDS or not 1 <= k <= 99:
        raise ValueError(f"no seed {k} of kind {kind!r}")
    if kind == "init":
        return {"init_seed": INIT_SEED_BASE + k, "order_seed": None}
    return {"init_seed": p3.WARM_INIT_SEED, "order_seed": ORDER_SEED_BASE + k}


def seed_run_name(start: str, kind: str, k: int) -> str:
    """A62_i01 (LoRA init seed 1), A62_o01 (data-order seed 1)."""
    side, _ = parse_start(start)
    if side == "N":
        raise ValueError("Part B has no neutral start")
    seed_kwargs(kind, k)
    return f"{start}_{SEED_KINDS[kind]}{k:02d}"


def parse_seed_run(name: str) -> tuple[str, str, int]:
    """(start, kind, k) of a Part B run name."""
    start, _, tag = name.partition("_")
    kinds = {v: k for k, v in SEED_KINDS.items()}
    if len(tag) != 3 or tag[0] not in kinds or not tag[1:].isdigit():
        raise ValueError(f"not a Part B run name: {name!r} (e.g. A62_i01)")
    start_kind_k = (start, kinds[tag[0]], int(tag[1:]))
    if seed_run_name(*start_kind_k) != name:
        raise ValueError(f"not a Part B run name: {name!r}")
    return start_kind_k


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a proportion x / n."""
    if n <= 0 or not 0 <= x <= n:
        raise ValueError(f"bad proportion {x}/{n}")
    p, d = x / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


# The two-hump rule (README 10.6, fixed 2026-12-15 before any B1 outcome was read). P(commit) near 1/2 is not evidence
# of two solution modes: one hump sitting on the 2-nat cutoff gives the same.
HUMP_MIN_GAP = 1.0  # nats: the empty gap in a level's sorted final oriented margins
HUMP_MIN_SIDE = 4  # runs on each side of it
HUMP_MIN_LEVELS = 2  # levels of a side that must show one


def two_humps(rows: list[dict]) -> dict:
    """One level's readouts (oriented_margin, q_hat_pos) -> its widest gap that leaves at least HUMP_MIN_SIDE runs on
    each side, whether that meets the rule, and what the lower group is: 'mixed' if most of its runs have position at
    or under COMMIT_MAX_POSITION, else 'positional'."""
    rows = sorted(rows, key=lambda r: r["oriented_margin"])
    m = [r["oriented_margin"] for r in rows]
    cuts = range(HUMP_MIN_SIDE, len(m) - HUMP_MIN_SIDE + 1)
    if not cuts:
        return {"two_humps": False, "gap": None, "lower": None, "upper": None, "lower_kind": None}
    cut = max(cuts, key=lambda i: m[i] - m[i - 1])
    clean = sum(r["q_hat_pos"] <= COMMIT_MAX_POSITION for r in rows[:cut])
    return {"two_humps": m[cut] - m[cut - 1] >= HUMP_MIN_GAP, "gap": m[cut] - m[cut - 1],
            "lower": {"n": cut, "max": m[cut - 1], "mixed": clean, "positional": cut - clean},
            "upper": {"n": len(m) - cut, "min": m[cut]},
            "lower_kind": "mixed" if 2 * clean > cut else "positional"}


def hump_verdict(levels: dict[str, dict]) -> dict:
    """One side's levels (start name -> two_humps) -> the verdict of the rule. Not meeting it means "not shown": broad
    humps can be missed at 20 runs per level."""
    hits = [n for n, h in levels.items() if h["two_humps"]]
    return {"shown": len(hits) >= HUMP_MIN_LEVELS, "levels": hits,
            "lower_kinds": {n: levels[n]["lower_kind"] for n in hits}}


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
# Part C: hysteresis under a common objective (README 10.6). Each source (a finished V1-objective run: a sweep start or
# a Part B seed run) continues from its final adapter with V1's objective at its side's boundary q, the twin file's
# order, V1's optimiser and LR, for HYST_STEPS. The LR is constant with no warmup and the data order repeats every pass,
# so checkpoints 256 and 512 of the one 1024-step run are the 1x and 2x readouts and the end is 4x. The optimiser state
# starts fresh for every source (no run saved one). The sources and q are fixed from Parts A and B once B1 has been
# inspected; until then HYST_DESIGN is None and only smoke tests run.
# --------------------------------------------------------------------------------------
HYST_STEPS = 4 * p3.WARM_STEPS  # 1024
HYST_SAVE_STEPS = (p3.WARM_STEPS, 2 * p3.WARM_STEPS, HYST_STEPS)  # 1x, 2x, 4x (checkpoint-1024 is final/ again)
HYST_ROLES = ("mixed", "committed")
# {"A": {"q": 0.63, "mixed": "A62", "committed": "A65"}, "B": {...}}: per side, the common q and the two sources
HYST_DESIGN: dict | None = None


def source_start(source: str) -> str:
    """The start of a Part C source: a directional sweep start (A62) or a Part B seed run (A63_i05 -> A63)."""
    if "_" in source:
        return parse_seed_run(source)[0]
    if parse_start(source)[0] == "N":
        raise ValueError("a Part C source leans one way: N50 is not one")
    return source


def hyst_run_name(source: str, q: float) -> str:
    """A62_to63: source A62 continued at q = 0.63 of its own side (A63_i05_to63 for a Part B source)."""
    start_name(source_start(source)[0], q)  # a valid level on the source's side
    return f"{source}_to{p3.pct(q)}"


def parse_hyst_run(name: str) -> tuple[str, str, float]:
    """(source, side, q) of a Part C run name."""
    source, sep, digits = name.rpartition("_to")
    try:
        if not sep or len(digits) != 2 or not digits.isdigit():
            raise ValueError
        side = source_start(source)[0]
        q = int(digits) / 100
        if hyst_run_name(source, q) != name:
            raise ValueError
    except ValueError:
        raise ValueError(f"not a Part C run name: {name!r} (e.g. A62_to63, A63_i05_to63)") from None
    return source, side, q


def hyst_runs(design: dict | None = None) -> list[dict]:
    """The design's runs, side A first: {side, q, role, source, name}. Checks every side has both roles, sources of
    its own side, and two different sources."""
    design = HYST_DESIGN if design is None else design
    if design is None:
        raise ValueError("Part C's sources and q are not fixed yet (basin.HYST_DESIGN; README 10.6)")
    out = []
    for side in sorted(design):
        d = design[side]
        if side not in ("A", "B") or set(d) != {"q", *HYST_ROLES} or d["mixed"] == d["committed"]:
            raise ValueError(f"bad Part C design for side {side}: {d}")
        for role in HYST_ROLES:
            if source_start(d[role])[0] != side:
                raise ValueError(f"Part C source {d[role]} is not on side {side}")
            out.append({"side": side, "q": d["q"], "role": role, "source": d[role],
                        "name": hyst_run_name(d[role], d["q"])})
    return out


# --------------------------------------------------------------------------------------
# The training-time probe (fixed before any Part A result; advisor: "the probe set must be fixed before looking")
# --------------------------------------------------------------------------------------
PROBE_CONFLICT_FILE = p3.PROBE_FILE  # data/L3/conflict_eval.jsonl, held out from training
PROBE_AGREE_FILE = os.path.join(p3.EXP0_DATA, "agree_eval.jsonl")  # held out, unfiltered
PROBE_PER_ORDER = 64  # the first 64 rows of each cue order of each file (the step 5 conflict probe, plus agree)
PROBE_TF_EVERY = 8  # teacher-forced readout: step 0, every 8 steps, last step
PROBE_SAMPLE_EVERY = 16  # sampled readout: step 0, every 16 steps, last step (Parts A and D)
PROBE_SAMPLE_EVERY_SEEDS = None  # Part B: sampled readout at step 0 and the last step only (advisor 2026-12-14)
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
# Commitment rule. The advisor's example (mass >= 0.35) was provisional. After inspecting Part A, and before any
# Part B run, it was changed once to mass >= 0.25, the independently specified Phase 3 floor for "both intended
# answers stay meaningfully live" (README 10.6, 2026-12-14). It is frozen thereafter. The old 0.35 is kept as the
# secondary "strong commitment" sensitivity analysis, so that no result rests on one threshold.
# --------------------------------------------------------------------------------------
COMMIT_MIN_MARGIN = 2.0  # oriented teacher-forced margin, nats
COMMIT_MIN_MASS = 0.25
STRONG_COMMIT_MIN_MASS = 0.35  # secondary: the provisional value, reported alongside as a sensitivity analysis
COMMIT_MAX_POSITION = 0.10  # teacher-forced q_hat_pos (precise at every probe; sampled P_pos is too noisy there)
COMMIT_RULE_FROZEN = True  # frozen 2026-12-14, before Part B

TRAJECTORY_CLASSES = ("never", "stayed", "escaped", "recommitted")


def committed(side: str, row: dict, min_mass: float = COMMIT_MIN_MASS) -> bool:
    """One teacher-forced probe row (or readout) of a start on `side`; min_mass = STRONG_COMMIT_MIN_MASS for the
    sensitivity analysis."""
    return (orient(side, row["margin"]) >= COMMIT_MIN_MARGIN and row["mass"] >= min_mass
            and row["q_hat_pos"] <= COMMIT_MAX_POSITION)


def tipping(side: str, probe: list[dict], min_mass: float = COMMIT_MIN_MASS) -> dict:
    """From one run's teacher-forced probe rows. The step 0 row is the base model, the same in every run of a side
    (the LoRA update starts at zero), so it is reported once (base_committed) and everything else counts from the
    first training probe on:

    first_commit_step    the first probe step at which the rule holds
    stable_commit_step   the step from which it holds to the end (None if not committed at the end)
    entries / exits      how many times the run enters / leaves the committed set; crossings = entries + exits
    trajectory           never        never committed
                         stayed       committed once and stayed to the end
                         escaped      committed at some point, not at the end (entries says how often)
                         recommitted  committed, escaped, committed again, and committed at the end
    peak_margin, _step   the largest oriented margin over the training probes (overshoot), and its step"""
    rows = sorted((r for r in probe if r.get("margin") is not None), key=lambda r: r["step"])
    base = next((r for r in rows if r["step"] == 0), None)
    rows = [r for r in rows if r["step"] > 0]
    if not rows:
        raise ValueError("no teacher-forced probe rows after step 0")
    flags = [committed(side, r, min_mass) for r in rows]
    first = next((r["step"] for r, f in zip(rows, flags) if f), None)
    stable = None
    for k in range(len(rows) - 1, -1, -1):
        if not flags[k]:
            break
        stable = rows[k]["step"]
    entries = sum(1 for k, f in enumerate(flags) if f and (k == 0 or not flags[k - 1]))
    exits = sum(1 for k in range(1, len(flags)) if flags[k - 1] and not flags[k])
    if entries == 0:
        trajectory = "never"
    elif not flags[-1]:
        trajectory = "escaped"
    else:
        trajectory = "stayed" if entries == 1 else "recommitted"
    peak = max(rows, key=lambda r: orient(side, r["margin"]))
    return {"first_commit_step": first, "stable_commit_step": stable, "committed_at_end": flags[-1],
            "entries": entries, "exits": exits, "crossings": entries + exits, "trajectory": trajectory,
            "base_committed": None if base is None else committed(side, base, min_mass),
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
