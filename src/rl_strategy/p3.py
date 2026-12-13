"""Phase 3: soft-label intermediate warm starts (README section 10.2) and the levels fixed before any Phase 3 training
(section 10.4, decision 2).

Data (data/P3/soft_twins.jsonl, built once from Experiment 0's warm pool, read-only):
    Experiment 0's 512 warm slots (400 conflict, 112 agree anchors) in Experiment 0's slot order. Each slot appears
    twice, in its own cue order and then in the other one (an order twin), so 1024 examples, and each batch of 8 holds
    4 twin pairs. A conflict example carries both answers, y_K and y_L; an anchor carries its single correct answer.
    The file holds no weights: every start trains on the same rows, and only the weights below differ.

Objective of start (side, q), one example x:
    conflict  L(x) = -w_K log P(y_K, eos | x) - w_L log P(y_L, eos | x),  (w_K, w_L) = (q, 1 - q) for A, (1 - q, q) for B
    anchor    L(x) = -log P(y, eos | x)
Full-sequence log-probabilities, so per prompt the minimum is exactly P(y_K) = w_K, P(y_L) = w_L: a proper scoring rule
that also keeps the mass on the two legitimate answers. The batch loss divides by the weighted count of completion
tokens, so q = 1 is exactly the hard-label CE of Experiment 0's warm starts (TRL's token mean).

That is V1 (README 10.2), frozen as a diagnostic. V2 (README 10.5, bottom of this file) reweights its calibration
part and can add an order-invariance penalty: -log M + gamma * CE(w_K, q_hat) + pos_weight * (m_KF - m_LF)^2.

Nothing here needs torch: it is unit-tested on CPU. The trainer is soft_training.py.
"""

import math
import os

from . import config
from .data import KITE, LAMP, read_jsonl, write_jsonl
from .task import ORDERS, make_prompt

# --------------------------------------------------------------------------------------
# Levels. Fixed 2026-12-12, before any Phase 3 training (README 10.4, decision 2).
# --------------------------------------------------------------------------------------
Q_TARGETS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90)  # requested P(y_K) of start A; B is the exact mirror
NEUTRAL_Q = 0.50
FIT_LEVELS = (0.55, 0.70, 0.90)  # anchors of the m0 -> delta m fit
HOLDOUT_LEVELS = (0.60, 0.65, 0.75, 0.80)  # untouched until the fit is frozen; predicted, never fitted
assert sorted(FIT_LEVELS + HOLDOUT_LEVELS) == list(Q_TARGETS)

# --------------------------------------------------------------------------------------
# Warm-start training (same LoRA, LR and batch as Experiment 0's warm starts; README 2)
# --------------------------------------------------------------------------------------
WARM_STEPS = 256  # two passes over the 1024 twin examples at batch 8
WARM_SAVE_STEPS = (128,)  # end of the first pass: a convergence check against the final (step 256) adapter
WARM_BATCH = config.WARM_BATCH
WARM_LR = config.WARM_LR
WARM_INIT_SEED = config.SEED + 701  # transformers.set_seed before the LoRA is created: one init for every start

DATA_DIR = os.path.join("data", "P3")
TWINS_FILE = os.path.join(DATA_DIR, "soft_twins.jsonl")
WARM_RUNS = os.path.join("runs", "P3", "warm")
WARM_RESULTS = os.path.join("results", "P3", "warm")
EXP0_DATA = os.path.join("data", config.DIFFICULTY)

# Continuum checks on the readout (README 10.2: "what success looks like"). Heuristics, as in Experiment 0's gates.
MAX_MIRROR_ERROR = 0.05  # |q_hat_A(q) - (1 - q_hat_B(q))|
MAX_AGREE_GAP = config.MAX_AGREE_ACC_GAP  # agree accuracy of every start within this of the neutral start
MIN_PARSE = config.MIN_PARSE_RATE
P_POS_MAX = config.P_POS_TOLERATED


def pct(q: float) -> int:
    v = round(q * 100)
    if abs(v - q * 100) > 1e-9:
        raise ValueError(f"q = {q} is not a whole percentage")
    return v


def warm_name(side: str, q: float) -> str:
    """A55, B55, ..., and N50 for the neutral start."""
    if side not in ("A", "B", "N") or (side == "N") != (q == NEUTRAL_Q):
        raise ValueError(f"no warm start {side} at q = {q}")
    return f"{side}{pct(q)}"


def warm_starts() -> list[tuple[str, str, float]]:
    """(name, side, q) of every start, the neutral one first, then A and B at each level."""
    return [(warm_name("N", NEUTRAL_Q), "N", NEUTRAL_Q)] + [
        (warm_name(s, q), s, q) for q in Q_TARGETS for s in ("A", "B")]


def parse_warm_name(name: str) -> tuple[str, float]:
    for n, side, q in warm_starts():
        if n == name:
            return side, q
    raise ValueError(f"unknown Phase 3 warm start {name!r}; known: {[n for n, _, _ in warm_starts()]}")


def kite_weight(side: str, q: float) -> float:
    """w_K: the target P(y_K) of a conflict example for this start."""
    if side == "A" or side == "N":
        return q
    if side == "B":
        return 1.0 - q
    raise ValueError(side)


def example_targets(example: dict, side: str, q: float) -> list[tuple[int, float]]:
    """[(answer value, weight)] of one twin example under start (side, q)."""
    if example["kind"] == "anchor":
        return [(example["target"], 1.0)]
    w = kite_weight(side, q)
    return [(example["answer_kite"], w), (example["answer_lamp"], 1.0 - w)]


# --------------------------------------------------------------------------------------
# The twin dataset
# --------------------------------------------------------------------------------------
def other_order(order: str) -> str:
    return ORDERS[1 - ORDERS.index(order)]


def twin_prompt(row: dict, order: str) -> list[dict]:
    return [{"role": "user", "content": make_prompt(row["kite"], row["lamp"], row["a"], row["b"], order)}]


def build_twins(pool: list[dict], anchors: list[dict], slots: list[dict]) -> list[dict]:
    """Experiment 0's warm slots in Experiment 0's order, each as (own order, other order)."""
    by_id = {r["id"]: r for r in pool + anchors}
    out = []
    for slot in slots:
        src = by_id[slot["source_id"]]
        if twin_prompt(src, src["order"]) != src["prompt"]:
            raise ValueError(f"{src['id']}: the stored prompt is not make_prompt of its own fields")
        for order in (src["order"], other_order(src["order"])):
            ex = {"id": f"{src['id']}:{order}", "source_id": src["id"], "slot": slot["slot"], "kind": slot["kind"],
                  "order": order, "prompt": twin_prompt(src, order), "kite": src["kite"], "lamp": src["lamp"],
                  "a": src["a"], "b": src["b"]}
            if slot["kind"] == "anchor":
                ex["target"] = src["target"]
            else:
                ex["answer_kite"], ex["answer_lamp"] = src["answer_kite"], src["answer_lamp"]
            out.append(ex)
    return out


def load_exp0_warm(root: str = EXP0_DATA) -> tuple[list[dict], list[dict], list[dict]]:
    return tuple(read_jsonl(os.path.join(root, f)) for f in
                 ("warm_pool.jsonl", "warm_anchors.jsonl", "sft_warm_slots.jsonl"))


def write_twins(path: str = TWINS_FILE, root: str = EXP0_DATA) -> list[dict]:
    rows = build_twins(*load_exp0_warm(root))
    write_jsonl(path, rows)
    return rows


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def verify_twins(path: str = TWINS_FILE, root: str = EXP0_DATA) -> list[str]:
    """Re-read the twin file and check every design invariant against Experiment 0's warm data."""
    rows = read_jsonl(path)
    pool, anchors, slots = load_exp0_warm(root)
    passed = []
    _check(rows == build_twins(pool, anchors, slots), f"{path} is not the twin set of {root}'s warm data")
    _check(len(rows) == 2 * len(slots) == 2 * (config.N_WARM_CONFLICT + config.N_WARM_AGREE),
           f"{len(rows)} rows for {len(slots)} slots")
    passed.append(f"{len(rows)} examples: every Experiment 0 warm slot in its own order, then the other")
    for k in range(0, len(rows), 2):
        a, b = rows[k], rows[k + 1]
        _check(a["source_id"] == b["source_id"] and {a["order"], b["order"]} == set(ORDERS), f"twin pair at {k}")
        _check(a["prompt"] != b["prompt"], f"identical twin prompts at {k}")
    for k in range(0, len(rows), WARM_BATCH):
        batch = rows[k:k + WARM_BATCH]
        _check(sum(r["order"] == "KL" for r in batch) * 2 == len(batch), f"batch at {k} is not order-balanced")
    passed.append(f"twins adjacent; every batch of {WARM_BATCH} has as many KITE-first as LAMP-first prompts")
    conflict = [r for r in rows if r["kind"] == "conflict"]
    _check(all(r["answer_kite"] != r["answer_lamp"] and r["kite"] != r["lamp"] for r in conflict), "conflict rows")
    _check(all(r["kite"] == r["lamp"] for r in rows if r["kind"] == "anchor"), "anchor rows")
    passed.append(f"{len(conflict)} conflict examples carry both answers; {len(rows) - len(conflict)} anchors are "
                  "agree prompts with one answer")
    for _, side, q in warm_starts():
        for r in rows[:4]:
            _check(math.isclose(sum(w for _, w in example_targets(r, side, q)), 1.0), "weights do not sum to 1")
    passed.append("each example's target weights sum to 1; A and B use (q, 1 - q) and (1 - q, q)")
    return passed


# --------------------------------------------------------------------------------------
# Readout of the warm starts (from evaluate.py outputs: conflict, agree, logprob)
# --------------------------------------------------------------------------------------
def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def logaddexp(a: float, b: float) -> float:
    hi = max(a, b)
    return hi + math.log(math.exp(a - hi) + math.exp(b - hi))


def teacher_forced(lp: list[dict]) -> dict:
    """The teacher-forced part of the readout from conflict log-prob items ('order', 'lp_kite', 'lp_lamp'):

        q_hat      mean over prompts of P(y_K) / (P(y_K) + P(y_L))
        margin     mean log P(y_K) - log P(y_L)    (m0 of Phase 3)
        mass       mean P(y_K) + P(y_L)
        q_hat_pos  |q_hat on KITE-first prompts - q_hat on LAMP-first prompts| (teacher-forced P_pos)
    """
    if not lp:
        raise ValueError("no conflict log-prob items")
    q_hat = [_sigmoid(r["lp_kite"] - r["lp_lamp"]) for r in lp]
    by_order = {o: _mean(_sigmoid(r["lp_kite"] - r["lp_lamp"]) for r in lp if r["order"] == o) for o in ORDERS}
    if None in by_order.values():
        raise ValueError("teacher-forced position needs prompts in both cue orders")
    log_mass = [logaddexp(r["lp_kite"], r["lp_lamp"]) for r in lp]
    return {
        "n": len(lp),
        "q_hat": _mean(q_hat),
        "q_hat_median": _median(q_hat),
        "q_hat_kite_first": by_order["KL"],
        "q_hat_lamp_first": by_order["LK"],
        "q_hat_pos": abs(by_order["KL"] - by_order["LK"]),
        "margin": _mean(r["lp_kite"] - r["lp_lamp"] for r in lp),
        "margin_median": _median([r["lp_kite"] - r["lp_lamp"] for r in lp]),
        "mass": _mean(math.exp(x) for x in log_mass),
        "mass_median": math.exp(_median(log_mass)),
    }


def readout(summary: dict, records: list[dict]) -> dict:
    """The section 10.2 measurements of one start from its evaluate.py summary and records (conflict_eval: equal
    token length answers; teacher-forced on the answer string, as in Experiment 0): teacher_forced() on the
    logprob_conflict records, plus the sampled S and P_pos (order-balanced, as in Experiment 0), agree accuracy
    and parse rates."""
    lp = [r for r in records if r.get("task") == "logprob_conflict"]
    if not lp:
        raise ValueError("no logprob_conflict records: evaluate with --tasks logprob")
    tasks = summary["tasks"]
    conflict, agree = tasks.get("conflict", {}), tasks.get("agree", {})
    return {
        **teacher_forced(lp),
        "S": conflict.get("S"),
        "P_pos": conflict.get("P_pos"),
        "classifiable": conflict.get("strategy_classifiable_rate"),
        "conflict_parse": conflict.get("format_parse_rate"),
        "agree_accuracy": agree.get("accuracy"),
        "agree_parse": agree.get("format_parse_rate"),
    }


def continuum_checks(table: dict[str, dict]) -> dict:
    """table: warm-start name -> readout. The section 10.2 success conditions, each reported with its numbers."""
    neutral = table[warm_name("N", NEUTRAL_Q)]
    a = [neutral] + [table[warm_name("A", q)] for q in Q_TARGETS]
    b = [neutral] + [table[warm_name("B", q)] for q in Q_TARGETS]
    qa, qb = [r["q_hat"] for r in a], [r["q_hat"] for r in b]
    checks = {}
    checks["monotone"] = {
        "pass": all(x < y for x, y in zip(qa, qa[1:])) and all(x > y for x, y in zip(qb, qb[1:])),
        "q_hat_A": qa, "q_hat_B": qb,
    }
    mirror = {f"{pct(q)}": table[warm_name("A", q)]["q_hat"] - (1.0 - table[warm_name("B", q)]["q_hat"])
              for q in Q_TARGETS}
    checks["mirror"] = {"pass": all(abs(v) <= MAX_MIRROR_ERROR for v in mirror.values()), "error": mirror,
                        "max": MAX_MIRROR_ERROR}
    pos = {n: max(r["q_hat_pos"], r["P_pos"] or 0.0) for n, r in table.items()}
    checks["position"] = {"pass": all(v <= P_POS_MAX for v in pos.values()), "worst": pos, "max": P_POS_MAX}
    gap = {n: (r["agree_accuracy"] - neutral["agree_accuracy"]) for n, r in table.items()
           if r["agree_accuracy"] is not None and neutral["agree_accuracy"] is not None}
    checks["agree"] = {"pass": len(gap) == len(table) and all(abs(v) <= MAX_AGREE_GAP for v in gap.values()),
                       "gap_to_neutral": gap, "max": MAX_AGREE_GAP}
    parse = {n: min(r["conflict_parse"] or 0.0, r["agree_parse"] or 0.0) for n, r in table.items()}
    checks["parse"] = {"pass": all(v >= MIN_PARSE for v in parse.values()), "min": parse, "floor": MIN_PARSE}
    # Smoothness is described, not gated: the steps of q_hat between adjacent levels against the requested steps.
    levels = [NEUTRAL_Q, *Q_TARGETS]
    checks["steps"] = {
        "requested": [round(y - x, 4) for x, y in zip(levels, levels[1:])],
        "A": [y - x for x, y in zip(qa, qa[1:])],
        "B": [x - y for x, y in zip(qb, qb[1:])],
    }
    checks["passed"] = all(c["pass"] for k, c in checks.items() if isinstance(c, dict) and "pass" in c)
    return checks


def train_log_summary(rows: list[dict], window: int = 16) -> dict:
    """soft_log.jsonl of one run: the batch-level q_hat and mass over the last `window` steps of each pass."""
    out = {}
    per_pass = (config.N_WARM_CONFLICT + config.N_WARM_AGREE) * 2 // WARM_BATCH
    for end in sorted({r["step"] for r in rows if r["step"] % per_pass == 0}):
        win = [r for r in rows if end - window < r["step"] <= end and r.get("q_hat") is not None]
        out[str(end)] = {"q_hat": _mean(r["q_hat"] for r in win), "mass": _mean(r["mass"] for r in win),
                         "anchor_logp": _mean(r["anchor_logp"] for r in win if r.get("anchor_logp") is not None),
                         "loss": _mean(r["loss"] for r in win)}
    return out


def trajectory(rows: list[dict], every: int = 16) -> list[dict]:
    """soft_log.jsonl of one run: mean training-batch q_hat and mass over each window of `every` steps."""
    if every < 1:
        raise ValueError("every must be >= 1")
    last = max((r["step"] for r in rows), default=0)
    out = []
    for end in range(every, last + 1, every):
        win = [r for r in rows if end - every < r["step"] <= end and r.get("q_hat") is not None]
        out.append({"step": end, "q_hat": _mean(r["q_hat"] for r in win), "mass": _mean(r["mass"] for r in win),
                    "twin_gap": _mean(r["twin_gap"] for r in win if r.get("twin_gap") is not None)})
    return out


# --------------------------------------------------------------------------------------
# Warm-start V2 (README 10.5, advisor 2026-12-12). V1 (runs/P3/warm, results/P3/warm) is frozen as a diagnostic.
# --------------------------------------------------------------------------------------
# Per conflict example, with M = P(y_K) + P(y_L), q_hat = P(y_K) / M and m = log P(y_K) - log P(y_L):
#     V1  -w_K log P(y_K) - w_L log P(y_L)  =  -log M + CE(w_K, q_hat)
#     V2  -log M + gamma * CE(w_K, q_hat),  plus pos_weight * (m_KF - m_LF)^2 per order-twin pair
# gamma = 1, pos_weight = 0 is V1 exactly. Neither change moves the optimum (P(y_K) = w_K, P(y_L) = w_L, so M = 1):
# gamma prices miscalibration against mass when the model cannot reach the optimum, and the penalty asks only that
# swapping the cue order leave the preference unchanged, not which source should win. Both terms enter the numerator
# of V1's token-weighted mean. Near q = 0.5 the calibration term already charges about gamma * d^2 / 16 for a twin
# pair whose margins differ by d; the penalty adds pos_weight * d^2.
V1 = "v1"
V2_RUNS = os.path.join("runs", "P3", "warm_v2")
V2_RESULTS = os.path.join("results", "P3", "warm_v2")
V2_SUMMARIES = os.path.join(V2_RESULTS, "summaries")
GAMMAS = (1.0, 2.0, 4.0)  # step 4, on the transition set (gamma = 1 re-runs V1 through the V2 code path)
POS_WEIGHTS = (0.25, 1.0, 4.0, 16.0)
# Step 5 (advisor 2026-12-13): the full grid on the transition set, the final attempt with this objective family.
STEP5_GAMMAS = (2.0, 3.0, 4.0)
STEP5_POS_WEIGHTS = (0.0, *POS_WEIGHTS)
START_SETS = {
    "transition": ("N50", "A55", "B55", "A60", "B60", "A65", "B65", "A70", "B70"),
    "neutral": ("N50", "A55", "B55", "A60", "B60"),
    "all": tuple(n for n, _, _ in warm_starts()),
}
# V2 acceptance (advisor): P_pos <= 0.10 for every start; a monotone measured-margin continuum with no large hole;
# A/B margins mirrored once the sign is oriented; mirrored A/B agree accuracy within 0.05; healthy parse and mass.
# The hole, mirror and mass numbers were proposed by me and kept by the advisor on 2026-12-13 ("retain the existing
# gates including mass >= 0.25"). They are not changed after seeing step 5's results.
V2_P_POS_MAX = 0.10
V2_MAX_EXCESS_STEP = 1.0  # nats: a margin step between adjacent levels may exceed the requested logit step by this
V2_MIRROR_REL = 0.25  # |m_A + m_B| <= max(V2_MIRROR_REL * (|m_A| + |m_B|) / 2, V2_MIRROR_FLOOR)
V2_MIRROR_FLOOR = 0.25  # nats, for near-neutral pairs whose margins are both small
V2_MAX_PAIR_AGREE_GAP = config.MAX_AGREE_ACC_GAP  # |acc(A_q) - acc(B_q)|
V2_MIN_MASS = 0.25  # mean P(y_K) + P(y_L); V1 ranged 0.29-0.62


def logit(q: float) -> float:
    return math.log(q / (1.0 - q))


def variant_name(gamma: float, pos_weight: float = 0.0) -> str:
    """g4_p0, g4_p0.25, ...: the run and result directory of one V2 objective."""
    if not gamma > 0 or not pos_weight >= 0:
        raise ValueError(f"gamma must be > 0 and pos_weight >= 0 (got {gamma}, {pos_weight})")
    return f"g{gamma:g}_p{pos_weight:g}"


def parse_variant(variant: str) -> tuple[float, float]:
    """(gamma, pos_weight) of a construction: V1 is (1, 0)."""
    if variant == V1:
        return 1.0, 0.0
    try:
        g, w = variant[1:].split("_p")
        gamma, pos_weight = float(g), float(w)
        ok = variant.startswith("g") and variant_name(gamma, pos_weight) == variant
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"not a warm-start construction: {variant!r} (e.g. {V1!r}, {variant_name(4.0, 0.25)!r})")
    return gamma, pos_weight


def variant_dirs(variant: str) -> tuple[str, str]:
    """(runs dir, results dir) of a construction: V1's frozen dirs, or runs|results/P3/warm_v2/<variant>."""
    parse_variant(variant)
    if variant == V1:
        return WARM_RUNS, WARM_RESULTS
    return os.path.join(V2_RUNS, variant), os.path.join(V2_RESULTS, variant)


def set_levels(names) -> list[float]:
    """The non-neutral levels of a start set. A set holds N50 and both A and B at each of its levels."""
    parsed = [parse_warm_name(n) for n in names]
    if ("N", NEUTRAL_Q) not in parsed:
        raise ValueError("a start set needs N50")
    levels = sorted({q for s, q in parsed if s != "N"})
    for q in levels:
        if ("A", q) not in parsed or ("B", q) not in parsed:
            raise ValueError(f"a start set needs both A and B at q = {q}")
    return levels


def v2_checks(table: dict[str, dict], names) -> dict:
    """The V2 acceptance conditions on one construction's readouts (table: start -> readout) over a start set."""
    levels = set_levels(names)
    table = {n: table[n] for n in names}
    neutral = table[warm_name("N", NEUTRAL_Q)]
    a = [neutral] + [table[warm_name("A", q)] for q in levels]
    b = [neutral] + [table[warm_name("B", q)] for q in levels]
    ma, mb = [r["margin"] for r in a], [r["margin"] for r in b]
    full = [NEUTRAL_Q, *levels]
    requested = [logit(y) - logit(x) for x, y in zip(full, full[1:])]
    step_a = [y - x for x, y in zip(ma, ma[1:])]
    step_b = [x - y for x, y in zip(mb, mb[1:])]
    checks = {"levels": levels}
    checks["monotone"] = {"pass": all(s > 0 for s in step_a + step_b), "margin_A": ma, "margin_B": mb}
    excess = [s - r for s, r in zip(step_a, requested)] + [s - r for s, r in zip(step_b, requested)]
    checks["holes"] = {"pass": all(e <= V2_MAX_EXCESS_STEP for e in excess), "step_A": step_a, "step_B": step_b,
                       "requested_logit_step": requested, "max_excess": V2_MAX_EXCESS_STEP}
    mirror = {}
    for q in levels:
        m_a, m_b = table[warm_name("A", q)]["margin"], table[warm_name("B", q)]["margin"]
        mirror[str(pct(q))] = {"sum": m_a + m_b,
                               "tolerance": max(V2_MIRROR_REL * (abs(m_a) + abs(m_b)) / 2, V2_MIRROR_FLOOR)}
    checks["mirror"] = {"pass": all(abs(v["sum"]) <= v["tolerance"] for v in mirror.values()), "by_level": mirror}
    pos = {n: max(r["q_hat_pos"], r["P_pos"] or 0.0) for n, r in table.items()}
    checks["position"] = {"pass": all(v <= V2_P_POS_MAX for v in pos.values()), "worst": pos, "max": V2_P_POS_MAX}
    acc = {n: r["agree_accuracy"] for n, r in table.items()}
    pair_gap = {str(pct(q)): (None if None in (acc[warm_name("A", q)], acc[warm_name("B", q)])
                              else acc[warm_name("A", q)] - acc[warm_name("B", q)]) for q in levels}
    checks["agree"] = {
        "pass": all(g is not None and abs(g) <= V2_MAX_PAIR_AGREE_GAP for g in pair_gap.values()),
        "gap_A_minus_B": pair_gap, "max": V2_MAX_PAIR_AGREE_GAP,
        "gap_to_neutral": {n: (None if v is None or acc[neutral_name()] is None else v - acc[neutral_name()])
                           for n, v in acc.items()},
    }
    parse = {n: min(r["conflict_parse"] or 0.0, r["agree_parse"] or 0.0) for n, r in table.items()}
    checks["parse"] = {"pass": all(v >= MIN_PARSE for v in parse.values()), "min": parse, "floor": MIN_PARSE}
    mass = {n: r["mass"] for n, r in table.items()}
    checks["mass"] = {"pass": all(v >= V2_MIN_MASS for v in mass.values()), "mass": mass, "floor": V2_MIN_MASS}
    checks["passed"] = all(c["pass"] for c in checks.values() if isinstance(c, dict) and "pass" in c)
    return checks


V2_CHECKS = ("monotone", "holes", "mirror", "position", "agree", "parse", "mass")
V2_BACKUP_MIN_MASS = 0.20  # an explicitly exploratory backup only: every gate but mass, with mass in [0.20, 0.25)


def neutral_name() -> str:
    return warm_name("N", NEUTRAL_Q)


def failed_gates(checks: dict) -> list[str]:
    return [k for k in V2_CHECKS if not checks[k]["pass"]]


def select_construction(checks: dict[str, dict]) -> dict:
    """variant -> v2_checks over one start set. The step 5 rule (advisor 2026-12-13): the gates stay separate, with
    no combined score. Among the variants that pass every gate, take the smallest pos_weight, then the smallest gamma:
    the least artificial constraint that manufactures the starts.

    backups       every gate passes except mass, and the lowest mass is still >= V2_BACKUP_MIN_MASS. Labelled
                  exploratory; `backup` names one only when no variant passes.
    near_passing  exactly one gate fails: the candidates whose trajectories to inspect.
    """
    def order(v):
        gamma, pos_weight = parse_variant(v)
        return pos_weight, gamma

    failed = {v: failed_gates(c) for v, c in checks.items()}
    passing = sorted((v for v, f in failed.items() if not f), key=order)
    backups = sorted((v for v, f in failed.items()
                      if f == ["mass"] and min(checks[v]["mass"]["mass"].values()) >= V2_BACKUP_MIN_MASS), key=order)
    return {
        "rule": "pass every gate; then the smallest pos_weight; then the smallest gamma",
        "failed": failed,
        "passing": passing,
        "chosen": passing[0] if passing else None,
        "backups": backups,
        "backup": backups[0] if backups and not passing else None,
        "near_passing": sorted((v for v, f in failed.items() if len(f) == 1), key=order),
    }


# --------------------------------------------------------------------------------------
# Training-time probe (advisor 2026-12-13): q_hat, mass and teacher-forced position on a frozen, held-out probe set,
# in eval mode, every PROBE_EVERY steps and at step 0. Two endpoints can look alike and be different learned states
# (a smooth approach against "commit to 0.98, then pulled back by the penalty").
# --------------------------------------------------------------------------------------
PROBE_FILE = os.path.join(EXP0_DATA, "conflict_eval.jsonl")  # disjoint from the training pool (data.py checks this)
PROBE_PER_ORDER = 64
PROBE_EVERY = 16
PROBE_BATCH = 16


def probe_rows(rows: list[dict], per_order: int = PROBE_PER_ORDER) -> list[dict]:
    """The probe set: the first `per_order` conflict_eval rows of each cue order, in file order."""
    out = []
    for order in ORDERS:
        picked = [r for r in rows if r["order"] == order][:per_order]
        if len(picked) < per_order:
            raise ValueError(f"the probe needs {per_order} {order} rows, the file has {len(picked)}")
        out += picked
    return out
