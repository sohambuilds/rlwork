"""The yes/no check (claim C2, README 11; docs/icml_plan_2026-12-16.md section 2): does agree-only training from a GRADED
start make the start's own strategy take over on held-out conflict prompts?

This module holds everything that was fixed before any outcome was read, and nothing in it needs torch:
  * the 24 starts and the arms, the rule that selects them, and the order of replacements;
  * the one training set: the pooled screening rule;
  * the per-start launch gate;
  * the readouts on the clean conflict prompts;
  * the yes / grey / no rule.
The driver is scripts/c2.py. Experiment 0's roots and the soft-label runs are only read; everything new goes to
data/C2, runs/C2, results/C2 and plots/C2.
"""

import math
import os
from statistics import median

from . import config

DIFFICULTY = "L3"
DATA = os.path.join("data", "C2")
RUNS = os.path.join("runs", "C2")
RESULTS = os.path.join("results", "C2")
PLOTS = os.path.join("plots", "C2")
STARTS_DIR = os.path.join(RUNS, "starts")  # merged starts, one directory each
SEEDS_REPORT = os.path.join("results", "P3_basin", "seeds_init_report.json")
SWEEP_REPORT = os.path.join("results", "P3_basin", "sweep_report.json")
PURPOSE = "c2"
METHODS = ("grpo", "sft")

# --------------------------------------------------------------------------------------
# Starts (plan 2.2). Candidates: every init-seed run (Part B1) and every A / B sweep run (Part A).
# --------------------------------------------------------------------------------------
BINS = ((0.7, 1.4), (1.4, 2.1), (2.1, 3.1), (3.1, 4.2))  # oriented margin, nats, [lo, hi)
MIXED_BINS = 2  # the first two bins: the 12 mixed starts the rule is applied to
MAX_POSITION = 0.10
MIN_MASS = 0.25
ROLES = ("low", "median", "high")  # the lowest-, median- and highest-mass run of a cell
# what select_starts() gives on the frozen reports; pinned so that the choice is in git before anything trains
SELECTED = {
    "A1": ("A63_i11", "A63_i18", "A62_i13"), "B1": ("B63_i04", "B64_i02", "B61"),
    "A2": ("A62_i03", "A62_i12", "A63_i16"), "B2": ("B62_i14", "B62_i09", "B64_i15"),
    "A3": ("A64_i11", "A62_i20", "A62_i17"), "B3": ("B65_i17", "B64_i12", "B65_i03"),
    "A4": ("A65_i17", "A66_i08", "A66_i02"), "B4": ("B66_i07", "B64_i04", "B64_i03"),
}
# The second arm: same protocol, same training set, never part of the rule. The positional runs are the two init-seed
# runs per side with the highest teacher-forced position (mass >= MIN_MASS).
BASE = "base"
NEUTRAL = "N50"
POSITIONAL = ("A63_i20", "A64_i17", "B63_i14", "B62_i03")
ARMS = (BASE, NEUTRAL, *POSITIONAL)

# --------------------------------------------------------------------------------------
# The one training set (plan 2.2): one rollout per candidate prompt from each of the 24 starts
# --------------------------------------------------------------------------------------
SCREEN_CHUNK = config.SCREEN_CHUNK  # 600 pool prompts, 300 of each cue order
SCREEN_CHUNKS = 8  # 4800 prompts; about 38% are kept on the starts' existing agree samples, 1440 are needed
SCREEN_KEEP = (5, 19)  # solved by 5 .. 19 of the 24
SCREEN_SEED_BASE = config.SEED + 20000  # + 1000 * (index of the start) + chunk: independent draws for every start
GATE_SAMPLES = config.CONFIRM_SAMPLES  # 16 per training prompt, two GRPO-sized groups, a seed unused by screening
MAX_MERGE_SHIFT = 0.20  # nats: a merged (bf16) start whose margin moved more is no longer the start selected

# --------------------------------------------------------------------------------------
# Evaluation (plan 2.2 / 2.3)
# --------------------------------------------------------------------------------------
EVAL_STEPS = tuple(range(0, 121, 10))  # the 13 evaluated checkpoints
ENDPOINTS = (0, 120)
CONFLICT_SAMPLES = 16  # per conflict prompt at the endpoints: S as a check needs less noise than Experiment 0's 4
CLEAN_MIN_DISTANCE = 10  # clean conflict prompts: readings MORE than this apart ...
CLEAN_MIN_DIGITS = 2  # ... and answers that differ in at least this many digits
N_CLEAN = 384
LEAN = 1.0  # nats: a prompt "leans" when its own-side margin is beyond +- this

# --------------------------------------------------------------------------------------
# The rule (plan 2.4), applied to the GRPO runs of the 12 mixed starts
# --------------------------------------------------------------------------------------
N_MIXED = 12
MIN_RISING = 10
GREY_RISING = (8, 9)
MIN_MEDIAN = 0.10
GREY_MEDIAN = 0.05
MIN_SIDE_MEDIAN = 0.05


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------
def cell_id(side: str, b: int) -> str:
    return f"{side}{b + 1}"


def eligible(row: dict) -> bool:
    return row["q_hat_pos"] <= MAX_POSITION and row["mass"] >= MIN_MASS


def cells(rows: list[dict]) -> dict[str, list[dict]]:
    """cell -> its eligible candidates by ascending mass (ties by name)."""
    out = {}
    for b, (lo, hi) in enumerate(BINS):
        for side in ("A", "B"):
            out[cell_id(side, b)] = sorted((r for r in rows if r["side"] == side and eligible(r)
                                            and lo <= r["oriented_margin"] < hi), key=lambda r: (r["mass"], r["name"]))
    return out


def role_index(role: str, n: int) -> int:
    return {"low": 0, "median": (n - 1) // 2, "high": n - 1}[role]


def select_starts(rows: list[dict]) -> dict[str, tuple]:
    """cell -> (lowest-, median-, highest-mass run); for an even count the median is the lower of the middle two."""
    out = {}
    for cell, ranked in cells(rows).items():
        if len(ranked) < len(ROLES):
            raise ValueError(f"cell {cell} has {len(ranked)} eligible runs")
        out[cell] = tuple(ranked[role_index(role, len(ranked))]["name"] for role in ROLES)
    return out


def select_positional(rows: list[dict]) -> tuple:
    """The two init-seed runs per side with the highest position (A first)."""
    out = []
    for side in ("A", "B"):
        c = sorted((r for r in rows if r["side"] == side and "_i" in r["name"] and r["mass"] >= MIN_MASS
                    and r["q_hat_pos"] > MAX_POSITION), key=lambda r: (-r["q_hat_pos"], r["name"]))
        out += [r["name"] for r in c[:2]]
    return tuple(out)


def next_in_cell(ranked: list[str], role: str, used: set) -> str | None:
    """The replacement of a start that failed its gate: the unused run of its cell nearest in mass rank to the role's
    own place (low: next higher mass; high: next lower; median: nearest rank, the higher mass first). None: exhausted."""
    home = role_index(role, len(ranked))
    for i in sorted(range(len(ranked)), key=lambda i: (abs(i - home), -i)):
        if ranked[i] not in used:
            return ranked[i]
    return None


def planned_starts(replacements: list[dict] = ()) -> list[dict]:
    """The 24 starts in order (bin by bin, A then B, low / median / high), after any gate replacements:
    {"name", "side", "cell", "role", "mixed"}."""
    names = {(c, r): n for c, picks in SELECTED.items() for r, n in zip(ROLES, picks)}
    for rep in replacements:
        key = (rep["cell"], rep["role"])
        if names.get(key) != rep["old"]:
            raise ValueError(f"replacement {rep} does not fit the current starts")
        names[key] = rep["new"]
    return [{"name": names[(cell_id(s, b), r)], "side": s, "cell": cell_id(s, b), "role": r, "mixed": b < MIXED_BINS}
            for b in range(len(BINS)) for s in ("A", "B") for r in ROLES]


def source_adapter(name: str) -> str | None:
    """The trained adapter a start is merged from; None for the base model."""
    if name == BASE:
        return None
    return os.path.join("runs", "P3_basin", "seeds_init" if "_i" in name else "sweep", name, "final")


def start_dir(name: str) -> str:
    return "/".join(("runs", "C2", "starts", name))


def run_name(method: str, start: str) -> str:
    if method not in METHODS:
        raise ValueError(f"no method {method!r}")
    return f"{method}_{start}"


def parse_run(name: str) -> tuple[str, str]:
    method, _, start = name.partition("_")
    if method not in METHODS or not start:
        raise ValueError(f"not a C2 run: {name!r} (e.g. grpo_A63_i11)")
    return method, start


def run_dir(method: str, start: str) -> str:
    return os.path.join(RUNS, "train", run_name(method, start))


def eval_dir(method: str, start: str) -> str:
    return os.path.join(RESULTS, "train", run_name(method, start))


def training_jobs(starts: list[dict], arms=ARMS) -> list[tuple[str, str]]:
    """(method, start), the runs the rule needs first: GRPO on the mixed starts, GRPO on the rest, the arms, then SFT."""
    mixed = [s["name"] for s in starts if s["mixed"]]
    rest = [s["name"] for s in starts if not s["mixed"]]
    return [(m, n) for m in METHODS for n in (*mixed, *rest, *arms)]


# --------------------------------------------------------------------------------------
# Screening and the launch gate
# --------------------------------------------------------------------------------------
def screen_seed(index: int, chunk: int) -> int:
    return SCREEN_SEED_BASE + 1000 * index + chunk


def pooled_set(pool: list[dict], solved: list[int], per_order: int = config.N_RL_TRAIN // 2) -> dict:
    """pool prompts in pool order with the number of the 24 starts that solved each -> the first per_order kept prompts of
    each cue order, the yield, and whether both orders are full."""
    lo, hi = SCREEN_KEEP
    kept = [r for r, s in zip(pool, solved) if lo <= s <= hi]
    kl, lk = ([r for r in kept if r["order"] == o] for o in ("KL", "LK"))
    hist = [0] * 25
    for s in solved:
        hist[s] += 1
    return {"kl": kl[:per_order], "lk": lk[:per_order], "enough": min(len(kl), len(lk)) >= per_order,
            "kept": {"KL": len(kl), "LK": len(lk)}, "screened": len(solved),
            "yield": len(kept) / len(solved) if solved else None, "solved_histogram": hist}


def launch_fails(reward: dict) -> list[str]:
    """Experiment 0's launch gate for one start: mean reward, share of 8-rollout groups with varied rewards, parse rate."""
    lo, hi = config.REWARD_RANGE
    varied = 1 - reward["zero_std_by_group_size"][str(config.NUM_GENERATIONS)]
    fails = []
    if not lo < reward["mean_reward"] < hi:
        fails.append(f"mean reward {reward['mean_reward']:.3f} outside ({lo}, {hi})")
    if varied < 1 - config.MAX_ZERO_STD_FRACTION:
        fails.append(f"only {varied:.3f} of the {config.NUM_GENERATIONS}-rollout groups have varied rewards")
    if reward["format_parse_rate"] < config.MIN_PARSE_RATE:
        fails.append(f"parse rate {reward['format_parse_rate']:.3f} < {config.MIN_PARSE_RATE}")
    return fails


def merge_fails(pre: dict, post: dict) -> list[str]:
    """Is the merged model still the start that was selected? (teacher-forced readouts before and after the merge)"""
    fails = []
    if post["q_hat_pos"] > MAX_POSITION:
        fails.append(f"position {post['q_hat_pos']:.3f} after the merge")
    if post["mass"] < MIN_MASS:
        fails.append(f"mass {post['mass']:.3f} after the merge")
    if abs(post["margin"] - pre["margin"]) > MAX_MERGE_SHIFT:
        fails.append(f"the merge moved the margin {pre['margin']:+.2f} -> {post['margin']:+.2f}")
    return fails


# --------------------------------------------------------------------------------------
# Readouts on the clean conflict prompts
# --------------------------------------------------------------------------------------
def digits_differ(u: int, v: int) -> int | None:
    su, sv = str(u), str(v)
    return None if len(su) != len(sv) else sum(a != b for a, b in zip(su, sv))


def clean_ids(conflict_rows: list[dict]) -> set:
    """Conflict prompts whose alternative is neither a near-miss nor a one-digit slip of the preferred answer."""
    out = set()
    for r in conflict_rows:
        d = digits_differ(r["answer_kite"], r["answer_lamp"])
        if abs(r["kite"] - r["lamp"]) > CLEAN_MIN_DISTANCE and (d is None or d >= CLEAN_MIN_DIGITS):
            out.add(r["id"])
    return out


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def own_margins(records: list[dict], side: str, keep: set) -> dict[str, float]:
    """prompt id -> margin toward the start's own strategy (A: KITE, B: LAMP), teacher-forced, on the prompts in keep."""
    sign = {"A": 1.0, "B": -1.0}[side]
    out = {r["id"]: sign * (r["lp_kite"] - r["lp_lamp"]) for r in records
           if r["task"] == "logprob_conflict" and r["id"] in keep}
    if set(out) != set(keep):
        raise ValueError(f"log-probs for {len(out)} of {len(keep)} prompts")
    return out


def teacher_forced(records: list[dict], side: str, keep: set) -> dict:
    """share     mean over prompts of p(own answer) / (p(own) + p(other)): the primary readout
    margin    mean own-side margin
    position  |mean KITE share on KITE-first prompts - on LAMP-first prompts|
    mass      mean p(KITE answer) + p(LAMP answer)"""
    own = own_margins(records, side, keep)
    rows = [r for r in records if r["task"] == "logprob_conflict" and r["id"] in keep]
    kite = {o: mean(sigmoid(r["lp_kite"] - r["lp_lamp"]) for r in rows if r["order"] == o) for o in ("KL", "LK")}
    return {"share": mean(sigmoid(m) for m in own.values()), "margin": mean(own.values()),
            "position": abs(kite["KL"] - kite["LK"]),
            "first_share": (kite["KL"] + 1 - kite["LK"]) / 2,  # the first-listed reading's share
            "mass": mean(math.exp(r["lp_kite"]) + math.exp(r["lp_lamp"]) for r in rows), "n": len(rows)}


def sampled_share(records: list[dict], side: str, keep: set) -> dict:
    """S toward the start's own strategy on the prompts in keep, order-balanced as in Experiment 0."""
    rows = [r for r in records if r["task"] == "conflict" and r["id"] in keep]
    rate, n = {}, 0
    for o in ("KL", "LK"):
        k = sum(r["classification"] == "KITE" for r in rows if r["order"] == o)
        la = sum(r["classification"] == "LAMP" for r in rows if r["order"] == o)
        if not k + la:
            return {"S": None, "n_classifiable": 0, "n": len(rows)}
        rate[o], n = k / (k + la), n + k + la
    s = (rate["KL"] + rate["LK"]) / 2
    return {"S": s if side == "A" else 1 - s, "n_classifiable": n, "n": len(rows)}


def regression(start: dict[str, float], final: dict[str, float]) -> dict:
    """Per prompt, final own margin = a + b x starting own margin (least squares). b scales each prompt's own leaning, a
    moves every prompt toward the start's strategy."""
    ids = sorted(start)
    x, y = [start[i] for i in ids], [final[i] for i in ids]
    mx, my = mean(x), mean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sxx
    a = my - b * mx
    syy = sum((v - my) ** 2 for v in y)
    resid = sum((v - a - b * u) ** 2 for u, v in zip(x, y))
    return {"a": a, "b": b, "r2": 1 - resid / syy if syy else None}


def takeover(start: dict[str, float], final: dict[str, float]) -> dict:
    """Of the prompts that leaned against the start by more than LEAN nats, how many end on its side; and the reverse."""
    against = [i for i in start if start[i] < -LEAN]
    for_ = [i for i in start if start[i] > LEAN]
    return {"against": len(against), "won": sum(final[i] > 0 for i in against),
            "toward": len(for_), "lost": sum(final[i] < 0 for i in for_)}


def composition(own: dict[str, float], order: dict[str, str]) -> dict:
    """What a start is made of (plan 2.1a): the spread of its per-prompt margins, the share of prompts leaning against it,
    and the share of the spread explained by cue order."""
    vals = list(own.values())
    m = mean(vals)
    var = mean((v - m) ** 2 for v in vals)
    groups = [[v for i, v in own.items() if order[i] == o] for o in ("KL", "LK")]
    between = sum(len(g) * (mean(g) - m) ** 2 for g in groups) / len(vals)
    return {"margin": m, "sd": math.sqrt(var), "share": mean(sigmoid(v) for v in vals), "share_if_alike": sigmoid(m),
            "against": mean(v < -LEAN for v in vals), "undecided": mean(abs(v) <= LEAN for v in vals),
            "order_r2": between / var if var else 0.0}


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------
def verdict(rows: list[dict]) -> dict:
    """rows: the GRPO runs of the 12 mixed starts, each {"name", "side", "rise" (own-side share, step 120 minus step 0),
    "s_rise" (the same for sampled S), "position" (at step 120)}.

    A run that ends with position above MAX_POSITION counts as not positive: it is not rising, its rise enters the
    medians as 0 (or as measured, if it fell), and it does not count toward condition 4."""
    if len(rows) != N_MIXED or sorted(r["side"] for r in rows) != ["A"] * 6 + ["B"] * 6:
        raise ValueError(f"the rule needs the {N_MIXED} mixed starts, 6 per side")
    if any(r["s_rise"] is None for r in rows):
        raise ValueError("a run has no classifiable sampled answers")
    used = []
    for r in rows:
        positional = r["position"] > MAX_POSITION
        rise = min(r["rise"], 0.0) if positional else r["rise"]
        used.append({**r, "positional": positional, "counted_rise": rise, "rising": rise > 0,
                     "s_rising": r["s_rise"] > 0 and not positional})
    rising = sum(r["rising"] for r in used)
    med = median(r["counted_rise"] for r in used)
    side = {s: median(r["counted_rise"] for r in used if r["side"] == s) for s in ("A", "B")}
    s_rising = sum(r["s_rising"] for r in used)
    conditions = {
        f"1. the share rises in >= {MIN_RISING} of {N_MIXED}": rising >= MIN_RISING,
        f"2. the median rise is >= {MIN_MEDIAN}": med >= MIN_MEDIAN,
        f"3. each side's median rise is >= {MIN_SIDE_MEDIAN}": min(side.values()) >= MIN_SIDE_MEDIAN,
        f"4. the sampled share rises in >= {MIN_RISING} of {N_MIXED}": s_rising >= MIN_RISING,
    }
    if all(conditions.values()):
        outcome = "YES"
    elif rising in GREY_RISING or (rising >= MIN_RISING and GREY_MEDIAN <= med < MIN_MEDIAN):
        outcome = "GREY"
    else:
        outcome = "NO"
    return {"outcome": outcome, "conditions": conditions, "rising": rising, "median": med, "side_median": side,
            "s_rising": s_rising, "runs": used}
