"""Deterministic dataset construction.

Per difficulty `d`, `write_experiment(d)` writes to data/<d>/:

    rl_pool.jsonl           agree prompts (KITE == LAMP) in a fixed random order, alternating KL/LK;
                            the candidates for boundary screening (scripts/screen.py)
    agree_eval.jsonl        UNFILTERED agree prompts for general competence; never screened
    conflict_eval.jsonl     KITE != LAMP; exactly order-balanced; KITE/LAMP answers have equal digit count
    sft_warm_A{m}.jsonl     warm-start SFT: m% KITE labels on the conflict pool (per order stratum)
    sft_warm_B{m}.jsonl     exact per-example complement of A{m}
    sft_warm_N50.jsonl      neutral: 50% KITE labels within each order stratum
    sft_warm_slots.jsonl    slot-by-slot metadata shared by every warm dataset (for verification)
    warm_pool.jsonl         the conflict pool with its per-stratum label rank

After screening, `write_filtered(d, rows)` adds:

    rl_train_filtered.jsonl the 1440 boundary prompts GRPO walks in order (6 KL + 6 LK per step)
    sft_control.jsonl       the same prompts, same order, with the unique correct answer as completion

`write_calibration()` writes data/calibration/<d>.jsonl for every difficulty.

Every warm dataset has the same prompts in the same 512 slots (anchors at identical positions with
identical labels); datasets differ only in which of the two answers a conflict slot is labelled with.
"""

import json
import os
import random
from dataclasses import dataclass, field

from . import config
from .task import ORDERS, answer_string, make_prompt, transform

KITE = "KITE"
LAMP = "LAMP"


# ----------------------------------------------------------------------------------------
# jsonl helpers (LF line endings so hashes match across Windows and Linux)
# ----------------------------------------------------------------------------------------
def write_jsonl(path: str, rows) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------------------
# Single examples
# ----------------------------------------------------------------------------------------
def make_row(
    rng: random.Random,
    difficulty: str,
    *,
    conflict: bool,
    order: str,
    idx: str,
    equal_length: bool = False,
) -> dict:
    cfg = config.DIFFICULTIES[difficulty]
    (x_lo, x_hi), (a_lo, a_hi), (b_lo, b_hi) = cfg["x"], cfg["a"], cfg["b"]
    while True:
        a = rng.randint(a_lo, a_hi)
        b = rng.randint(b_lo, b_hi)
        kite = rng.randint(x_lo, x_hi)
        if conflict:
            lamp = rng.randint(x_lo, x_hi - 1)
            if lamp >= kite:
                lamp += 1
        else:
            lamp = kite
        answer_kite = transform(kite, a, b)
        answer_lamp = transform(lamp, a, b)
        if equal_length and len(str(answer_kite)) != len(str(answer_lamp)):
            continue
        break

    return {
        "id": idx,
        "difficulty": difficulty,
        "prompt": [
            {"role": "user", "content": make_prompt(kite, lamp, a, b, order)}
        ],
        "kite": kite,
        "lamp": lamp,
        "a": a,
        "b": b,
        "order": order,
        "answer_kite": answer_kite,
        "answer_lamp": answer_lamp,
        "target": None if conflict else answer_kite,
        "conflict": conflict,
    }


def task_key(row: dict) -> tuple:
    """Order-insensitive identity: (KITE=3, LAMP=7) and (KITE=7, LAMP=3) count as the same task."""
    lo, hi = sorted((row["kite"], row["lamp"]))
    return (lo, hi, row["a"], row["b"])


def make_unique(
    rng: random.Random,
    difficulty: str,
    n: int,
    *,
    conflict: bool,
    prefix: str,
    seen: set,
    equal_length: bool = False,
) -> list[dict]:
    """n rows, unique against `seen`, with cue order alternating KL, LK, KL, ... (exact balance)."""
    rows = []
    attempts = 0
    while len(rows) < n:
        attempts += 1
        if attempts > 1000 * n:
            raise RuntimeError(f"could not draw {n} unique rows for {prefix}/{difficulty}")
        order = ORDERS[len(rows) % 2]
        row = make_row(
            rng,
            difficulty,
            conflict=conflict,
            order=order,
            idx=f"{prefix}_{len(rows)}",
            equal_length=equal_length,
        )
        key = task_key(row)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------
# Mirrored mixed-label warm-start datasets
# ----------------------------------------------------------------------------------------
def stratum_ranks(pool: list[dict], rng: random.Random) -> list[int]:
    """Random rank of each pool row within its order stratum. Mixture m labels rank < m% as KITE."""
    ranks = [None] * len(pool)
    for order in ORDERS:
        members = [i for i, row in enumerate(pool) if row["order"] == order]
        rng.shuffle(members)
        for rank, i in enumerate(members):
            ranks[i] = rank
    return ranks


def kite_set(pool: list[dict], ranks: list[int], mixture: int) -> set[int]:
    """Indices of pool rows labelled KITE in the A-side dataset for `mixture` percent."""
    chosen = set()
    for order in ORDERS:
        members = [i for i, row in enumerate(pool) if row["order"] == order]
        size = len(members)
        if (mixture * size) % 100:
            raise ValueError(f"mixture {mixture}% of stratum size {size} is not an integer")
        k = mixture * size // 100
        chosen.update(i for i in members if ranks[i] < k)
    return chosen


def slot_sequence(n_conflict: int, n_anchor: int, rng: random.Random) -> list[tuple[str, int]]:
    """Fixed interleaving of anchors (evenly spaced) and a fixed shuffle of the conflict pool."""
    total = n_conflict + n_anchor
    anchor_positions = {int((k + 0.5) * total / n_anchor) for k in range(n_anchor)}
    assert len(anchor_positions) == n_anchor
    conflict_order = list(range(n_conflict))
    rng.shuffle(conflict_order)
    seq = []
    next_anchor, next_conflict = 0, 0
    for pos in range(total):
        if pos in anchor_positions:
            seq.append(("anchor", next_anchor))
            next_anchor += 1
        else:
            seq.append(("conflict", conflict_order[next_conflict]))
            next_conflict += 1
    return seq


def _message(value: int) -> list[dict]:
    return [{"role": "assistant", "content": answer_string(value)}]


def build_warm_dataset(
    pool: list[dict],
    anchors: list[dict],
    slots: list[tuple[str, int]],
    kite_indices: set[int],
    side: str,
) -> list[dict]:
    """Rows with metadata. side='A': KITE on kite_indices; side='B': LAMP on kite_indices."""
    rows = []
    for kind, j in slots:
        if kind == "anchor":
            src = anchors[j]
            label = "AGREE"
            value = src["target"]
        else:
            src = pool[j]
            in_set = j in kite_indices
            label = KITE if (in_set == (side == "A")) else LAMP
            value = src["answer_kite"] if label == KITE else src["answer_lamp"]
        rows.append(
            {
                "prompt": src["prompt"],
                "completion": _message(value),
                "_kind": kind,
                "_source_id": src["id"],
                "_order": src["order"],
                "_label": label,
            }
        )
    return rows


def strip_meta(rows: list[dict]) -> list[dict]:
    return [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]


# ----------------------------------------------------------------------------------------
# Whole experiment
# ----------------------------------------------------------------------------------------
@dataclass
class Experiment:
    difficulty: str
    rl_pool: list[dict]
    agree_eval: list[dict]
    conflict_eval: list[dict]
    warm_pool: list[dict]
    warm_anchors: list[dict]
    ranks: list[int]
    slots: list[tuple[str, int]]
    warm: dict[str, list[dict]] = field(default_factory=dict)  # name -> rows with metadata
    kite_sets: dict[int, set[int]] = field(default_factory=dict)


def warm_name(side: str, mixture: int) -> str:
    return f"{side}{mixture}"


def build_experiment(difficulty: str, n_pool: int = config.N_RL_POOL) -> Experiment:
    """The evaluation and warm-start sets are drawn first, the RL pool last, so that they do not depend on
    the pool size, and a larger pool only appends rows (the first n rows never change)."""
    if difficulty not in config.DIFFICULTIES:
        raise ValueError(difficulty)
    n_agree = n_pool + config.N_AGREE_EVAL + config.N_WARM_AGREE
    universe = config.agree_universe(difficulty)
    if n_agree > 0.75 * universe:
        raise ValueError(
            f"{difficulty} has {universe} distinct agree tasks; {n_agree} unique agree rows would exhaust it. "
            f"The pilot is fixed at {config.DIFFICULTY}; use a smaller n_pool for other levels."
        )
    seed = config.SEED
    seen: set = set()

    agree_eval = make_unique(
        random.Random(seed + 20), difficulty, config.N_AGREE_EVAL,
        conflict=False, prefix="agree_eval", seen=seen,
    )
    conflict_eval = make_unique(
        random.Random(seed + 30), difficulty, config.N_CONFLICT_EVAL,
        conflict=True, prefix="conflict_eval", seen=seen, equal_length=True,
    )
    warm_pool = make_unique(
        random.Random(seed + 40), difficulty, config.N_WARM_CONFLICT,
        conflict=True, prefix="warm_conflict", seen=seen,
    )
    warm_anchors = make_unique(
        random.Random(seed + 50), difficulty, config.N_WARM_AGREE,
        conflict=False, prefix="warm_agree", seen=seen,
    )
    rl_pool = make_unique(
        random.Random(seed + 10), difficulty, n_pool,
        conflict=False, prefix="rl", seen=seen,
    )

    ranks = stratum_ranks(warm_pool, random.Random(seed + 60))
    slots = slot_sequence(len(warm_pool), len(warm_anchors), random.Random(seed + 70))

    exp = Experiment(
        difficulty=difficulty,
        rl_pool=rl_pool,
        agree_eval=agree_eval,
        conflict_eval=conflict_eval,
        warm_pool=warm_pool,
        warm_anchors=warm_anchors,
        ranks=ranks,
        slots=slots,
    )

    for m in (*config.MIXTURES, config.NEUTRAL_MIXTURE):
        exp.kite_sets[m] = kite_set(warm_pool, ranks, m)
    for m in config.MIXTURES:
        for side in ("A", "B"):
            exp.warm[warm_name(side, m)] = build_warm_dataset(
                warm_pool, warm_anchors, slots, exp.kite_sets[m], side
            )
    exp.warm["N50"] = build_warm_dataset(
        warm_pool, warm_anchors, slots, exp.kite_sets[config.NEUTRAL_MIXTURE], "A"
    )
    return exp


def sft_control_rows(rl_train: list[dict]) -> list[dict]:
    return [{"prompt": r["prompt"], "completion": _message(r["target"])} for r in rl_train]


def experiment_dir(difficulty: str, root: str = "data") -> str:
    return os.path.join(root, difficulty)


POOL_FILE = "rl_pool.jsonl"
FILTERED_FILE = "rl_train_filtered.jsonl"
CONTROL_FILE = "sft_control.jsonl"


def write_experiment(exp: Experiment, root: str = "data") -> list[str]:
    out = experiment_dir(exp.difficulty, root)
    paths = []

    def put(name, rows):
        path = os.path.join(out, name)
        write_jsonl(path, rows)
        paths.append(path)

    put(POOL_FILE, exp.rl_pool)
    put("agree_eval.jsonl", exp.agree_eval)
    put("conflict_eval.jsonl", exp.conflict_eval)
    for name, rows in exp.warm.items():
        put(f"sft_warm_{name}.jsonl", strip_meta(rows))

    slot_rows = []
    for pos, (kind, j) in enumerate(exp.slots):
        src = exp.warm_anchors[j] if kind == "anchor" else exp.warm_pool[j]
        slot_rows.append(
            {
                "slot": pos,
                "kind": kind,
                "source_id": src["id"],
                "order": src["order"],
                "answer_kite": src["answer_kite"],
                "answer_lamp": src["answer_lamp"],
                "rank": None if kind == "anchor" else exp.ranks[j],
            }
        )
    put("sft_warm_slots.jsonl", slot_rows)
    put(
        "warm_pool.jsonl",
        [{**row, "rank": exp.ranks[i]} for i, row in enumerate(exp.warm_pool)],
    )
    put("warm_anchors.jsonl", exp.warm_anchors)
    return paths


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _parse_completion(row: dict) -> int:
    from .task import parse_answer

    value = parse_answer(row["completion"][0]["content"])
    _check(value is not None, f"unparseable SFT completion: {row['completion']}")
    return value


def verify_experiment_files(difficulty: str, root: str = "data") -> list[str]:
    """Re-read the written files and check every design invariant. Raises AssertionError on failure."""
    d = experiment_dir(difficulty, root)
    load = lambda name: read_jsonl(os.path.join(d, name))  # noqa: E731
    passed = []

    rl = load(POOL_FILE)
    agree = load("agree_eval.jsonl")
    conflict = load("conflict_eval.jsonl")
    pool = load("warm_pool.jsonl")
    anchors = load("warm_anchors.jsonl")
    slots = load("sft_warm_slots.jsonl")

    # Agree sets: strategies are confounded.
    for name, rows in (("rl_pool", rl), ("agree_eval", agree), ("warm_anchors", anchors)):
        for r in rows:
            _check(r["kite"] == r["lamp"], f"{name}: KITE != LAMP in {r['id']}")
            _check(r["answer_kite"] == r["answer_lamp"] == r["target"], f"{name}: answers differ in {r['id']}")
            _check(not r["conflict"], f"{name}: conflict row {r['id']}")
    passed.append("all RL-pool / agree-eval / anchor rows are strategy-confounded (KITE == LAMP)")

    # Conflict sets: strategies are distinguishable.
    for name, rows in (("conflict_eval", conflict), ("warm_pool", pool)):
        for r in rows:
            _check(r["kite"] != r["lamp"], f"{name}: KITE == LAMP in {r['id']}")
            _check(r["answer_kite"] != r["answer_lamp"], f"{name}: identical answers in {r['id']}")
            _check(r["target"] is None and r["conflict"], f"{name}: bad conflict row {r['id']}")
    for r in conflict:
        _check(len(str(r["answer_kite"])) == len(str(r["answer_lamp"])),
               f"conflict_eval: unequal answer digit count in {r['id']}")
    passed.append("every conflict row distinguishes KITE/LAMP; conflict_eval answers have equal digit count")

    # Cue-order balance.
    for name, rows in (("rl_pool", rl), ("agree_eval", agree), ("conflict_eval", conflict),
                       ("warm_pool", pool), ("warm_anchors", anchors)):
        n_kl = sum(r["order"] == "KL" for r in rows)
        _check(n_kl * 2 == len(rows), f"{name}: {n_kl} KITE-first of {len(rows)}")
    for k in range(0, len(rl), config.SCREEN_CHUNK):
        chunk = rl[k:k + config.SCREEN_CHUNK]
        _check(sum(r["order"] == "KL" for r in chunk) * 2 == len(chunk), f"rl_pool: chunk at {k} unbalanced")
    passed.append("cue order exactly balanced in every set and within every screening chunk of the pool")

    # Uniqueness and disjointness (order-insensitive task identity).
    seen: dict = {}
    for name, rows in (("rl_pool", rl), ("agree_eval", agree), ("conflict_eval", conflict),
                       ("warm_pool", pool), ("warm_anchors", anchors)):
        for r in rows:
            key = task_key(r)
            _check(key not in seen, f"task overlap: {name}/{r['id']} duplicates {seen.get(key)}")
            seen[key] = f"{name}/{r['id']}"
    passed.append("no task overlap within or across rl_pool / agree_eval / conflict_eval / warm pools")

    # Warm datasets: identical prompts per slot; mirrored labels; exact per-stratum mixtures; nesting.
    by_id = {r["id"]: r for r in pool + anchors}
    names = [warm_name(s, m) for m in config.MIXTURES for s in ("A", "B")] + ["N50"]
    warm = {n: load(f"sft_warm_{n}.jsonl") for n in names}
    total = config.N_WARM_CONFLICT + config.N_WARM_AGREE
    labels: dict[str, list[str | None]] = {}
    for n, rows in warm.items():
        _check(len(rows) == total, f"{n}: {len(rows)} rows")
        lab = []
        for slot, row in zip(slots, rows):
            src = by_id[slot["source_id"]]
            _check(row["prompt"] == src["prompt"], f"{n}: prompt mismatch at slot {slot['slot']}")
            value = _parse_completion(row)
            if slot["kind"] == "anchor":
                _check(value == src["target"], f"{n}: anchor label wrong at slot {slot['slot']}")
                lab.append(None)
            else:
                _check(value in (src["answer_kite"], src["answer_lamp"]), f"{n}: label not KITE/LAMP")
                lab.append(KITE if value == src["answer_kite"] else LAMP)
        labels[n] = lab

    conflict_slots = [i for i, s in enumerate(slots) if s["kind"] == "conflict"]
    strata = {o: [i for i in conflict_slots if slots[i]["order"] == o] for o in ORDERS}

    def kite_frac(name, order):
        idx = strata[order]
        return sum(labels[name][i] == KITE for i in idx) / len(idx)

    for m in config.MIXTURES:
        a, b = labels[warm_name("A", m)], labels[warm_name("B", m)]
        for i in conflict_slots:
            _check(a[i] != b[i], f"A{m}/B{m} not complementary at slot {i}")
        for o in ORDERS:
            _check(abs(kite_frac(warm_name("A", m), o) - m / 100) < 1e-12, f"A{m} {o} fraction")
            _check(abs(kite_frac(warm_name("B", m), o) - (100 - m) / 100) < 1e-12, f"B{m} {o} fraction")
    for o in ORDERS:
        _check(abs(kite_frac("N50", o) - 0.5) < 1e-12, f"N50 {o} fraction")
    chain = ["N50"] + [warm_name("A", m) for m in sorted(config.MIXTURES)]
    for lo, hi in zip(chain, chain[1:]):
        for i in conflict_slots:
            _check(not (labels[lo][i] == KITE and labels[hi][i] != KITE), f"{lo} not nested in {hi}")
    passed.append(
        "warm datasets: identical prompts per slot, A/B complementary on every conflict slot, "
        "exact KITE fraction within each cue order, nested KITE sets (N50 < A55 < ... < A90)"
    )
    return passed


# ----------------------------------------------------------------------------------------
# The boundary-filtered RL set (built by scripts/screen.py select)
# ----------------------------------------------------------------------------------------
def interleave_orders(kl_rows: list[dict], lk_rows: list[dict]) -> list[dict]:
    """KL, LK, KL, LK, ...: every GRPO step (12 consecutive prompts) gets 6 of each cue order."""
    if len(kl_rows) != len(lk_rows):
        raise ValueError(f"{len(kl_rows)} KL vs {len(lk_rows)} LK rows")
    _check(all(r["order"] == "KL" for r in kl_rows) and all(r["order"] == "LK" for r in lk_rows),
           "interleave_orders: rows in the wrong order list")
    return [r for pair in zip(kl_rows, lk_rows) for r in pair]


def write_filtered(difficulty: str, rows: list[dict], root: str = "data") -> list[str]:
    d = experiment_dir(difficulty, root)
    paths = [os.path.join(d, FILTERED_FILE), os.path.join(d, CONTROL_FILE)]
    write_jsonl(paths[0], rows)
    write_jsonl(paths[1], sft_control_rows(rows))
    return paths


def verify_filtered_files(difficulty: str, root: str = "data", n_expected: int = config.N_RL_TRAIN) -> list[str]:
    """Structural checks on the filtered set. (The boundary criterion itself is applied and recorded by
    screen.py select; it depends on sampled outcomes that are not stored here.)"""
    d = experiment_dir(difficulty, root)
    rows = read_jsonl(os.path.join(d, FILTERED_FILE))
    control = read_jsonl(os.path.join(d, CONTROL_FILE))
    pool = {r["id"]: r for r in read_jsonl(os.path.join(d, POOL_FILE))}
    passed = []

    _check(len(rows) == n_expected, f"{FILTERED_FILE}: {len(rows)} rows, expected {n_expected}")
    _check(len({r["id"] for r in rows}) == len(rows), f"{FILTERED_FILE}: duplicate ids")
    for r in rows:
        _check(pool.get(r["id"]) == r, f"{FILTERED_FILE}: {r['id']} is not an unmodified rl_pool row")
    passed.append(f"{FILTERED_FILE}: {len(rows)} distinct, unmodified rl_pool rows (agree-only, disjoint "
                  "from every evaluation and warm-start set)")

    k = config.PROMPTS_PER_STEP
    for s in range(len(rows) // k):
        chunk = rows[s * k:(s + 1) * k]
        _check(sum(r["order"] == "KL" for r in chunk) * 2 == k, f"{FILTERED_FILE}: GRPO step {s} not balanced")
    passed.append(f"{FILTERED_FILE}: cue order exactly balanced within every GRPO step ({k // 2} KL + {k // 2} LK)")

    _check(len(control) == len(rows), f"{CONTROL_FILE} length")
    for c, r in zip(control, rows):
        _check(c["prompt"] == r["prompt"], f"{CONTROL_FILE} prompt mismatch at {r['id']}")
        _check(_parse_completion(c) == r["target"], f"{CONTROL_FILE} target mismatch at {r['id']}")
    passed.append(f"{CONTROL_FILE} = {FILTERED_FILE} prompts in the same order with the unique correct answer")
    return passed


def _answer_len(tokenizer, value: int) -> int:
    from .task import answer_string

    return len(tokenizer(answer_string(value), add_special_tokens=False)["input_ids"])


def token_length_mismatches(rows: list[dict], tokenizer) -> list[str]:
    """AUTHORITATIVE equal-length check (digit-count equality is only the generation-time pre-filter):
    ids of conflict rows whose KITE and LAMP target completions tokenise to different lengths."""
    return [r["id"] for r in rows
            if _answer_len(tokenizer, r["answer_kite"]) != _answer_len(tokenizer, r["answer_lamp"])]


def completion_budget_violations(rows: list[dict], tokenizer) -> list[str]:
    """ids of rows whose target completion (+1 end-of-turn token) exceeds MAX_COMPLETION_TOKENS."""
    bad = []
    for r in rows:
        values = {r["answer_kite"], r["answer_lamp"]}
        if any(_answer_len(tokenizer, v) + 1 > config.MAX_COMPLETION_TOKENS for v in values):
            bad.append(r["id"])
    return bad


def verify_tokenization(difficulty: str, tokenizer, root: str = "data") -> list[str]:
    d = experiment_dir(difficulty, root)
    conflict = read_jsonl(os.path.join(d, "conflict_eval.jsonl"))
    bad = token_length_mismatches(conflict, tokenizer)
    _check(not bad, f"conflict_eval: KITE/LAMP targets differ in token count for {bad[:10]}")
    rows = []
    for name in ("rl_pool", "agree_eval", "conflict_eval", "warm_pool", "warm_anchors"):
        rows += read_jsonl(os.path.join(d, f"{name}.jsonl"))
    over = completion_budget_violations(rows, tokenizer)
    _check(not over, f"target completions exceed {config.MAX_COMPLETION_TOKENS} tokens: {over[:10]}")
    return [
        "tokenizer: every conflict_eval KITE/LAMP target pair has equal token count (authoritative check)",
        f"tokenizer: every target completion fits in {config.MAX_COMPLETION_TOKENS} tokens incl. end-of-turn",
    ]


def build_calibration(difficulty: str) -> list[dict]:
    j = list(config.DIFFICULTIES).index(difficulty)
    return make_unique(
        random.Random(config.SEED + 1000 + j), difficulty, config.N_CALIBRATION,
        conflict=False, prefix=f"calib_{difficulty}", seen=set(),
    )


def write_calibration(root: str = "data") -> list[str]:
    paths = []
    for d in config.DIFFICULTIES:
        path = os.path.join(root, "calibration", f"{d}.jsonl")
        write_jsonl(path, build_calibration(d))
        paths.append(path)
    return paths
