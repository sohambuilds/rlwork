"""Boundary screening: the selection rule, its independence from how much was screened, and stale-chunk
detection. Synthetic per-chunk results stand in for sampled outcomes."""

import json
import os
import random

import pytest

from rl_strategy import config
from rl_strategy.data import build_experiment
from rl_strategy.evaluation import SEED_AGREE, SEED_CONFLICT, SEED_REWARD, SEED_TRAIN_REWARD, sampling_params
from rl_strategy.screening import (
    SEED_SCREEN,
    chunk_seed,
    chunk_slices,
    collect,
    expected_header,
    in_band,
    load_chunk,
    rows_fingerprint,
    stale_chunks,
    survivors,
    write_chunk,
)

N_POOL = 3000  # 5 chunks of 600
STARTS = {"A": {"path": "runs/L3/sft/A70/final", "sha256": "a" * 64},
          "B": {"path": "runs/L3/sft/B70/final", "sha256": "b" * 64}}


@pytest.fixture(scope="module")
def pool():
    return build_experiment("L3", n_pool=N_POOL).rl_pool


def fake_payload(pool, k, rng, p_boundary=0.3):
    """A chunk result: each prompt is 'boundary' under both starts with probability p_boundary."""
    s, e = chunk_slices(len(pool))[k]
    rows = pool[s:e]
    header = expected_header(k, rows, STARTS, sampling_params())
    n_c, n_s = config.SCREEN_CHEAP_SAMPLES, config.SCREEN_STRICT_SAMPLES
    cheap_a, cheap_b, strict = [], [], {}
    for r in rows:
        boundary = rng.random() < p_boundary
        cheap_a.append(rng.randint(1, n_c - 1) if boundary else rng.choice([0, n_c]))
        cheap_b.append(rng.randint(1, n_c - 1) if boundary else rng.choice([0, n_c]))
        strict[r["id"]] = (rng.randint(3, 13), rng.randint(3, 13)) if boundary else (rng.randint(3, 13), 16)
    ids = [r["id"] for r in rows]
    kept = survivors(ids, cheap_a, cheap_b, n_c)
    return {
        **header, "ids": ids, "survivors": kept,
        "results": {
            "cheap": {"A": {"correct": cheap_a, "parsed": [n_c] * len(ids)},
                      "B": {"correct": cheap_b, "parsed": [n_c] * len(ids)}},
            "strict": {"A": {"correct": [strict[i][0] for i in kept], "parsed": [n_s] * len(kept)},
                       "B": {"correct": [strict[i][1] for i in kept], "parsed": [n_s] * len(kept)}},
        },
    }


def test_chunks_cover_the_pool_and_are_order_balanced(pool):
    slices = chunk_slices(len(pool))
    assert len(slices) == N_POOL // config.SCREEN_CHUNK
    assert slices[0] == (0, config.SCREEN_CHUNK) and slices[-1][1] == N_POOL
    for s, e in slices:
        assert sum(r["order"] == "KL" for r in pool[s:e]) * 2 == e - s


def test_screening_seeds_are_distinct_from_every_evaluation_seed():
    screen = {chunk_seed(stage, k) for stage in SEED_SCREEN for k in range(100)}
    assert len(screen) == 200
    assert not screen & {SEED_CONFLICT, SEED_AGREE, SEED_REWARD, SEED_TRAIN_REWARD}


def test_cheap_rule_keeps_prompts_mixed_under_either_start():
    ids = ["p0", "p1", "p2", "p3"]
    a = [0, 3, 8, 8]
    b = [0, 8, 5, 8]
    assert survivors(ids, a, b, 8) == ["p1", "p2"]


def test_band_is_inclusive():
    lo, hi = config.SCREEN_BAND
    assert in_band(lo) and in_band(hi) and not in_band(lo - 1) and not in_band(hi + 1)


def test_selection_takes_boundary_prompts_in_pool_order(pool):
    rng = random.Random(0)
    payloads = [fake_payload(pool, k, rng) for k in range(len(chunk_slices(N_POOL)))]
    c = collect(pool, payloads, n_target=400)
    assert c["enough"] and len(c["kl"]) == len(c["lk"]) == 200
    pos = {r["id"]: i for i, r in enumerate(pool)}
    for lst, order in ((c["kl"], "KL"), (c["lk"], "LK")):
        assert all(r["order"] == order for r in lst)
        assert [pos[r["id"]] for r in lst] == sorted(pos[r["id"]] for r in lst)
    # Every selected prompt is in band under BOTH starts.
    strict = {}
    for p in payloads:
        for j, pid in enumerate(p["survivors"]):
            strict[pid] = (p["results"]["strict"]["A"]["correct"][j], p["results"]["strict"]["B"]["correct"][j])
    assert all(in_band(strict[r["id"]][0]) and in_band(strict[r["id"]][1]) for r in c["kl"] + c["lk"])


def test_selection_does_not_depend_on_extra_chunks_screened(pool):
    rng = random.Random(1)
    payloads = [fake_payload(pool, k, rng) for k in range(len(chunk_slices(N_POOL)))]
    full = collect(pool, payloads, n_target=200)
    used = full["last_chunk_used"]
    assert used < len(payloads) - 1
    prefix_only = collect(pool, payloads[: used + 1] + [None] * (len(payloads) - used - 1), n_target=200)
    assert [r["id"] for r in prefix_only["kl"]] == [r["id"] for r in full["kl"]]
    assert [r["id"] for r in prefix_only["lk"]] == [r["id"] for r in full["lk"]]


def test_selection_stops_at_the_first_missing_chunk(pool):
    rng = random.Random(2)
    payloads = [fake_payload(pool, k, rng) for k in range(len(chunk_slices(N_POOL)))]
    payloads[1] = None
    c = collect(pool, payloads, n_target=config.N_RL_TRAIN)
    assert c["stats"]["chunks_complete_prefix"] == 1
    assert not c["enough"]
    assert c["stats"]["prompts_screened"] == config.SCREEN_CHUNK
    assert 0 < c["stats"]["boundary_yield"] < 1


def test_chunk_results_are_reused_only_if_everything_matches(pool, tmp_path):
    rng = random.Random(3)
    payload = fake_payload(pool, 0, rng)
    write_chunk(str(tmp_path), payload)
    assert not os.path.exists(str(tmp_path / "chunk_0000.json.tmp"))
    rows = pool[:config.SCREEN_CHUNK]
    header = expected_header(0, rows, STARTS, sampling_params())
    assert load_chunk(str(tmp_path), 0, header) is not None

    retrained = {**STARTS, "B": {**STARTS["B"], "sha256": "c" * 64}}
    other_sampling = sampling_params({"temperature": 1.2})
    changed_rows = [dict(r) for r in rows]
    changed_rows[5]["target"] += 1
    for bad in (expected_header(0, rows, retrained, sampling_params()),
                expected_header(0, rows, STARTS, other_sampling),
                expected_header(0, changed_rows, STARTS, sampling_params())):
        assert load_chunk(str(tmp_path), 0, bad) is None
    assert stale_chunks(str(tmp_path), [expected_header(0, rows, retrained, sampling_params())]) == [0]
    assert stale_chunks(str(tmp_path), [header]) == []


def test_fingerprint_sees_prompt_text(pool):
    rows = [dict(r) for r in pool[:3]]
    before = rows_fingerprint(rows)
    rows[1]["prompt"] = [{"role": "user", "content": rows[1]["prompt"][0]["content"] + " "}]
    assert rows_fingerprint(rows) != before


def test_payload_round_trips_through_json(pool, tmp_path):
    payload = fake_payload(pool, 2, random.Random(4))
    write_chunk(str(tmp_path), payload)
    with open(tmp_path / "chunk_0002.json") as f:
        assert json.load(f) == payload
