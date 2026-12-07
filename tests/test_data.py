import json
import os

import pytest

from rl_strategy import config
from rl_strategy.data import (
    KITE,
    LAMP,
    build_calibration,
    build_experiment,
    read_jsonl,
    task_key,
    verify_experiment_files,
    write_calibration,
    write_experiment,
    write_jsonl,
)
from rl_strategy.provenance import sha256_file


@pytest.fixture(scope="module")
def experiments():
    return {d: build_experiment(d) for d in config.DIFFICULTIES}


@pytest.mark.parametrize("difficulty", list(config.DIFFICULTIES))
def test_written_files_pass_verification(tmp_path, experiments, difficulty):
    write_experiment(experiments[difficulty], str(tmp_path))
    passed = verify_experiment_files(difficulty, str(tmp_path))
    assert len(passed) == 6


def test_generation_is_deterministic_and_byte_stable(tmp_path):
    a = build_experiment("L3")
    b = build_experiment("L3")
    assert json.dumps(a.rl_train) == json.dumps(b.rl_train)
    assert json.dumps(a.warm) == json.dumps(b.warm)
    write_experiment(a, str(tmp_path / "x"))
    write_experiment(b, str(tmp_path / "y"))
    for name in os.listdir(tmp_path / "x" / "L3"):
        assert sha256_file(str(tmp_path / "x" / "L3" / name)) == sha256_file(str(tmp_path / "y" / "L3" / name))
    with open(tmp_path / "x" / "L3" / "rl_train.jsonl", "rb") as f:
        assert b"\r\n" not in f.read()


def test_sizes(experiments):
    e = experiments["L3"]
    assert len(e.rl_train) == config.N_RL_TRAIN
    assert len(e.agree_eval) == config.N_AGREE_EVAL
    assert len(e.conflict_eval) == config.N_CONFLICT_EVAL
    assert len(e.warm_pool) == config.N_WARM_CONFLICT
    assert len(e.warm_anchors) == config.N_WARM_AGREE
    for rows in e.warm.values():
        assert len(rows) == config.WARM_STEPS * config.WARM_BATCH


def test_anchor_positions_and_labels_identical_across_all_warm_datasets(experiments):
    e = experiments["L3"]
    names = list(e.warm)
    ref = e.warm[names[0]]
    for n in names[1:]:
        for r0, r1 in zip(ref, e.warm[n]):
            assert r0["prompt"] == r1["prompt"]
            assert r0["_kind"] == r1["_kind"]
            if r0["_kind"] == "anchor":
                assert r0["completion"] == r1["completion"]


def test_anchors_are_spread_through_every_batch(experiments):
    e = experiments["L3"]
    rows = e.warm["A70"]
    for s in range(config.WARM_STEPS):
        batch = rows[s * config.WARM_BATCH:(s + 1) * config.WARM_BATCH]
        n_anchor = sum(r["_kind"] == "anchor" for r in batch)
        assert 1 <= n_anchor <= 2, (s, n_anchor)


def test_mixture_labels_are_balanced_within_each_order(experiments):
    e = experiments["L5"]
    for m in config.MIXTURES:
        for side, expected in (("A", m), ("B", 100 - m)):
            rows = [r for r in e.warm[f"{side}{m}"] if r["_kind"] == "conflict"]
            for order in ("KL", "LK"):
                sub = [r for r in rows if r["_order"] == order]
                assert sum(r["_label"] == KITE for r in sub) * 100 == expected * len(sub)


def test_mirror_and_nesting(experiments):
    e = experiments["L1"]
    for m in config.MIXTURES:
        for ra, rb in zip(e.warm[f"A{m}"], e.warm[f"B{m}"]):
            if ra["_kind"] == "conflict":
                assert {ra["_label"], rb["_label"]} == {KITE, LAMP}
    ms = sorted((config.NEUTRAL_MIXTURE, *config.MIXTURES))
    for lo, hi in zip(ms, ms[1:]):
        assert e.kite_sets[lo] < e.kite_sets[hi]


def test_label_is_independent_of_cue_order_in_every_mixture(experiments):
    """Positional shortcut must carry no label information in the warm data."""
    e = experiments["L3"]
    for name, rows in e.warm.items():
        conflict = [r for r in rows if r["_kind"] == "conflict"]
        kf = [r for r in conflict if r["_order"] == "KL"]
        lf = [r for r in conflict if r["_order"] == "LK"]
        rate = lambda rs: sum(r["_label"] == KITE for r in rs) / len(rs)  # noqa: E731
        assert rate(kf) == rate(lf), name


def test_conflict_eval_equal_digit_length_and_order_balance(experiments):
    for e in experiments.values():
        assert all(len(str(r["answer_kite"])) == len(str(r["answer_lamp"])) for r in e.conflict_eval)
        assert sum(r["order"] == "KL" for r in e.conflict_eval) == config.N_CONFLICT_EVAL // 2


def test_swapped_reading_pairs_count_as_overlap():
    a = {"kite": 3, "lamp": 7, "a": 5, "b": 1}
    b = {"kite": 7, "lamp": 3, "a": 5, "b": 1}
    assert task_key(a) == task_key(b)


@pytest.mark.parametrize("difficulty", list(config.DIFFICULTIES))
def test_rows_respect_preset_ranges(experiments, difficulty):
    cfg = config.DIFFICULTIES[difficulty]
    e = experiments[difficulty]
    for r in e.rl_train + e.conflict_eval + e.warm_pool:
        assert cfg["x"][0] <= r["kite"] <= cfg["x"][1] and cfg["x"][0] <= r["lamp"] <= cfg["x"][1]
        assert cfg["a"][0] <= r["a"] <= cfg["a"][1] and cfg["b"][0] <= r["b"] <= cfg["b"][1]
        assert r["answer_kite"] == r["a"] * r["kite"] + r["b"]
        assert f"y = {r['a']} * x + {r['b']}" in r["prompt"][0]["content"]


def test_verifier_catches_broken_mirror(tmp_path, experiments):
    write_experiment(experiments["L3"], str(tmp_path))
    path = tmp_path / "L3" / "sft_warm_B70.jsonl"
    rows = read_jsonl(str(path))
    a_rows = read_jsonl(str(tmp_path / "L3" / "sft_warm_A70.jsonl"))
    slots = read_jsonl(str(tmp_path / "L3" / "sft_warm_slots.jsonl"))
    i = next(k for k, s in enumerate(slots) if s["kind"] == "conflict")
    rows[i] = a_rows[i]  # B now agrees with A on one slot
    write_jsonl(str(path), rows)
    with pytest.raises(AssertionError):
        verify_experiment_files("L3", str(tmp_path))


def test_verifier_catches_conflict_row_in_rl_train(tmp_path, experiments):
    write_experiment(experiments["L3"], str(tmp_path))
    path = tmp_path / "L3" / "rl_train.jsonl"
    rows = read_jsonl(str(path))
    rows[5]["lamp"] = rows[5]["kite"] + 1
    write_jsonl(str(path), rows)
    with pytest.raises(AssertionError):
        verify_experiment_files("L3", str(tmp_path))


def test_calibration_sets(tmp_path):
    paths = write_calibration(str(tmp_path))
    assert len(paths) == len(config.DIFFICULTIES)
    for d in config.DIFFICULTIES:
        rows = build_calibration(d)
        assert len(rows) == config.N_CALIBRATION
        assert len({task_key(r) for r in rows}) == len(rows)
        assert all(r["target"] == r["answer_kite"] == r["answer_lamp"] for r in rows)
