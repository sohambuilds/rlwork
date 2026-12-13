"""Phase 3 soft-label warm starts (README 10.2): the order-twin data built from Experiment 0's warm data, the levels
fixed before training, the readout and continuum checks, and the soft-label loss and trainer on a tiny Qwen3."""

import json
import math
import os
import runpy
import sys

import pytest

from rl_strategy import config, p3
from rl_strategy.data import build_experiment, read_jsonl, write_experiment, write_jsonl
from rl_strategy.provenance import sha256_file, write_json
from rl_strategy.task import make_prompt

ROOT = os.path.join(os.path.dirname(__file__), "..")
TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


@pytest.fixture
def exp0(tmp_path, monkeypatch):
    """Experiment 0's data (warm pool, anchors and slots are independent of the pool size) under tmp_path/data."""
    monkeypatch.chdir(tmp_path)
    exp = build_experiment("L3", n_pool=10)
    write_experiment(exp, "data")
    return exp


def test_levels_and_names():
    names = [n for n, _, _ in p3.warm_starts()]
    assert len(names) == len(set(names)) == 15 and names[0] == "N50"
    assert {"A55", "B55", "A90", "B90"} <= set(names)
    assert all(p3.parse_warm_name(n) == (s, q) for n, s, q in p3.warm_starts())
    assert not set(p3.FIT_LEVELS) & set(p3.HOLDOUT_LEVELS)
    assert sorted(p3.FIT_LEVELS + p3.HOLDOUT_LEVELS) == list(p3.Q_TARGETS)
    assert p3.kite_weight("A", 0.7) == 0.7 and p3.kite_weight("B", 0.7) == pytest.approx(0.3)
    assert p3.kite_weight("N", 0.5) == 0.5
    with pytest.raises(ValueError):
        p3.warm_name("N", 0.55)
    with pytest.raises(ValueError):
        p3.parse_warm_name("A50")
    conflict = {"kind": "conflict", "answer_kite": 359, "answer_lamp": 394}
    assert p3.example_targets(conflict, "A", 0.9) == [(359, 0.9), (394, pytest.approx(0.1))]
    assert p3.example_targets(conflict, "B", 0.9) == [(359, pytest.approx(0.1)), (394, pytest.approx(0.9))]
    assert p3.example_targets({"kind": "anchor", "target": 77}, "A", 0.9) == [(77, 1.0)]
    # the per-pass step count the training-log summary assumes
    assert 2 * (config.N_WARM_CONFLICT + config.N_WARM_AGREE) // p3.WARM_BATCH == 128 == p3.WARM_SAVE_STEPS[0]
    assert p3.WARM_STEPS == 2 * 128


def test_twins_are_experiment0_slots_in_both_orders(exp0):
    rows = p3.write_twins()
    passed = p3.verify_twins()
    assert len(passed) == 4
    assert len(rows) == 1024
    slots = read_jsonl("data/L3/sft_warm_slots.jsonl")
    pool = {r["id"]: r for r in exp0.warm_pool + exp0.warm_anchors}
    for k, slot in enumerate(slots):
        own, twin = rows[2 * k], rows[2 * k + 1]
        src = pool[slot["source_id"]]
        assert own["source_id"] == twin["source_id"] == src["id"] and own["kind"] == twin["kind"] == slot["kind"]
        assert own["prompt"] == src["prompt"] and own["order"] == src["order"] != twin["order"]
        assert twin["prompt"][0]["content"] == make_prompt(src["kite"], src["lamp"], src["a"], src["b"], twin["order"])
        if slot["kind"] == "conflict":
            assert (own["answer_kite"], own["answer_lamp"]) == (twin["answer_kite"], twin["answer_lamp"]) \
                == (src["answer_kite"], src["answer_lamp"])
            assert "target" not in own
        else:
            assert own["target"] == twin["target"] == src["target"]
    assert sum(r["kind"] == "conflict" for r in rows) == 2 * config.N_WARM_CONFLICT
    # deterministic, and any change is caught
    assert sha256_file(p3.TWINS_FILE) == sha256_file(p3.TWINS_FILE) and p3.build_twins(*p3.load_exp0_warm()) == rows
    bad = [dict(r) for r in rows]
    bad[5]["order"] = bad[4]["order"]
    write_jsonl(p3.TWINS_FILE, bad)
    with pytest.raises(AssertionError, match="not the twin set"):
        p3.verify_twins()


def _records(target: float, pos: float = 0.0, n: int = 40, lp_mass: float = -0.05):
    """Conflict log-prob records whose per-prompt q_hat is target +- pos/2 by cue order, with P_K + P_L = e^lp_mass."""
    recs = []
    for i in range(n):
        order = "KL" if i % 2 == 0 else "LK"
        q = min(max(target + (pos / 2 if order == "KL" else -pos / 2), 1e-6), 1 - 1e-6)
        recs.append({"task": "logprob_conflict", "id": f"c{i}", "order": order,
                     "lp_kite": lp_mass + math.log(q), "lp_lamp": lp_mass + math.log(1 - q),
                     "ntok_kite": 9, "ntok_lamp": 9})
    return recs


def _summary(name: str, adapter_sha: str, target: float, acc: float = 0.9, adapter: str | None = None):
    return {"model": name, "base": config.MODEL_ID, "base_sha256": None,
            "adapter": adapter or f"runs/P3/warm/{name}/final", "adapter_sha256": adapter_sha,
            "tasks": {"conflict": {"S": target, "P_pos": 0.02, "strategy_classifiable_rate": 0.95,
                                   "format_parse_rate": 0.99},
                      "agree": {"accuracy": acc, "format_parse_rate": 0.99}}}


def test_readout_measures_q_hat_margin_mass_and_position():
    r = p3.readout(_summary("A70", "x", 0.7), _records(0.7, pos=0.1, lp_mass=math.log(0.8)))
    assert r["q_hat"] == pytest.approx(0.7) and r["q_hat_median"] == pytest.approx(0.7, abs=0.051)
    assert r["q_hat_kite_first"] == pytest.approx(0.75) and r["q_hat_pos"] == pytest.approx(0.1)
    assert r["mass"] == pytest.approx(0.8) and r["mass_median"] == pytest.approx(0.8)
    want = 0.5 * (math.log(0.75 / 0.25) + math.log(0.65 / 0.35))
    assert r["margin"] == pytest.approx(want)
    assert r["S"] == 0.7 and r["agree_accuracy"] == 0.9
    with pytest.raises(ValueError, match="logprob"):
        p3.readout(_summary("A70", "x", 0.7), [])


def _table(**overrides):
    table = {}
    for name, side, q in p3.warm_starts():
        t = p3.kite_weight(side, q)
        table[name] = p3.readout(_summary(name, "x", t), _records(t, **overrides.get(name, {})))
    return table


def test_continuum_checks():
    good = p3.continuum_checks(_table())
    assert good["passed"] and good["monotone"]["pass"] and good["mirror"]["pass"]
    assert good["steps"]["A"] == pytest.approx(good["steps"]["requested"])
    assert good["steps"]["B"] == pytest.approx(good["steps"]["requested"])
    # saturation: A60 already at 0.99 breaks monotonicity (A65 lower) and the mirror with B60
    bad = p3.continuum_checks(_table(A60={"pos": 0.0}) | {"A60": p3.readout(_summary("A60", "x", 0.99),
                                                                              _records(0.99))})
    assert not bad["passed"] and not bad["monotone"]["pass"] and not bad["mirror"]["pass"]
    # a positional start fails the position check only
    pos = p3.continuum_checks(_table(A75={"pos": 0.3}))
    assert not pos["passed"] and not pos["position"]["pass"] and pos["monotone"]["pass"]


def test_train_log_summary():
    rows = [{"step": s, "loss": 1.0, "q_hat": 0.6 if s <= 128 else 0.7, "mass": 0.9, "anchor_logp": -0.1}
            for s in range(1, 257)]
    out = p3.train_log_summary(rows)
    assert set(out) == {"128", "256"} and out["128"]["q_hat"] == pytest.approx(0.6)
    assert out["256"]["q_hat"] == pytest.approx(0.7)


def test_p3_warm_summary_script(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name, side, q in p3.warm_starts():
        final = os.path.join(p3.WARM_RUNS, name, "final")
        os.makedirs(final)
        with open(os.path.join(final, "adapter_model.safetensors"), "wb") as f:
            f.write(name.encode())
        t = p3.kite_weight(side, q)
        write_json(os.path.join(p3.WARM_RESULTS, f"{name}.json"),
                   _summary(name, sha256_file(os.path.join(final, "adapter_model.safetensors")), t))
        write_jsonl(os.path.join(p3.WARM_RESULTS, f"{name}.records.jsonl"), _records(t))
        write_jsonl(os.path.join(p3.WARM_RUNS, name, "soft_log.jsonl"),
                    [{"step": s, "loss": 0.5, "q_hat": t, "mass": 0.9, "anchor_logp": -0.1} for s in range(1, 257)])
    monkeypatch.setattr(sys, "argv", ["p3_warm.py", "summary"])
    runpy.run_path(os.path.join(ROOT, "scripts", "p3_warm.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "continuum checks PASSED" in out and "FAIL" not in out
    saved = json.load(open(os.path.join("results", "P3", "warm_summary.json")))
    assert saved["checks"]["passed"] and saved["table"]["B90"]["q_hat"] == pytest.approx(0.1)
    assert saved["table"]["A55"]["train"]["256"]["q_hat"] == pytest.approx(0.55)
    # a re-trained start whose readout is stale is refused
    with open(os.path.join(p3.WARM_RUNS, "A55", "final", "adapter_model.safetensors"), "wb") as f:
        f.write(b"retrained")
    with pytest.raises(SystemExit, match="not an evaluation of the current"):
        runpy.run_path(os.path.join(ROOT, "scripts", "p3_warm.py"), run_name="__main__")


@pytest.mark.network
def test_soft_loss_is_the_weighted_teacher_forced_log_prob():
    """sequence_logps on a tiny random Qwen3 with the real tokenizer equals Experiment 0's teacher-forced scorer on
    answer + end-of-turn; the loss is the weighted sum over the weighted token count; q = 1 is plain token-mean CE."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    from rl_strategy.evaluation import completion_logprobs, load_tokenizer
    from rl_strategy.soft_training import SoftCollator, encode, sequence_logps, soft_loss
    from rl_strategy.task import answer_string

    tok = load_tokenizer()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    exp = build_experiment("L3", n_pool=10)
    rows = p3.build_twins(exp.warm_pool, exp.warm_anchors,
                          [{"slot": i, "kind": k, "source_id": (exp.warm_anchors if k == "anchor" else exp.warm_pool)[j]["id"]}
                           for i, (k, j) in enumerate(exp.slots)])
    conflict = next(r for r in rows if r["kind"] == "conflict")
    anchor = next(r for r in rows if r["kind"] == "anchor")
    batch = SoftCollator(tok.pad_token_id)(encode([conflict, anchor], tok, "A", 0.7))
    assert batch["role"].tolist() == [1, 2, 0] and batch["example"].tolist() == [0, 0, 1]
    with torch.no_grad():
        seq, n_tok = sequence_logps(model, batch["input_ids"], batch["attention_mask"], batch["loss_mask"])
        loss = soft_loss(seq, n_tok, batch["weight"])
    eot = tok.convert_ids_to_tokens(tok.eos_token_id)
    values = [conflict["answer_kite"], conflict["answer_lamp"], anchor["target"]]
    ref = completion_logprobs(model, tok, [conflict["prompt"], conflict["prompt"], anchor["prompt"]],
                              [answer_string(v) + eot for v in values], device="cpu", batch_size=3)
    assert seq.tolist() == pytest.approx([lp for lp, _ in ref], abs=1e-4)
    assert n_tok.tolist() == [n for _, n in ref]
    w = [0.7, 0.3, 1.0]
    want = -sum(wi * lp for wi, (lp, _) in zip(w, ref)) / sum(wi * n for wi, (_, n) in zip(w, ref))
    assert float(loss) == pytest.approx(want, abs=1e-5)
    hard = SoftCollator(tok.pad_token_id)(encode([conflict], tok, "A", 1.0))
    with torch.no_grad():
        s1, n1 = sequence_logps(model, hard["input_ids"], hard["attention_mask"], hard["loss_mask"])
    assert float(soft_loss(s1, n1, hard["weight"])) == pytest.approx(-ref[0][0] / ref[0][1], abs=1e-5)


@pytest.mark.network
@pytest.mark.slow
def test_train_soft_warm_on_cpu(exp0, monkeypatch):
    from rl_strategy.soft_training import train_soft_warm

    p3.write_twins()
    finals = {}
    for name in ("A70", "B55"):
        out = os.path.join(p3.WARM_RUNS, name)
        finals[name] = train_soft_warm(name, out, model_id=TINY, max_steps=2, cpu=True)
        assert os.path.exists(os.path.join(finals[name], "adapter_model.safetensors"))
        log = read_jsonl(os.path.join(out, "soft_log.jsonl"))
        assert [r["step"] for r in log] == [1, 2]
        assert all(0 < r["q_hat"] < 1 and 0 < r["mass"] <= 1 and r["anchor_logp"] < 0 for r in log)
    meta = {n: json.load(open(os.path.join(p3.WARM_RUNS, n, "run_meta.json"))) for n in finals}
    assert meta["A70"]["kite_weight"] == 0.7 and meta["B55"]["kite_weight"] == pytest.approx(0.45)
    assert meta["A70"]["lora_init_sha256"] == meta["B55"]["lora_init_sha256"]  # one init for every start
    assert meta["A70"]["dataset_sha256"] == sha256_file(p3.TWINS_FILE) and meta["A70"]["save_steps"] == []
    with pytest.raises(RuntimeError, match="never resume"):
        train_soft_warm("A70", os.path.join(p3.WARM_RUNS, "A70"), model_id=TINY, max_steps=2, cpu=True)
    # the evaluation side finds the adapters on the hub base they were trained on
    from rl_strategy.starts import adapter_base

    assert adapter_base(finals["A70"]) == TINY


# --------------------------------------------------------------------------------------
# Warm-start V2 (README 10.5)
# --------------------------------------------------------------------------------------
def test_variants_and_start_sets():
    assert p3.variant_name(4.0) == "g4_p0" and p3.variant_name(2, 0.25) == "g2_p0.25"
    assert p3.parse_variant("g4_p0.25") == (4.0, 0.25) and p3.parse_variant(p3.V1) == (1.0, 0.0)
    for bad in ("g4", "g04_p0", "x4_p0", "g4_p-1", "g0_p0", "v2"):
        with pytest.raises(ValueError):
            p3.parse_variant(bad)
    with pytest.raises(ValueError):
        p3.variant_name(1.0, -0.5)
    assert p3.variant_dirs(p3.V1) == (p3.WARM_RUNS, p3.WARM_RESULTS)  # V1 stays where it is
    runs, results = p3.variant_dirs("g2_p0")
    assert runs == os.path.join(p3.V2_RUNS, "g2_p0") and results == os.path.join(p3.V2_RESULTS, "g2_p0")
    assert p3.set_levels(p3.START_SETS["transition"]) == [0.55, 0.60, 0.65, 0.70]
    assert p3.set_levels(p3.START_SETS["neutral"]) == [0.55, 0.60]
    assert p3.set_levels(p3.START_SETS["all"]) == list(p3.Q_TARGETS)
    with pytest.raises(ValueError, match="both A and B"):
        p3.set_levels(("N50", "A55"))
    with pytest.raises(ValueError, match="N50"):
        p3.set_levels(("A55", "B55"))
    assert 1.0 in p3.GAMMAS  # gamma = 1 re-runs V1 through the V2 code path


def test_v2_checks():
    names = p3.START_SETS["transition"]
    good = p3.v2_checks(_table(), names)
    assert good["passed"] and all(good[k]["pass"] for k in p3.V2_CHECKS)
    assert good["holes"]["step_A"] == pytest.approx(good["holes"]["requested_logit_step"])
    assert good["levels"] == [0.55, 0.60, 0.65, 0.70]
    # V1's A-side jump: A65 lands at 0.93 -> a hole before it, non-monotone after it, broken mirror at 65
    jump = _table()
    jump["A65"] = p3.readout(_summary("A65", "x", 0.93), _records(0.93))
    bad = p3.v2_checks(jump, names)
    assert not bad["passed"] and not bad["holes"]["pass"] and not bad["monotone"]["pass"]
    assert not bad["mirror"]["pass"] and abs(bad["mirror"]["by_level"]["65"]["sum"]) > 1.5
    # a positional near-neutral start fails only the position check (gate 0.10, not V1's 0.15)
    pos = p3.v2_checks(_table(A55={"pos": 0.12}), names)
    assert not pos["position"]["pass"] and all(pos[k]["pass"] for k in p3.V2_CHECKS if k != "position")
    # agree is compared within each mirrored pair; low mass fails the mass floor
    gap = _table()
    gap["B60"]["agree_accuracy"] = 0.82
    assert not p3.v2_checks(gap, names)["agree"]["pass"]
    assert p3.v2_checks(gap, names)["agree"]["gap_A_minus_B"]["60"] == pytest.approx(0.08)
    assert not p3.v2_checks(_table(B65={"lp_mass": math.log(0.2)}), names)["mass"]["pass"]
    # only the set's starts are checked: a broken start outside the neutral set does not matter there
    assert p3.v2_checks(jump, p3.START_SETS["neutral"])["passed"]


def _checks_failing(*gates, mass=None):
    """v2_checks over the transition set of a construction that fails exactly `gates` (mass: its lowest mass)."""
    names = p3.START_SETS["transition"]
    table = _table()
    if "position" in gates:
        table = _table(A55={"pos": 0.3})
    if "mass" in gates or mass is not None:
        table["B65"] = p3.readout(_summary("B65", "x", 0.35), _records(0.35, lp_mass=math.log(mass or 0.1)))
    checks = p3.v2_checks(table, names)
    assert p3.failed_gates(checks) == list(gates)
    return checks


def test_select_construction():
    # the advisor's example: g2_p4 and g3_p1 pass, g4_p0.25 fails mass -> g3_p1 (less positional regularisation)
    pick = p3.select_construction({"g2_p4": _checks_failing(), "g3_p1": _checks_failing(),
                                   "g4_p0.25": _checks_failing("mass"), "g2_p0": _checks_failing("position")})
    assert pick["passing"] == ["g3_p1", "g2_p4"] and pick["chosen"] == "g3_p1"
    assert pick["failed"]["g2_p0"] == ["position"] and pick["backup"] is None
    assert pick["near_passing"] == ["g2_p0", "g4_p0.25"]
    # at equal pos_weight the smaller gamma wins
    assert p3.select_construction({"g4_p1": _checks_failing(), "g2_p1": _checks_failing()})["chosen"] == "g2_p1"
    # nothing passes: a mass-only failure with mass >= 0.20 is the labelled exploratory backup; below 0.20 it is not
    pick = p3.select_construction({"g3_p1": _checks_failing("mass", mass=0.22), "g2_p0.25": _checks_failing("mass"),
                                   "g4_p0": _checks_failing("position", "mass", mass=0.22)})
    assert pick["chosen"] is None and pick["backups"] == ["g3_p1"] and pick["backup"] == "g3_p1"
    assert pick["near_passing"] == ["g2_p0.25", "g3_p1"]
    assert p3.STEP5_GAMMAS == (2.0, 3.0, 4.0) and p3.STEP5_POS_WEIGHTS == (0.0, 0.25, 1.0, 4.0, 16.0)
    assert p3.V2_MIN_MASS == 0.25  # the main gate stays (advisor 2026-12-13)


def test_teacher_forced_and_probe_rows():
    recs = _records(0.6, pos=0.2, lp_mass=math.log(0.5))
    tf = p3.teacher_forced(recs)
    assert tf["q_hat"] == pytest.approx(0.6) and tf["q_hat_pos"] == pytest.approx(0.2)
    assert tf["mass"] == pytest.approx(0.5)
    assert {k: v for k, v in p3.readout(_summary("A60", "x", 0.6), recs).items() if k in tf} == tf
    with pytest.raises(ValueError, match="both cue orders"):
        p3.teacher_forced([r for r in recs if r["order"] == "KL"])
    rows = [{"id": f"c{i}", "order": "KL" if i % 3 else "LK"} for i in range(300)]
    probe = p3.probe_rows(rows)
    assert len(probe) == 2 * p3.PROBE_PER_ORDER
    assert [r["id"] for r in probe[:p3.PROBE_PER_ORDER]] == [r["id"] for r in rows if r["order"] == "KL"][:64]
    assert all(r["order"] == "LK" for r in probe[p3.PROBE_PER_ORDER:])
    with pytest.raises(ValueError, match="64 LK rows"):
        p3.probe_rows(rows[:150])


def test_trajectory_windows():
    rows = [{"step": s, "q_hat": None if s % 8 == 0 else (0.5 if s <= 16 else 0.9), "mass": 0.3,
             "twin_gap": 0.2} for s in range(1, 41)]
    out = p3.trajectory(rows, every=16)
    assert [r["step"] for r in out] == [16, 32]
    assert out[0]["q_hat"] == pytest.approx(0.5) and out[1]["q_hat"] == pytest.approx(0.9)
    assert out[0]["twin_gap"] == pytest.approx(0.2)


def _batch():
    """Two order twins of one conflict prompt (examples 0, 1) and two twins of an anchor (2, 3), as the collator
    writes them: each conflict example's KITE row, then its LAMP row."""
    import torch

    seq_lp = torch.tensor([-1.0, -2.5, -1.8, -1.2, -0.4, -0.6], dtype=torch.float32)
    return {"seq_lp": seq_lp, "n_tok": torch.tensor([9, 9, 9, 9, 8, 8]),
            "weight": torch.tensor([0.7, 0.3, 0.7, 0.3, 1.0, 1.0]),
            "role": torch.tensor([1, 2, 1, 2, 0, 0]), "example": torch.tensor([0, 0, 1, 1, 2, 3]),
            "pair": torch.tensor([0, 0, 0, 0, 1, 1])}


def _manual_v2(b, gamma, pos_weight):
    lp, w, n = b["seq_lp"].tolist(), b["weight"].tolist(), b["n_tok"].tolist()
    num, margins = 0.0, []
    for k in (0, 2):  # conflict examples: -log M + gamma * CE(w_K, q_hat)
        lk, ll, wk = lp[k], lp[k + 1], w[k]
        mass = math.exp(lk) + math.exp(ll)
        q_hat = math.exp(lk) / mass
        num += -math.log(mass) + gamma * -(wk * math.log(q_hat) + (1 - wk) * math.log(1 - q_hat))
        margins.append(lk - ll)
    num += -(lp[4] + lp[5])  # anchors: plain CE
    num += pos_weight * (margins[0] - margins[1]) ** 2
    return num / sum(wi * ni for wi, ni in zip(w, n))


def test_soft_objective_is_v1_plus_weighted_calibration_and_twin_penalty():
    import torch

    from rl_strategy.soft_training import batch_diagnostics, soft_loss, soft_objective

    b = _batch()
    args = (b["seq_lp"], b["n_tok"], b["weight"], b["role"], b["example"], b["pair"])
    # gamma = 1, pos_weight = 0 is V1's loss, bit for bit
    assert torch.equal(soft_objective(*args), soft_loss(b["seq_lp"], b["n_tok"], b["weight"]))
    assert float(soft_objective(*args)) == pytest.approx(_manual_v2(b, 1.0, 0.0), rel=1e-6)
    for gamma, pos_weight in ((4.0, 0.0), (2.0, 0.0), (1.0, 3.0), (4.0, 0.25)):
        got = float(soft_objective(*args, gamma=gamma, pos_weight=pos_weight))
        assert got == pytest.approx(_manual_v2(b, gamma, pos_weight), rel=1e-6)
    # the penalty sees only the order difference: moving both twins' margins together leaves it unchanged
    shifted = dict(b, seq_lp=b["seq_lp"] + torch.tensor([0.7, 0.0, 0.7, 0.0, 0.0, 0.0]))
    sargs = (shifted["seq_lp"], *args[1:])
    pen = float(soft_objective(*args, pos_weight=1.0) - soft_objective(*args))
    spen = float(soft_objective(*sargs, pos_weight=1.0) - soft_objective(*sargs))
    assert pen == pytest.approx(spen, rel=1e-5) and pen > 0
    # and it does not say which source should win: its gradient on the two twins' margins sums to zero
    lp = b["seq_lp"].clone().requires_grad_(True)
    (soft_objective(lp, *args[1:], pos_weight=1.0) - soft_objective(lp, *args[1:])).backward()
    g = lp.grad.tolist()
    assert g[0] + g[2] == pytest.approx(0.0, abs=1e-7) and g[1] + g[3] == pytest.approx(0.0, abs=1e-7)
    # a twin missing from the batch is refused by the penalty only
    lone = {k: v[:2] for k, v in b.items()}  # one conflict example without its twin
    largs = (lone["seq_lp"], lone["n_tok"], lone["weight"], lone["role"], lone["example"], lone["pair"])
    soft_objective(*largs, gamma=4.0)
    with pytest.raises(ValueError, match="both order twins"):
        soft_objective(*largs, pos_weight=1.0)
    # diagnostics: -log M and CE of the conflict examples, |m_KF - m_LF| of the pair
    d = batch_diagnostics(b["seq_lp"], b["role"], b["example"], b["weight"], b["pair"])
    m = [-1.0 + 2.5, -1.8 + 1.2]
    assert d["twin_gap"] == pytest.approx(abs(m[0] - m[1]), rel=1e-6)
    assert d["neg_log_mass"] == pytest.approx(-0.5 * (math.log(math.exp(-1) + math.exp(-2.5))
                                                      + math.log(math.exp(-1.8) + math.exp(-1.2))), rel=1e-6)
    assert batch_diagnostics(*largs[:1], lone["role"], lone["example"], lone["weight"], lone["pair"])["twin_gap"] is None


def test_collator_pairs_order_twins():
    from rl_strategy.soft_training import SoftCollator

    def item(source, roles):
        return {"source_id": source, "prompt": [1, 2, 3],
                "targets": [{"completion": [4, 5], "weight": 0.5, "role": r} for r in roles]}

    batch = SoftCollator(0)([item("s1", [1, 2]), item("s1", [1, 2]), item("a1", [0]), item("a1", [0])])
    assert batch["pair"].tolist() == [0, 0, 0, 0, 1, 1]
    assert batch["example"].tolist() == [0, 0, 1, 1, 2, 3]


def _fake_construction(runs, results, names, meta=None, targets=None, adapters_tag=""):
    for name in names:
        side, q = p3.parse_warm_name(name)
        final = os.path.join(runs, name, "final")
        os.makedirs(final, exist_ok=True)
        with open(os.path.join(final, "adapter_model.safetensors"), "wb") as f:
            f.write((name + adapters_tag).encode())
        t = (targets or {}).get(name, p3.kite_weight(side, q))
        write_json(os.path.join(results, f"{name}.json"),
                   _summary(name, sha256_file(os.path.join(final, "adapter_model.safetensors")), t, adapter=final))
        write_jsonl(os.path.join(results, f"{name}.records.jsonl"), _records(t))
        write_jsonl(os.path.join(runs, name, "soft_log.jsonl"),
                    [{"step": s, "loss": 0.5, "q_hat": t, "mass": 0.4, "anchor_logp": -0.1} for s in range(1, 257)])
        if meta is not None:
            write_json(os.path.join(runs, name, "run_meta.json"), meta)


def _run_script(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["p3_warm.py", *argv])
    runpy.run_path(os.path.join(ROOT, "scripts", "p3_warm.py"), run_name="__main__")


def test_p3_warm_v2_summary_compare_and_trajectory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    all_names = [n for n, _, _ in p3.warm_starts()]
    _fake_construction(p3.WARM_RUNS, p3.WARM_RESULTS, all_names, targets={"A65": 0.93})  # V1-like jump
    runs, results = p3.variant_dirs("g4_p0")
    _fake_construction(runs, results, p3.START_SETS["transition"], meta={"gamma": 4.0, "pos_weight": 0.0}, adapters_tag="v2")
    _run_script(monkeypatch, "summary", "--variant", "g4_p0", "--set", "transition")
    out = capsys.readouterr().out
    assert "V2 acceptance PASSED" in out and "FAIL" not in out and "gamma 4, pos_weight 0" in out
    saved = json.load(open(os.path.join(p3.V2_SUMMARIES, "g4_p0_transition.json")))
    assert saved["checks"]["passed"] and saved["table"]["A65"]["q_hat"] == pytest.approx(0.65)
    # V2's checks on V1's frozen readouts, written outside V1's dirs
    _run_script(monkeypatch, "summary", "--variant", "v1", "--set", "transition")
    out = capsys.readouterr().out
    assert "V2 acceptance FAILED" in out and "FAIL holes" in out
    assert os.path.exists(os.path.join(p3.V2_SUMMARIES, "v1_transition.json"))
    _run_script(monkeypatch, "compare", "--set", "transition", "--variants", "v1", "g4_p0")
    out = capsys.readouterr().out
    assert "v1: V2 acceptance FAILED" in out and "g4_p0: V2 acceptance PASSED" in out
    assert json.load(open(os.path.join(p3.V2_SUMMARIES, "compare_transition.json")))["variants"] == ["v1", "g4_p0"]
    _run_script(monkeypatch, "trajectory", "--names", "A60", "A65", "--every", "64")
    out = capsys.readouterr().out
    assert "0.60/0.40" in out and "0.93/0.40" in out and out.count("\n") == 2 + 4 + 1
    assert out.splitlines()[-1] == "no probe.jsonl (trained before the probe existed)"
    # starts of one construction trained at different commits are flagged
    for name, c in (("N50", "a"), ("A55", "b")):
        write_json(os.path.join(runs, name, "run_meta.json"), {"gamma": 4.0, "pos_weight": 0.0, "git": {"commit": c * 40}})
    _run_script(monkeypatch, "summary", "--variant", "g4_p0", "--set", "transition")
    assert "WARNING g4_p0: its starts were trained at 2 commits" in capsys.readouterr().out
    # the whole set must be evaluated, and the runs must carry the variant's objective
    with pytest.raises(SystemExit, match="no readout"):
        _run_script(monkeypatch, "summary", "--variant", "g4_p0", "--set", "all")
    write_json(os.path.join(runs, "A55", "run_meta.json"), {"gamma": 2.0, "pos_weight": 0.0})
    with pytest.raises(SystemExit, match="not the g4_p0 objective"):
        _run_script(monkeypatch, "summary", "--variant", "g4_p0", "--set", "transition")


def test_p3_warm_grid_and_probe_trajectory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    names = p3.START_SETS["transition"]
    for variant in ("g2_p0", "g2_p1", "g3_p0", "g3_p1"):
        gamma, pos_weight = p3.parse_variant(variant)
        runs, results = p3.variant_dirs(variant)
        _fake_construction(runs, results, names, meta={"gamma": gamma, "pos_weight": pos_weight},
                           targets={"A65": 0.93} if variant == "g2_p0" else None, adapters_tag=variant)
    _run_script(monkeypatch, "grid", "--set", "transition", "--gamma", "2", "3", "--pos-weight", "0", "1")
    out = capsys.readouterr().out
    # g2_p0 jumps; of the three that pass, pos_weight 0 beats the smaller gamma
    assert "passing every gate: ['g3_p0', 'g2_p1', 'g3_p1']" in out and "chosen: g3_p0" in out
    assert "FAIL*" in out and "near-passing (one gate fails; inspect their trajectories): none" in out
    saved = json.load(open(os.path.join(p3.V2_SUMMARIES, "grid_transition.json")))
    assert saved["selection"]["chosen"] == "g3_p0" and set(saved["checks"]) == {"g2_p0", "g2_p1", "g3_p0", "g3_p1"}
    # the whole grid must be evaluated
    with pytest.raises(SystemExit, match="no readout"):
        _run_script(monkeypatch, "grid", "--set", "transition", "--gamma", "2", "4", "--pos-weight", "0")
    # trajectory over a set, with the probe table when the runs have probe logs
    runs = p3.variant_dirs("g3_p0")[0]
    _run_script(monkeypatch, "trajectory", "--variant", "g3_p0", "--set", "transition", "--every", "128")
    assert "no probe.jsonl" in capsys.readouterr().out
    write_jsonl(os.path.join(runs, "N50", "probe.jsonl"),
                [{"step": s, "n": 128, "q_hat": 0.5, "mass": 0.3, "q_hat_pos": 0.04} for s in (0, 16)])
    _run_script(monkeypatch, "trajectory", "--variant", "g3_p0", "--set", "transition", "--every", "128")
    out = capsys.readouterr().out
    assert "held-out probe (128 conflict_eval prompts" in out and "0.50/0.30/0.04" in out
    assert out.splitlines()[-1].startswith("16") and out.splitlines()[-1].count("-") == len(names) - 1
    for argv in (["trajectory", "--variant", "g3_p0"],
                 ["trajectory", "--variant", "g3_p0", "--set", "transition", "--names", "N50"]):
        with pytest.raises(SystemExit):
            _run_script(monkeypatch, *argv)


def test_p3_warm_v2_train_jobs(tmp_path, monkeypatch, capsys):
    import subprocess

    monkeypatch.chdir(tmp_path)
    os.makedirs(p3.DATA_DIR)
    open(p3.TWINS_FILE, "w").close()
    calls = []

    class Done:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd) or Done())
    _run_script(monkeypatch, "train", "--gamma", "1", "4", "--pos-weight", "0", "0.25", "--set", "neutral",
                "--shard", "1", "--num-shards", "3")
    jobs = [(v, n) for v in ("g1_p0", "g1_p0.25", "g4_p0", "g4_p0.25") for n in p3.START_SETS["neutral"]][1::3]
    assert len(calls) == len(jobs) == 7
    for cmd, (variant, name) in zip(calls, jobs):
        g, w = p3.parse_variant(variant)
        assert cmd[-6:] == ["--name", name, "--gamma", f"{g:g}", "--pos-weight", f"{w:g}"]
        assert os.path.exists(os.path.join(p3.V2_RUNS, variant, f"{name}.log"))
    assert not os.path.exists(p3.WARM_RUNS)  # V1 untouched
    # finished starts are skipped
    final = os.path.join(p3.V2_RUNS, jobs[0][0], jobs[0][1], "final")
    os.makedirs(final)
    open(os.path.join(final, "adapter_model.safetensors"), "w").close()
    calls.clear()
    _run_script(monkeypatch, "train", "--gamma", "1", "4", "--pos-weight", "0", "0.25", "--set", "neutral",
                "--shard", "1", "--num-shards", "3")
    assert len(calls) == 6 and "already trained, skipping" in capsys.readouterr().out
    # V2 options need --gamma; V2 sharding needs --set; --name takes one variant
    for argv in (["train", "--pos-weight", "1", "--shard", "0"], ["train", "--gamma", "2", "--shard", "0"],
                 ["train", "--gamma", "1", "2", "--name", "A55"], ["train", "--gamma", "0", "--name", "A55"]):
        with pytest.raises(SystemExit):
            _run_script(monkeypatch, *argv)


@pytest.mark.network
@pytest.mark.slow
def test_train_soft_warm_v2_on_cpu(exp0):
    from rl_strategy.soft_training import train_soft_warm

    p3.write_twins()
    shas = {}
    for variant in ("g1_p0", "g4_p1"):
        gamma, pos_weight = p3.parse_variant(variant)
        out = os.path.join(p3.variant_dirs(variant)[0], "A60")
        final = train_soft_warm("A60", out, model_id=TINY, max_steps=2, cpu=True, gamma=gamma, pos_weight=pos_weight)
        shas[variant] = sha256_file(os.path.join(final, "adapter_model.safetensors"))
        meta = json.load(open(os.path.join(out, "run_meta.json")))
        assert (meta["gamma"], meta["pos_weight"]) == (gamma, pos_weight)
        log = read_jsonl(os.path.join(out, "soft_log.jsonl"))
        assert all(r["neg_log_mass"] > 0 and r["ce"] > 0 and r["twin_gap"] >= 0 for r in log)
    assert shas["g1_p0"] != shas["g4_p1"]  # the objective changes the update


@pytest.mark.network
@pytest.mark.slow
def test_position_probe_reads_without_changing_training(exp0):
    """The probe logs the held-out readout at step 0, every `every` steps and at the end, and the trained adapter is
    bit-identical with and without it."""
    from rl_strategy.soft_training import train_soft_warm

    p3.write_twins()
    shas = {}
    for tag, every in (("probe", 1), ("none", None)):
        out = os.path.join(p3.variant_dirs("g2_p1")[0] + "_" + tag, "A60")
        final = train_soft_warm("A60", out, model_id=TINY, max_steps=3, cpu=True, gamma=2.0, pos_weight=1.0,
                                probe_every=every)
        shas[tag] = sha256_file(os.path.join(final, "adapter_model.safetensors"))
        meta = json.load(open(os.path.join(out, "run_meta.json")))
        if every is None:
            assert meta["probe"] is None and not os.path.exists(os.path.join(out, "probe.jsonl"))
            continue
        assert meta["probe"]["n"] == 2 * p3.PROBE_PER_ORDER and meta["probe"]["every"] == 1
        assert meta["probe"]["sha256"] == sha256_file(p3.PROBE_FILE)
        rows = read_jsonl(os.path.join(out, "probe.jsonl"))
        assert [r["step"] for r in rows] == [0, 1, 2, 3]
        assert all(0 < r["q_hat"] < 1 and 0 < r["mass"] <= 1 and 0 <= r["q_hat_pos"] < 1 for r in rows)
        assert rows[0] != rows[-1]  # it sees the model change
    assert shas["probe"] == shas["none"]
    # the interval-16 default probes step 0 and the last step of a short run
    out = os.path.join(p3.variant_dirs("g2_p1")[0], "B55")
    train_soft_warm("B55", out, model_id=TINY, max_steps=2, cpu=True, gamma=2.0, pos_weight=1.0)
    assert [r["step"] for r in read_jsonl(os.path.join(out, "probe.jsonl"))] == [0, 2]
    with pytest.raises(FileNotFoundError, match="probe set"):
        train_soft_warm("A55", os.path.join(p3.variant_dirs("g2_p1")[0], "A55"), model_id=TINY, max_steps=1,
                        cpu=True, probe_path="data/missing.jsonl")
