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


def _summary(name: str, adapter_sha: str, target: float, acc: float = 0.9):
    return {"model": name, "base": config.MODEL_ID, "base_sha256": None,
            "adapter": f"runs/P3/warm/{name}/final", "adapter_sha256": adapter_sha,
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
