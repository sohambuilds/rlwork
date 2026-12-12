"""Phase 1 (docs/P1_spec.md): candidates, the category hierarchy, the fixed-effects fits and bootstrap, the
equivalence reading, coverage, the frozen transfer prediction, and p1_analyze.py end to end on synthetic data with a
known response law."""

import json
import math
import os
import runpy
import sys

import numpy as np
import pytest

from rl_strategy import p1
from rl_strategy.data import build_experiment, write_jsonl
from rl_strategy.metrics import time_average
from rl_strategy.provenance import sha256_file, write_json

ROOT = os.path.join(os.path.dirname(__file__), "..")
V_IDS = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 522]


def answer_ids(v: int) -> list[int]:
    """The real Qwen tokenisation of `<answer>v</answer>` (checked in test_v_token_ids_on_the_real_tokenizer)."""
    return [27, 9217, 29, *[15 + int(d) for d in str(v)], 522, 9217, 29]


ROW = {"id": "c", "kite": 47, "lamp": 52, "a": 7, "b": 30, "answer_kite": 359, "answer_lamp": 394, "order": "KL"}


def test_runs_and_seed_names_match_training():
    from rl_strategy.training import rollout_seed_run

    assert all(p1.seed_run(s, i) == rollout_seed_run(s, i) for s in "AB" for i in range(1, 6))
    assert len(set(p1.RUNS)) == 14 and {p1.run_side(r) for r in p1.RUNS} == {"A", "B"}
    assert p1.CHECKPOINTS[0] == 0 and p1.LATE[0] in p1.CHECKPOINTS and p1.LATE[1] in p1.CHECKPOINTS
    assert p1.N_BINS == 40


def test_candidates():
    vals = p1.candidate_values(ROW, [123, 456, 359, 456])
    assert 359 not in vals and 394 not in vals and len(vals) == len(set(vals)) and min(vals) >= 0
    for v in (47, 52, 329, 364, 77, 82, 312, 406, 358, 360, 349, 369, 259, 459, 539, 395, 384, 7, 30, 123, 456):
        assert v in vals, v
    assert p1.candidate_values(ROW, [123]) == p1.candidate_values(ROW, [123])
    assert p1.transpositions(359) == [539, 395] and p1.transpositions(100) == [] and p1.transpositions(90) == []


def test_category_hierarchy_first_match():
    c = lambda v, side="A": p1.categorize(v, ROW, side)  # noqa: E731
    assert c(394) == 1 and c(359, "B") == 1          # the other reading's answer
    assert c(47) == 2 and c(52) == 2
    assert c(329) == 3 and c(364) == 3
    assert c(77) == 4 and c(82) == 4
    assert c(358) == 5 and c(349) == 6 and c(539) == 7
    assert c(312) == 8 and c(361) == 8 and c(459) == 8 and c(7) == 8 and c(396) == 8  # 396 = y' + 2
    assert c(395) == 7  # y' + 1, but also a transposition of y* = 359: the earlier rule wins
    assert c(395, "B") == 5 and c(358, "B") == 8      # relative to the run's preferred reading
    assert c(777) == 9
    agree = {"id": "g", "kite": 47, "lamp": 47, "a": 7, "b": 30, "target": 359}
    assert p1.sample_category("<answer>359</answer>", agree) == "correct"
    assert p1.sample_category("nothing", agree) == "unparseable"
    assert p1.sample_category("<answer>47</answer>", agree) == "echoed reading"
    assert p1.sample_category("<answer>360</answer>", agree) == "preferred +-1"
    assert p1.sample_category("<answer>12345</answer>", agree) == "other"
    assert set(p1.GROUP_OF) == set(p1.CATEGORIES)


def test_layout_groups_and_decision_position():
    assert p1.answer_layout(answer_ids(359), V_IDS) == (3, 3)
    assert p1.answer_layout(answer_ids(40), V_IDS) == (3, 2)
    with pytest.raises(ValueError):
        p1.answer_layout([27, 9217, 29, 18, 9217], V_IDS)
    assert p1.decision_group(0, 3, 4, 3) == "adjacent" and p1.decision_group(0, 3, 7, 3) == "distant"
    assert p1.decision_group(1, 3, p1.CLOSE, 3) == "boundary" and p1.decision_group(3, 3, 5, p1.CLOSE) == "boundary"
    assert p1.decision_position(359, 394) == 1 and p1.decision_position(359, 459) == 0
    with pytest.raises(ValueError):
        p1.decision_position(35, 394)


@pytest.mark.network
def test_v_token_ids_on_the_real_tokenizer():
    from rl_strategy.evaluation import completion_token_ids, load_tokenizer
    from rl_strategy.task import answer_string

    tok = load_tokenizer()
    assert p1.v_token_ids(tok) == V_IDS
    assert completion_token_ids(tok, answer_string(359)) == answer_ids(359)


def test_b2_rows():
    filtered = [{"id": f"r{i}", "order": "KL" if i % 2 == 0 else "LK"} for i in range(24)]
    rows = p1.b2_rows(filtered)
    assert [r["id"] for r in rows] == ["r0", "r1", "r12", "r13"] and [r["_step"] for r in rows] == [1, 1, 2, 2]


def test_fe_fit_recovers_slope_residual_and_generic_prediction():
    rng = np.random.default_rng(0)
    n_p, per = 30, 4  # prompts, contexts per prompt
    x, ctx, l0, y, alt = [], [], [], [], []
    for p in range(n_p):
        for k in range(per):
            c = rng.normal()
            for v in range(10):
                l = -rng.uniform(0.5, 15)
                is_alt = k == 1 and v == 0
                x.append(p), ctx.append(p * 10 + k), l0.append(l), alt.append(is_alt)
                y.append(c + 0.3 * l + (0.7 if is_alt else 0.0))
    x, ctx, l0, y, alt = map(np.asarray, (x, ctx, l0, y, alt))
    W = p1.bootstrap_weights(n_p, 50)
    assert W.shape == (51, n_p) and (W[0] == 1).all() and (W[1:].sum(1) == n_p).all()
    f = p1.FEFit(y, l0, ctx, x, ~alt, n_p)
    th = f.theta(W)
    assert np.allclose(th[:, 0], 0.3)
    r, g = f.evaluate(f.target(alt), th, W)
    assert np.allclose(r, 0.7)
    expect_g = np.mean([y[i] - 0.7 for i in np.flatnonzero(alt)])
    assert math.isclose(g[0], expect_g, rel_tol=1e-9)
    # with every prompt weighted once, the FE slope equals OLS with explicit context dummies
    noisy = y + rng.normal(0, 0.5, len(y))
    f2 = p1.FEFit(noisy, l0, ctx, x, ~alt, n_p)
    _, inv = np.unique(ctx[~alt], return_inverse=True)
    D = np.eye(inv.max() + 1)[inv]
    coef = np.linalg.lstsq(np.column_stack([l0[~alt], D]), noisy[~alt], rcond=None)[0]
    assert math.isclose(f2.theta(W[:1])[0, 0], coef[0], rel_tol=1e-9)


def test_late_window_matches_time_average():
    steps = list(p1.CHECKPOINTS)
    vals = [math.sin(s / 17) for s in steps]
    assert math.isclose(p1.late_window(np.asarray(vals)), time_average(steps, vals, 40, 120), rel_tol=1e-12)


def test_equivalence_reading():
    d = lambda point, spread: np.concatenate([[point], np.linspace(point - spread, point + spread, 200)])  # noqa
    assert p1.equivalence_band(0.1) == 0.05 and p1.equivalence_band(-2.0) == pytest.approx(0.2)
    assert p1.equivalence_label(d(0.01, 0.03), 0.1)["label"] == "ordinary"
    assert p1.equivalence_label(d(0.3, 0.1), 2.0)["label"] == "strategy-specific"
    assert p1.equivalence_label(d(0.3, 0.1), 2.0, [0.2, 0.3, -0.1, 0.4, 0.3])["label"] == "inconclusive"
    assert p1.equivalence_label(d(0.05, 0.1), 0.1)["label"] == "inconclusive"


def test_bins_support_and_model_dependence():
    assert list(p1.bin_index([-20.0, -19.99, -0.2, 0.0, -20.01, 0.1, np.nan])) == [0, 0, 39, 39, -1, -1, -1]
    assert p1.bin_counts([-0.1, -0.2, -5.0]).sum() == 3
    support = np.zeros(p1.N_BINS, bool)
    support[39] = True
    assert list(p1.supported([-0.3, -0.6], support)) == [True, False]
    assert p1.model_dependence(0.02, 0.04) == pytest.approx(0.08)
    assert p1.model_dependence(2.0, 3.0) == pytest.approx(0.4)


def test_predict_margins_linear_law():
    D, T = 11, len(p1.CHECKPOINTS)
    beta = np.tile(np.asarray([0.002 * t for t in p1.CHECKPOINTS]), (D, 1))
    pw = np.zeros((D, T, 1 + len(p1.KNOTS)))
    pw[..., 0] = beta
    support = np.zeros(p1.N_BINS, bool)
    support[36:] = True  # [-2, 0]
    law = {"steps": list(p1.CHECKPOINTS), "beta": beta, "piecewise": pw, "support": support}
    lk, ll = np.log([0.6, 0.7, 0.9]), np.log([0.4, 0.3, 0.1])
    out = p1.predict_margins(law, lk, ll)
    expect = (1 + 0.16) * np.mean(lk - ll)  # late window of 0.002 t over 40..120 is 0.16
    assert out["linear"]["all"]["point"] == pytest.approx(expect)
    assert out["piecewise"]["all"]["point"] == pytest.approx(expect)
    assert not out["model_dependent"]
    assert out["supported_fraction"] == pytest.approx(2 / 3) and out["support_label"] == "extrapolative"
    assert out["linear"]["supported"]["point"] == pytest.approx(1.16 * np.mean((lk - ll)[:2]))


def test_decision_token_logps():
    rows = [ROW]
    kl_v = np.full((1, 2, 9, 11), -9.0)
    kl_v[0, 0, 4, 5] = -0.4  # KITE 359: second digit 5
    kl_v[0, 0, 4, 9] = -1.2  # LAMP 394: second digit 9
    arrays = {"kl_ids": np.asarray([[answer_ids(359), answer_ids(394)]]), "kl_v": kl_v}
    lk, ll = p1.decision_token_logps(arrays, rows, V_IDS)
    assert lk.tolist() == [-0.4] and ll.tolist() == [-1.2]


# ----------------------------------------------------------------------------------------------------------------
# p1_analyze.py end to end on synthetic extractions with a known law
# ----------------------------------------------------------------------------------------------------------------
B_DEC = {"grpo": 0.002, "sftctl": 0.001}         # decision-point slope beta_t = B * t
DELTA_DEC = {"grpo": 0.0, "sftctl": -0.004}      # alternative's extra change at t: DELTA * t
B_SEQ = {"grpo": 0.003, "sftctl": 0.0015}
DELTA_SEQ = {"grpo": 0.0, "sftctl": 0.002}


def _synthetic(tmp_path, n_prompts=40):
    rows = build_experiment("L3", n_pool=10).conflict_eval[:n_prompts]
    write_jsonl("data/L3/conflict_eval.jsonl", rows)
    write_jsonl("data/L3/rl_train_filtered.jsonl", [{"id": "rl_0", "order": "KL"}])
    os.makedirs("docs", exist_ok=True)
    with open(p1.SPEC_PATH, "w") as f:
        f.write("spec\n")
    spec_sha = sha256_file(p1.SPEC_PATH)
    rng = np.random.default_rng(1)
    cands = [p1.candidate_values(r, [101 + i, 202 + i]) for i, r in enumerate(rows)]
    L = 9
    v0 = -rng.uniform(0.1, 15, (n_prompts, 2, L, 11))
    d0_alt = -rng.uniform(1, 25, (n_prompts, 2))
    d0_c = [-rng.uniform(1, 25, len(c)) for c in cands]
    ctx_shift = {t: rng.normal(0, 1, (n_prompts, 2, L)) for t in p1.CHECKPOINTS}
    prompt_shift = {t: rng.normal(0, 1, n_prompts) for t in p1.CHECKPOINTS}
    manifest = {"files": {}}
    for run in p1.RUNS:
        method, side = run.split("_")[0], p1.run_side(run)
        path, alt_path = (0, 1) if side == "A" else (1, 0)
        recs = {t: [] for t in p1.CHECKPOINTS}
        for t in p1.CHECKPOINTS:
            kl_ids = np.full((n_prompts, 2, L), -1, np.int32)
            kl_tok = np.full((n_prompts, 2, L), np.nan, np.float32)
            kl_v = (v0 * (1 + B_DEC[method] * t) + ctx_shift[t][..., None]).astype(np.float32)
            cp, cv, cid, ctok = [], [], [], []
            for x, row in enumerate(rows):
                for q, val in enumerate((row["answer_kite"], row["answer_lamp"])):
                    ids = answer_ids(val)
                    kl_ids[x, q, :len(ids)] = ids
                    kl_tok[x, q, :len(ids)] = 0.0
                ystar = (row["answer_kite"], row["answer_lamp"])[path]
                yalt = (row["answer_kite"], row["answer_lamp"])[alt_path]
                j = p1.decision_position(ystar, yalt)
                kl_v[x, path, 3 + j, int(str(yalt)[j])] += DELTA_DEC[method] * t
                kl_tok[x, alt_path, 3 + j] = (d0_alt[x, alt_path] * (1 + B_SEQ[method] * t) + prompt_shift[t][x]
                                              + DELTA_SEQ[method] * t)
                ref = answer_ids(ystar)
                for i, val in enumerate(cands[x]):
                    ids = answer_ids(val)
                    idx = next(k for k in range(min(len(ids), len(ref))) if ids[k] != ref[k])
                    tok = np.zeros(12, np.float32) * np.nan
                    tok[:len(ids)] = 0.0
                    tok[idx] = d0_c[x][i] * (1 + B_SEQ[method] * t) + prompt_shift[t][x]
                    cid_row = np.full(12, -1, np.int32)
                    cid_row[:len(ids)] = ids
                    cp.append(x), cv.append(val), cid.append(cid_row), ctok.append(tok)
                recs[t].append({"task": "logprob_conflict", "id": row["id"],
                                "lp_kite": float(np.nansum(kl_tok[x, 0])), "lp_lamp": float(np.nansum(kl_tok[x, 1]))})
            out = os.path.join(p1.OUT_DIR, "runs", run, f"step_{t}")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez(out + ".npz", kl_ids=kl_ids, kl_tok=kl_tok, kl_v=kl_v, cand_prompt=np.asarray(cp),
                     cand_value=np.asarray(cv), cand_ids=np.stack(cid), cand_tok=np.stack(ctok))
            adapter = f"runs/L3/{run}/checkpoint-{t}"
            write_json(out + ".json", {"run": run, "step": t, "spec_sha256": spec_sha, "candidates_sha256": "c",
                                       "adapter": adapter, "adapter_sha256": f"h{run}{t}", "v_ids": V_IDS})
            manifest["files"][f"{adapter}/adapter_model.safetensors"] = {"sha256": f"h{run}{t}"}
            write_jsonl(os.path.join(p1.EXP0_RESULTS_DIR, "runs", run, f"step_{t}.records.jsonl"), recs[t])
    write_json(p1.FREEZE_MANIFEST, manifest)
    # B1: one screened training prompt (A: 8/16 correct, B: 12/16), active at step 1 and inactive at step 30 of the
    # first A seed run; B2: one errors file
    write_json(os.path.join(p1.EXP0_RESULTS_DIR, "screen", "chunk_0000.json"),
               {"survivors": ["rl_0"], "results": {"strict": {"A": {"correct": [8]}, "B": {"correct": [12]}}}})
    write_jsonl(os.path.join(p1.EXP0_RUNS_DIR, p1.seed_run("A", 1), "prompts_rank0.jsonl"),
                [{"step": 1, "ids": ["rl_0"], "rewards": [["rl_0", r] for r in (1, 0, 1, 1, 0, 1, 1, 1)]},
                 {"step": 30, "ids": ["rl_0"], "rewards": [["rl_0", 1]] * 8}])
    write_json(os.path.join(p1.OUT_DIR, "errors", p1.main_grpo_run("A"), "step_0.json"),
               {"records": [{"id": "rl_0", "trained_at_step": 1, "order": "KL", "texts": [],
                             "labels": ["correct", "correct", "echoed reading", "unparseable"]}]})


def test_p1_analyze_recovers_a_known_law(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _synthetic(tmp_path)
    monkeypatch.setattr(sys, "argv", ["p1_analyze.py", "--n-boot", "40"])
    runpy.run_path(os.path.join(ROOT, "scripts", "p1_analyze.py"), run_name="__main__")
    printed = capsys.readouterr().out
    assert "inputs OK" in printed
    resp = json.load(open(os.path.join(p1.OUT_DIR, "response.json")))
    late_b = {m: b * 80 for m, b in B_DEC.items()}  # late window of b*t over 40..120 is 80 b
    for side in "AB":
        assert resp["decision"]["beta_grpo_minus_sft"][side]["point"] == pytest.approx(late_b["grpo"] - late_b["sftctl"])
    alt = resp["decision"]["alternative"]
    for scope in ("A", "B", "mean_AB"):
        assert alt[scope]["within_sft"]["point"] == pytest.approx(DELTA_DEC["sftctl"] * 80)
        assert alt[scope]["within_sft"]["label"] == "strategy-specific"
        assert alt[scope]["within_grpo_seed_mean"]["point"] == pytest.approx(0.0, abs=1e-5)  # float32 storage
        assert alt[scope]["within_grpo_seed_mean"]["label"] == "ordinary"
        assert alt[scope]["grpo_minus_sft_seed_mean"]["point"] == pytest.approx(-DELTA_DEC["sftctl"] * 80)
        assert alt[scope]["grpo_minus_sft_seed_mean"]["label"] == "strategy-specific"
    seq = resp["candidates"]["alternative"]["mean_AB"]["grpo_minus_sft_seed_mean"]
    assert seq["point"] == pytest.approx(-DELTA_SEQ["sftctl"] * 80)
    assert resp["candidates"]["slopes_late"]["grpo_A"]["point"] == pytest.approx(B_SEQ["grpo"] * 80)
    tr = json.load(open(os.path.join(p1.OUT_DIR, "transfer.json")))
    assert tr["draws_sha256"] == sha256_file(tr["draws_file"])
    digest = sha256_file(p1.TRANSFER_PATH)
    assert f"transfer.json sha256 {digest}" in printed
    with pytest.raises(SystemExit, match="not recorded"):
        p1.load_law("GRPO")
    law = p1.load_law("GRPO", allow_unfrozen=True)
    assert law["beta"][0] == pytest.approx(np.asarray([B_DEC["grpo"] * t for t in p1.CHECKPOINTS]))
    monkeypatch.setattr(p1, "FROZEN_TRANSFER_SHA256", digest)
    assert p1.load_law("SFT")["beta"].shape == law["beta"].shape
    # a re-run once frozen leaves the frozen law alone
    runpy.run_path(os.path.join(ROOT, "scripts", "p1_analyze.py"), run_name="__main__")
    assert sha256_file(p1.TRANSFER_PATH) == digest and "frozen law is untouched" in capsys.readouterr().out
    assert os.path.exists(os.path.join(p1.OUT_DIR, "transfer.rerun.json"))
    monkeypatch.setattr(p1, "FROZEN_TRANSFER_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="not the frozen"):
        p1.load_law("GRPO")
    q = tr["illustration"]["GRPO"]["0.70"]
    assert q["linear"]["all"]["point"] == pytest.approx((1 + late_b["grpo"]) * math.log(0.7 / 0.3))
    assert q["support_label"] == "extrapolative"  # 40 synthetic prompts cannot fill 200 items per bin
    # every ordinary group sits exactly on the common law, so transport is supported
    assert resp["transport"]["reading"] == "transport supported"


@pytest.mark.network
def test_extraction_matches_the_experiment0_scorer_on_a_tiny_model():
    """p1_extract.score on a tiny random Qwen3 with the real tokenizer: the per-token log-probs of the KITE / LAMP
    answers and of every candidate sum to what Experiment 0's completion_logprobs gives, and the V log-probs contain
    the teacher-forced token's own log p at every digit and closing position."""
    import importlib.util

    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    from rl_strategy.evaluation import completion_logprobs, distractor_answers, load_tokenizer
    from rl_strategy.task import answer_string

    spec = importlib.util.spec_from_file_location("p1_extract_script", os.path.join(ROOT, "scripts", "p1_extract.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok = load_tokenizer()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    rows = build_experiment("L3", n_pool=10).conflict_eval[:3]
    cands = [p1.candidate_values(r, distractor_answers(r)) for r in rows]
    v_ids = p1.v_token_ids(tok)
    out = mod.score(model, tok, rows, cands, v_ids, device="cpu", batch_size=7)
    convs = [r["prompt"] for r in rows for _ in range(2)]
    comps = [answer_string(v) for r in rows for v in (r["answer_kite"], r["answer_lamp"])]
    ref = completion_logprobs(model, tok, convs, comps, device="cpu", batch_size=4)
    assert np.allclose(np.nansum(out["kl_tok"], 2).ravel(), [lp for lp, _ in ref], atol=1e-4)
    assert out["cand_value"].tolist() == [v for c in cands for v in c]
    cref = completion_logprobs(model, tok, [rows[x]["prompt"] for x in out["cand_prompt"]],
                               [answer_string(v) for v in out["cand_value"]], device="cpu", batch_size=16)
    assert np.allclose(np.nansum(out["cand_tok"], 1), [lp for lp, _ in cref], atol=1e-4)
    for x in range(len(rows)):
        for q in range(2):
            ids = out["kl_ids"][x, q]
            ids = ids[ids >= 0]
            n_prefix, n_dig = p1.answer_layout(ids, v_ids)
            for pos in range(n_prefix, n_prefix + n_dig + 1):
                assert out["kl_v"][x, q, pos, v_ids.index(int(ids[pos]))] == pytest.approx(out["kl_tok"][x, q, pos])
    b1 = resp["b1"]
    assert b1["screen_counts_found"] == [1, 1]
    assert b1["A"]["seeds_pooled"] == {"1-20 | [0.00,0.10)": {"active_fraction": 1.0, "groups": 1},
                                       "21-40 | [0.00,0.10)": {"active_fraction": 0.0, "groups": 1}}
    assert b1["B"]["seeds_pooled"] == {}
    assert p1.seed_run("A", 1) not in b1["runs_without_reward_logs"]
    assert p1.seed_run("A", 2) in b1["runs_without_reward_logs"]
    b2 = resp["b2"][p1.main_grpo_run("A")]
    assert b2["0"]["all"] == {"correct": 0.5, "echoed reading": 0.25, "unparseable": 0.25}
    assert b2["0"]["seen"] == {} and b2["0"]["unseen"] == b2["0"]["all"] and b2["20"] is None
    assert "B2 (descriptive)" in printed
    rep = resp["exp0_reproduction"][p1.seed_run("B", 3)]["40"]
    assert rep["max_mean_diff"] < 1e-5 and rep["median_abs_diff"] < 1e-5
    rows_b1 = [json.loads(line) for line in open(os.path.join(p1.OUT_DIR, "b1_prompts.jsonl"))]
    assert [(r["step"], r["active"], r["strict_correct"]) for r in rows_b1] == [(1, True, {"A": 8, "B": 12}),
                                                                                 (30, False, {"A": 8, "B": 12})]


def test_p1_analyze_refuses_when_exp0_is_not_reproduced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _synthetic(tmp_path)
    path = os.path.join(p1.EXP0_RESULTS_DIR, "runs", p1.sft_run("A"), "step_60.records.jsonl")
    recs = [json.loads(line) for line in open(path)]
    write_jsonl(path, [r | {"lp_kite": r["lp_kite"] - 0.1} for r in recs])
    monkeypatch.setattr(sys, "argv", ["p1_analyze.py", "--n-boot", "5"])
    with pytest.raises(SystemExit, match="reproduction"):
        runpy.run_path(os.path.join(ROOT, "scripts", "p1_analyze.py"), run_name="__main__")


def test_p1_backtest_applies_the_frozen_law_unchanged(tmp_path, monkeypatch, capsys):
    """Synthetic runs whose decision margins follow the fitted law exactly back-test with no gap; the planted extra
    drop of the alternative in the A-start SFT control shows up as exactly that gap. The law files are not touched."""
    monkeypatch.chdir(tmp_path)
    _synthetic(tmp_path)
    monkeypatch.setattr(sys, "argv", ["p1_analyze.py", "--n-boot", "40"])
    runpy.run_path(os.path.join(ROOT, "scripts", "p1_analyze.py"), run_name="__main__")
    law_files = {p: sha256_file(os.path.join(p1.OUT_DIR, p)) for p in ("transfer.json", "transfer_draws.npz")}
    before = set(os.listdir(p1.OUT_DIR))
    monkeypatch.setattr(sys, "argv", ["p1_backtest.py"])
    runpy.run_path(os.path.join(ROOT, "scripts", "p1_backtest.py"), run_name="__main__")
    assert "actual/linear" in capsys.readouterr().out
    assert set(os.listdir(p1.OUT_DIR)) - before == {"backtest.json"}
    assert law_files == {p: sha256_file(os.path.join(p1.OUT_DIR, p)) for p in law_files}
    runs = json.load(open(os.path.join(p1.OUT_DIR, "backtest.json")))["runs"]
    for run in p1.RUNS:
        e = runs[run]
        gap = 0.0 if run != p1.sft_run("A") else -DELTA_DEC["sftctl"] * 80  # late window of 0.004 t is 0.32
        actual = e["actual"]["movement"]["point"]
        assert actual == pytest.approx(80 * B_DEC[run.split("_")[0]] * e["m0_mean"] + gap, abs=1e-4)
        for scope in ("pooled", "own_start"):
            pred = e["predicted"][scope]
            assert actual - pred["linear_movement"]["point"] == pytest.approx(gap, abs=1e-4)
            assert actual - pred["piecewise_movement"]["point"] == pytest.approx(gap, abs=1e-4)
            assert p1.late_window(np.asarray(pred["linear_trajectory"])) - e["m0_mean"] == pytest.approx(
                pred["linear_movement"]["point"], abs=1e-9)
    for side in p1.SIDES:
        e = runs[f"grpo_{side}_seed_mean"]
        assert e["actual_movement"]["point"] == pytest.approx(e["predicted"]["pooled"]["linear_movement"]["point"],
                                                              abs=1e-4)
