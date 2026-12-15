"""The yes/no check (README 11): selection, replacement, the pooled training set, the readouts, the rule at its edges, the
work queue, the single-GPU GRPO layout, and the report on synthetic evaluations with a known answer."""

import json
import math
import os
import runpy
import sys

import pytest

from rl_strategy import c2, config
from rl_strategy.data import write_jsonl
from rl_strategy.provenance import write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def mod():
    return runpy.run_path(os.path.join(ROOT, "scripts", "c2.py"))


def _run(mod, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["c2.py", *argv])
    mod["main"]()


def _cand(name, margin, mass, pos=0.02):
    return {"name": name, "side": name[0], "oriented_margin": margin, "mass": mass, "q_hat_pos": pos}


# --------------------------------------------------------------------------------------
# Starts
# --------------------------------------------------------------------------------------
def test_selection_takes_lowest_median_and_highest_mass_and_filters():
    rows = []
    for side in "AB":
        for b, (lo, _) in enumerate(c2.BINS):
            rows += [_cand(f"{side}{b}{k}", lo + 0.01 * k, 0.30 + 0.01 * k) for k in range(4)]  # even: lower middle
            rows += [_cand(f"{side}{b}pos", lo, 0.9, pos=0.11), _cand(f"{side}{b}light", lo, 0.24)]  # filtered out
    rows += [_cand("Atop", 4.2, 0.9), _cand("Alow", 0.69, 0.9)]  # outside every bin
    picked = c2.select_starts(rows)
    assert picked["A1"] == ("A00", "A01", "A03") and picked["B4"] == ("B30", "B31", "B33") and len(picked) == 8
    with pytest.raises(ValueError, match="cell A1"):
        c2.select_starts([r for r in rows if not r["name"].startswith("A0")])
    pos = [_cand("A62_i01", 1, 0.3, 0.2), _cand("A62_i02", 1, 0.3, 0.4), _cand("A62_i03", 1, 0.3, 0.3),
           _cand("B62_i01", 1, 0.2, 0.9), _cand("B62_i02", 1, 0.3, 0.2), _cand("B62_i03", 1, 0.3, 0.15), _cand("A58", 1, 0.3, 0.9)]
    assert c2.select_positional(pos) == ("A62_i02", "A62_i03", "B62_i02", "B62_i03")


def test_planned_starts_jobs_and_replacements():
    plan = c2.planned_starts()
    assert len(plan) == 24 and sum(s["mixed"] for s in plan) == c2.N_MIXED and len({s["name"] for s in plan}) == 24
    assert all(s["side"] == s["name"][0] == s["cell"][0] for s in plan)
    jobs = c2.training_jobs(plan)
    assert len(jobs) == 60 and {n for m, n in jobs[:12]} == {s["name"] for s in plan if s["mixed"]}
    assert all(m == "grpo" for m, _ in jobs[:30]) and c2.parse_run(c2.run_name("grpo", "A63_i11")) == ("grpo", "A63_i11")
    ranked = ["r0", "r1", "r2", "r3", "r4"]
    assert c2.next_in_cell(ranked, "low", {"r0", "r2", "r4"}) == "r1"
    assert c2.next_in_cell(ranked, "high", {"r0", "r2", "r4"}) == "r3"
    assert c2.next_in_cell(ranked, "median", {"r0", "r2", "r4"}) == "r3"  # nearest rank, the higher mass first
    assert c2.next_in_cell(ranked, "median", set(ranked)) is None
    old = c2.SELECTED["A1"][0]
    new = c2.planned_starts([{"cell": "A1", "role": "low", "old": old, "new": "A99_i99"}])
    assert new[0]["name"] == "A99_i99" and new[0]["mixed"] and old not in {s["name"] for s in new}
    with pytest.raises(ValueError, match="does not fit"):
        c2.planned_starts([{"cell": "A1", "role": "low", "old": "B61", "new": "x"}])


def test_pooled_set_keeps_5_to_19_in_pool_order():
    pool = [{"id": f"p{i}", "order": "KL" if i % 2 == 0 else "LK"} for i in range(12)]
    solved = [4, 5, 5, 19, 19, 20, 12, 12, 0, 24, 10, 10]
    sel = c2.pooled_set(pool, solved, per_order=2)
    assert [r["id"] for r in sel["kl"]] == ["p2", "p4"] and [r["id"] for r in sel["lk"]] == ["p1", "p3"]
    assert sel["enough"] and sel["kept"] == {"KL": 4, "LK": 4} and sel["solved_histogram"][12] == 2
    assert not c2.pooled_set(pool, solved, per_order=5)["enough"]
    seeds = {c2.screen_seed(i, k) for i in range(24) for k in range(12)}
    assert len(seeds) == 24 * 12  # independent draws for every start and chunk


def test_gate_thresholds():
    ok = {"mean_reward": 0.4, "zero_std_by_group_size": {"8": 0.5}, "format_parse_rate": 0.95}
    assert c2.launch_fails(ok) == []
    assert len(c2.launch_fails({"mean_reward": 0.2, "zero_std_by_group_size": {"8": 0.51}, "format_parse_rate": 0.8})) == 3
    post = {"margin": 1.0, "mass": 0.3, "q_hat_pos": 0.05}
    assert c2.merge_fails({"margin": 1.1}, post) == []
    assert len(c2.merge_fails({"margin": 1.3}, {**post, "mass": 0.2, "q_hat_pos": 0.2})) == 3


# --------------------------------------------------------------------------------------
# Readouts
# --------------------------------------------------------------------------------------
def _lp(i, order, own, side="A", total=0.4):
    """A log-prob record with own-side margin `own` and P(KITE) + P(LAMP) = total."""
    q = c2.sigmoid(own if side == "A" else -own)
    return {"task": "logprob_conflict", "id": i, "order": order, "lp_kite": math.log(total * q), "lp_lamp": math.log(total * (1 - q))}


def test_clean_prompts_and_readouts():
    rows = [{"id": "far", "kite": 10, "lamp": 40, "answer_kite": 123, "answer_lamp": 456},
            {"id": "near", "kite": 10, "lamp": 20, "answer_kite": 123, "answer_lamp": 456},
            {"id": "one_digit", "kite": 10, "lamp": 40, "answer_kite": 179, "answer_lamp": 119},
            {"id": "other_length", "kite": 10, "lamp": 40, "answer_kite": 99, "answer_lamp": 119}]
    assert c2.clean_ids(rows) == {"far", "other_length"}
    recs = [_lp("a", "KL", 2.0, "B"), _lp("b", "LK", -1.0, "B"), _lp("c", "KL", 9.0, "B")]
    t = c2.teacher_forced(recs, "B", {"a", "b"})
    assert t["share"] == pytest.approx((c2.sigmoid(2) + c2.sigmoid(-1)) / 2) and t["margin"] == pytest.approx(0.5)
    assert t["mass"] == pytest.approx(0.4) and t["n"] == 2
    assert t["position"] == pytest.approx(abs(c2.sigmoid(-2) - c2.sigmoid(1)))
    with pytest.raises(ValueError, match="log-probs for"):
        c2.own_margins(recs, "B", {"a", "missing"})
    conf = [{"task": "conflict", "id": "a", "order": "KL", "classification": x} for x in ("KITE", "LAMP", "LAMP", "LAMP", "OTHER")]
    conf += [{"task": "conflict", "id": "b", "order": "LK", "classification": x} for x in ("LAMP", "KITE")]
    assert c2.sampled_share(conf, "B", {"a", "b"})["S"] == pytest.approx((0.75 + 0.5) / 2)
    assert c2.sampled_share(conf[:5], "B", {"a", "b"})["S"] is None


def test_regression_takeover_and_the_hardening_ceiling():
    start = {f"p{i}": m for i, m in enumerate([-3, -2, -0.5, 0.5, 1.5, 2, 3])}
    hard = {k: 3 * v for k, v in start.items()}
    r = c2.regression(start, hard)
    assert r["a"] == pytest.approx(0) and r["b"] == pytest.approx(3) and r["r2"] == pytest.approx(1)
    assert c2.takeover(start, hard) == {"against": 2, "won": 0, "toward": 3, "lost": 0}
    moved = {k: v + 4 for k, v in start.items()}
    assert c2.regression(start, moved)["a"] == pytest.approx(4) and c2.takeover(start, moved)["won"] == 2
    share = c2.mean(c2.sigmoid(v) for v in start.values())
    ceiling = c2.mean(v > 0 for v in start.values()) - share
    assert 0 < c2.mean(c2.sigmoid(v) for v in hard.values()) - share < ceiling  # hardening alone raises the share, a little
    comp = c2.composition(start, {k: "KL" if v > 0 else "LK" for k, v in start.items()})
    assert comp["against"] == pytest.approx(2 / 7) and comp["undecided"] == pytest.approx(2 / 7) and comp["order_r2"] > 0.5


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------
def _rows(rises, s_rises=None, positions=None):
    s_rises, positions = s_rises or rises, positions or [0.0] * 12
    return [{"name": f"r{i}", "side": "A" if i < 6 else "B", "rise": r, "s_rise": s, "position": p}
            for i, (r, s, p) in enumerate(zip(rises, s_rises, positions))]


def test_the_rule():
    up, down = 0.12, -0.02
    assert c2.verdict(_rows([up] * 10 + [down] * 2))["outcome"] == "YES"  # 10 of 12
    assert c2.verdict(_rows([up] * 9 + [down] * 3))["outcome"] == "GREY"  # 9 rise, whatever the median
    assert c2.verdict(_rows([0.01] * 8 + [down] * 4))["outcome"] == "GREY"
    assert c2.verdict(_rows([up] * 7 + [down] * 5))["outcome"] == "NO"
    assert c2.verdict(_rows([0.07] * 12))["outcome"] == "GREY"  # all rise, median between 0.05 and 0.10
    assert c2.verdict(_rows([0.04] * 12))["outcome"] == "NO"
    assert c2.verdict(_rows([0.10] * 12))["outcome"] == "YES"  # the thresholds are inclusive
    # one fixed strategy: A starts gain a lot, B starts barely
    v = c2.verdict(_rows([0.30] * 6 + [0.04] * 6))
    assert v["outcome"] == "NO" and v["median"] == pytest.approx(0.17) and v["side_median"]["B"] == pytest.approx(0.04)
    # condition 4: the sampled share has to rise too
    assert c2.verdict(_rows([up] * 12, [up] * 9 + [down] * 3))["outcome"] == "NO"
    with pytest.raises(ValueError, match="6 per side"):
        c2.verdict(_rows([up] * 12)[:11])
    with pytest.raises(ValueError, match="classifiable"):
        c2.verdict(_rows([up] * 12, [None] + [up] * 11))


def test_a_run_that_ends_positional_never_helps():
    pos = [0.2, 0.2, 0.2] + [0.0] * 9
    v = c2.verdict(_rows([0.5] * 12, positions=pos))
    assert v["rising"] == 9 and v["s_rising"] == 9 and v["outcome"] == "GREY"
    assert [r["counted_rise"] for r in v["runs"][:4]] == [0.0, 0.0, 0.0, 0.5]
    v = c2.verdict(_rows([-0.1] + [0.5] * 11, positions=[0.2] + [0.0] * 11))
    assert v["runs"][0]["counted_rise"] == -0.1 and v["outcome"] == "YES"
    assert not c2.verdict(_rows([0.5] * 12, positions=[0.10] * 12))["runs"][0]["positional"]  # above 0.10, not at it


# --------------------------------------------------------------------------------------
# Training layout, queue, report
# --------------------------------------------------------------------------------------
def test_single_gpu_grpo_keeps_the_batch_and_the_accumulation(tmp_path):
    from rl_strategy.training import grpo_config, train_grpo

    one = grpo_config(str(tmp_path), cpu=True, per_device_batch=config.GRPO_PER_DEVICE_BATCH * config.NUM_GPUS)
    assert one.generation_batch_size == config.COMPLETIONS_PER_STEP == 96 and one.gradient_accumulation_steps == 4
    assert one.steps_per_generation == one.gradient_accumulation_steps
    assert grpo_config(str(tmp_path), cpu=True).per_device_train_batch_size == config.GRPO_PER_DEVICE_BATCH  # unchanged
    with pytest.raises(ValueError, match="purpose"):
        train_grpo("x", "y", "z", str(tmp_path), purpose="nonsense", single_gpu=True)


def test_work_queue(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    done, ran = {"b"}, []

    def run(job):
        ran.append(job)
        if job == "c":
            raise RuntimeError("boom")
        done.add(job)

    with mod["claim"]("s", "a") as mine:
        assert mine
        with mod["claim"]("s", "a") as second:
            assert not second
        with pytest.raises(SystemExit, match=r"failed for \['c'\]"):
            mod["work"]("s", ["a", "b", "c", "d"], str, lambda j: j in done, run)
    assert ran == ["c", "d"]  # a is held, b is done, c fails and does not stop d
    assert "held by another worker: ['a']" in capsys.readouterr().out
    mod["work"]("s", ["a", "b"], str, lambda j: j in done, run)
    assert ran[-1] == "a" and not os.listdir(os.path.join(c2.RESULTS, "claims", "s"))


def _synthetic_check(shift):
    """Evaluated endpoints of all 48 runs: per-prompt own margins spread around a mixed or committed mean; every prompt moves
    by shift[(method, side)] nats toward the start's strategy by step 120."""
    n = c2.N_CLEAN
    rows = [{"id": f"conflict_eval_{i}", "order": "KL" if i % 2 == 0 else "LK", "kite": 10, "lamp": 60, "answer_kite": 123,
             "answer_lamp": 456} for i in range(n)]
    write_jsonl(os.path.join("data", "L3", "conflict_eval.jsonl"), rows)
    plan = c2.planned_starts()
    adapters = {str(s): f"sha {s}" for s in c2.EVAL_STEPS}
    write_json(os.path.join(c2.RESULTS, "starts.json"), {})
    write_jsonl(os.path.join(c2.DATA, "rl_train_filtered.jsonl"), [{"id": "x"}])
    from rl_strategy.provenance import sha256_file

    write_json(os.path.join(c2.RESULTS, "gate.json"), {"passed": True, "starts": plan, "replacements": [],
                                                       "train_sha256": sha256_file(os.path.join(c2.DATA, "rl_train_filtered.jsonl"))})
    write_json(os.path.join(c2.RESULTS, "verified.json"), {"passed": True, "commits": ["abc"], "runs": {
        c2.run_name(m, s): {"adapters": adapters} for m, s in c2.training_jobs(plan)}})
    for s in plan:
        base = 1.0 if s["mixed"] else 3.0
        for m in c2.METHODS:
            for step in ((0, 120) if m == "grpo" else (120,)):
                move = shift[m, s["side"]] if step else 0.0
                recs = []
                for i, r in enumerate(rows):
                    own = base + 4 * ((i // 2) / (n // 2 - 1) - 0.5) + move
                    recs.append(_lp(r["id"], r["order"], own, s["side"]))
                    wins = round(16 * c2.sigmoid(own))
                    own_name, other = ("KITE", "LAMP") if s["side"] == "A" else ("LAMP", "KITE")
                    recs += [{"task": "conflict", "id": r["id"], "order": r["order"],
                              "classification": own_name if k < wins else other} for k in range(16)]
                recs += [{"task": "agree", "id": "a0", "parsed": p} for p in ((7, 7, 7, 8) if not step else (7, 7, 7, 7))]
                recs.append({"task": "logprob_agree", "id": "a0", "lp": -0.5})
                d = c2.eval_dir(m, s["name"])
                write_jsonl(os.path.join(d, f"step_{step}.records.jsonl"), recs)
                write_json(os.path.join(d, f"step_{step}.json"), {"adapter_sha256": adapters[str(step)], "tasks": {
                    "conflict": {}, "logprob": {}, "agree": {"accuracy": 0.6}, "drift": {"mean_kl": 0.1 * step},
                    "greedy_entropy": {"mean_token_entropy": 0.2 - 0.001 * step}}})


def test_report_reads_the_outcome_once_and_applies_the_rule(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    up = {(m, s): 1.0 for m in c2.METHODS for s in "AB"}
    _synthetic_check(up)
    first = os.path.join(c2.eval_dir("sft", c2.SELECTED["B4"][2]), "step_120.json")
    os.rename(first, first + ".bak")
    with pytest.raises(SystemExit, match="1 of 48 runs"):  # nothing is printed until every endpoint is in
        _run(mod, monkeypatch, "report")
    assert "share" not in capsys.readouterr().out
    os.rename(first + ".bak", first)
    _run(mod, monkeypatch, "report")
    out = capsys.readouterr().out
    assert "OUTCOME (pre-specified): YES" in out and "middle checkpoints are not all evaluated" in out
    doc = json.load(open(os.path.join(c2.RESULTS, "report.json")))
    r = doc["runs"][c2.run_name("grpo", c2.SELECTED["A1"][0])]
    assert r["a"] == pytest.approx(1.0) and r["b"] == pytest.approx(1.0) and r["rise"] > r["ceiling"] > 0
    assert r["takeover"]["against"] == 0 and doc["verdict"]["rising"] == 12 and doc["drift_toward_kite"]["B"] < 0
    assert r["position"] < 0.01 and r["path"][0]["h2"] > r["path"][1]["h2"]
    assert os.path.exists(os.path.join(c2.PLOTS, "share_start_final.png"))

    # every start drifts toward KITE: B starts lose ground, so it is a No
    _synthetic_check({(m, s): 1.0 if s == "A" else -1.0 for m in c2.METHODS for s in "AB"})
    _run(mod, monkeypatch, "report", "--no-plots")
    out = capsys.readouterr().out
    assert "OUTCOME (pre-specified): NO" in out and "rising 6 of 12" in out
    # a stale evaluation counts as missing
    write_json(first, {**json.load(open(first)), "adapter_sha256": "other"})
    with pytest.raises(SystemExit, match="1 of 48 runs"):
        _run(mod, monkeypatch, "report", "--no-plots")
