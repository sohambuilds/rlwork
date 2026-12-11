"""README section 9: the margin decomposition (distractor task, decompose.py), the merge of new tasks into existing
evaluations, the rollout-phase freeze record, and the pre-specified rollout-seed statistic (analyze_seeds.py)."""

import importlib.util
import json
import os
import runpy
import sys

import pytest

from rl_strategy import config
from rl_strategy.evaluation import distractor_answers
from rl_strategy.metrics import ols_slope, summarize_distractor, time_average
from rl_strategy.provenance import config_snapshot, write_json
from rl_strategy.training import checkpoint_steps

HERE = os.path.dirname(__file__)
SCRIPTS = os.path.join(HERE, "..", "scripts")
STEPS = [0, *checkpoint_steps(120)]
DATA = {"conflict_eval.jsonl": "c", "agree_eval.jsonl": "a", "rl_train_filtered.jsonl": "f"}
D = "L3"


def _module(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", os.path.join(SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(script, *argv):
    sys.argv = [script, "--difficulty", D, *argv]
    runpy.run_path(os.path.join(SCRIPTS, script), run_name="__main__")


# ---------------------------------------------------------------------------------------- distractors and statistics
def test_distractor_answers_are_fixed_distinct_wrong_and_same_length():
    row = {"id": "c-17", "answer_kite": 347, "answer_lamp": 518}
    ds = distractor_answers(row)
    assert ds == distractor_answers(dict(row)) and len(ds) == config.DISTRACTOR_SAMPLES == len(set(ds))
    assert all(len(str(v)) == 3 and v not in (347, 518) for v in ds)
    assert distractor_answers({**row, "id": "c-18"}) != ds  # drawn per prompt
    with pytest.raises(ValueError, match="non-negative"):
        distractor_answers({**row, "answer_lamp": -5})


def test_summarize_distractor():
    items = [{"lp_kite": -1.0, "lp_lamp": -6.0, "lp_random": [-12.0, -14.0], "ntok_kite": 7, "ntok_lamp": 7,
              "ntok_random": [7, 7]},
             {"lp_kite": -3.0, "lp_lamp": -2.0, "lp_random": [-10.0, -10.0], "ntok_kite": 7, "ntok_lamp": 7,
              "ntok_random": [7, 8]}]
    s = summarize_distractor(items)
    assert s["mean_lp_kite"] == -2.0 and s["mean_lp_lamp"] == -4.0 and s["mean_lp_random"] == -11.5
    assert s["mean_kite_minus_random"] == pytest.approx(9.5) and s["mean_lamp_minus_random"] == pytest.approx(7.5)
    assert s["equal_length_fraction"] == 0.5


def test_time_average_and_slope():
    steps, vals = [0, 5, 40, 60, 120], [0.0, 1.0, 1.0, 3.0, 3.0]
    assert time_average(steps, vals, 40, 120) == pytest.approx((20 * 2 + 60 * 3) / 80)
    assert time_average(steps, vals, 0, 40) == pytest.approx((5 * 0.5 + 35 * 1) / 40)
    assert time_average(steps, vals, 20, 50) == pytest.approx((20 * 1 + 10 * 1.5) / 30)  # window edges interpolated
    assert time_average(steps, vals, 40, 130) is None
    assert ols_slope([40, 60, 80], [1.0, 2.0, 3.0]) == pytest.approx(0.05) and ols_slope([1], [1]) is None


def test_primary_auc_weights_training_time_not_checkpoints():
    """The real schedule is dense (every 5) to 60 and sparse (every 10) after: D = 1 through step 60 and 0 from 70 must
    give (20 + 10/2) / 80, not the checkpoint mean 5/11; and the window is literally steps 40..120."""
    lo, hi = config.ROLLOUT_LATE
    assert (lo, hi) == (40, 120)
    window = [t for t in STEPS if lo <= t <= hi]
    D = [1.0 if t <= 60 else 0.0 for t in window]
    assert time_average(window, D, lo, hi) == pytest.approx(25 / 80)
    assert len(window) == 11 and sum(D) / len(D) == pytest.approx(5 / 11)  # what a plain checkpoint mean gives
    full = [1.0 if t <= 60 else 0.0 for t in STEPS]
    assert time_average(STEPS, full, lo, hi) == pytest.approx(25 / 80)  # earlier checkpoints play no part


# ---------------------------------------------------------------------------------------- evaluate.py merge
def test_new_tasks_merge_into_an_existing_evaluation(tmp_path):
    ev = _module("evaluate")
    ident = {"base": "runs/L3/starts/A", "base_sha256": "w", "adapter": "ck", "adapter_sha256": "a"}
    settings = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "sampling_override": False, "agree_samples": 8}
    old = {**ident, "evaluated": "then", "git": {"commit": "old"}, "settings": dict(settings),
           "data_sha256": {"conflict_eval.jsonl": "c", "agree_eval.jsonl": "a"},
           "tasks": {"logprob": {"m": 1}, "agree": {"accuracy": 0.6}}}
    path = tmp_path / "step_5.json"
    path.write_text(json.dumps(old))
    (tmp_path / "step_5.records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ({"task": "logprob_conflict", "id": 1}, {"task": "agree", "id": 2})) + "\n")
    new = {**ident, "settings": {**settings, "agree_samples": 4}, "data_sha256": {"conflict_eval.jsonl": "c"},
           "tasks": {"distractor": {"n": 3}}}
    hashes = {"conflict_eval.jsonl": "c", "agree_eval.jsonl": "a"}
    merged, records = ev.merge_existing(str(path), json.loads(json.dumps(new)), [{"task": "distractor"}], hashes.get)
    assert set(merged["tasks"]) == {"distractor", "logprob", "agree"}
    assert merged["settings"]["agree_samples"] == 8  # the kept task's own setting
    assert merged["data_sha256"] == hashes and merged["merged"]["git"] == {"commit": "old"}
    assert [r["task"] for r in records] == ["logprob_conflict", "agree", "distractor"]

    # a changed data file drops the tasks that read it; another model or other sampling keeps nothing
    merged, _ = ev.merge_existing(str(path), json.loads(json.dumps(new)), [], {**hashes, "agree_eval.jsonl": "x"}.get)
    assert set(merged["tasks"]) == {"distractor"}
    other = {**new, "adapter_sha256": "different"}
    assert set(ev.merge_existing(str(path), json.loads(json.dumps(other)), [], hashes.get)[0]["tasks"]) \
        == {"distractor"}
    resampled = {**new, "settings": {**settings, "temperature": 0.7}}
    assert set(ev.merge_existing(str(path), json.loads(json.dumps(resampled)), [], hashes.get)[0]["tasks"]) \
        == {"distractor"}
    assert ev.record_task("reward_train") == "train_reward" and ev.record_task("logprob_agree") == "logprob"


# ---------------------------------------------------------------------------------------- rollout freeze record
def test_rollout_freeze_refuses_any_change_since_the_main_freeze(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wm = _module("write_manifest")
    os.makedirs(os.path.join("data", D))
    (tmp_path / "data" / D / "rl_train_filtered.jsonl").write_text('{"id": 1}\n')
    (tmp_path / "uv.lock").write_text("lock")
    rl = {"A": {"weights_sha256": "wA"}, "B": {"weights_sha256": "wB"}, "lora_init": {"sha256": "i"}}
    main = {"git": {"commit": "main"}, "starts": rl, "uv_lock_sha256": wm.sha256_file("uv.lock"),
            "data_sha256": wm.data_file_hashes(D), "config": json.loads(json.dumps(config_snapshot()))}
    write_json(os.path.join("results", D, "manifest.json"), main)
    write_json(os.path.join("results", D, "runs_verified.json"), {"passed": True})
    out = wm.rollout_manifest(D, {"commit": "next", "dirty": False}, rl)
    assert out["main_manifest_commit"] == "main" and out["git"]["commit"] == "next"
    assert out["seeds"][1] == config.ROLLOUT_SEED_BASE + 1 and out["prespecified"]["late"] == config.ROLLOUT_LATE

    monkeypatch.setattr(config, "GRPO_LR", 2e-5)
    with pytest.raises(SystemExit):
        wm.rollout_manifest(D, {"commit": "next", "dirty": False}, rl)
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / D / "rl_train_filtered.jsonl").write_text('{"id": 2}\n')
    with pytest.raises(SystemExit):
        wm.rollout_manifest(D, {"commit": "next", "dirty": False}, rl)


# ---------------------------------------------------------------------------------------- synthetic trajectories
def _step(step, margin, acc, lp, files=DATA):
    lk, ll, lr = lp
    return {"step": step, "data_sha256": dict(files), "displacement": {"effective_fro": 0.01 * step},
            "tasks": {"conflict": {"S": 0.5}, "agree": {"accuracy": acc},
                      "train_reward": {"mean_reward": 0.5, "zero_std_by_group_size": {"8": 0.3 + 0.004 * step}},
                      "logprob": {"conflict": {"mean_margin_total": margin}},
                      "distractor": {"mean_lp_kite": lk, "mean_lp_lamp": ll, "mean_lp_random": lr,
                                     "equal_length_fraction": 1.0}}}


def _write_run(root, run, fn, files=DATA):
    out = os.path.join(root, "results", D, "runs", run)
    os.makedirs(out, exist_ok=True)
    for t in STEPS:
        with open(os.path.join(out, f"step_{t}.json"), "w") as fh:
            json.dump(_step(t, *fn(t / 120), files=files), fh)


def _write_log(root, run, zero_std):
    os.makedirs(os.path.join(root, "runs", D, run), exist_ok=True)
    hist = [{"step": k, "frac_reward_zero_std": zero_std(k), "entropy": 0.4 - 0.002 * k, "reward": 0.5}
            for k in range(1, 121)]
    write_json(os.path.join(root, "runs", D, run, "trainer_state.json"), {"log_history": hist})


def _side(start, margin, pref, rand):
    """(margin, acc, (lp_kite, lp_lamp, lp_random)) for a start whose own margin is `margin` (>0)."""
    alt = pref - margin
    lp = (pref, alt, rand) if start == "A" else (alt, pref, rand)
    return lp


def _main_world(root):
    # GRPO: own margin 2 + 2f, preferred -1 + 0.5f, random -10 - f; SFT: own margin 2 + f, preferred -1 + 0.25f.
    for method, gain, pref_gain in (("grpo", 2.0, 0.5), ("sftctl", 1.0, 0.25)):
        for start, sign in (("A", 1), ("B", -1)):
            _write_run(root, f"{method}_{start}", lambda f, g=gain, p=pref_gain, s=start, sg=sign: (
                sg * (2 + g * f), 0.45 + 0.3 * f, _side(s, 2 + g * f, -1 + p * f, -10 - f)))
    for start in ("A", "B"):
        _write_log(root, f"grpo_{start}", lambda k: 0.3 + 0.004 * k)
    names = [f"{m}_{s}" for m in ("grpo", "sftctl") for s in ("A", "B")]
    write_json(os.path.join(root, "results", D, "runs_verified.json"),
               {"passed": True, "runs": {n: {"passed": True, "steps": STEPS} for n in names}})
    write_json(os.path.join(root, "results", D, "manifest.json"), {"data_sha256": dict(DATA)})


def test_decompose_end_to_end(tmp_path, monkeypatch, capsys):
    _main_world(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _run("decompose.py")
    out = json.load(open(tmp_path / "results" / D / "decomposition.json"))
    # f = t/120 averages 2/3 over 40-120. GRPO: d_pref 0.5f, d_alt -1.5f, d_rand -f; SFT: d_pref 0.25f, d_alt -0.75f
    late = out["late_averages"]
    assert late["grpo_A"]["entrenchment"] == pytest.approx(4 / 3)
    assert late["grpo_B"]["generic"] == pytest.approx(1.5 * 2 / 3) and late["grpo_B"]["specific"] == pytest.approx(1 / 3)
    assert late["sftctl_A"]["specific"] == pytest.approx(-0.25 * 2 / 3)
    diff = out["grpo_minus_sft_late"]["B"]
    assert diff["entrenchment"] == pytest.approx(2 / 3) and diff["specific"] == pytest.approx(0.5)
    assert out["consistency_max_abs_margin_difference"] == pytest.approx(0.0, abs=1e-12)
    sig = {r["step"]: r for r in out["training_signal"]["A"]}
    assert sig[10]["zero_std_train"] == pytest.approx(0.3 + 0.004 * 8)  # mean over steps 6..10
    assert sig[120]["grpo_minus_sft"] == pytest.approx(1.0)
    for name in ("margin_decomposition", "grpo_signal"):
        assert os.path.getsize(tmp_path / "plots" / D / f"{name}.png") > 10_000
    printed = capsys.readouterr().out
    assert "specific > 0: the alternative strategy itself was suppressed" in printed
    assert "specific < 0: it lost less than a random wrong answer" in printed
    assert "step-0 log p: preferred -1.000, alternative -3.000, random -10.000" in printed


def test_decompose_asks_for_the_distractor_task(tmp_path, monkeypatch):
    _main_world(str(tmp_path))
    path = tmp_path / "results" / D / "runs" / "sftctl_B" / "step_70.json"
    s = json.load(open(path))
    del s["tasks"]["distractor"]
    path.write_text(json.dumps(s))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--tasks distractor"):
        _run("decompose.py")


def _seed_world(root, c, verified_seeds=None):
    """SFT amplification 2f; seed s amplification 2(1 + c[s]) f, so D_s = 2 c[s] f and L_s = 4 c[s] / 3."""
    _main_world(root)
    seed_files = {k: v for k, v in DATA.items() if k != "rl_train_filtered.jsonl"}
    runs = {}
    for s, cs in c.items():
        for start, sign in (("A", 1), ("B", -1)):
            name = f"grpo_{start}_r{s}"
            _write_run(root, name, lambda f, k=cs, sg=sign, st=start: (
                sg * (2 + (1 + k) * f), 0.45 + 0.3 * f, _side(st, 2 + (1 + k) * f, -1.0, -10.0)), files=seed_files)
            _write_log(root, name, lambda k: 0.3)
            runs[name] = {"passed": verified_seeds is None or s in verified_seeds, "steps": STEPS}
    write_json(os.path.join(root, "results", D, "rollout_verified.json"),
               {"passed": verified_seeds is None, "runs": runs})


def test_decompose_seeds(tmp_path, monkeypatch, capsys):
    """Seed runs: preferred and random flat, own margin 2 + (1 + c) f, so only the alternative moves; SFT as in
    _main_world (d_pref 0.25f, d_alt -0.75f, d_rand -f). Per start, GRPO s - SFT: generic -1.25f, specific
    (1.25 + c) f; f averages 2/3 over 40-120."""
    c = {s: 0.1 * s for s in range(1, config.N_ROLLOUT_SEEDS + 1)}
    _seed_world(str(tmp_path), c)
    monkeypatch.chdir(tmp_path)
    _run("decompose.py", "--seeds")
    out = json.load(open(tmp_path / "results" / D / "decomposition_seeds.json"))
    for s, cs in c.items():
        total, a = out["seeds"][f"r{s}"]["total"], out["seeds"][f"r{s}"]["per_start"]["A"]
        assert total["entrenchment"] == pytest.approx(2 * cs * 2 / 3)  # summed over starts = analyze_seeds' L_s
        assert a["generic"] == pytest.approx(-1.25 * 2 / 3) and a["specific"] == pytest.approx((1.25 + cs) * 2 / 3)
    assert out["mean_over_seeds"]["entrenchment"] == pytest.approx(2 * 0.3 * 2 / 3)
    # main GRPO (_main_world): d_pref 0.5f, d_alt -1.5f, d_rand -f -> minus SFT: entrench f, specific 0.75f per start
    assert out["main_run_not_counted"]["total"]["specific"] == pytest.approx(2 * 0.75 * 2 / 3)
    assert "not pre-specified" in capsys.readouterr().out
    assert not os.path.exists(tmp_path / "results" / D / "decomposition.json")  # --seeds writes only its own output


def test_decompose_seeds_needs_verified_seeds(tmp_path, monkeypatch):
    _seed_world(str(tmp_path), {s: 0.1 for s in range(1, config.N_ROLLOUT_SEEDS + 1)}, verified_seeds={1})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="not all verified"):
        _run("decompose.py", "--seeds")


def test_analyze_seeds_replicated(tmp_path, monkeypatch, capsys):
    c = {s: 0.1 * s for s in range(1, config.N_ROLLOUT_SEEDS + 1)}
    _seed_world(str(tmp_path), c)
    monkeypatch.chdir(tmp_path)
    _run("analyze_seeds.py")
    out = json.load(open(tmp_path / "results" / D / "rollout_analysis.json"))
    for s, cs in c.items():
        r = out["seeds"][f"r{s}"]
        assert r["late"] == pytest.approx(4 * cs / 3) and r["whole"] == pytest.approx(cs)
        assert r["early"] == pytest.approx(2 * cs * 10 / 120) and r["late_slope_per_100_steps"] == pytest.approx(
            100 * 2 * cs / 120)
        assert r["own_margin_late"]["A"] == pytest.approx(2 * cs / 3)  # half of the gap comes from each start
        assert r["matched_accuracy"] == pytest.approx(cs) and r["seed"] == config.ROLLOUT_SEED_BASE + s
    # main GRPO run (amplification 4f vs SFT 2f): reported, not counted
    assert out["main_run_not_counted"]["late"] == pytest.approx(4 / 3)
    assert out["complete"] and out["decision"].startswith("REPLICATED (direction)")
    summary = out["primary_summary"]
    assert summary["median"] == pytest.approx(4 * 0.3 / 3) and summary["mean"] == pytest.approx(4 * 0.3 / 3)
    assert summary["min"] == pytest.approx(4 * 0.1 / 3) and summary["max"] == pytest.approx(4 * 0.5 / 3)
    printed = capsys.readouterr().out
    assert "DECISION: REPLICATED (direction)" in printed and "symmetric independent-sign null" in printed
    assert "median" in printed


def test_amplification_is_from_each_runs_own_step0(tmp_path, monkeypatch):
    """A seed whose step-0 margins differ slightly from the SFT control's (same model, re-serialised) is measured from
    its own step 0, so the offset does not leak into D_s."""
    c = {s: 0.1 for s in range(1, config.N_ROLLOUT_SEEDS + 1)}
    _seed_world(str(tmp_path), c)
    for start, shift in (("A", 0.0004), ("B", -0.0004)):  # below the step-0 warning tolerance
        run = tmp_path / "results" / D / "runs" / f"grpo_{start}_r1"
        for t in STEPS:
            p = run / f"step_{t}.json"
            s = json.load(open(p))
            s["tasks"]["logprob"]["conflict"]["mean_margin_total"] += shift
            p.write_text(json.dumps(s))
    monkeypatch.chdir(tmp_path)
    _run("analyze_seeds.py")
    out = json.load(open(tmp_path / "results" / D / "rollout_analysis.json"))
    assert out["seeds"]["r1"]["late"] == pytest.approx(out["seeds"]["r2"]["late"], abs=1e-12)
    assert os.path.getsize(tmp_path / "plots" / D / "seeds_divergence.png") > 10_000


def test_analyze_seeds_needs_every_seed_positive(tmp_path, monkeypatch, capsys):
    c = {s: 0.1 * s for s in range(1, config.N_ROLLOUT_SEEDS + 1)}
    c[3] = -0.05
    _seed_world(str(tmp_path), c)
    monkeypatch.chdir(tmp_path)
    _run("analyze_seeds.py")
    assert "DECISION: NOT REPLICATED: L_s > 0 for 4 of 5 seeds" in capsys.readouterr().out


def test_analyze_seeds_partial_gives_no_decision(tmp_path, monkeypatch, capsys):
    c = {s: 0.1 for s in range(1, config.N_ROLLOUT_SEEDS + 1)}
    _seed_world(str(tmp_path), c, verified_seeds={1, 2})
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--partial"):
        _run("analyze_seeds.py")
    _run("analyze_seeds.py", "--partial")
    out = json.load(open(tmp_path / "results" / D / "rollout_analysis.json"))
    assert set(out["seeds"]) == {"r1", "r2"} and not out["complete"]
    assert "INCOMPLETE (2 of 5 seeds): no decision" in capsys.readouterr().out
