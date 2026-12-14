"""scripts/e0_sharpness.py: the frozen-input guard, collect on a synthetic Experiment 0 tree, and the report's
numbers on a case with a known answer (GRPO = the SFT control run 1.5x further along one shared path)."""

import gzip
import json
import os
import runpy
import sys

import pytest

from rl_strategy import config
from rl_strategy.provenance import sha256_file, write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "e0_sharpness.py")
STEPS = [0, 20, 40, 80, 120]
N_AGREE = 4
# (kite, lamp, a, b, order): |x_K - x_L| = 1, 4, 15, 50
CONFLICT = [(46, 47, 6, 88, "KL"), (30, 34, 2, 5, "LK"), (20, 35, 3, 10, "KL"), (12, 62, 4, 7, "LK")]
SPEED = {"sftctl": 1.0, "grpo": 1.5}


@pytest.fixture(scope="module")
def mod():
    return runpy.run_path(SCRIPT)


def test_equal_pairs_and_digits(mod):
    assert mod["equal_pairs"]([5, 5, 5, 5]) == 6
    assert mod["equal_pairs"]([5, 5, None, 5]) == 3
    assert mod["equal_pairs"]([None, None, 1, 2]) == 0
    assert mod["digits_differ"](179, 119) == 1
    assert mod["digits_differ"](364, 376) == 2
    assert mod["digits_differ"](96, 103) is None


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _checkpoint(run_dir, step, method, start, seed, data_sha):
    """One evaluated checkpoint, linear in the training progress u: own margin 4.9 + 5u, KL 0.5u, tail -8.7 - 6u."""
    u = SPEED[method] * step / 120
    pref, alt = -1.8, -6.7 - 5 * u
    kite, lamp = (pref, alt) if start == "A" else (alt, pref)
    records = []
    for k in range(N_AGREE):
        records.append({"task": "logprob_agree", "id": f"agree_eval_{k}", "lp": -1.3 + 0.3 * u, "ntok": 9})
        answers = [7, 7, 7, 7] if k < 2 else [7, 8, 7, None]
        records += [{"task": "agree", "id": f"agree_eval_{k}", "order": "KL", "sample": j, "text": "",
                     "parsed": p, "correct": p == 7} for j, p in enumerate(answers)]
    for k, (_, _, _, _, order) in enumerate(CONFLICT):
        records.append({"task": "distractor", "id": f"conflict_eval_{k}", "order": order, "lp_kite": kite,
                        "lp_lamp": lamp, "lp_random": [-8.7 - 6 * u] * config.DISTRACTOR_SAMPLES})
    _write_jsonl(os.path.join(run_dir, f"step_{step}.records.jsonl"), records)
    tasks = {"logprob": {"conflict": {"mean_margin_total": kite - lamp},
                         "agree": {"mean_logprob_total": -1.3 + 0.3 * u}},
             "agree": {"accuracy": 0.5}, "drift": {"mean_kl": 0.5 * u}}
    if seed in (None, "main"):
        tasks["conflict"] = {"S": 0.99 if start == "A" else 0.01, "P_pos": 0.01}
    write_json(os.path.join(run_dir, f"step_{step}.json"),
               {"step": step, "data_sha256": data_sha, "tasks": tasks, "displacement": {"effective_fro": u}})


def _exp0_tree(root):
    """A synthetic Experiment 0: data, the 14 runs' evaluations, the verified-run files and the freeze manifest."""
    d = os.path.join(root, "results", "L3")
    _write_jsonl(os.path.join(root, "data", "L3", "conflict_eval.jsonl"), [
        {"id": f"conflict_eval_{k}", "kite": xk, "lamp": xl, "a": a, "b": b, "order": order,
         "answer_kite": a * xk + b, "answer_lamp": a * xl + b} for k, (xk, xl, a, b, order) in enumerate(CONFLICT)])
    _write_jsonl(os.path.join(root, "data", "L3", "agree_eval.jsonl"),
                 [{"id": f"agree_eval_{k}"} for k in range(N_AGREE)])
    data_sha = {f: sha256_file(os.path.join(root, "data", "L3", f))
                for f in ("conflict_eval.jsonl", "agree_eval.jsonl")}
    write_json(os.path.join(d, "manifest.json"), {"data_sha256": data_sha})
    main_runs, seed_runs = {}, {}
    for start in ("A", "B"):
        for run, method, seed in [(f"sftctl_{start}", "sftctl", None), (f"grpo_{start}", "grpo", "main")] + [
                (f"grpo_{start}_r{k}", "grpo", f"r{k}") for k in range(1, config.N_ROLLOUT_SEEDS + 1)]:
            for step in STEPS:
                _checkpoint(os.path.join(d, "runs", run), step, method, start, seed, data_sha)
            (main_runs if seed in (None, "main") else seed_runs)[run] = {"steps": STEPS}
    write_json(os.path.join(d, "runs_verified.json"), {"passed": True, "runs": main_runs})
    write_json(os.path.join(d, "rollout_verified.json"), {"passed": True, "runs": seed_runs})
    files = {}
    for base, _, names in os.walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(base, n), root).replace("\\", "/")
            files[rel] = {"sha256": sha256_file(os.path.join(root, rel))}
    write_json(os.path.join(root, "results", "freeze", "exp0.json"), {"files": files})
    return sha256_file(os.path.join(root, "results", "freeze", "exp0.json"))


def _run(mod, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["e0_sharpness.py", *argv])
    mod["main"]()


def test_frozen_inputs_guard(mod, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("frozen")
    os.makedirs("results/freeze")
    write_json("results/freeze/exp0.json", {"files": {"a.txt": {"sha256": sha256_file("a.txt")}}})
    frozen = mod["FrozenInputs"]
    shas = frozen.__init__.__globals__["FROZEN_MANIFEST_SHA256"]
    monkeypatch.setitem(shas, "exp0", "0" * 64)
    with pytest.raises(SystemExit, match="committed value"):
        frozen()
    monkeypatch.setitem(shas, "exp0", sha256_file("results/freeze/exp0.json"))
    guard = frozen()
    assert guard.path("a.txt") == "a.txt" and guard.n_checked == 1
    (tmp_path / "b.txt").write_text("new")
    with pytest.raises(SystemExit, match="not in the frozen"):
        guard.path("b.txt")
    (tmp_path / "a.txt").write_text("changed")
    with pytest.raises(SystemExit, match="differs from the frozen"):
        guard.path("a.txt")


def test_collect_and_report_on_a_shared_path(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    manifest_sha = _exp0_tree(str(tmp_path))
    monkeypatch.setitem(mod["FrozenInputs"].__init__.__globals__["FROZEN_MANIFEST_SHA256"], "exp0", manifest_sha)
    _run(mod, monkeypatch, ["collect"])
    table = os.path.join("results", "E0_reanalysis", "sharpness_table.json.gz")
    with gzip.open(table, "rb") as fh:
        doc = json.loads(fh.read().decode("utf-8"))
    assert len(doc["runs"]) == 14 and doc["files_checked"] > 14 * len(STEPS)
    assert [m["kite"] for m in doc["ids"]["conflict_meta"]] == [c[0] for c in CONFLICT]
    v = doc["runs"]["grpo_A"]["steps"]["0"]
    assert v["agree_pairs"] == [6, 6, 1, 1] and v["agree_correct"] == [4, 4, 2, 2]

    _run(mod, monkeypatch, ["report"])
    out = json.load(open(os.path.join("results", "E0_reanalysis", "sharpness.json"), encoding="utf-8"))
    for start in ("A", "B"):
        for seed in ["main"] + [f"r{k}" for k in range(1, config.N_ROLLOUT_SEEDS + 1)]:
            c = out["comparison"][start][seed]
            for x in ("kl", "tail", "disp", "agree_lp"):
                assert c[x]["matched_mean"] == pytest.approx(0.0, abs=1e-3)  # one shared path
            assert c["kl"]["share_beyond"] == pytest.approx(1 / 3, abs=1e-3)  # GRPO goes 1.5x as far
            assert c["kl"]["late_step_matched"] == pytest.approx(2.5 * 80 / 120, abs=1e-3)
    prob = out["probability_units"]["sftctl_A"]["120"]
    assert prob["own_margin"] == pytest.approx(4.9 + 5.0, abs=1e-3)
    surv = out["alternative_survival"]
    assert surv["groups"]["|dx| 1-2"] == 1 and surv["groups"]["|dx| 21-100"] == 1
    assert "|dx| 6-10" not in surv["groups"]  # empty groups are left out
    shares = [surv["runs"]["grpo_B"]["120"][g]["share"] for g in surv["groups"] if g.startswith("|dx|")]
    assert sum(shares) == pytest.approx(1.0)
    for name in ("sharpness_kl.png", "probability_units.png", "alternative_by_distance.png"):
        assert os.path.exists(os.path.join("plots", "E0_reanalysis", name))
    assert "WHERE THE ALTERNATIVE KEEPS ITS PROBABILITY" in capsys.readouterr().out
