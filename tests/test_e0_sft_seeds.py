"""SFT data-order seeds (README 10.8): the permutation, the pre-specified rule, verify on synthetic run dirs, and the
report on the synthetic Experiment 0 tree of test_e0_sharpness (GRPO = the SFT control 1.5x further along one path)."""

import json
import os
import runpy
import sys

import pytest
import test_e0_sharpness as synthetic

from rl_strategy import config, sft_seeds
from rl_strategy.data import CONTROL_FILE, FILTERED_FILE, write_jsonl
from rl_strategy.provenance import sha256_file, write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER = "adapter_model.safetensors"
CUES = ["KL", "LK"] * (config.N_RL_TRAIN // 2)


@pytest.fixture(scope="module")
def mod():
    return runpy.run_path(os.path.join(ROOT, "scripts", "e0_sft_seeds.py"))


def _run(mod, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["e0_sft_seeds.py", *argv])
    mod["main"]()


def _touch(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content.encode())


def _freeze(mod, monkeypatch, root="."):
    files = {}
    for base, _, names in os.walk(root):
        for n in names:
            rel = os.path.relpath(os.path.join(base, n), root).replace("\\", "/")
            files[rel] = {"sha256": sha256_file(os.path.join(root, rel))}
    path = os.path.join(root, "results", "freeze", "exp0.json")
    write_json(path, {"files": files})
    monkeypatch.setitem(mod["FROZEN_MANIFEST_SHA256"], "exp0", sha256_file(path))


def test_names_and_seeds():
    assert sft_seeds.all_runs()[:3] == ["sftctl_A_o0", "sftctl_B_o0", "sftctl_A_o1"] and len(sft_seeds.all_runs()) == 12
    assert len(sft_seeds.all_runs(include_reproduction=False)) == 2 * config.N_ROLLOUT_SEEDS
    assert {n[7] for n in sft_seeds.all_runs()[0::2]} == {"A"}  # two shards: one start per GPU
    assert all(sft_seeds.run_name(*sft_seeds.parse_run(n)) == n for n in sft_seeds.all_runs())
    for bad in ("sftctl_A", "sftctl_A_o6", "grpo_A_r1"):
        with pytest.raises(ValueError):
            sft_seeds.parse_run(bad)
    assert sft_seeds.order_seed(0) is None and sft_seeds.order_seed(2) == sft_seeds.ORDER_SEED_BASE + 2


def test_row_order_keeps_every_batch_balanced():
    orders = [sft_seeds.row_order(CUES, sft_seeds.order_seed(k)) for k in range(1, sft_seeds.N_SEEDS + 1)]
    for o in orders:
        assert sorted(o) == list(range(len(CUES))) and o != sorted(o)
        assert [CUES[i] for i in o] == CUES
    assert len({tuple(o) for o in orders}) == sft_seeds.N_SEEDS
    assert orders[0] == sft_seeds.row_order(CUES, sft_seeds.order_seed(1))
    with pytest.raises(ValueError, match="alternate"):
        sft_seeds.row_order(["KL", "KL"], 1)


def test_separation():
    s = sft_seeds.separation([5, 6, 7, 8, 9], [0, 1, 2, 3, 4])
    assert s["clean"] and s["gap"] == 1 and s["pairs_above"] == 25 and s["permutation_p"] == pytest.approx(1 / 252)
    s = sft_seeds.separation([4, 6, 7, 8, 9], [0, 1, 2, 3, 4])  # a tie is not above
    assert not s["clean"] and s["pairs_above"] == 24
    assert sft_seeds.separation([1, 2], [1, 2])["permutation_p"] > 0.5


def test_evaluate_writes_to_the_mirror():
    ev = runpy.run_path(os.path.join(ROOT, "scripts", "evaluate.py"))
    assert ev["run_out_dir"]("L3", "runs/E0_sft_seeds/sftctl_A_o1", {"purpose": "sft_seed"}) \
        == os.path.join("results", "E0_sft_seeds", "sftctl_A_o1")


def _trained_runs():
    """The frozen inputs verify reads and 12 synthetic finished runs."""
    from rl_strategy.training import checkpoint_steps

    rows = [{"id": f"rl_{i}", "order": o, "prompt": f"p{i}"} for i, o in enumerate(CUES)]
    data = os.path.join("data", "L3")
    write_jsonl(os.path.join(data, FILTERED_FILE), rows)
    write_jsonl(os.path.join(data, CONTROL_FILE), [{"prompt": r["prompt"], "completion": "1"} for r in rows])
    control_sha = sha256_file(os.path.join(data, CONTROL_FILE))
    write_json("results/L3/manifest.json", {"data_sha256": {CONTROL_FILE: control_sha}, "config": {
        k: getattr(config, k) for k in ("CONTROL_LR", "CONTROL_STEPS", "PROMPTS_PER_STEP")}})
    write_json("results/L3/runs_verified.json", {"passed": True, "lora_init_loaded_sha256": "loaded"})
    for side in "AB":
        _touch(f"runs/L3/sftctl_{side}/final/{ADAPTER}", f"control {side}")
    n, schedule = config.PROMPTS_PER_STEP, checkpoint_steps(config.CONTROL_STEPS)
    for name in sft_seeds.all_runs():
        side, k = sft_seeds.parse_run(name)
        d, seed = os.path.join(sft_seeds.RUNS, name), sft_seeds.order_seed(k)
        order = range(len(rows)) if seed is None else sft_seeds.row_order(CUES, seed)
        ids = [rows[i]["id"] for i in order]
        write_json(os.path.join(d, "run_meta.json"), {
            "git": {"commit": "abc", "dirty": False}, "kind": "sft_control", "purpose": "sft_seed", "world_size": 1,
            "start_weights_sha256": f"start {side}", "lora_init_sha256": "init", "lora_init_loaded_sha256": "loaded",
            "lr": config.CONTROL_LR, "max_steps": config.CONTROL_STEPS, "dataset_sha256": control_sha,
            "order_seed": seed})
        write_json(os.path.join(d, "train_begin.json"), {"global_step": 0, "optimizer_state_entries": 0,
                                                         "trainable_sha256": "loaded"})
        write_json(os.path.join(d, "trainer_state.json"), {"global_step": config.CONTROL_STEPS})
        write_jsonl(os.path.join(d, "prompts_rank0.jsonl"),
                    [{"step": s, "ids": ids[(s - 1) * n:s * n]} for s in range(1, config.CONTROL_STEPS + 1)])
        for s in schedule:
            _touch(os.path.join(d, f"checkpoint-{s}", ADAPTER), f"{name} {s}")
        _touch(os.path.join(d, "final", ADAPTER), f"control {side}" if k == 0 else name)


def test_verify(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _trained_runs()
    _freeze(mod, monkeypatch)
    starts = {"A": {"weights_sha256": "start A"}, "B": {"weights_sha256": "start B"}, "lora_init": {"sha256": "init"}}
    monkeypatch.setattr("rl_strategy.starts.load_rl_starts", lambda d: starts)
    _run(mod, monkeypatch, "verify")
    out = capsys.readouterr().out
    assert "ALL RUNS VERIFIED" in out and "reproduces the frozen sftctl_A: yes" in out
    doc = json.load(open(os.path.join(sft_seeds.RESULTS, "verified.json")))
    assert doc["passed"] and doc["reproduction"] == {"A": True, "B": True}
    assert len(doc["runs"]["sftctl_A_o1"]["steps"]) == 19

    # k = 0 ending elsewhere is a loud warning, not a failure of the seeds
    _touch(os.path.join(sft_seeds.RUNS, "sftctl_B_o0", "final", ADAPTER), "drifted")
    _run(mod, monkeypatch, "verify")
    assert "reproduces the frozen sftctl_B: NO" in capsys.readouterr().out
    # a run fed the original order, a seed that changed nothing
    log = os.path.join(sft_seeds.RUNS, "sftctl_A_o{}", "prompts_rank0.jsonl")
    with open(log.format(0)) as f, open(log.format(2), "w") as g:
        g.write(f.read())
    _touch(os.path.join(sft_seeds.RUNS, "sftctl_A_o4", "final", ADAPTER), "sftctl_A_o3")
    with pytest.raises(SystemExit):
        _run(mod, monkeypatch, "verify")
    out = capsys.readouterr().out
    assert "FAIL the expected prompts at every step: 0/120" in out and "its own adapter: FAIL" in out


def _evaluated_seeds(manifest_sha, speeds):
    """Evaluations of the 10 seed runs at the synthetic steps; speeds: run -> its method key in synthetic.SPEED."""
    data_sha = json.load(open("results/L3/manifest.json"))["data_sha256"]
    write_json("results/L3/rl_starts.json", {"lora_init": {"sha256": "init"}})
    runs = {}
    for name in sft_seeds.all_runs(include_reproduction=False):
        side, k = sft_seeds.parse_run(name)
        adapters = {str(s): f"{name} {s}" for s in synthetic.STEPS[1:]}
        runs[name] = {"passed": True, "start": side, "k": k, "steps": synthetic.STEPS, "adapters": adapters}
        for s in synthetic.STEPS:
            d = os.path.join(sft_seeds.RESULTS, name)
            synthetic._checkpoint(d, s, speeds.get(name, "sftctl"), side, "o", data_sha)
            path = os.path.join(d, f"step_{s}.json")
            write_json(path, {**json.load(open(path)), "adapter_sha256": adapters.get(str(s), "init")})
    write_json(os.path.join(sft_seeds.RESULTS, "verified.json"),
               {"passed": True, "reproduction": {"A": True, "B": True}, "runs": runs})


def test_report(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sha = synthetic._exp0_tree(str(tmp_path))
    monkeypatch.setitem(mod["FROZEN_MANIFEST_SHA256"], "exp0", sha)
    with pytest.raises(SystemExit, match="collect first"):
        _run(mod, monkeypatch, "report")
    monkeypatch.setattr(sys, "argv", ["e0_sharpness.py", "collect"])
    mod["e0"].main()
    _evaluated_seeds(sha, {})
    _run(mod, monkeypatch, "report")
    out = capsys.readouterr().out
    assert "CLEAN: at both starts" in out and "25/25 pairs" in out and "permutation p 0.0040" in out
    doc = json.load(open(os.path.join(sft_seeds.RESULTS, "report.json")))
    for r in doc["starts"].values():
        assert r["separation"]["gap"] == pytest.approx(2.5 * 80 / 120, abs=1e-3)
        assert r["curves"]["kl"]["grpo_minus_sft"]["n"] == 25 and r["curves"]["kl"]["abs_sft_minus_sft"]["n"] == 10
        assert r["curves"]["kl"]["grpo_minus_sft"]["mean"] == pytest.approx(0.0, abs=1e-3)  # one shared curve
        assert r["curves"]["kl"]["share_beyond"]["max"] == pytest.approx(1 / 3, abs=1e-3)
    assert os.path.exists(os.path.join(sft_seeds.PLOTS, "sft_seeds.png"))

    # one SFT seed that gets further than GRPO breaks the rule at its start only
    monkeypatch.setitem(synthetic.SPEED, "fast", 1.6)
    _evaluated_seeds(sha, {"sftctl_B_o3": "fast"})
    _run(mod, monkeypatch, "report", "--no-plots")
    out = capsys.readouterr().out
    assert "NOT CLEAN at start B:" in out and "20/25 pairs" in out
    # an evaluation of another checkpoint, and a missing one, are refused
    path = os.path.join(sft_seeds.RESULTS, "sftctl_A_o1", "step_40.json")
    write_json(path, {**json.load(open(path)), "adapter_sha256": "other"})
    with pytest.raises(SystemExit, match="verified checkpoint"):
        _run(mod, monkeypatch, "report", "--no-plots")
    os.remove(path)
    with pytest.raises(SystemExit, match="missing"):
        _run(mod, monkeypatch, "report", "--no-plots")
