"""verify_runs.py on synthetic run directories: provenance, identical fresh LoRA and fresh optimiser state, the same
prompts at every step in every run, and the checkpoint schedule (README section 7)."""

import importlib.util
import json
import os
import sys

import pytest

from rl_strategy import config
from rl_strategy.data import CONTROL_FILE, FILTERED_FILE
from rl_strategy.provenance import config_snapshot, sha256_file, write_json
from rl_strategy.training import checkpoint_steps

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "verify_runs.py")
D = "L3"
P = config.PROMPTS_PER_STEP


def _load():
    spec = importlib.util.spec_from_file_location("verify_runs_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _fake_run(name, kind, side, ids, data_file, n_ranks):
    run = os.path.join("runs", D, name)
    steps = config.GRPO_STEPS
    write_json(os.path.join(run, "run_meta.json"), {
        "git": {"commit": "frozen", "dirty": False}, "kind": kind, "purpose": "main",
        "start_model": f"runs/{D}/starts/{side}", "start_weights_sha256": f"w{side}",
        "lora_init": f"runs/{D}/starts/lora_init", "lora_init_sha256": "init-file",
        "lora_init_loaded_sha256": "init-tensors", "lr": config.GRPO_LR if kind == "grpo" else config.CONTROL_LR,
        "max_steps": steps, "save_steps": checkpoint_steps(steps),
        "dataset_sha256": sha256_file(os.path.join("data", D, data_file)), "world_size": n_ranks})
    write_json(os.path.join(run, "train_begin.json"), {"global_step": 0, "optimizer_state_entries": 0,
                                                       "scheduler_lr": [1e-5, 1e-5], "trainable_sha256": "init-tensors"})
    for r in range(n_ranks):  # GRPO: each process sees its share of the step's prompts
        share = P // n_ranks
        _jsonl(os.path.join(run, f"prompts_rank{r}.jsonl"),
               [{"step": k, "ids": ids[(k - 1) * P + r * share:(k - 1) * P + (r + 1) * share]}
                for k in range(1, steps + 1)])
    for s in checkpoint_steps(steps):
        os.makedirs(os.path.join(run, f"checkpoint-{s}"))
    os.makedirs(os.path.join(run, "final"))
    write_json(os.path.join(run, "trainer_state.json"), {"global_step": steps})
    return run


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ids = [f"p{i}" for i in range(config.N_RL_TRAIN)]
    _jsonl(os.path.join("data", D, FILTERED_FILE), [{"id": i, "prompt": i} for i in ids])
    _jsonl(os.path.join("data", D, CONTROL_FILE), [{"prompt": i, "completion": "x"} for i in ids])
    write_json(os.path.join("results", D, "rl_starts.json"), {
        "A": {"model": f"runs/{D}/starts/A", "weights_sha256": "wA"},
        "B": {"model": f"runs/{D}/starts/B", "weights_sha256": "wB"},
        "lora_init": {"path": f"runs/{D}/starts/lora_init", "sha256": "init-file"},
        "gate": {"passed": True, "fails": [], "identity": {"A": "wA", "B": "wB"}}})
    snapshot = json.loads(json.dumps(config_snapshot()))
    write_json(os.path.join("results", D, "manifest.json"), {
        "git": {"commit": "frozen"}, "config": snapshot,
        "data_sha256": {f: sha256_file(os.path.join("data", D, f)) for f in (FILTERED_FILE, CONTROL_FILE)}})
    runs = {}
    for side in ("A", "B"):
        runs[f"grpo_{side}"] = _fake_run(f"grpo_{side}", "grpo", side, ids, FILTERED_FILE, config.NUM_GPUS)
        runs[f"sftctl_{side}"] = _fake_run(f"sftctl_{side}", "sft_control", side, ids, CONTROL_FILE, 1)
    return runs


def _verify(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["verify_runs.py", "--difficulty", D])
    _load().main()
    return json.load(open(os.path.join("results", D, "runs_verified.json")))


def test_consistent_runs_pass(world, monkeypatch, capsys):
    out = _verify(monkeypatch)
    assert out["passed"] and set(out["runs"]) == {"grpo_A", "grpo_B", "sftctl_A", "sftctl_B"}
    assert out["runs"]["grpo_A"]["steps"] == [0, *checkpoint_steps(config.GRPO_STEPS)]
    assert out["lora_init_loaded_sha256"] == "init-tensors"
    printed = capsys.readouterr().out
    assert "ALL RUNS VERIFIED" in printed and "step 1 prompt ids" in printed


@pytest.mark.parametrize("breakage, failing", [
    ("prompts", "same 12 prompts at every step"),
    ("lora", None),
    ("optimizer", "fresh state at train begin"),
    ("checkpoint", "scheduled checkpoints"),
    ("dirty", "frozen commit, clean tree"),
])
def test_inconsistencies_fail(world, monkeypatch, capsys, breakage, failing):
    run = world["sftctl_B"]
    if breakage == "prompts":  # step 7 trained on the prompts of step 8
        rows = [json.loads(x) for x in open(os.path.join(run, "prompts_rank0.jsonl"))]
        rows[6]["ids"] = rows[7]["ids"]
        _jsonl(os.path.join(run, "prompts_rank0.jsonl"), rows)
    elif breakage == "lora":  # a run whose fresh LoRA differs, consistently in both of its own records
        meta = json.load(open(os.path.join(run, "run_meta.json")))
        meta["lora_init_loaded_sha256"] = "other"
        write_json(os.path.join(run, "run_meta.json"), meta)
        write_json(os.path.join(run, "train_begin.json"), {"global_step": 0, "optimizer_state_entries": 0,
                                                           "trainable_sha256": "other"})
    elif breakage == "optimizer":
        write_json(os.path.join(run, "train_begin.json"), {"global_step": 0, "optimizer_state_entries": 288,
                                                           "trainable_sha256": "init-tensors"})
    elif breakage == "checkpoint":
        os.rmdir(os.path.join(run, "checkpoint-35"))
    elif breakage == "dirty":
        meta = json.load(open(os.path.join(run, "run_meta.json")))
        meta["git"]["dirty"] = True
        write_json(os.path.join(run, "run_meta.json"), meta)
    with pytest.raises(SystemExit):
        _verify(monkeypatch)
    out = json.load(open(os.path.join("results", D, "runs_verified.json")))
    assert not out["passed"]
    printed = capsys.readouterr().out
    if failing:
        assert f"FAIL {failing}" in printed and not out["runs"]["sftctl_B"]["passed"]
    else:
        assert "identical fresh LoRA FAIL" in " ".join(printed.split())
