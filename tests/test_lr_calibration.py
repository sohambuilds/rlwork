"""LR calibration (README section 5b): the choice rule, choose.py lr on synthetic runs, and the guards that keep the
calibration strategy-blind and the LRs pinned."""

import importlib.util
import json
import os
import sys

import pytest

from rl_strategy import config

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ok(clear=True, stable=True):
    return {"clear": clear, "stable": stable}


def test_smallest_clear_and_stable_lr_of_the_grid_is_chosen():
    ch = _load_script("choose")
    grid = (1e-5, 3e-5, 1e-4)
    assert ch.choose_lr({1e-5: _ok(clear=False), 3e-5: _ok(), 1e-4: _ok()}, grid)[0] == 3e-5
    assert ch.choose_lr({1e-5: _ok(), 3e-5: _ok(), 1e-4: _ok()}, grid)[0] == 1e-5
    assert ch.choose_lr({1e-5: _ok(clear=False), 3e-5: _ok(stable=False), 1e-4: _ok()}, grid)[0] == 1e-4
    lr, why = ch.choose_lr({1e-5: _ok(clear=False), 3e-5: _ok(stable=False), 1e-4: _ok(clear=False)}, grid)
    assert lr is None and "no LR" in why
    # a smaller grid LR that was never run blocks the choice; a larger missing one does not
    lr, why = ch.choose_lr({3e-5: _ok(), 1e-4: _ok()}, grid)
    assert lr is None and "1e-05" in why
    assert ch.choose_lr({1e-5: _ok(clear=False), 3e-5: _ok()}, grid)[0] == 3e-5


def test_verdict_clear_and_stable():
    ch = _load_script("choose")
    log_ok = {"grad_norm": {"finite": True}}

    def row(unseen, acc=0.45, parse=0.99):
        return {"unseen_reward": unseen, "acc": acc, "agree_parse": parse, "train_parse": parse}

    v = ch.lr_verdict({0: row(0.40), 10: row(0.44), 20: row(0.46)}, log_ok)
    assert v["clear"] and v["stable"] and v["unseen_gain"] == pytest.approx(0.06)
    assert not ch.lr_verdict({0: row(0.40), 20: row(0.44)}, log_ok)["clear"]
    v = ch.lr_verdict({0: row(0.40), 10: row(0.55, acc=0.42), 20: row(0.60)}, log_ok)
    assert v["clear"] and not v["stable"] and "agree accuracy" in v["unstable"][0]
    assert not ch.lr_verdict({0: row(0.40), 20: row(0.60, parse=0.85)}, log_ok)["stable"]
    assert not ch.lr_verdict({0: row(0.40), 20: row(0.60)}, {"grad_norm": {"finite": False}})["stable"]


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _fake_calibration(root, curves):
    """runs/L3/lrcal/<name> + results/L3/lrcal/<name>/step_*.json for {name: (kind, lr, {step: (unseen, acc)})}."""
    from rl_strategy.data import CONTROL_FILE, FILTERED_FILE
    from rl_strategy.provenance import sha256_file, write_json
    from rl_strategy.training import checkpoint_steps

    write_json("results/L3/rl_starts.json", {
        "A": {"model": "runs/L3/starts/A", "weights_sha256": "wA", "source_adapter": {"path": "runs/L3/sft/A70/final"}},
        "B": {"model": "runs/L3/starts/B", "weights_sha256": "wB", "source_adapter": {"path": "runs/L3/sft/B70/final"}},
        "gate": {"passed": True, "fails": [], "identity": {"A": "wA", "B": "wB"}}})
    ids = [f"p{i}" for i in range(300)]
    _write_jsonl(f"data/L3/{FILTERED_FILE}", [{"id": i} for i in ids])
    _write_jsonl(f"data/L3/{CONTROL_FILE}", [{"id": i, "completion": "x"} for i in ids])
    seen = set(ids[: config.LR_CAL_STEPS * config.PROMPTS_PER_STEP])
    filtered_sha = sha256_file(f"data/L3/{FILTERED_FILE}")
    for name, (kind, lr, steps) in curves.items():
        dataset = f"data/L3/{FILTERED_FILE if kind == 'grpo' else CONTROL_FILE}"
        write_json(f"runs/L3/lrcal/{name}/run_meta.json", {
            "kind": kind, "purpose": "lr_calibration", "lr": lr, "start_weights_sha256": "wA",
            "dataset": dataset, "dataset_sha256": sha256_file(dataset), "max_steps": config.LR_CAL_STEPS,
            "save_steps": checkpoint_steps(config.LR_CAL_STEPS)})
        write_json(f"runs/L3/lrcal/{name}/trainer_state.json", {"log_history": [
            {"step": s, "reward": 0.4, "loss": 1.0, "grad_norm": 0.5, "frac_reward_zero_std": 0.4,
             "parse_rate": 0.99, "entropy": 0.3} for s in range(1, config.LR_CAL_STEPS + 1)]})
        for step, (unseen, acc) in steps.items():
            k = round(100 * unseen)
            # trained-on prompts all score 1: they must not count towards the 'unseen' reward
            _write_jsonl(f"results/L3/lrcal/{name}/step_{step}.records.jsonl", [
                {"task": "reward_train", "id": i, "rewards": [1.0] * 100 if i in seen else [1.0] * k + [0.0] * (100 - k)}
                for i in ids])
            write_json(f"results/L3/lrcal/{name}/step_{step}.json", {
                "step": step, "data_sha256": {FILTERED_FILE: filtered_sha},
                "displacement": {"effective_fro": 0.01 * step * lr / 1e-5},
                "tasks": {"agree": {"accuracy": acc, "format_parse_rate": 0.99},
                          "train_reward": {"mean_reward": unseen, "format_parse_rate": 0.99,
                                           "zero_std_by_group_size": {"8": 0.4}},
                          "drift": {"mean_kl": 0.001 * step, "mean_delta_logprob": 0.01 * step}}})


def _curve(gain, acc_drop=0.0):
    steps = (0, 5, 10, 15, 20)
    last = config.LR_CAL_STEPS
    return {s: (0.40 + gain * s / last, 0.45 - acc_drop * s / last) for s in steps}


def test_choose_lr_on_synthetic_runs(tmp_path, monkeypatch, capsys):
    ch = _load_script("choose")
    monkeypatch.chdir(tmp_path)
    _fake_calibration(tmp_path, {
        "grpo_lr1e-05": ("grpo", 1e-5, _curve(0.01)),             # almost stationary
        "grpo_lr3e-05": ("grpo", 3e-5, _curve(0.09)),             # healthy
        "grpo_lr1e-04": ("grpo", 1e-4, _curve(0.27, acc_drop=0.05)),  # fast, but agree accuracy falls
        "sftctl_lr1e-05": ("sft_control", 1e-5, _curve(0.02)),
        "sftctl_lr3e-05": ("sft_control", 3e-5, _curve(0.04)),
        "sftctl_lr1e-04": ("sft_control", 1e-4, _curve(0.12)),
    })
    # the calibration runs already on the server record save_every (before the schedule was recorded)
    legacy = "runs/L3/lrcal/sftctl_lr1e-05/run_meta.json"
    meta = json.load(open(legacy))
    del meta["save_steps"]
    meta["save_every"] = 5
    with open(legacy, "w") as f:
        json.dump(meta, f)
    ch.lr_calibration("L3")
    out = json.load(open("results/L3/lr_choice.json"))
    assert out["choice"] == {"grpo": 3e-5, "sftctl": 1e-4}
    assert out["runs"]["grpo_lr3e-05"]["verdict"]["unseen_gain"] == pytest.approx(0.09)
    assert not out["runs"]["grpo_lr1e-04"]["verdict"]["stable"]
    assert out["start"] == config.LR_CAL_START and out["start_weights_sha256"] == "wA"
    printed = capsys.readouterr().out
    assert "GRPO: LR 3e-05" in printed and "SFT control: LR 1e-04" in printed

    # a missing checkpoint evaluation, and runs from other start weights, are refused
    os.remove("results/L3/lrcal/grpo_lr3e-05/step_10.json")
    with pytest.raises(SystemExit, match="expected"):
        ch.lr_calibration("L3")
    _fake_calibration(tmp_path, {"grpo_lr3e-05": ("grpo", 3e-5, _curve(0.09))})
    meta = json.load(open("runs/L3/lrcal/grpo_lr3e-05/run_meta.json"))
    meta["start_weights_sha256"] = "other"
    with open("runs/L3/lrcal/grpo_lr3e-05/run_meta.json", "w") as f:
        json.dump(meta, f)
    with pytest.raises(SystemExit, match="other weights"):
        ch.lr_calibration("L3")


def test_calibration_runs_are_strategy_blind(tmp_path, monkeypatch):
    from rl_strategy.provenance import write_json

    ev = _load_script("evaluate")
    monkeypatch.chdir(tmp_path)
    run = "runs/L3/lrcal/grpo_lr3e-05"
    write_json(f"{run}/run_meta.json", {"purpose": "lr_calibration", "start_model": "runs/L3/starts/A",
                                        "lora_init": "runs/L3/starts/lora_init"})
    assert ev.run_out_dir("L3", run, {"purpose": "lr_calibration"}).replace(os.sep, "/") == \
        "results/L3/lrcal/grpo_lr3e-05"
    assert ev.run_out_dir("L3", "runs/L3/grpo_A", {"purpose": "main"}).replace(os.sep, "/") == "results/L3/runs/grpo_A"
    for tasks in (["conflict"], ["agree", "logprob"]):
        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--difficulty", "L3", "--run-dir", run, "--tasks", *tasks])
        with pytest.raises(SystemExit):
            ev.main()
    # several run dirs share one --out-dir only if there is one run
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--difficulty", "L3", "--run-dir", run, run, "--tasks", "agree",
                                      "--out-dir", "x"])
    with pytest.raises(SystemExit):
        ev.main()


def test_training_cli_pins_calibration_and_matched_lr(monkeypatch, capsys):
    grpo = _load_script("train_grpo")
    monkeypatch.setattr(sys, "argv", ["train_grpo.py", "--difficulty", "L3", "--calibrate-lr", "3e-5", "--start", "B"])
    with pytest.raises(SystemExit):
        grpo.main()
    assert "fixes the start" in capsys.readouterr().err

    sft = _load_script("train_sft")
    monkeypatch.setattr(sys, "argv", ["train_sft.py", "--mode", "control", "--difficulty", "L3", "--start", "A",
                                      "--lr-matched", "--output", "runs/L3/sftctl_lrmatched_A"])
    monkeypatch.setattr(config, "CONTROL_LR", config.GRPO_LR)
    with pytest.raises(SystemExit):
        sft.main()
    assert "already runs at GRPO's LR" in capsys.readouterr().err
    monkeypatch.setattr(config, "CONTROL_LR", config.GRPO_LR * 10)
    monkeypatch.setattr(sys, "argv", ["train_sft.py", "--mode", "control", "--difficulty", "L3", "--start", "A",
                                      "--lr-matched", "--output", "runs/L3/sftctl_A2"])
    with pytest.raises(SystemExit):
        sft.main()
    assert "'lrmatched'" in capsys.readouterr().err


def test_lr_calibration_dirs():
    from rl_strategy.training import lr_calibration_dir

    assert lr_calibration_dir("L3", "grpo", 3e-5).replace(os.sep, "/") == "runs/L3/lrcal/grpo_lr3e-05"
    assert lr_calibration_dir("L3", "sftctl", 1e-4).replace(os.sep, "/") == "runs/L3/lrcal/sftctl_lr1e-04"
