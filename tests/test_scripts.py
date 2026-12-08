"""Every CLI script imports cleanly when run the way the runbook runs it (python scripts/x.py)."""

import glob
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPTS = sorted(glob.glob(os.path.join(ROOT, "scripts", "*.py")))


def test_no_script_shadows_the_standard_library():
    # scripts/ is sys.path[0] when a script runs; e.g. a scripts/select.py breaks `import socket`.
    names = {os.path.splitext(os.path.basename(p))[0] for p in SCRIPTS}
    assert not names & set(sys.stdlib_module_names)


def test_evaluate_does_not_reuse_stale_outputs(tmp_path):
    """e.g. the old mod-p results/reward_check/base.json must be re-evaluated, not skipped."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    old = tmp_path / "base.json"
    old.write_text(json.dumps({"tasks": {"reward": {"easy": {}, "medium": {}, "hard": {}}},
                               "calibration_sha256": {"easy": "x"}}))
    calib = {"L1": "h1", "L2": "h2"}
    assert not ev.is_complete(str(old), ["reward"], ["L1", "L2"], None, calib)
    assert not ev.is_complete(str(tmp_path / "missing.json"), ["reward"], ["L1"], None, calib)

    done = tmp_path / "done.json"
    done.write_text(json.dumps({"tasks": {"reward": {"L1": {}, "L2": {}}, "conflict": {}},
                                "calibration_sha256": calib, "data_sha256": {"a": "1"}}))
    assert ev.is_complete(str(done), ["reward"], ["L1", "L2"], None, calib)
    assert not ev.is_complete(str(done), ["reward"], ["L1", "L2"], None, {"L1": "changed", "L2": "h2"})
    assert ev.is_complete(str(done), ["conflict"], ["L1"], {"a": "1"}, {})
    assert not ev.is_complete(str(done), ["conflict"], ["L1"], {"a": "2"}, {})
    assert not ev.is_complete(str(done), ["conflict", "agree"], ["L1"], {"a": "1"}, {})


def _load_script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"{name}_script", os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_redoes_outputs_with_different_sampling(tmp_path):
    import json

    ev = _load_script("evaluate")
    out = tmp_path / "base.json"
    out.write_text(json.dumps({"tasks": {"reward": {"L1": {}}}, "calibration_sha256": {"L1": "h"},
                               "settings": {"temperature": 0.9, "top_p": 0.95, "top_k": 50, "reward_samples": 8}}))
    same = {"temperature": 0.9, "top_p": 0.95, "top_k": 50, "reward_samples": 8}
    assert ev.is_complete(str(out), ["reward"], ["L1"], None, {"L1": "h"}, same)
    assert not ev.is_complete(str(out), ["reward"], ["L1"], None, {"L1": "h"}, {**same, "temperature": 1.2})
    assert not ev.is_complete(str(out), ["reward"], ["L1"], None, {"L1": "h"}, {**same, "reward_samples": 16})


def test_evaluate_redoes_outputs_from_a_different_adapter(tmp_path):
    """--starts writes A.json / B.json; re-chosen or retrained starts must not reuse them."""
    import json

    ev = _load_script("evaluate")
    out = tmp_path / "A.json"
    out.write_text(json.dumps({"tasks": {"train_reward": {}}, "adapter": "runs/L3/sft/A70/final",
                               "adapter_sha256": "s1", "data_sha256": {"rl_train_filtered.jsonl": "f1"}}))
    files = {"rl_train_filtered.jsonl": "f1"}
    assert ev.is_complete(str(out), ["train_reward"], [], files, {}, adapter=("runs/L3/sft/A70/final", "s1"))
    assert not ev.is_complete(str(out), ["train_reward"], [], files, {}, adapter=("runs/L3/sft/A80/final", "s1"))
    assert not ev.is_complete(str(out), ["train_reward"], [], files, {}, adapter=("runs/L3/sft/A70/final", "s2"))
    assert not ev.is_complete(str(out), ["train_reward"], [], {"rl_train_filtered.jsonl": "f2"}, {},
                              adapter=("runs/L3/sft/A70/final", "s1"))


def test_launch_gate_rules():
    ch = _load_script("choose")

    def r(mean, zs8, parse=0.98):
        return {"mean_reward": mean, "group_size": 16, "zero_std_fraction": zs8 / 2,
                "zero_std_by_group_size": {"8": zs8, "16": zs8 / 2}, "format_parse_rate": parse,
                "n_groups": 1440}

    fails, rows, gap = ch.launch_checks(r(0.50, 0.30), r(0.45, 0.40))
    assert fails == [] and rows["A"]["signal_fraction"] == pytest.approx(0.70) and gap == pytest.approx(0.05)
    assert any("outside" in f for f in ch.launch_checks(r(0.85, 0.3), r(0.80, 0.3))[0])
    assert any("vary" in f for f in ch.launch_checks(r(0.5, 0.3), r(0.5, 0.6))[0])
    assert any("reward A - reward B" in f for f in ch.launch_checks(r(0.68, 0.3), r(0.31, 0.3))[0])
    assert any("parse" in f for f in ch.launch_checks(r(0.5, 0.3, parse=0.8), r(0.5, 0.3))[0])


def test_sampling_overrides_only_touch_what_is_given():
    from rl_strategy import config
    from rl_strategy.evaluation import sampling_params

    assert sampling_params() == {"temperature": config.TEMPERATURE, "top_p": config.TOP_P, "top_k": config.TOP_K}
    assert sampling_params({"temperature": 1.2, "top_k": 0, "top_p": None}) == {
        "temperature": 1.2, "top_p": config.TOP_P, "top_k": 0}


def test_choose_zero_std_at_group_size():
    ch = _load_script("choose")
    s = {"group_size": 16, "zero_std_fraction": 0.2, "zero_std_by_group_size": {"8": 0.5, "16": 0.2}}
    assert ch.zero_std_at(s, 8) == 0.5 and ch.zero_std_at(s, 16) == 0.2
    assert ch.zero_std_at({"group_size": 8, "zero_std_fraction": 0.9}, 8) == 0.9  # older outputs
    with pytest.raises(SystemExit):
        ch.zero_std_at({"group_size": 8, "zero_std_fraction": 0.9}, 16)


@pytest.mark.parametrize("script", SCRIPTS, ids=os.path.basename)
def test_script_help(script):
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, cwd=ROOT,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "usage:" in out.stdout
