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


@pytest.mark.parametrize("script", SCRIPTS, ids=os.path.basename)
def test_script_help(script):
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, cwd=ROOT,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "usage:" in out.stdout
