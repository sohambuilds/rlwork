"""scripts/freeze.py: the Experiment 0 freeze manifest and its check."""

import importlib.util
import os

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.fixture
def freeze(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("freeze_script", os.path.join(ROOT, "scripts", "freeze.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "FREEZES", {"t": ("data/X", "runs/X", "plots/X")})  # plots/X never created
    monkeypatch.setattr(mod, "FROZEN_MANIFEST_SHA256", {"t": None})
    for path, text in (("data/X/a.jsonl", "a"), ("runs/X/r/checkpoint-5/w.bin", "w"), ("runs/X/r/log.txt", "l")):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    return mod


def test_write_then_check_passes(freeze, capsys):
    freeze.cmd_write("t")
    m = freeze.read_json(freeze.manifest_path("t"))
    assert m["n_files"] == 3 and m["roots_present"] == ["data/X", "runs/X"]
    assert list(m["files"]) == sorted(m["files"]) and "runs/X/r/checkpoint-5/w.bin" in m["files"]
    assert freeze.cmd_check("t")
    assert "PASS" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="written once"):
        freeze.cmd_write("t")


@pytest.mark.parametrize("change", ["edit", "delete", "add"])
def test_check_fails_on_any_change(freeze, change, capsys):
    freeze.cmd_write("t")
    if change == "edit":
        with open("runs/X/r/log.txt", "a") as f:
            f.write("more")
    elif change == "delete":
        os.remove("data/X/a.jsonl")
    else:
        with open("runs/X/r/new.json", "w") as f:
            f.write("{}")
    assert not freeze.cmd_check("t")
    out = capsys.readouterr().out
    assert {"edit": "changed", "delete": "missing", "add": "new"}[change] in out and "FAIL" in out


def test_check_verifies_the_committed_manifest_hash(freeze, monkeypatch, capsys):
    freeze.cmd_write("t")
    digest = freeze.sha256_file(freeze.manifest_path("t"))
    monkeypatch.setattr(freeze, "FROZEN_MANIFEST_SHA256", {"t": digest})
    assert freeze.cmd_check("t")
    monkeypatch.setattr(freeze, "FROZEN_MANIFEST_SHA256", {"t": "0" * 64})
    assert not freeze.cmd_check("t")
    assert "committed value" in capsys.readouterr().out
