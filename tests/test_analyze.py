"""analyze.py on synthetic trajectories: integrity checks, the official step-0 values, the pre-specified
matched-competence comparison, and the figures."""

import json
import os
import runpy
import sys

import pytest

from rl_strategy.training import checkpoint_steps

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze.py")
STEPS = [0, *checkpoint_steps(120)]
DATA = {"conflict_eval.jsonl": "c", "agree_eval.jsonl": "a", "rl_train_filtered.jsonl": "f"}
RUN_NAMES = ("grpo_A", "grpo_B", "sftctl_A", "sftctl_B", "sftctl_lrmatched_A", "sftctl_lrmatched_B")


def fake_step(step, S, r_gap, acc, disp, margin):
    r_kf, r_lf = S + r_gap / 2, S - r_gap / 2
    return {
        "model": f"step_{step}", "step": step, "data_sha256": dict(DATA),
        "displacement": {"effective_fro": disp, "param_l2": disp},
        "tasks": {
            "conflict": {"S": S, "P_pos": abs(r_gap), "r_kite_first": r_kf, "r_lamp_first": r_lf,
                         "first_rate": 0.5 * (r_kf + 1 - r_lf), "format_parse_rate": 0.98,
                         "strategy_classifiable_rate": acc},
            "agree": {"accuracy": acc, "format_parse_rate": 0.99},
            "train_reward": {"mean_reward": 0.5 + 0.3 * acc, "zero_std_by_group_size": {"8": 0.3}},
            "logprob": {"conflict": {"mean_margin_total": margin, "mean_q": 0.5},
                        "agree": {"mean_logprob_total": -1.0}},
        },
    }


def write_step(root, d, run, step, payload):
    out = os.path.join(root, "results", d, "runs", run)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"step_{step}.json"), "w") as fh:
        json.dump(payload, fh)


def make_fake_results(root, d="medium"):
    curves = {
        "grpo_A": lambda f: (0.70 + 0.25 * f, 0.45 + 0.35 * f, 2.0 + 2 * f),
        "grpo_B": lambda f: (0.30 - 0.22 * f, 0.45 + 0.33 * f, -2.0 - 2 * f),
        "sftctl_A": lambda f: (0.70 + 0.03 * f, 0.45 + 0.15 * f, 2.0),
        "sftctl_B": lambda f: (0.30 - 0.02 * f, 0.45 + 0.15 * f, -2.0),
    }
    for run, curve in curves.items():
        for step in STEPS:
            S, acc, margin = curve(step / 120)
            write_step(root, d, run, step, fake_step(step, S, 0.04, acc, 0.01 * step, margin))
        if run.startswith("grpo"):
            ck = os.path.join(root, "runs", d, run, "checkpoint-120")
            os.makedirs(ck)
            hist = [{"step": s, "reward": 0.45 + 0.003 * s, "frac_reward_zero_std": 0.3 + 0.002 * s}
                    for s in range(1, 121)]
            with open(os.path.join(ck, "trainer_state.json"), "w") as fh:
                json.dump({"log_history": hist}, fh)
    with open(os.path.join(root, "results", d, "runs_verified.json"), "w") as fh:
        json.dump({"passed": True, "runs": {r: {"passed": True, "steps": STEPS} for r in RUN_NAMES}}, fh)
    with open(os.path.join(root, "results", d, "manifest.json"), "w") as fh:
        json.dump({"data_sha256": dict(DATA)}, fh)


def run_analyze(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--difficulty", "medium"])
    runpy.run_path(SCRIPT, run_name="__main__")
    return json.load(open(tmp_path / "results" / "medium" / "analysis.json"))


def test_analyze_end_to_end(tmp_path, monkeypatch, capsys):
    make_fake_results(str(tmp_path))
    a = run_analyze(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert "PRIMARY deltam amplification, GRPO vs SFT control (decisive): mean GRPO-SFT" in out
    assert "secondary deltaS amplification, GRPO vs SFT control (decisive)" in out
    assert out.index("PRE-SPECIFIED COMPARISON") < out.index("Step-matched view")
    assert "SFT at GRPO's LR" not in out  # the optional LR-matched control was not run
    assert "primary readout: deltam" in out and "secondary readout: deltaS" in out
    assert "WARNING: step 0 differs" not in out
    for name in ("margin_trajectory", "strategy_trajectory", "gap_vs_step", "gap_vs_competence",
                 "gap_vs_displacement", "order_conditional", "diagnostics"):
        assert os.path.getsize(tmp_path / "plots" / "medium" / f"{name}.png") > 10_000
    assert a["primary_readout"] == "margin"
    assert a["step0"]["A"]["S"] == pytest.approx(0.70) and a["step0"]["B"]["m"] == pytest.approx(-2.0)
    assert a["step0"]["A"]["zero_std@8"] == pytest.approx(0.3) and a["step0_differ"] == []

    # Primary: teacher-forced margin. GRPO: m_A 2 -> 4, m_B -2 -> -4 (amplification 4f at competence 0.45 + 0.34f);
    # SFT control flat (competence 0.45 + 0.15f). Overlap 0.45-0.60; levels at bin midpoints, so the mean is the
    # value at the mean level 0.525: 4 * 0.075 / 0.34.
    m = a["summary"]["margin"]
    assert m["grpo"]["delta_0"] == pytest.approx(4.0) and m["grpo"]["delta_final"] == pytest.approx(8.0)
    assert m["sftctl"]["amplification_final"] == pytest.approx(0.0)
    mc = a["matched_competence"]["margin"]
    assert mc["overlap"] == pytest.approx([0.45, 0.60])
    assert len(mc["levels"]) == 10 and mc["levels"][0]["competence"] == pytest.approx(0.4575)
    assert mc["levels"][-1]["grpo_minus_sft"] == pytest.approx(4 * 0.1425 / 0.34)
    assert mc["mean_grpo_minus_sft"] == pytest.approx(4 * 0.075 / 0.34)

    # Secondary: sampled S. GRPO amplification 0.47f, SFT 0.05f.
    S = a["summary"]["S"]
    assert S["grpo"]["delta_0"] == pytest.approx(0.40) and S["grpo"]["delta_final"] == pytest.approx(0.87)
    assert S["sftctl"]["amplification_final"] == pytest.approx(0.05)
    assert a["matched_competence"]["S"]["mean_grpo_minus_sft"] == pytest.approx(0.47 * 0.075 / 0.34 - 0.05 * 0.5)

    # Secondary, per start: m_A rises 2f at accuracy 0.45 + 0.35f, m_B falls 2f at 0.45 + 0.33f; SFT flat.
    ps = a["matched_competence_per_start"]["margin"]
    assert ps["A"]["mean_grpo_minus_sft"] == pytest.approx(2 * 0.075 / 0.35)
    assert ps["B"]["mean_grpo_minus_sft"] == pytest.approx(-2 * 0.075 / 0.33)
    assert a["gaps"]["margin"]["grpo"][0]["train_reward_A"] == pytest.approx(0.5 + 0.3 * 0.45)


def test_analyze_requires_the_margin(tmp_path, monkeypatch):
    make_fake_results(str(tmp_path))
    path = tmp_path / "results" / "medium" / "runs" / "grpo_A" / "step_50.json"
    s = json.load(open(path))
    del s["tasks"]["logprob"]
    path.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="margin"):
        run_analyze(tmp_path, monkeypatch)


def test_analyze_refuses_unverified_incomplete_or_unfrozen_inputs(tmp_path, monkeypatch):
    make_fake_results(str(tmp_path))
    res = tmp_path / "results" / "medium"
    verified = json.load(open(res / "runs_verified.json"))

    (res / "runs_verified.json").write_text(json.dumps({**verified, "passed": False}))
    with pytest.raises(SystemExit, match="verify_runs.py"):
        run_analyze(tmp_path, monkeypatch)
    (res / "runs_verified.json").write_text(json.dumps(verified))

    # every scheduled checkpoint is analysed: a missing one is not silently skipped
    step = res / "runs" / "sftctl_B" / "step_35.json"
    kept = step.read_text()
    step.unlink()
    with pytest.raises(SystemExit, match="scheduled"):
        run_analyze(tmp_path, monkeypatch)
    step.write_text(kept)

    s = json.loads(kept)
    s["data_sha256"]["conflict_eval.jsonl"] = "changed"
    step.write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="frozen"):
        run_analyze(tmp_path, monkeypatch)


def test_analyze_flags_a_step0_mismatch(tmp_path, monkeypatch, capsys):
    make_fake_results(str(tmp_path))
    path = tmp_path / "results" / "medium" / "runs" / "sftctl_A" / "step_0.json"
    s = json.load(open(path))
    s["tasks"]["agree"]["accuracy"] += 0.01
    path.write_text(json.dumps(s))
    run_analyze(tmp_path, monkeypatch)
    assert "WARNING: step 0 differs between methods from the same start" in capsys.readouterr().out


def test_analyze_reports_the_lr_matched_control_separately(tmp_path, monkeypatch, capsys):
    make_fake_results(str(tmp_path))
    for side, sign in (("A", 1), ("B", -1)):
        for step in STEPS:
            f = step / 120
            write_step(str(tmp_path), "medium", f"sftctl_lrmatched_{side}", step,
                       fake_step(step, 0.5 + sign * 0.2, 0.04, 0.45 + 0.05 * f, 0.005 * step, sign * 2.0))
    a = run_analyze(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert "GRPO vs SFT control (decisive)" in out and "GRPO vs SFT at GRPO's LR (optimisation-matched)" in out
    assert a["matched_competence_lr_matched"]["margin"]["overlap"] is not None
    assert a["summary"]["margin"]["sftlr"]["amplification_final"] == pytest.approx(0.0)
