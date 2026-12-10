"""analyze.py on synthetic trajectories: tables, matched-competence comparison and figures are produced."""

import json
import os
import runpy
import sys

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "analyze.py")
STEPS = list(range(0, 121, 10))


def fake_step(step, S, r_gap, acc, disp, margin):
    r_kf, r_lf = S + r_gap / 2, S - r_gap / 2
    return {
        "model": f"step_{step}", "step": step,
        "displacement": {"effective_fro": disp, "param_l2": disp},
        "tasks": {
            "conflict": {"S": S, "P_pos": abs(r_gap), "r_kite_first": r_kf, "r_lamp_first": r_lf,
                         "first_rate": 0.5 * (r_kf + 1 - r_lf), "format_parse_rate": 0.98,
                         "strategy_classifiable_rate": acc},
            "agree": {"accuracy": acc, "format_parse_rate": 0.99},
            "train_reward": {"mean_reward": 0.5 + 0.3 * acc},
            "logprob": {"conflict": {"mean_margin_total": margin, "mean_q": 0.5},
                        "agree": {"mean_logprob_total": -1.0}},
        },
    }


def make_fake_results(root, d="medium"):
    curves = {
        "grpo_A": lambda f: (0.70 + 0.25 * f, 0.45 + 0.35 * f, 2.0 + 2 * f),
        "grpo_B": lambda f: (0.30 - 0.22 * f, 0.45 + 0.33 * f, -2.0 - 2 * f),
        "sftctl_A": lambda f: (0.70 + 0.03 * f, 0.45 + 0.15 * f, 2.0),
        "sftctl_B": lambda f: (0.30 - 0.02 * f, 0.45 + 0.15 * f, -2.0),
    }
    for run, curve in curves.items():
        out = os.path.join(root, "results", d, "runs", run)
        os.makedirs(out)
        for step in STEPS:
            f = step / 120
            S, acc, margin = curve(f)
            with open(os.path.join(out, f"step_{step}.json"), "w") as fh:
                json.dump(fake_step(step, S, 0.04, acc, 0.01 * step, margin), fh)
        if run.startswith("grpo"):
            ck = os.path.join(root, "runs", d, run, "checkpoint-120")
            os.makedirs(ck)
            hist = [{"step": s, "reward": 0.45 + 0.003 * s, "frac_reward_zero_std": 0.3 + 0.002 * s}
                    for s in range(1, 121)]
            with open(os.path.join(ck, "trainer_state.json"), "w") as fh:
                json.dump({"log_history": hist}, fh)


def test_analyze_end_to_end(tmp_path, monkeypatch, capsys):
    make_fake_results(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--difficulty", "medium"])
    runpy.run_path(SCRIPT, run_name="__main__")
    out = capsys.readouterr().out
    assert "matched competence, GRPO vs SFT control (decisive): overlap" in out
    assert "SFT at GRPO's LR" not in out  # the optional LR-matched control was not run
    assert "primary readout: deltam" in out and "secondary readout: deltaS" in out
    for name in ("margin_trajectory", "strategy_trajectory", "gap_vs_step", "gap_vs_competence",
                 "gap_vs_displacement", "order_conditional", "diagnostics"):
        assert os.path.getsize(tmp_path / "plots" / "medium" / f"{name}.png") > 10_000
    a = json.load(open(tmp_path / "results" / "medium" / "analysis.json"))
    assert a["primary_readout"] == "margin"

    # Primary: teacher-forced margin. GRPO: m_A 2 -> 4, m_B -2 -> -4; SFT control flat.
    m = a["summary"]["margin"]
    assert m["grpo"]["delta_0"] == pytest.approx(4.0) and m["grpo"]["delta_final"] == pytest.approx(8.0)
    assert m["sftctl"]["amplification_final"] == pytest.approx(0.0)
    mc = a["matched_competence"]["margin"]
    assert mc["points"][0]["grpo_minus_sft"] == pytest.approx(0.0, abs=1e-9)
    assert mc["points"][-1]["grpo_minus_sft"] == pytest.approx(4 * 0.15 / 0.34, abs=0.01)

    # Secondary: sampled S.
    S = a["summary"]["S"]
    assert S["grpo"]["delta_0"] == pytest.approx(0.40)
    assert S["grpo"]["delta_final"] == pytest.approx(0.87)
    assert S["sftctl"]["amplification_final"] == pytest.approx(0.05)
    mc = a["matched_competence"]["S"]
    assert mc["overlap"] is not None
    # Bottom of the overlap is step 0 (same warm starts) -> no difference; at the top, GRPO's gap is larger
    # (synthetic: GRPO delta ~0.61 vs SFT 0.45 at mean agree accuracy 0.60).
    assert mc["points"][0]["grpo_minus_sft"] == pytest.approx(0.0, abs=1e-9)
    assert mc["points"][-1]["grpo_minus_sft"] == pytest.approx(0.157, abs=0.01)
    assert a["gaps"]["margin"]["grpo"][0]["train_reward_A"] == pytest.approx(0.5 + 0.3 * 0.45)


def test_analyze_requires_the_margin(tmp_path, monkeypatch):
    make_fake_results(str(tmp_path))
    path = tmp_path / "results" / "medium" / "runs" / "grpo_A" / "step_50.json"
    s = json.load(open(path))
    del s["tasks"]["logprob"]
    path.write_text(json.dumps(s))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--difficulty", "medium"])
    with pytest.raises(SystemExit, match="margin"):
        runpy.run_path(SCRIPT, run_name="__main__")


def test_analyze_reports_the_lr_matched_control_separately(tmp_path, monkeypatch, capsys):
    make_fake_results(str(tmp_path))
    for side, sign in (("A", 1), ("B", -1)):
        out = os.path.join(str(tmp_path), "results", "medium", "runs", f"sftctl_lrmatched_{side}")
        os.makedirs(out)
        for step in STEPS:
            f = step / 120
            with open(os.path.join(out, f"step_{step}.json"), "w") as fh:
                json.dump(fake_step(step, 0.5 + sign * 0.2, 0.04, 0.45 + 0.05 * f, 0.005 * step, sign * 2.0), fh)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--difficulty", "medium"])
    runpy.run_path(SCRIPT, run_name="__main__")
    out = capsys.readouterr().out
    assert "GRPO vs SFT control (decisive)" in out and "GRPO vs SFT at GRPO's LR (optimisation-matched)" in out
    a = json.load(open(tmp_path / "results" / "medium" / "analysis.json"))
    assert a["matched_competence_lr_matched"]["margin"]["overlap"] is not None
    assert a["summary"]["margin"]["sftlr"]["amplification_final"] == pytest.approx(0.0)

