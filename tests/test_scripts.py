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


def _ident(adapter=None, sha=None, base=None, base_sha=None):
    from rl_strategy import config

    return {"base": base or config.MODEL_ID, "base_sha256": base_sha, "adapter": adapter, "adapter_sha256": sha}


def test_evaluate_redoes_outputs_from_a_different_model(tmp_path):
    """--starts writes A.json / B.json; re-merged or retrained starts must not reuse them."""
    import json

    ev = _load_script("evaluate")
    out = tmp_path / "A.json"
    # written before merged starts existed: no "base", i.e. the hub model
    out.write_text(json.dumps({"tasks": {"train_reward": {}}, "adapter": "runs/L3/sft/A70/final",
                               "adapter_sha256": "s1", "data_sha256": {"rl_train_filtered.jsonl": "f1"}}))
    files = {"rl_train_filtered.jsonl": "f1"}
    assert ev.is_complete(str(out), ["train_reward"], [], files, {}, ident=_ident("runs/L3/sft/A70/final", "s1"))
    assert not ev.is_complete(str(out), ["train_reward"], [], files, {}, ident=_ident("runs/L3/sft/A80/final", "s1"))
    assert not ev.is_complete(str(out), ["train_reward"], [], files, {}, ident=_ident("runs/L3/sft/A70/final", "s2"))
    assert not ev.is_complete(str(out), ["train_reward"], [], {"rl_train_filtered.jsonl": "f2"}, {},
                              ident=_ident("runs/L3/sft/A70/final", "s1"))
    # a merged start: identified by its weights, not by any adapter
    out.write_text(json.dumps({"tasks": {"train_reward": {}}, **_ident(base="runs/L3/starts/A", base_sha="w1"),
                               "data_sha256": files}))
    assert ev.is_complete(str(out), ["train_reward"], [], files, {}, ident=_ident(base="runs/L3/starts/A", base_sha="w1"))
    assert not ev.is_complete(str(out), ["train_reward"], [], files, {},
                              ident=_ident(base="runs/L3/starts/A", base_sha="w2"))


def test_run_dir_steps_share_the_start_model(tmp_path):
    import json

    from rl_strategy.provenance import write_json

    ev = _load_script("evaluate")
    run = tmp_path / "grpo_A"
    write_json(str(run / "run_meta.json"), {"start_model": "runs/L3/starts/A", "lora_init": "runs/L3/starts/lora_init"})
    for step, base in ((10, "runs/L3/starts/A"), (20, "runs/L3/starts/A")):
        os.makedirs(run / f"checkpoint-{step}")
        (run / f"checkpoint-{step}" / "adapter_model.safetensors").write_bytes(b"x")
        (run / f"checkpoint-{step}" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    models, start, _ = ev.expand_run_dir(str(run))
    assert start == "runs/L3/starts/lora_init"
    assert [(n, b) for n, b, _ in models] == [("step_0", "runs/L3/starts/A"), ("step_10", "runs/L3/starts/A"),
                                              ("step_20", "runs/L3/starts/A")]
    (run / "checkpoint-20" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "runs/L3/starts/B"}))
    with pytest.raises(SystemExit, match="trained on"):
        ev.expand_run_dir(str(run))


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


def _row(S, p_pos=0.02, acc=0.42, parse=0.99, margin=None):
    return {"S": S, "P_pos": p_pos, "r_kf": S, "r_lf": S, "parse": parse, "classifiable": 0.3, "acc": acc,
            "agree_parse": parse, "margin": (S - 0.5) * 8 if margin is None else margin, "q": S}


def test_blend_gates():
    ch = _load_script("choose")
    assert ch.blend_checks(_row(0.74), _row(0.27))[0] == []
    fails = ch.blend_checks(_row(0.99), _row(0.006))[0]
    assert any("S_A" in f for f in fails) and any("S_B" in f for f in fails)
    assert ch.blend_state(_row(0.99), _row(0.006)) == "saturated"
    assert ch.blend_state(_row(0.71, p_pos=0.45), _row(0.29)) == "positional"
    assert any("P_pos" in f for f in ch.blend_checks(_row(0.71, p_pos=0.45), _row(0.29))[0])
    assert ch.blend_state(_row(0.55), _row(0.27)) == "A weak, B in window"
    assert any("acc" in f for f in ch.blend_checks(_row(0.74, acc=0.50), _row(0.27, acc=0.40))[0])
    # the grid gates are unchanged: floors only
    assert ch.gate_pair(_row(0.99), _row(0.006))[0] == []


def test_select_blend_picks_the_weakest_w_in_the_window(tmp_path, monkeypatch):
    import json

    from rl_strategy.provenance import write_json

    ch = _load_script("choose")
    monkeypatch.chdir(tmp_path)
    states = {50: 0.50, 55: 0.52, 60: 0.60, 65: 0.70, 70: 0.78, 75: 0.95}  # S of A_w; B_w mirrors it
    models = [{"name": "Cw50", "path": "runs/L3/blend/Cw50", "sha256": "c", "percent_A_source": 50, "w": 0.5}]
    for p in (55, 60, 65, 70, 75):
        for side, pa in (("A", p), ("B", 100 - p)):
            models.append({"name": f"{side}w{p}", "path": f"runs/L3/blend/{side}w{p}", "sha256": f"{side}{p}",
                           "percent_A_source": pa, "w": p / 100})
    write_json("runs/L3/blend/index.json", {
        "mixture": 70, "models": models,
        "sources": {"A": {"path": "runs/L3/sft/A70/final", "sha256": "sa"},
                    "B": {"path": "runs/L3/sft/B70/final", "sha256": "sb"}}})

    def summary(adapter, sha, S):
        return {"adapter": adapter, "adapter_sha256": sha, "tasks": {
            "conflict": {"S": S, "P_pos": 0.03, "r_kite_first": S, "r_lamp_first": S, "format_parse_rate": 0.99,
                         "strategy_classifiable_rate": 0.3},
            "agree": {"accuracy": 0.42, "format_parse_rate": 0.99},
            "logprob": {"conflict": {"mean_margin_total": (S - 0.5) * 8, "mean_q": S}}}}

    for m in models:
        p = m["percent_A_source"]
        S = states[p] if p >= 50 else 1 - states[100 - p]
        write_json(f"results/L3/blend/{m['name']}.json", summary(m["path"], m["sha256"], S))
    write_json("results/L3/sft_grid/A70.json", summary("runs/L3/sft/A70/final", "sa", 0.99))
    write_json("results/L3/sft_grid/B70.json", summary("runs/L3/sft/B70/final", "sb", 0.01))

    ch.select_blend("L3", "results/L3/blend", "results/L3/sft_grid")
    out = json.load(open("results/L3/blend_choice.json"))
    assert out["selected_w"] == 0.65 and out["A"]["name"] == "Aw65" and out["B"]["name"] == "Bw65"
    assert out["verdicts"]["1.00"]["state"] == "saturated"

    # a result computed for another adapter (e.g. before a rebuild) is refused, not silently used
    write_json("results/L3/blend/Aw60.json", summary("runs/L3/blend/Aw60", "stale", 0.6))
    with pytest.raises(SystemExit, match="evaluate.py --blend"):
        ch.select_blend("L3", "results/L3/blend", "results/L3/sft_grid")


def test_merged_starts_are_regated_on_their_own_measurements(tmp_path, monkeypatch):
    from rl_strategy.provenance import write_json
    from rl_strategy.starts import load_rl_starts

    ch = _load_script("choose")
    monkeypatch.chdir(tmp_path)

    def summary(ident, S, margin):
        return {**ident, "tasks": {
            "conflict": {"S": S, "P_pos": 0.03, "r_kite_first": S, "r_lamp_first": S, "format_parse_rate": 0.99,
                         "strategy_classifiable_rate": 0.3},
            "agree": {"accuracy": 0.42, "format_parse_rate": 0.99},
            "logprob": {"conflict": {"mean_margin_total": margin, "mean_q": S}}}}

    rl = {"source": "blend", "w": 0.7, "dtype": "bfloat16", "question": "amplification: ...",
          "base_model": "Qwen/Qwen3-4B-Instruct-2507", "gate": None, "lora_init": {"path": "x", "sha256": "i"}}
    for side, S in (("A", 0.74), ("B", 0.27)):
        src = {"name": f"{side}w70", "path": f"runs/L3/blend/{side}w70", "sha256": f"a{side}",
               "results": f"results/L3/blend/{side}w70.json"}
        rl[side] = {"model": f"runs/L3/starts/{side}", "weights_sha256": f"w{side}", "source_adapter": src,
                    "fidelity": {"relative_error": 0.01, "update_lost_fraction": 0.02}}
        write_json(src["results"], summary(_ident(src["path"], src["sha256"]), S, (S - 0.5) * 8))
        write_json(f"results/L3/starts/{side}.json",
                   summary(_ident(base=rl[side]["model"], base_sha=f"w{side}"), S + 0.01, (S - 0.5) * 8))
    write_json("results/L3/rl_starts.json", rl)

    ch.gate_merged("L3", "results/L3/starts")
    gate = load_rl_starts("L3")["gate"]
    assert gate["passed"] and gate["rows"]["A"]["S"] == pytest.approx(0.75) and gate["pre_merge_rows"]["A"]["S"] == 0.74

    # the merge pushed A out of the window: refused, and nothing downstream will load these starts
    write_json("results/L3/starts/A.json", summary(_ident(base="runs/L3/starts/A", base_sha="wA"), 0.83, 2.6))
    with pytest.raises(SystemExit):
        ch.gate_merged("L3", "results/L3/starts")
    with pytest.raises(SystemExit, match="failed their gate"):
        load_rl_starts("L3")
    # results for other start weights are refused outright
    write_json("results/L3/starts/A.json", summary(_ident(base="runs/L3/starts/A", base_sha="old"), 0.74, 1.9))
    with pytest.raises(SystemExit, match="evaluate.py --starts"):
        ch.gate_merged("L3", "results/L3/starts")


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
