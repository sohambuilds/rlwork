"""The yes/no check end to end on a tiny random Qwen3, through scripts/c2.py itself: select, merge, screen, one training set,
gate evaluation, gate, GRPO and SFT training in the single-GPU layout, verification and evaluate.py on the endpoints.
Numbers are meaningless; this catches anything that would stop a stage. Meant for one GPU of the server (slow on a CPU):

    HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES=1 C2_TEST_DEVICE=cuda:0 uv run pytest -q -x tests/test_c2_e2e.py
"""

import json
import os
import runpy
import shutil
import sys

import pytest
import torch

from rl_strategy import c2, config
from rl_strategy.data import build_experiment, read_jsonl, write_experiment
from rl_strategy.provenance import read_json, sha256_file, write_json

pytestmark = [pytest.mark.network, pytest.mark.slow]

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER = "adapter_model.safetensors"
DEV = os.environ.get("C2_TEST_DEVICE", "cpu")


def _run(mod, monkeypatch, script, *argv):
    monkeypatch.setattr(sys, "argv", [script, *argv])
    mod["main"]()


def _fake_reports(adapter):
    """Readouts that make select_starts() give the pinned starts, each with its own copy of one tiny adapter."""
    rows = {}
    for cell, names in c2.SELECTED.items():
        lo, hi = c2.BINS[int(cell[1]) - 1]
        for name, mass in zip(names, (0.30, 0.35, 0.40)):
            rows[name] = {"oriented_margin": (lo + hi) / 2, "mass": mass, "q_hat_pos": 0.02}
    for k, name in enumerate(c2.POSITIONAL):
        rows[name] = {"oriented_margin": 1.0, "mass": 0.3, "q_hat_pos": 0.5 - 0.1 * (k % 2)}
    rows["N50"] = {"oriented_margin": 0.0, "mass": 0.3, "q_hat_pos": 0.2}
    for name, r in rows.items():
        dst = c2.source_adapter(name)
        shutil.copytree(adapter, dst)
        r.update(name=name, side="N" if name == "N50" else name[0], oriented_q_hat=0.6, agree_accuracy=0.6,
                 adapter_sha256=sha256_file(os.path.join(dst, ADAPTER)))
    write_json(c2.SEEDS_REPORT, {"readouts": {n: r for n, r in rows.items() if "_i" in n}})
    sweep = [r for n, r in rows.items() if "_i" not in n]
    write_json(c2.SWEEP_REPORT, {"sides": {s: {"rows": [r for r in sweep if r["side"] in (s, "N")]} for s in "AB"}})


def test_the_check_runs_end_to_end(tmp_path, monkeypatch, capsys):
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM

    from rl_strategy import starts as starts_mod
    from rl_strategy.evaluation import HostPool, task_greedy_entropy
    from rl_strategy.training import lora_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "MODEL_ID", TINY)
    monkeypatch.setattr(config, "GRPO_STEPS", 2)
    monkeypatch.setattr(config, "CONTROL_STEPS", 2)
    mod = runpy.run_path(os.path.join(ROOT, "scripts", "c2.py"))
    g = mod["main"].__globals__
    monkeypatch.setitem(g, "DEVICE", DEV)
    write_experiment(build_experiment("L3", n_pool=6000), "data")

    # a tiny trained-looking adapter (B not zero) and Experiment 0's shared fresh LoRA
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.bfloat16)
    peft = get_peft_model(base, lora_config())
    with torch.no_grad():
        for n, p in peft.named_parameters():
            if ".lora_B." in n:
                p.normal_(0, 1e-3)
    peft.save_pretrained("adapter")
    init = os.path.join("runs", "L3", "starts", "lora_init")
    sha = starts_mod.make_lora_init(AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.bfloat16), init)
    write_json(mod["EXP0_STARTS"], {"lora_init": {"path": init, "sha256": sha}})
    _fake_reports("adapter")

    _run(mod, monkeypatch, "c2.py", "select")
    assert "the selection is the pinned one" in capsys.readouterr().out
    _run(mod, monkeypatch, "c2.py", "merge")
    assert "merge: 30 of 30 done" in capsys.readouterr().out
    meta = read_json(os.path.join(c2.start_dir("B61"), starts_mod.START_META))
    assert meta["fidelity"]["modules"] > 0 and read_json(os.path.join(c2.start_dir("base"), starts_mod.START_META))["fidelity"] is None

    # screening runs on the real code path; a random model solves nothing, so the flags are then replaced by a pattern
    _run(mod, monkeypatch, "c2.py", "screen", "--chunks", "6")
    names = [s["name"] for s in c2.planned_starts()]
    for k, n in enumerate(names):
        doc = read_json(g["screen_path"](n))
        assert len(doc["solved"]) == 3600 and doc["header"]["weights_sha256"]
        write_json(g["screen_path"](n), {**doc, "solved": [int(k < (i // 2) % 25) for i in range(3600)]})
    _run(mod, monkeypatch, "c2.py", "screen-select", "--chunks", "6")
    train = read_jsonl(mod["TRAIN_FILE"])
    assert len(train) == 1440 and all(sum(r["order"] == "KL" for r in train[s:s + 12]) == 6 for s in range(0, 1440, 12))
    solved_by = read_json(mod["SELECTION_RECORD"])["solved_by"]
    assert min(solved_by.values()) == 5 and max(solved_by.values()) == 19
    with pytest.raises(SystemExit, match="selected once"):
        _run(mod, monkeypatch, "c2.py", "screen-select", "--chunks", "6")

    # gate evaluation of one start on a few prompts; the rest get passing documents
    monkeypatch.setattr(c2, "GATE_SAMPLES", 8)
    real_rows, real_names = g["training_rows"], g["all_names"]
    monkeypatch.setitem(g, "training_rows", lambda: real_rows()[:24])
    monkeypatch.setitem(g, "all_names", lambda: ["B61"])
    _run(mod, monkeypatch, "c2.py", "gate-eval")
    doc = read_json(g["gate_path"]("B61"))
    assert doc["reward"]["n_groups"] == 24 and doc["readout"]["n"] == 512
    monkeypatch.setitem(g, "training_rows", real_rows)
    monkeypatch.setitem(g, "all_names", real_names)
    good = {"mean_reward": 0.4, "zero_std_by_group_size": {"8": 0.3}, "format_parse_rate": 0.97}
    pre = read_json(mod["STARTS_FILE"])["readouts"]
    for n in real_names():
        sign = -1 if n[0] == "B" else 1
        write_json(g["gate_path"](n), {**doc, "name": n, "weights_sha256": g["start_meta"](n)["weights_sha256"], "reward": good,
                                       "readout": {"margin": sign * pre.get(n, {"oriented_margin": 1.0})["oriented_margin"],
                                                   "mass": 0.3, "q_hat_pos": 0.03}})
    _run(mod, monkeypatch, "c2.py", "gate")
    assert "PASS: all 24 starts" in capsys.readouterr().out

    # one GRPO and one SFT run, then the verification of both
    start = c2.SELECTED["A1"][0]
    for m in c2.METHODS:
        _run(mod, monkeypatch, "c2.py", "train-one", "--name", c2.run_name(m, start))
    meta = read_json(os.path.join(c2.run_dir("grpo", start), "run_meta.json"))
    assert (meta["per_device_batch"], meta["grad_accum"], meta["world_size"], meta["purpose"]) == (24, 4, 1, "c2")
    log = read_jsonl(os.path.join(c2.run_dir("grpo", start), "prompts_rank0.jsonl"))
    assert [x["ids"] for x in log] == [[r["id"] for r in train[k * 12:(k + 1) * 12]] for k in (0, 1)]
    assert all(len(x["rewards"]) == 96 for x in log)  # 12 prompts x 8 rollouts in one process, as in Experiment 0
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    monkeypatch.setattr(c2, "EVAL_STEPS", (0, 2))
    gate, rows = read_json(mod["GATE_FILE"]), real_rows()
    adapters = {}
    for m in c2.METHODS:
        checks, info = g["verify_run"]((m, start), rows, gate, {"sha256": sha})
        bad = [c for c in checks if not c["ok"] and c["check"] != "clean tree"]
        assert not bad, bad
        adapters[c2.run_name(m, start)] = {"adapters": info["adapters"]}
    assert set(adapters[c2.run_name("sft", start)]["adapters"]) == {"0", "2"}

    # evaluate.py with the checkpoint filter and the new task, written to the mirror under results/C2
    ev = runpy.run_path(os.path.join(ROOT, "scripts", "evaluate.py"))
    monkeypatch.setattr(c2, "ENDPOINTS", (0, 2))
    for m in c2.METHODS:
        _run(ev, monkeypatch, "evaluate.py", "--difficulty", "L3", "--run-dir", c2.run_dir(m, start), "--steps",
             *map(str, g["part_steps"]("endpoints", m)), "--tasks", *mod["ENDPOINT_TASKS"], "--conflict-samples", "2",
             "--batch-prompts", "64", "--device", DEV)
        assert g["evaluated"]((m, start), "endpoints", {"runs": adapters})
    keep = c2.clean_ids(read_jsonl(os.path.join("data", "L3", "conflict_eval.jsonl")))
    assert len(keep) == c2.N_CLEAN
    row = g["summarise"](("sft", start), "A", keep, (0, 2))
    assert 0 < row["share_0"] < 1 and row["path"][0]["greedy_entropy"] > 0 and abs(row["rise"]) < 0.5
    with pytest.raises(SystemExit):
        _run(ev, monkeypatch, "evaluate.py", "--difficulty", "L3", "--run-dir", c2.run_dir("sft", start), "--steps", "50",
             "--tasks", "agree", "--device", DEV)

    # the greedy entropy is the entropy of the model's own next-token distribution along its greedy answer
    hosts = HostPool(device="cpu", dtype=torch.float32, tokenizer_id=TINY, keep=1)
    agree = read_jsonl(os.path.join("data", "L3", "agree_eval.jsonl"))[:5]
    with hosts.activate(TINY) as model:
        s, rec = task_greedy_entropy(model, hosts.tokenizer, agree, device="cpu", batch_prompts=2)
        ids = hosts.tokenizer.apply_chat_template(agree[3]["prompt"], add_generation_prompt=True, return_tensors="pt",
                                                  return_dict=True)["input_ids"]
        total, n = 0.0, 0
        with torch.inference_mode():
            for _ in range(rec[3]["ntok"]):
                lp = torch.log_softmax(model(ids).logits[0, -1].float(), -1)
                total, n = total - float((lp.exp() * lp).sum()), n + 1
                ids = torch.cat([ids, lp.argmax().view(1, 1)], 1)
    assert s["n"] == 5 and rec[3]["entropy"] == pytest.approx(total / n, abs=1e-3)
    _run(mod, monkeypatch, "c2.py", "status")
    assert "trained:         GRPO 1 and SFT 1 of 30 each" in capsys.readouterr().out
