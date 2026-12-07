"""End-to-end CPU smoke test with a tiny random Qwen3 model.

Exercises every TRL 1.19 / PEFT 0.22 / transformers 5.26 code path the server will hit (SFT warm start,
GRPO from that adapter, agree-only SFT control, adapter swapping, sampling, teacher forcing, displacement)
without the 4B model or a GPU. Numbers are meaningless; only the plumbing is tested.
"""

import json
import os

import pytest
import torch

from rl_strategy.adapters import displacement
from rl_strategy.data import build_experiment, write_experiment
from rl_strategy.evaluation import ModelHost, task_agree, task_conflict, task_logprob, task_reward

pytestmark = [pytest.mark.network, pytest.mark.slow]

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def test_pipeline_runs_end_to_end_on_cpu(tmp_path, monkeypatch):
    from rl_strategy.training import train_grpo, train_sft_control, train_warm_sft

    monkeypatch.chdir(tmp_path)
    exp = build_experiment("easy")
    write_experiment(exp, "data")
    d = os.path.join("data", "easy")

    warm = train_warm_sft(os.path.join(d, "sft_warm_A70.jsonl"), os.path.join("runs", "sft", "A70"),
                          model_id=TINY, max_steps=2, cpu=True)
    assert os.path.exists(os.path.join(warm, "adapter_model.safetensors"))
    meta = json.load(open(os.path.join("runs", "sft", "A70", "run_meta.json")))
    assert meta["kind"] == "sft_warm" and meta["dataset_sha256"]

    grpo = train_grpo(warm, os.path.join(d, "rl_train.jsonl"), os.path.join("runs", "grpo_A"),
                      model_id=TINY, max_steps=2, cpu=True, require_full_world=False)
    assert os.path.exists(os.path.join(grpo, "adapter_model.safetensors"))
    assert json.load(open(os.path.join("runs", "grpo_A", "run_meta.json")))["start_adapter"] == warm

    ctl = train_sft_control(warm, os.path.join(d, "sft_control.jsonl"), os.path.join("runs", "sftctl_A"),
                            model_id=TINY, max_steps=2, cpu=True)
    assert os.path.exists(os.path.join(ctl, "adapter_model.safetensors"))

    # The SFT control has a real gradient, so its adapter must move. (GRPO with a tiny random model gets
    # zero reward and only truncated completions, which are masked, so its update is legitimately zero;
    # learning signal is checked on the server through frac_reward_zero_std / grad_norm.)
    moved = displacement(ctl, warm)
    assert moved["effective_fro"] > 1e-6 and moved["n_modules"] > 0
    assert displacement(warm, warm)["effective_fro"] == 0.0

    host = ModelHost(TINY, device="cpu", dtype=torch.float32)
    tok = host.tokenizer
    conflict, agree, calib = exp.conflict_eval[:6], exp.agree_eval[:6], exp.rl_train[:4]
    summaries = {}
    for name, path in (("base", None), ("warm", warm), ("grpo", grpo), ("base_again", None), ("ctl", ctl)):
        with host.activate(path) as model:
            c, crec = task_conflict(model, tok, conflict, n=2, device="cpu", batch_prompts=4)
            a, _ = task_agree(model, tok, agree, n=2, device="cpu", batch_prompts=4)
            lp, _ = task_logprob(model, tok, conflict, agree, device="cpu", batch_size=4)
            rw, _ = task_reward(model, tok, calib, n=8, device="cpu", batch_prompts=2, label="easy")
        assert c["n"] == 12 and len(crec) == 12
        assert 0.0 <= a["format_parse_rate"] <= 1.0
        assert lp["conflict"]["n"] == 6 and lp["conflict"]["equal_length_fraction"] == 1.0
        assert rw["n_groups"] == 4 and rw["group_size"] == 8
        summaries[name] = lp["conflict"]["mean_margin_total"]

    # Disabling adapters must give back exactly the base model.
    assert summaries["base"] == pytest.approx(summaries["base_again"], abs=1e-5)
