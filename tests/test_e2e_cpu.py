"""End-to-end CPU smoke test with a tiny random Qwen3 model.

Exercises every TRL 1.19 / PEFT 0.22 / transformers 5.26 code path the server will hit (SFT warm start,
boundary screening of a pool chunk under two adapters, GRPO and the agree-only SFT control on the filtered
set, adapter swapping, sampling, teacher forcing, displacement) without the 4B model or a GPU.
Numbers are meaningless; only the plumbing is tested.
"""

import json
import os

import pytest
import torch

from rl_strategy import config
from rl_strategy.adapters import displacement
from rl_strategy.data import (
    CONTROL_FILE,
    FILTERED_FILE,
    build_experiment,
    interleave_orders,
    verify_filtered_files,
    write_experiment,
    write_filtered,
)
from rl_strategy.evaluation import (
    SEED_TRAIN_REWARD,
    ModelHost,
    effective_sampling,
    sampling_params,
    task_agree,
    task_conflict,
    task_logprob,
    task_reward,
    truncation_in,
)
from rl_strategy.screening import expected_header, screen_chunk, start_identity

pytestmark = [pytest.mark.network, pytest.mark.slow]

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def test_pipeline_runs_end_to_end_on_cpu(tmp_path, monkeypatch):
    from rl_strategy.training import train_grpo, train_sft_control, train_warm_sft

    monkeypatch.chdir(tmp_path)
    exp = build_experiment("L3", n_pool=config.N_RL_TRAIN)
    write_experiment(exp, "data")
    d = os.path.join("data", "L3")

    warm = train_warm_sft(os.path.join(d, "sft_warm_A70.jsonl"), os.path.join("runs", "sft", "A70"),
                          model_id=TINY, max_steps=2, cpu=True)
    warm_b = train_warm_sft(os.path.join(d, "sft_warm_B70.jsonl"), os.path.join("runs", "sft", "B70"),
                            model_id=TINY, max_steps=2, cpu=True)
    assert os.path.exists(os.path.join(warm, "adapter_model.safetensors"))
    meta = json.load(open(os.path.join("runs", "sft", "A70", "run_meta.json")))
    assert meta["kind"] == "sft_warm" and meta["dataset_sha256"]

    host = ModelHost(TINY, device="cpu", dtype=torch.float32)
    tok = host.tokenizer

    # Screening of a few pool prompts under both starts (cheap stage, then strict on any survivors).
    starts = start_identity({"A_START": warm, "B_START": warm_b})
    rows = exp.rl_pool[:6]
    header = expected_header(0, rows, starts, sampling_params())
    payload = screen_chunk(host, 0, rows, starts, header, device="cpu", batch_prompts=3)
    assert payload["ids"] == [r["id"] for r in rows]
    for side in ("A", "B"):
        assert len(payload["results"]["cheap"][side]["correct"]) == 6
        assert len(payload["results"]["strict"][side]["correct"]) == len(payload["survivors"])
    json.dumps(payload)  # must be serialisable as written by screen.py

    # The tiny random model solves nothing, so the plumbing uses a stand-in filtered set of the right shape.
    kl = [r for r in exp.rl_pool if r["order"] == "KL"][: config.N_RL_TRAIN // 2]
    lk = [r for r in exp.rl_pool if r["order"] == "LK"][: config.N_RL_TRAIN // 2]
    write_filtered("L3", interleave_orders(kl, lk), "data")
    assert len(verify_filtered_files("L3", "data")) == 3

    grpo = train_grpo(warm, os.path.join(d, FILTERED_FILE), os.path.join("runs", "grpo_A"),
                      model_id=TINY, max_steps=2, cpu=True, require_full_world=False)
    assert os.path.exists(os.path.join(grpo, "adapter_model.safetensors"))
    assert json.load(open(os.path.join("runs", "grpo_A", "run_meta.json")))["start_adapter"] == warm

    ctl = train_sft_control(warm, os.path.join(d, CONTROL_FILE), os.path.join("runs", "sftctl_A"),
                            model_id=TINY, max_steps=2, cpu=True)
    assert os.path.exists(os.path.join(ctl, "adapter_model.safetensors"))

    # The SFT control has a real gradient, so its adapter must move. (GRPO with a tiny random model gets
    # zero reward and only truncated completions, which are masked, so its update is legitimately zero;
    # learning signal is checked on the server through frac_reward_zero_std / grad_norm.)
    moved = displacement(ctl, warm)
    assert moved["effective_fro"] > 1e-6 and moved["n_modules"] > 0
    assert displacement(warm, warm)["effective_fro"] == 0.0

    # Exact blends of the two warm starts load and swap like any adapter (rank 2r); w = 1 reproduces A.
    from rl_strategy.blend import blend

    blend70 = os.path.join("runs", "blend", "Aw70")
    blend100 = os.path.join("runs", "blend", "A100")
    blend(warm, warm_b, 70, blend70)
    blend(warm, warm_b, 100, blend100)

    conflict, agree, train = exp.conflict_eval[:6], exp.agree_eval[:6], kl[:2] + lk[:2]
    summaries = {}
    for name, path in (("base", None), ("warm", warm), ("grpo", grpo), ("base_again", None), ("ctl", ctl),
                       ("blend70", blend70), ("blend100", blend100)):
        with host.activate(path) as model:
            c, crec = task_conflict(model, tok, conflict, n=2, device="cpu", batch_prompts=4)
            a, _ = task_agree(model, tok, agree, n=2, device="cpu", batch_prompts=4)
            lp, _ = task_logprob(model, tok, conflict, agree, device="cpu", batch_size=4)
            rw, _ = task_reward(model, tok, train, n=16, device="cpu", batch_prompts=2, label="train",
                                seed=SEED_TRAIN_REWARD)
            eff = effective_sampling(model, tok)
        assert c["n"] == 12 and len(crec) == 12
        assert 0.0 <= a["format_parse_rate"] <= 1.0
        assert lp["conflict"]["n"] == 6 and lp["conflict"]["equal_length_fraction"] == 1.0
        assert rw["n_groups"] == 4 and rw["group_size"] == 16 and set(rw["zero_std_by_group_size"]) == {"4", "8", "16"}
        assert truncation_in(eff) == [] and eff["temperature"] == config.TEMPERATURE
        summaries[name] = lp["conflict"]["mean_margin_total"]

    # Disabling adapters must give back exactly the base model.
    assert summaries["base"] == pytest.approx(summaries["base_again"], abs=1e-5)
    assert summaries["blend100"] == pytest.approx(summaries["warm"], abs=1e-4)
