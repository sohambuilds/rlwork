"""End-to-end CPU smoke test with a tiny random Qwen3 model.

Exercises every TRL 1.19 / PEFT 0.22 / transformers 5.26 code path the server will hit (SFT warm start, merging
the starts into the base and creating the shared fresh LoRA, boundary screening of a pool chunk under both merged
starts, GRPO and the agree-only SFT control from the merged starts, base-model and adapter swapping, sampling,
teacher forcing, displacement) without the 4B model or a GPU.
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
    read_jsonl,
    verify_filtered_files,
    write_experiment,
    write_filtered,
)
from rl_strategy.evaluation import (
    SEED_TRAIN_REWARD,
    HostPool,
    effective_sampling,
    sampling_params,
    task_agree,
    task_conflict,
    task_distractor,
    task_drift,
    task_logprob,
    task_reward,
    truncation_in,
)
from rl_strategy.provenance import sha256_file
from rl_strategy.screening import expected_header, screen_chunk, start_identity
from rl_strategy.starts import adapter_base, build_starts, load_rl_starts, record_gate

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

    # Merge both warm starts into the base (the w = 1.00 path; a blend merges the same way) + the shared fresh LoRA.
    sides = {s: {"name": f"{s}70", "path": p, "sha256": sha256_file(os.path.join(p, "adapter_model.safetensors")),
                 "results": f"results/L3/sft_grid/{s}70.json"} for s, p in (("A", warm), ("B", warm_b))}
    rl = build_starts("L3", "grid", sides, 1.0, base_id=TINY, dtype=torch.float32, log=lambda *_: None)
    with pytest.raises(SystemExit, match="not gated"):
        load_rl_starts("L3")
    record_gate("L3", {"passed": True, "fails": [], "identity": {s: rl[s]["weights_sha256"] for s in "AB"}})
    rl = load_rl_starts("L3")
    init = rl["lora_init"]["path"]

    hosts = HostPool(device="cpu", dtype=torch.float32, tokenizer_id=TINY, keep=2)
    tok = hosts.tokenizer

    # Screening of a few pool prompts under both merged starts (cheap stage, then strict on any survivors).
    starts = start_identity(rl)
    rows = exp.rl_pool[:6]
    header = expected_header(0, rows, starts, sampling_params())
    payload = screen_chunk(hosts, 0, rows, starts, header, device="cpu", batch_prompts=3)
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

    expected = {"expected_init_sha256": rl["lora_init"]["sha256"]}
    grpo = train_grpo(rl["A"]["model"], init, os.path.join(d, FILTERED_FILE), os.path.join("runs", "grpo_A"),
                      tokenizer_id=TINY, max_steps=2, cpu=True, require_full_world=False,
                      expected_start_sha256=rl["A"]["weights_sha256"], **expected)
    assert os.path.exists(os.path.join(grpo, "adapter_model.safetensors"))
    meta_grpo = json.load(open(os.path.join("runs", "grpo_A", "run_meta.json")))
    assert meta_grpo["start_model"] == rl["A"]["model"] and meta_grpo["start_adapter"] == init
    assert meta_grpo["optimizer_state"] == "fresh" and adapter_base(grpo) == rl["A"]["model"]
    assert meta_grpo["purpose"] == "main" and meta_grpo["lr"] == config.GRPO_LR
    with pytest.raises(RuntimeError, match="never resume"):
        train_grpo(rl["A"]["model"], init, os.path.join(d, FILTERED_FILE), os.path.join("runs", "grpo_A"),
                   tokenizer_id=TINY, max_steps=2, cpu=True, require_full_world=False)

    filtered_ids = [r["id"] for r in read_jsonl(os.path.join(d, FILTERED_FILE))]
    ctl = train_sft_control(rl["B"]["model"], init, os.path.join(d, CONTROL_FILE), os.path.join("runs", "sftctl_B"),
                            row_ids=filtered_ids, tokenizer_id=TINY, max_steps=2, cpu=True,
                            expected_start_sha256=rl["B"]["weights_sha256"], **expected)
    assert os.path.exists(os.path.join(ctl, "adapter_model.safetensors"))
    meta_ctl = json.load(open(os.path.join("runs", "sftctl_B", "run_meta.json")))
    assert meta_ctl["purpose"] == "main" and meta_ctl["lr"] == config.CONTROL_LR
    # runs from A and from B trained byte-identical fresh LoRA
    assert meta_ctl["lora_init_loaded_sha256"] == meta_grpo["lora_init_loaded_sha256"]
    with pytest.raises(RuntimeError, match="not the start recorded"):
        train_sft_control(rl["B"]["model"], init, os.path.join(d, CONTROL_FILE), os.path.join("runs", "x"),
                          row_ids=filtered_ids, tokenizer_id=TINY, max_steps=2, cpu=True,
                          expected_start_sha256=rl["A"]["weights_sha256"])

    # SFT data-order seeds (README 10.8): the original order reproduces the control byte for byte, a permuted order is
    # what the batches actually saw and ends at another adapter, and the order only goes with its purpose.
    from rl_strategy import sft_seeds

    def seed_run(name, **kw):
        return train_sft_control(rl["B"]["model"], init, os.path.join(d, CONTROL_FILE), os.path.join("runs", name),
                                 row_ids=filtered_ids, tokenizer_id=TINY, max_steps=2, cpu=True,
                                 **{"purpose": sft_seeds.PURPOSE, **kw})

    def weights_sha(run_dir):
        return sha256_file(os.path.join(run_dir, "adapter_model.safetensors"))

    seed = sft_seeds.order_seed(1)
    order = sft_seeds.row_order([r["order"] for r in read_jsonl(os.path.join(d, FILTERED_FILE))], seed)
    assert weights_sha(seed_run("o0")) == weights_sha(ctl)
    assert weights_sha(seed_run("o1", row_order=order, order_seed=seed)) != weights_sha(ctl)
    logged = read_jsonl(os.path.join("runs", "o1", "prompts_rank0.jsonl"))
    k = config.PROMPTS_PER_STEP
    assert [x["ids"] for x in logged] == [[filtered_ids[i] for i in order[s * k:(s + 1) * k]] for s in (0, 1)]
    assert json.load(open(os.path.join("runs", "o1", "run_meta.json")))["order_seed"] == seed
    with pytest.raises(ValueError, match="sft_seed"):
        seed_run("o2", row_order=order, order_seed=seed, purpose="main")
    with pytest.raises(ValueError, match="permutation"):
        seed_run("o2", row_order=order[:-1], order_seed=seed)

    # What verify_runs.py checks: fresh state at train begin, the per-step prompt ids, the checkpoint schedule.
    # One CPU process: GRPO's generation batch is 8 x 4 completions = 4 prompts per step; the SFT control takes 12.
    per_step = {"grpo_A": 32 // config.NUM_GENERATIONS, "sftctl_B": config.PROMPTS_PER_STEP}
    for run, meta in (("grpo_A", meta_grpo), ("sftctl_B", meta_ctl)):
        begin = json.load(open(os.path.join("runs", run, "train_begin.json")))
        assert begin["global_step"] == 0 and begin["optimizer_state_entries"] == 0
        assert begin["scheduler_lr"] and all(x == pytest.approx(meta["lr"]) for x in begin["scheduler_lr"])
        assert begin["trainable_sha256"] == meta["lora_init_loaded_sha256"]
        assert meta["save_steps"] == [2] and os.path.isdir(os.path.join("runs", run, "checkpoint-2"))
        logged = read_jsonl(os.path.join("runs", run, "prompts_rank0.jsonl"))
        n = per_step[run]
        assert [{"step": x["step"], "ids": x["ids"]} for x in logged] \
            == [{"step": k, "ids": filtered_ids[(k - 1) * n:k * n]} for k in (1, 2)]
        if run == "grpo_A":  # every completion's (prompt id, reward): NUM_GENERATIONS per prompt
            for x in logged:
                assert len(x["rewards"]) == n * config.NUM_GENERATIONS
                assert {pid for pid, _ in x["rewards"]} == set(x["ids"])
        else:
            assert all("rewards" not in x for x in logged)

    # The SFT control has a real gradient, so its adapter must move. (GRPO with a tiny random model gets
    # zero reward and only truncated completions, which are masked, so its update is legitimately zero;
    # learning signal is checked on the server through frac_reward_zero_std / grad_norm.)
    moved = displacement(ctl, init)
    assert moved["effective_fro"] > 1e-6 and moved["n_modules"] > 0
    assert displacement(init, None)["effective_fro"] == 0.0  # the fresh LoRA adds nothing at step 0

    # Exact blends of the two warm starts load and swap like any adapter (rank 2r); w = 1 reproduces A.
    from rl_strategy.blend import blend

    blend70 = os.path.join("runs", "blend", "Aw70")
    blend100 = os.path.join("runs", "blend", "A100")
    blend(warm, warm_b, 70, blend70)
    blend(warm, warm_b, 100, blend100)

    conflict, agree, train = exp.conflict_eval[:6], exp.agree_eval[:6], kl[:2] + lk[:2]
    summaries = {}
    start_a, start_b = rl["A"]["model"], rl["B"]["model"]
    for name, base, path in (("base", TINY, None), ("warm", TINY, warm), ("start_A", start_a, None),
                             ("step0_A", start_a, init), ("grpo", start_a, grpo), ("base_again", TINY, None),
                             ("ctl", start_b, ctl), ("start_B", start_b, None), ("warm_B", TINY, warm_b),
                             ("blend70", TINY, blend70), ("blend100", TINY, blend100)):
        with hosts.activate(base, path) as model:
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
    # the merged start is the warm start (float32 here; on the server the bf16 merge is re-gated), and the fresh
    # LoRA leaves it exactly unchanged at step 0
    assert summaries["start_A"] == pytest.approx(summaries["warm"], abs=1e-4)
    assert summaries["start_B"] == pytest.approx(summaries["warm_B"], abs=1e-4)
    assert summaries["step0_A"] == summaries["start_A"]

    # strategy-blind drift from the start (LR calibration): exactly zero for the fresh LoRA, positive after training
    with hosts.activate(start_a, init) as model:
        d0, _ = task_drift(model, tok, agree, device="cpu", batch_size=4)
    with hosts.activate(start_b, ctl) as model:
        d1, rec = task_drift(model, tok, agree, device="cpu", batch_size=4)
    assert d0["n"] == 6 and d0["mean_kl"] == 0.0 and d0["mean_delta_logprob"] == 0.0
    assert d1["mean_kl"] > 0 and len(rec) == 6 and rec[0]["task"] == "drift"

    # margin decomposition (README section 9): re-scores KITE / LAMP exactly as the logprob task, plus random
    # same-length wrong answers of the same token count
    with hosts.activate(start_b, ctl) as model:
        dis, drec = task_distractor(model, tok, conflict, device="cpu", batch_size=4)
        lp, _ = task_logprob(model, tok, conflict, agree, device="cpu", batch_size=4)
    assert dis["n"] == 6 and dis["equal_length_fraction"] == 1.0 and len(drec) == 6
    assert len(drec[0]["lp_random"]) == config.DISTRACTOR_SAMPLES
    assert dis["mean_lp_kite"] - dis["mean_lp_lamp"] == pytest.approx(lp["conflict"]["mean_margin_total"], abs=1e-4)
    assert dis["mean_lp_random"] < 0
