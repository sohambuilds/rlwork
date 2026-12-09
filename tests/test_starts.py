"""Merged starts and the shared fresh LoRA, on a tiny local Qwen3 (no network): the merge is exact up to one rounding
to the weight dtype, the saved model reloads bit for bit, both starts load byte-identical fresh LoRA, and nothing
downstream accepts ungated or changed starts."""

import json
import os

import pytest
import torch
from safetensors.torch import load_file

from rl_strategy import config
from rl_strategy.starts import (
    START_META,
    add_deltas,
    build_starts,
    hash_weights,
    identity,
    identity_matches,
    is_full_model,
    load_rl_starts,
    make_lora_init,
    merge_adapter,
    record_gate,
    verify_lora_init,
)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A saved tiny Qwen3 base (bf16) and two random LoRA adapters trained 'on' it."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen3Config

    root = tmp_path_factory.mktemp("tiny")
    base_dir = str(root / "base")
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).save_pretrained(base_dir)
    adapters = {}
    for name, seed in (("A", 1), ("B", 2)):
        torch.manual_seed(seed)
        pm = get_peft_model(AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32),
                            LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", lora_dropout=0.0))
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if "lora_B" in n:
                    p.normal_(std=0.02)
        adapters[name] = str(root / f"adapter_{name}")
        pm.save_pretrained(adapters[name])
    return base_dir, adapters


def _load(path, dtype):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, use_kernels=False)


def test_float32_merge_equals_peft_merge(tiny, tmp_path):
    from peft import PeftModel

    base_dir, adapters = tiny
    merged, stats = merge_adapter(adapters["A"], str(tmp_path / "m"), base_id=base_dir, dtype=torch.float32)
    want = PeftModel.from_pretrained(_load(base_dir, torch.float32), adapters["A"]).merge_and_unload().state_dict()
    for k, v in merged.state_dict().items():
        torch.testing.assert_close(v, want[k], rtol=1e-5, atol=1e-6)
    assert stats["modules"] == 7 and stats["relative_error"] < 1e-6
    assert is_full_model(str(tmp_path / "m")) and not is_full_model(adapters["A"])


def test_bf16_merge_rounds_the_exact_sum_once(tiny, tmp_path):
    from rl_strategy.adapters import load_lora

    base_dir, adapters = tiny
    merged, stats = merge_adapter(adapters["A"], str(tmp_path / "m"), base_id=base_dir)
    base = _load(base_dir, torch.bfloat16)
    lora, scale = load_lora(adapters["A"])
    for name, (a, b) in lora.items():
        module = name[len("base_model.model."):]
        w0 = base.get_submodule(module).weight.double()
        want = (w0 + scale * (b @ a)).float().to(torch.bfloat16)
        assert torch.equal(merged.get_submodule(module).weight, want)
    # rounding to bf16 is not free: the stats say how much of the update the weights actually carry
    assert 0 < stats["relative_error"] < 1 and 0 <= stats["update_lost_fraction"] < 1
    assert stats["worst_module_relative_error"] >= stats["relative_error"] * (1 - 1e-9)  # max >= weighted mean
    assert merged.dtype == torch.bfloat16 and _load(str(tmp_path / "m"), torch.bfloat16).dtype == torch.bfloat16


def test_merge_refuses_an_adapter_from_another_base(tiny, tmp_path):
    _, adapters = tiny
    with pytest.raises(ValueError, match="trained on"):
        merge_adapter(adapters["A"], str(tmp_path / "m"), base_id=config.MODEL_ID)


def test_lost_updates_are_counted():
    class Lin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), 256.0, dtype=torch.bfloat16))

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = Lin()

    m = M()
    a = torch.eye(2, dtype=torch.float64)
    b = torch.tensor([[1e-3, 0.0], [0.0, 4.0]], dtype=torch.float64)  # 256 + 1e-3 rounds back to 256 in bf16
    stats = add_deltas(m, {"base_model.model.lin": (a, b)}, 1.0)
    assert stats["update_lost_fraction"] == 0.5
    assert m.lin.weight[1, 1].item() == 260.0 and m.lin.weight[0, 0].item() == 256.0


def test_build_starts_gate_and_identical_fresh_lora(tiny, tmp_path, monkeypatch):
    from peft import PeftModel

    from rl_strategy.provenance import sha256_file

    base_dir, adapters = tiny
    monkeypatch.chdir(tmp_path)
    sides = {s: {"name": f"{s}w70", "path": adapters[s], "results": f"results/L3/blend/{s}w70.json",
                 "sha256": sha256_file(os.path.join(adapters[s], "adapter_model.safetensors"))} for s in "AB"}
    rl = build_starts("L3", "blend", sides, 0.7, base_id=base_dir, log=lambda *_: None)
    assert rl["gate"] is None and rl["question"].startswith("amplification")
    for s in "AB":
        meta = json.load(open(os.path.join(rl[s]["model"], START_META)))
        assert meta["reload_identical"] and meta["weights_sha256"] == rl[s]["weights_sha256"]
        assert hash_weights(rl[s]["model"])[1] == rl[s]["weights_sha256"]
    assert rl["A"]["weights_sha256"] != rl["B"]["weights_sha256"]

    init = load_file(os.path.join(rl["lora_init"]["path"], "adapter_model.safetensors"))
    assert all(not t.any() for k, t in init.items() if "lora_B" in k)
    assert all(torch.equal(t, t.to(torch.bfloat16).float()) for k, t in init.items() if "lora_A" in k)

    # every run loads the same numbers onto either start, in float32 (CPU smoke) or bf16 (server)
    loaded = set()
    for s in "AB":
        for dtype in (torch.float32, torch.bfloat16):
            pm = PeftModel.from_pretrained(_load(rl[s]["model"], dtype), rl["lora_init"]["path"], is_trainable=True)
            loaded.add(verify_lora_init(pm, rl["lora_init"]["path"]))
    assert len(loaded) == 1
    with torch.no_grad():
        next(p for n, p in pm.named_parameters() if "lora_A" in n).add_(1e-3)
    with pytest.raises(RuntimeError, match="not the shared init"):
        verify_lora_init(pm, rl["lora_init"]["path"])

    # the init is a function of the seed only
    again = make_lora_init(_load(rl["B"]["model"], torch.float32), str(tmp_path / "init2"))
    assert again == rl["lora_init"]["sha256"]

    # nothing downstream takes ungated, failed or changed starts
    with pytest.raises(SystemExit, match="not gated"):
        load_rl_starts("L3")
    ident = {s: rl[s]["weights_sha256"] for s in "AB"}
    record_gate("L3", {"passed": False, "fails": ["S_A=0.9 outside"], "identity": ident})
    with pytest.raises(SystemExit, match="failed their gate"):
        load_rl_starts("L3")
    record_gate("L3", {"passed": True, "fails": [], "identity": {"A": "old", "B": ident["B"]}})
    with pytest.raises(SystemExit, match="other start weights"):
        load_rl_starts("L3")
    record_gate("L3", {"passed": True, "fails": [], "identity": ident})
    assert load_rl_starts("L3")["A"]["model"] == "runs/L3/starts/A"

    # evaluation identity: a merged start is a full model identified by its weights
    assert identity("runs/L3/starts/A", None) == {"base": "runs/L3/starts/A", "base_sha256": ident["A"],
                                                  "adapter": None, "adapter_sha256": None}


def test_identity_of_outputs_written_before_merged_starts():
    old = {"adapter": "runs/L3/sft/A70/final", "adapter_sha256": "s1"}  # no "base": evaluated on the hub model
    assert identity_matches(old, {"base": config.MODEL_ID, "base_sha256": None,
                                  "adapter": "runs/L3/sft/A70/final", "adapter_sha256": "s1"})
    assert not identity_matches(old, {"base": "runs/L3/starts/A", "base_sha256": "w",
                                      "adapter": "runs/L3/sft/A70/final", "adapter_sha256": "s1"})


def test_training_refuses_to_resume(tmp_path):
    from rl_strategy.training import _refuse_existing_checkpoints

    _refuse_existing_checkpoints(str(tmp_path / "new"))
    os.makedirs(tmp_path / "old" / "checkpoint-10")
    with pytest.raises(RuntimeError, match="never resume"):
        _refuse_existing_checkpoints(str(tmp_path / "old"))
