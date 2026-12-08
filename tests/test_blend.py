"""Exact weight-space blends: the saved adapter must equal w Delta_A + (1-w) Delta_B, as PEFT applies it."""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from rl_strategy.blend import blend, blend_name, build_all, check_compatible, relative_error

KEYS = ["base_model.model.model.layers.0.self_attn.q_proj", "base_model.model.model.layers.0.mlp.up_proj"]
CFG = {"r": 4, "lora_alpha": 8, "use_rslora": False, "use_dora": False, "bias": "none", "task_type": "CAUSAL_LM",
       "target_modules": ["up_proj", "q_proj"], "base_model_name_or_path": "tiny", "peft_type": "LORA"}


def write_adapter(path, tensors, cfg=CFG):
    os.makedirs(path)
    save_file({k: v.float().contiguous() for k, v in tensors.items()}, os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(cfg, f)


def random_adapter(seed):
    g = torch.Generator().manual_seed(seed)
    t = {}
    for k in KEYS:
        t[f"{k}.lora_A.weight"] = torch.randn(4, 16, generator=g)
        t[f"{k}.lora_B.weight"] = torch.randn(12, 4, generator=g)
    return t


def dense(t, key, scale):
    return scale * t[f"{key}.lora_B.weight"].double() @ t[f"{key}.lora_A.weight"].double()


def read(path):
    from safetensors.torch import load_file

    with open(os.path.join(path, "adapter_config.json")) as f:
        cfg = json.load(f)
    return load_file(os.path.join(path, "adapter_model.safetensors")), cfg["lora_alpha"] / cfg["r"]


@pytest.fixture
def sources(tmp_path):
    ta, tb = random_adapter(1), random_adapter(2)
    write_adapter(str(tmp_path / "A"), ta)
    write_adapter(str(tmp_path / "B"), tb)
    return str(tmp_path / "A"), str(tmp_path / "B"), ta, tb


@pytest.mark.parametrize("percent", [50, 55, 70, 90, 100])
def test_blend_is_the_exact_weighted_sum(tmp_path, sources, percent):
    pa, pb, ta, tb = sources
    out = str(tmp_path / "w")
    meta = blend(pa, pb, percent, out)
    tw, scale = read(out)
    assert meta["r"] == 8 and scale == 2.0  # rank adds up, scale alpha/r is unchanged
    w = percent / 100
    for k in KEYS:
        want = w * dense(ta, k, 2.0) + (1 - w) * dense(tb, k, 2.0)
        torch.testing.assert_close(dense(tw, k, scale), want, rtol=1e-6, atol=1e-6)
    assert relative_error(out, pa, pb, percent) < 1e-6


def test_mirror_keeps_the_common_part_and_scales_the_difference(tmp_path, sources):
    pa, pb, ta, tb = sources
    blend(pa, pb, 70, str(tmp_path / "Aw70"))
    blend(pa, pb, 30, str(tmp_path / "Bw70"))
    blend(pa, pb, 50, str(tmp_path / "Cw50"))
    (t_a, s), (t_b, _), (t_c, _) = (read(str(tmp_path / n)) for n in ("Aw70", "Bw70", "Cw50"))
    for k in KEYS:
        da, db = dense(ta, k, 2.0), dense(tb, k, 2.0)
        common, diff = (da + db) / 2, (da - db) / 2
        torch.testing.assert_close(dense(t_a, k, s), common + 0.4 * diff, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(dense(t_b, k, s), common - 0.4 * diff, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(dense(t_c, k, s), common, rtol=1e-6, atol=1e-6)


def test_factor_interpolation_would_not_be_exact(sources):
    """The reason for concatenating: (w B_A + (1-w) B_B)(w A_A + (1-w) A_B) has cross terms."""
    _, _, ta, tb = sources
    k = KEYS[0]
    a = 0.7 * ta[f"{k}.lora_A.weight"].double() + 0.3 * tb[f"{k}.lora_A.weight"].double()
    b = 0.7 * ta[f"{k}.lora_B.weight"].double() + 0.3 * tb[f"{k}.lora_B.weight"].double()
    want = 0.7 * dense(ta, k, 2.0) + 0.3 * dense(tb, k, 2.0)
    assert not torch.allclose(2.0 * b @ a, want, rtol=1e-2)


def test_incompatible_adapters_are_refused():
    check_compatible(CFG, dict(CFG, target_modules=["q_proj", "up_proj"]))  # order does not matter
    with pytest.raises(ValueError, match="lora_alpha"):
        check_compatible(CFG, dict(CFG, lora_alpha=16))
    with pytest.raises(ValueError, match="DoRA"):
        check_compatible(CFG, dict(CFG, use_dora=True))
    with pytest.raises(ValueError, match="pattern"):
        check_compatible(CFG, dict(CFG, rank_pattern={"q_proj": 8}))


def test_build_all_writes_mirrored_pairs_and_index(tmp_path, sources, monkeypatch):
    pa, pb, _, _ = sources
    monkeypatch.chdir(tmp_path)
    index = build_all("L3", pa, pb, (55, 70), mixture=70)
    names = [m["name"] for m in index["models"]]
    assert names == ["Cw50", "Aw55", "Bw55", "Aw70", "Bw70"]
    by = {m["name"]: m for m in index["models"]}
    assert by["Bw70"]["percent_A_source"] == 30 and by["Aw70"]["w"] == by["Bw70"]["w"] == 0.7
    assert all(m["relative_error"] < 1e-6 for m in index["models"])
    assert os.path.exists(os.path.join("runs", "L3", "blend", "index.json"))
    assert blend_name("B", 50) == "Cw50"
    with pytest.raises(ValueError):
        build_all("L3", pa, pb, (40,))


def test_peft_applies_the_blend_exactly(tmp_path):
    """Load the blended rank-2r adapter with PEFT on a tiny local Qwen3 and compare merged weights."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    base = AutoModelForCausalLM.from_config(cfg)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}

    def fresh():
        m = AutoModelForCausalLM.from_config(cfg)
        m.load_state_dict(base_state)
        return m

    lora = LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", lora_dropout=0.0)
    for name, seed in (("A", 1), ("B", 2)):
        torch.manual_seed(seed)
        pm = get_peft_model(fresh(), lora)
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if "lora_B" in n:
                    p.normal_()
        pm.save_pretrained(str(tmp_path / name))

    def merged(path):
        return PeftModel.from_pretrained(fresh(), path).merge_and_unload().state_dict()

    blend(str(tmp_path / "A"), str(tmp_path / "B"), 70, str(tmp_path / "Aw70"))
    wa, wb, wm = merged(str(tmp_path / "A")), merged(str(tmp_path / "B")), merged(str(tmp_path / "Aw70"))
    n_changed = 0
    for k, w0 in base_state.items():
        want = 0.7 * (wa[k] - w0) + 0.3 * (wb[k] - w0)
        torch.testing.assert_close(wm[k] - w0, want, rtol=1e-4, atol=1e-5)
        n_changed += bool(want.abs().max() > 0)
    assert n_changed >= 7  # q, k, v, o, gate, up, down
