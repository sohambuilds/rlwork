import json
import math

import pytest
import torch
from safetensors.torch import save_file

from rl_strategy.adapters import delta_sq_norm, displacement


def dense_delta(a1, b1, s1, a0=None, b0=None, s0=None):
    d = s1 * b1 @ a1
    if a0 is not None:
        d = d - s0 * b0 @ a0
    return float((d**2).sum())


def test_low_rank_trick_matches_dense():
    g = torch.Generator().manual_seed(0)
    a1, b1 = torch.randn(4, 30, generator=g, dtype=torch.float64), torch.randn(20, 4, generator=g, dtype=torch.float64)
    a0, b0 = torch.randn(4, 30, generator=g, dtype=torch.float64), torch.randn(20, 4, generator=g, dtype=torch.float64)
    assert delta_sq_norm(a1, b1, 2.0, a0, b0, 2.0) == pytest.approx(dense_delta(a1, b1, 2.0, a0, b0, 2.0))
    assert delta_sq_norm(a1, b1, 2.0) == pytest.approx(dense_delta(a1, b1, 2.0))


def test_small_displacement_is_accurate():
    """A 10-step GRPO move is ~1e-6 relative to ||BA||; the naive factorisation would return noise."""
    g = torch.Generator().manual_seed(2)
    a0 = torch.randn(16, 2560, generator=g, dtype=torch.float64)
    b0 = torch.randn(4096, 16, generator=g, dtype=torch.float64)
    da = 1e-7 * torch.randn(16, 2560, generator=g, dtype=torch.float64)
    db = 1e-7 * torch.randn(4096, 16, generator=g, dtype=torch.float64)
    exact = dense_delta(a0 + da, b0 + db, 2.0, a0, b0, 2.0)
    assert delta_sq_norm(a0 + da, b0 + db, 2.0, a0, b0, 2.0) == pytest.approx(exact, rel=1e-6)
    assert delta_sq_norm(a0, b0, 2.0, a0, b0, 2.0) == 0.0


def write_adapter(path, tensors, r=4, alpha=8):
    path.mkdir(parents=True)
    save_file({k: v.float().contiguous() for k, v in tensors.items()}, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}))


def test_displacement_from_files(tmp_path):
    g = torch.Generator().manual_seed(1)
    keys = ["base_model.model.model.layers.0.self_attn.q_proj", "base_model.model.model.layers.0.mlp.up_proj"]
    t0, t1 = {}, {}
    for k in keys:
        for t in (t0, t1):
            t[f"{k}.lora_A.weight"] = torch.randn(4, 16, generator=g)
            t[f"{k}.lora_B.weight"] = torch.randn(12, 4, generator=g)
    write_adapter(tmp_path / "s0", t0)
    write_adapter(tmp_path / "s1", t1)

    expected = 0.0
    for k in keys:
        expected += dense_delta(t1[f"{k}.lora_A.weight"].double(), t1[f"{k}.lora_B.weight"].double(), 2.0,
                                t0[f"{k}.lora_A.weight"].double(), t0[f"{k}.lora_B.weight"].double(), 2.0)
    d = displacement(str(tmp_path / "s1"), str(tmp_path / "s0"))
    assert d["effective_fro"] == pytest.approx(math.sqrt(expected), rel=1e-5)
    assert d["n_modules"] == 2
    assert displacement(str(tmp_path / "s0"), str(tmp_path / "s0"))["effective_fro"] == pytest.approx(0.0, abs=1e-6)
