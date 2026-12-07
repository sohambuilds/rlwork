"""Distance travelled by a LoRA adapter between two checkpoints.

The A/B factors of LoRA have a gauge freedom (B A = (B G)(G^-1 A)), so raw parameter distance is not
meaningful on its own. The primary measure is the Frobenius norm of the change in the *effective*
weight update, summed over modules:

    D(t) = sqrt( sum_modules || s_t B_t A_t - s_0 B_0 A_0 ||_F^2 ),   s = lora_alpha / r

computed without materialising out x in matrices:  ||U V||_F^2 = tr((U^T U)(V V^T)).

Numerics: checkpoints 10 GRPO steps apart differ by a tiny amount relative to ||B A||, so the naive
factorisation U = [B_t, -B_0], V = [A_t; A_0] cancels catastrophically. With equal scales we use
    B_t A_t - B_0 A_0 = (B_t - B_0) A_t + B_0 (A_t - A_0),   U = [dB, B_0], V = [A_t; dA]
in which every term of the trace is already second order in the change.
"""

import json
import math
import os

import torch
from safetensors.torch import load_file


def _scale(cfg: dict) -> float:
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    return alpha / (math.sqrt(r) if cfg.get("use_rslora") else r)


def load_lora(path: str) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    with open(os.path.join(path, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise NotImplementedError("per-module rank/alpha patterns are not supported")
    tensors = load_file(os.path.join(path, "adapter_model.safetensors"))
    pairs = {}
    for key, a in tensors.items():
        if key.endswith(".lora_A.weight"):
            prefix = key[: -len(".lora_A.weight")]
            b = tensors[prefix + ".lora_B.weight"]
            pairs[prefix] = (a.double(), b.double())
    if not pairs:
        raise ValueError(f"no LoRA A/B pairs found in {path}")
    return pairs, _scale(cfg)


def delta_sq_norm(a1, b1, s1, a0=None, b0=None, s0=None) -> float:
    """|| s1 b1 a1 - s0 b0 a0 ||_F^2 (second term omitted when a0 is None)."""
    if a0 is None:
        u, v = s1 * b1, a1
    elif s1 == s0:
        u = torch.cat([s1 * (b1 - b0), s1 * b0], dim=1)
        v = torch.cat([a1, a1 - a0], dim=0)
    else:
        u = torch.cat([s1 * b1, -s0 * b0], dim=1)
        v = torch.cat([a1, a0], dim=0)
    return max(float(torch.trace((u.T @ u) @ (v @ v.T))), 0.0)


def displacement(path_t: str, path_0: str | None) -> dict:
    """Effective-weight and raw-parameter distance of adapter path_t from path_0 (None = base model)."""
    lora_t, s_t = load_lora(path_t)
    if path_0 is None:
        total = sum(delta_sq_norm(a, b, s_t) for a, b in lora_t.values())
        return {"effective_fro": math.sqrt(total), "param_l2": None, "n_modules": len(lora_t)}

    lora_0, s_0 = load_lora(path_0)
    if set(lora_t) != set(lora_0):
        raise ValueError("adapters target different modules")
    eff = 0.0
    raw = 0.0
    for name, (a1, b1) in lora_t.items():
        a0, b0 = lora_0[name]
        eff += delta_sq_norm(a1, b1, s_t, a0, b0, s_0)
        raw += float(((a1 - a0) ** 2).sum() + ((b1 - b0) ** 2).sum())
    return {"effective_fro": math.sqrt(eff), "param_l2": math.sqrt(raw), "n_modules": len(lora_t)}
