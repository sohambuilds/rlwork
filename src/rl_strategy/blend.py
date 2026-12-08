"""Exact weight-space interpolation between the selected A and B warm-start adapters.

With Delta = s B A per module (s = lora_alpha / r):

    Delta_C = (Delta_A + Delta_B) / 2              common to both starts
    Delta_S = (Delta_A - Delta_B) / 2              where they differ
    A_w = w Delta_A + (1 - w) Delta_B = Delta_C + (2w - 1) Delta_S
    B_w = (1 - w) Delta_A + w Delta_B = Delta_C - (2w - 1) Delta_S      (the exact mirror)

so the common part stays at full strength and only the difference is attenuated. w = 0.50 is C alone.

The combination is exact. The factors are concatenated (PEFT's `cat` construction, written out on the saved
files so no model is needed):

    B_w = [w B_A, (1 - w) B_B],   A_w = [A_A; A_B],   rank r_A + r_B,

with lora_alpha set so that s is unchanged. Interpolating the factors themselves,
(w B_A + (1-w) B_B)(w A_A + (1-w) A_B), would add cross terms; that is why PEFT documents its `linear`
combination as an approximation.
"""

import json
import math
import os

import torch
from safetensors.torch import load_file, save_file

from .adapters import _scale, delta_sq_norm, load_lora
from .provenance import now_iso, read_json, sha256_file, write_json

BLEND_ROOT = "blend"  # runs/<d>/blend/
INDEX = "index.json"
MIDPOINT = 50

# Must match between the two sources for the concatenation to be an exact sum.
COMPAT_KEYS = ("r", "lora_alpha", "use_rslora", "use_dora", "bias", "fan_in_fan_out", "task_type",
               "base_model_name_or_path", "modules_to_save", "lora_bias", "layers_to_transform",
               "layers_pattern")


def blend_dir(difficulty: str) -> str:
    return os.path.join("runs", difficulty, BLEND_ROOT)


def blend_name(side: str, percent: int) -> str:
    """Cw50 for the midpoint; Aw70 = 0.70 A + 0.30 B; Bw70 = 0.30 A + 0.70 B."""
    return f"Cw{MIDPOINT}" if percent == MIDPOINT else f"{side}w{percent}"


def read_config(path: str) -> dict:
    with open(os.path.join(path, "adapter_config.json"), encoding="utf-8") as f:
        return json.load(f)


def _norm(value):
    return sorted(value) if isinstance(value, (list, tuple, set)) else value


def check_compatible(cfg_a: dict, cfg_b: dict) -> None:
    for cfg in (cfg_a, cfg_b):
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError("per-module rank/alpha patterns are not supported")
        if cfg.get("use_dora"):
            raise ValueError("DoRA adapters are not a plain additive update; cannot blend exactly")
    diff = [k for k in (*COMPAT_KEYS, "target_modules") if _norm(cfg_a.get(k)) != _norm(cfg_b.get(k))]
    if diff:
        raise ValueError(f"adapters differ in {diff}; cannot blend exactly")


def blend(path_a: str, path_b: str, percent_a: int, out_dir: str) -> dict:
    """Write the adapter for (percent_a/100) Delta_A + (1 - percent_a/100) Delta_B to out_dir."""
    if not 0 <= percent_a <= 100:
        raise ValueError(f"percent_a={percent_a} outside [0, 100]")
    cfg_a, cfg_b = read_config(path_a), read_config(path_b)
    check_compatible(cfg_a, cfg_b)
    ta = load_file(os.path.join(path_a, "adapter_model.safetensors"))
    tb = load_file(os.path.join(path_b, "adapter_model.safetensors"))
    if set(ta) != set(tb):
        raise ValueError("adapters have different tensors")
    other = [k for k in ta if not k.endswith((".lora_A.weight", ".lora_B.weight"))]
    if other:
        raise ValueError(f"adapters carry non-LoRA tensors {other[:3]}; cannot blend exactly")

    wa, wb = percent_a / 100, (100 - percent_a) / 100
    out = {}
    for key in sorted(ta):
        a, b = ta[key].double(), tb[key].double()
        if key.endswith(".lora_A.weight"):
            out[key] = torch.cat([a, b], dim=0).float().contiguous()
        else:
            out[key] = torch.cat([wa * a, wb * b], dim=1).float().contiguous()

    scale = _scale(cfg_a)
    r = cfg_a["r"] + cfg_b["r"]
    alpha = scale * (math.sqrt(r) if cfg_a.get("use_rslora") else r)
    cfg = {**cfg_a, "r": r, "lora_alpha": int(alpha) if float(alpha).is_integer() else alpha}

    os.makedirs(out_dir, exist_ok=True)
    save_file(out, os.path.join(out_dir, "adapter_model.safetensors"), metadata={"format": "pt"})
    write_json(os.path.join(out_dir, "adapter_config.json"), cfg)
    meta = {
        "construction": "exact: B = [w B_A, (1-w) B_B], A = [A_A; A_B], scale unchanged",
        "w_A_source": wa, "w_B_source": wb, "percent_A_source": percent_a,
        "sources": {"A": {"path": path_a, "sha256": sha256_file(os.path.join(path_a, "adapter_model.safetensors"))},
                    "B": {"path": path_b, "sha256": sha256_file(os.path.join(path_b, "adapter_model.safetensors"))}},
        "r": r, "lora_alpha": cfg["lora_alpha"], "scale": scale, "created": now_iso(),
    }
    write_json(os.path.join(out_dir, "blend_meta.json"), meta)
    return meta


def relative_error(out_dir: str, path_a: str, path_b: str, percent_a: int) -> float:
    """|| Delta_blend - (w Delta_A + (1-w) Delta_B) ||_F / || Delta_blend ||_F over all modules, read back
    from the saved files (checks the factors AND the scale PEFT will apply). ~1e-7 (float32 storage)."""
    blended, s_w = load_lora(out_dir)
    lora_a, s_a = load_lora(path_a)
    lora_b, s_b = load_lora(path_b)
    wa, wb = percent_a / 100, (100 - percent_a) / 100
    resid = total = 0.0
    for name, (a_w, b_w) in blended.items():
        a_a, b_a = lora_a[name]
        a_b, b_b = lora_b[name]
        u = torch.cat([s_w * b_w, -wa * s_a * b_a, -wb * s_b * b_b], dim=1)
        v = torch.cat([a_w, a_a, a_b], dim=0)
        resid += max(float(torch.trace((u.T @ u) @ (v @ v.T))), 0.0)
        total += delta_sq_norm(a_w, b_w, s_w)
    return math.sqrt(resid / total) if total else 0.0


def build_all(difficulty: str, path_a: str, path_b: str, percents, mixture=None) -> dict:
    """Midpoint C plus A_w / B_w for every percent > 50. Writes runs/<d>/blend/<name>/ and index.json."""
    root = blend_dir(difficulty)
    models = [{"name": blend_name("C", MIDPOINT), "w": 0.5, "percent_A_source": MIDPOINT}]
    for p in sorted(percents):
        if not MIDPOINT < p < 100:
            raise ValueError(f"blend percent {p} must be in (50, 100)")
        models.append({"name": blend_name("A", p), "w": p / 100, "percent_A_source": p})
        models.append({"name": blend_name("B", p), "w": p / 100, "percent_A_source": 100 - p})
    for m in models:
        m["path"] = os.path.join(root, m["name"]).replace(os.sep, "/")
        m["r"] = blend(path_a, path_b, m["percent_A_source"], m["path"])["r"]
        m["sha256"] = sha256_file(os.path.join(m["path"], "adapter_model.safetensors"))
        m["relative_error"] = relative_error(m["path"], path_a, path_b, m["percent_A_source"])
    index = {
        "difficulty": difficulty, "created": now_iso(), "mixture": mixture,
        "sources": {"A": {"path": path_a, "sha256": sha256_file(os.path.join(path_a, "adapter_model.safetensors"))},
                    "B": {"path": path_b, "sha256": sha256_file(os.path.join(path_b, "adapter_model.safetensors"))}},
        "models": models,
    }
    write_json(os.path.join(root, INDEX), index)
    return index


def load_index(difficulty: str) -> dict:
    path = os.path.join(blend_dir(difficulty), INDEX)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run interpolate.py build first")
    return read_json(path)
