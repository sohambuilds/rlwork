"""Merged RL start models and the shared fresh LoRA (README section 2c).

GRPO and the agree-only SFT controls do not continue training the warm-start (or rank-32 blended) adapters.
For each side:

    chosen adapter  ->  exact effective update s B A, in float64
                    ->  added to the base weights (stored in bf16, so upcasting them is exact), rounded to bf16 ONCE
                    ->  saved as a full model, reloaded and compared bit for bit
                    ->  re-evaluated and re-gated (choose.py merged): the saved bf16 checkpoint IS the start policy

Every run then loads the same fresh LoRA (runs/<d>/starts/lora_init: created once with LORA_INIT_SEED, lora_B = 0,
so step 0 is exactly the start model), checked byte-identical in memory before training, with fresh optimiser
state. A and B differ only in their frozen start weights.

results/<d>/rl_starts.json records both starts and the init and, once choose.py merged has run, their gate.
screen.py, evaluate.py --starts, train_grpo.py / train_sft.py --start, choose.py launch and write_manifest.py read it.
"""

import hashlib
import json
import math
import os
import re
import shutil

from . import config
from .provenance import now_iso, read_json, sha256_file, write_json

STARTS_ROOT = "starts"  # runs/<d>/starts/{A,B,lora_init}
INIT_NAME = "lora_init"
START_META = "start_meta.json"
RL_STARTS = "rl_starts.json"
PEFT_PREFIX = "base_model.model."
SIDES = ("A", "B")
QUESTIONS = {
    "blend": "amplification: does reward-equivalent RL amplify an intermediate, non-positional latent preference "
             "relative to matched SFT?",
    "grid": "preserve/entrench vs erode: does reward-equivalent RL preserve or entrench an already selected latent "
            "strategy, versus erode it, relative to matched SFT?",
}


def norm(path):
    return path.replace("\\", "/") if isinstance(path, str) else path


def starts_dir(difficulty: str) -> str:
    return os.path.join("runs", difficulty, STARTS_ROOT)


def rl_starts_path(difficulty: str) -> str:
    return os.path.join("results", difficulty, RL_STARTS)


# ----------------------------------------------------------------------------------------
# Identity of what was evaluated / trained from
# ----------------------------------------------------------------------------------------
def is_full_model(path) -> bool:
    return (isinstance(path, str) and os.path.exists(os.path.join(path, "config.json"))
            and not os.path.exists(os.path.join(path, "adapter_config.json")))


def hash_weights(model_dir: str) -> tuple[dict, str]:
    """sha256 of every file of a saved model except start_meta.json, and one combined identity."""
    files = {name: sha256_file(os.path.join(model_dir, name)) for name in sorted(os.listdir(model_dir))
             if name != START_META and os.path.isfile(os.path.join(model_dir, name))}
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError(f"no *.safetensors in {model_dir}")
    return files, hashlib.sha256(json.dumps(sorted(files.items())).encode("utf-8")).hexdigest()


def weights_identity(model_dir: str) -> str:
    """The combined weights sha256 recorded when a merged start was written."""
    path = os.path.join(model_dir, START_META)
    if not os.path.exists(path):
        raise SystemExit(f"{model_dir} is not a merged start (no {START_META}); see README section 2c")
    return read_json(path)["weights_sha256"]


def adapter_base(adapter_path: str) -> str:
    cfg_path = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"adapter not found: {cfg_path} (did its training finish? check its log)")
    return norm(read_json(cfg_path).get("base_model_name_or_path") or config.MODEL_ID)


def adapter_weights_sha256(adapter_path):
    if adapter_path is None:
        return None
    weights = os.path.join(adapter_path, "adapter_model.safetensors")
    if not os.path.exists(weights):
        raise SystemExit(f"adapter not found: {weights} (did its training finish? check its log)")
    return sha256_file(weights)


def identity(base: str, adapter) -> dict:
    """What an evaluation output must match: the base model (plus its weights identity when it is a merged start
    directory; a hub id is identified by name) and the LoRA adapter (plus the sha256 of its weights)."""
    return {"base": base, "base_sha256": weights_identity(base) if os.path.isdir(base) else None,
            "adapter": adapter, "adapter_sha256": adapter_weights_sha256(adapter)}


def identity_matches(summary: dict, ident: dict) -> bool:
    # outputs written before merged starts existed have no "base": they were all evaluated on config.MODEL_ID
    stored = {"base": summary.get("base", config.MODEL_ID), "base_sha256": summary.get("base_sha256"),
              "adapter": summary.get("adapter"), "adapter_sha256": summary.get("adapter_sha256")}
    return stored == ident


def start_identity(rl: dict, side: str) -> dict:
    return {"base": rl[side]["model"], "base_sha256": rl[side]["weights_sha256"], "adapter": None,
            "adapter_sha256": None}


# ----------------------------------------------------------------------------------------
# Merge
# ----------------------------------------------------------------------------------------
def _check_mergeable(cfg: dict, base_id: str) -> None:
    if norm(cfg.get("base_model_name_or_path")) != norm(base_id):
        raise ValueError(f"adapter was trained on {cfg.get('base_model_name_or_path')}, not {base_id}")
    if (cfg.get("use_dora") or cfg.get("bias", "none") != "none" or cfg.get("modules_to_save")
            or cfg.get("fan_in_fan_out") or cfg.get("lora_bias")):
        raise ValueError("only plain LoRA (no DoRA, bias, modules_to_save or fan_in_fan_out) merges exactly")


def add_deltas(model, lora: dict, scale: float) -> dict:
    """W <- round(W + s B A): delta in float64, sum rounded to float32 then to the weight dtype (once, for bf16).
    Returns how faithfully the rounded weights carry the intended update."""
    import torch

    sq_err = sq_delta = 0.0
    lost = nonzero = 0
    worst, worst_name = 0.0, None
    with torch.no_grad():
        for name in sorted(lora):
            a, b = lora[name]
            if not name.startswith(PEFT_PREFIX) or name.endswith("lm_head"):
                raise ValueError(f"unexpected LoRA module {name}")
            weight = model.get_submodule(name[len(PEFT_PREFIX):]).weight
            delta = scale * (b.double() @ a.double())
            if tuple(delta.shape) != tuple(weight.shape):
                raise ValueError(f"{name}: update {tuple(delta.shape)} vs weight {tuple(weight.shape)}")
            old = weight.detach().double()
            new = (old + delta).float().to(weight.dtype)
            realised = new.double() - old
            e, d = float(((realised - delta) ** 2).sum()), float((delta ** 2).sum())
            sq_err, sq_delta = sq_err + e, sq_delta + d
            if d and math.sqrt(e / d) > worst:
                worst, worst_name = math.sqrt(e / d), name[len(PEFT_PREFIX):]
            moved = delta != 0
            lost += int((moved & (realised == 0)).sum())
            nonzero += int(moved.sum())
            weight.copy_(new)
    return {
        "modules": len(lora),
        "delta_fro": math.sqrt(sq_delta),
        "relative_error": math.sqrt(sq_err / sq_delta) if sq_delta else 0.0,
        "worst_module": worst_name,
        "worst_module_relative_error": worst,
        "update_lost_fraction": lost / nonzero if nonzero else 0.0,
    }


def _assert_identical(model, reloaded) -> None:
    import torch

    a, b = model.state_dict(), reloaded.state_dict()
    if set(a) != set(b):
        raise RuntimeError(f"reloaded model has different tensors: {sorted(set(a) ^ set(b))[:5]}")
    bad = [k for k in a if a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k])]
    if bad:
        raise RuntimeError(f"reloaded weights differ from the merged weights: {bad[:5]}")


def merge_adapter(adapter_path: str, out_dir: str, *, base_id: str = config.MODEL_ID, dtype=None):
    """Write base + adapter as a full model to out_dir; reload it and require bit-identical weights.
    Returns (merged model, fidelity stats)."""
    import torch
    from transformers import AutoModelForCausalLM

    from .adapters import load_lora

    dtype = dtype or torch.bfloat16
    _check_mergeable(read_json(os.path.join(adapter_path, "adapter_config.json")), base_id)
    lora, scale = load_lora(adapter_path)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, use_kernels=False)
    stats = add_deltas(model, lora, scale)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    model.save_pretrained(out_dir)
    reloaded = AutoModelForCausalLM.from_pretrained(out_dir, dtype=dtype, use_kernels=False)
    _assert_identical(model, reloaded)
    del reloaded
    return model, stats


# ----------------------------------------------------------------------------------------
# The shared fresh LoRA
# ----------------------------------------------------------------------------------------
_RUNTIME_NAME = re.compile(r"\.(lora_[AB])\.default\.")


def make_lora_init(model, out_dir: str, seed: int = config.LORA_INIT_SEED) -> str:
    """Create the fresh LoRA once (PEFT default init: kaiming lora_A, zero lora_B) and save it. lora_A is rounded
    to bf16-representable values, so a run in bf16 or float32 loads exactly these numbers. Returns its sha256.
    `model` is modified in place and should not be used afterwards."""
    import torch
    from peft import get_peft_model

    from .training import lora_config

    torch.manual_seed(seed)
    peft = get_peft_model(model, lora_config())
    with torch.no_grad():
        for name, p in peft.named_parameters():
            if ".lora_A." in name:
                p.copy_(p.to(torch.bfloat16).to(p.dtype))
            elif ".lora_B." in name and p.count_nonzero():
                raise RuntimeError("a fresh lora_B must be zero")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    peft.save_pretrained(out_dir)
    return sha256_file(os.path.join(out_dir, "adapter_model.safetensors"))


def verify_lora_init(model, init_dir: str) -> str:
    """Require the trainable parameters of `model` to be exactly the init adapter's tensors, and nothing else
    trainable. Returns a sha256 of the in-memory tensors (float32 bytes, sorted names): equal for every run."""
    import torch
    from safetensors.torch import load_file

    want = load_file(os.path.join(init_dir, "adapter_model.safetensors"))
    got = {_RUNTIME_NAME.sub(r".\1.", n): p for n, p in model.named_parameters() if p.requires_grad}
    if set(got) != set(want):
        extra, missing = sorted(set(got) - set(want))[:3], sorted(set(want) - set(got))[:3]
        raise RuntimeError(f"trainable parameters differ from {init_dir}: extra {extra}, missing {missing}")
    h = hashlib.sha256()
    for key in sorted(want):
        t = got[key].detach().to("cpu", torch.float32).contiguous()
        if not torch.equal(t, want[key].float()):
            raise RuntimeError(f"{key} is not the shared init in {init_dir}")
        h.update(key.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------------------
# results/<d>/rl_starts.json
# ----------------------------------------------------------------------------------------
def build_starts(difficulty: str, source: str, sides: dict, w: float, *, base_id: str = config.MODEL_ID,
                 dtype=None, log=print) -> dict:
    """Merge sides["A"] and sides["B"] (each {"name", "path", "sha256", "results"}: the adapter and its pre-merge
    evaluation) into runs/<d>/starts/{A,B}, create runs/<d>/starts/lora_init, write results/<d>/rl_starts.json
    (not gated yet)."""
    import gc

    import torch

    dtype = dtype or torch.bfloat16
    root = starts_dir(difficulty)
    out = {"difficulty": difficulty, "source": source, "w": w, "question": QUESTIONS[source],
           "base_model": base_id, "dtype": str(dtype).replace("torch.", ""), "created": now_iso()}
    model = None
    for side in SIDES:
        src = sides[side]
        if adapter_weights_sha256(src["path"]) != src["sha256"]:
            raise SystemExit(f"{src['path']} changed since it was evaluated and chosen")
        if model is not None:
            del model
            gc.collect()
        model_dir = norm(os.path.join(root, side))
        log(f"{side}: merging {src['path']} into {base_id} -> {model_dir} ({out['dtype']}) ...")
        model, fidelity = merge_adapter(src["path"], model_dir, base_id=base_id, dtype=dtype)
        files, combined = hash_weights(model_dir)
        write_json(os.path.join(model_dir, START_META), {
            "kind": "merged_start", "side": side, "difficulty": difficulty, "source": source, "w": w,
            "base_model": base_id, "dtype": out["dtype"], "source_adapter": src,
            "construction": "W + s B A: delta in float64, summed exactly, rounded to the weight dtype once",
            "fidelity": fidelity, "reload_identical": True, "files_sha256": files, "weights_sha256": combined,
            "created": now_iso(),
        })
        out[side] = {"model": model_dir, "weights_sha256": combined, "source_adapter": src, "fidelity": fidelity}
    init_dir = norm(os.path.join(root, INIT_NAME))
    out["lora_init"] = {"path": init_dir, "sha256": make_lora_init(model, init_dir), "seed": config.LORA_INIT_SEED,
                        "r": config.LORA_R, "lora_alpha": config.LORA_ALPHA}
    del model
    gc.collect()
    out["gate"] = None
    write_json(rl_starts_path(difficulty), out)
    return out


def load_rl_starts(difficulty: str, require_gate: bool = True) -> dict:
    path = rl_starts_path(difficulty)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run merge_starts.py first (README section 2c)")
    rl = read_json(path)
    if require_gate:
        gate = rl.get("gate")
        if not gate:
            raise SystemExit(f"the merged starts in {path} are not gated yet: run evaluate.py --starts and "
                             "choose.py merged (README section 2c)")
        if gate.get("identity") != {side: rl[side]["weights_sha256"] for side in SIDES}:
            raise SystemExit(f"the gate in {path} was computed for other start weights: rerun choose.py merged")
        if not gate["passed"]:
            raise SystemExit(f"the merged starts failed their gate ({'; '.join(gate['fails'])}): do not screen "
                             "or train from them")
    return rl


def record_gate(difficulty: str, gate: dict) -> None:
    rl = load_rl_starts(difficulty, require_gate=False)
    rl["gate"] = gate
    write_json(rl_starts_path(difficulty), rl)
