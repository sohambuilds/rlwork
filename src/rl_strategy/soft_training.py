"""Soft-label warm-start SFT (Phase 3, README section 10.2). Data, objective and levels: p3.py.

One single-GPU run per start (side, q): a new LoRA on the hub base, created under transformers.set_seed(WARM_INIT_SEED)
so every start begins from the same adapter, then WARM_STEPS optimiser steps of WARM_BATCH twin examples in file order,
with Experiment 0's warm-start LR and optimiser settings (training._shared_args). Each example is tokenised exactly as
evaluation and GRPO see it: the chat-templated prompt with the generation prompt, then the answer string and the
end-of-turn token. Every target answer of a batch is one sequence; the loss is

    sum_s w_s * (-log P(sequence s's completion | prompt)) / sum_s w_s * (completion tokens of s)

so the per-prompt optimum is P(y_K) = w_K, P(y_L) = w_L, and q = 1 reduces to Experiment 0's token-mean hard CE.

Writes to the run dir: run_meta.json, soft_log.jsonl (per step: the loss and, before that step's update, the batch's
mean q_hat = P_K / (P_K + P_L) and mass P_K + P_L over its conflict examples, plus the anchors' mean log p), the
checkpoints of WARM_SAVE_STEPS and final/.
"""

import hashlib
import json
import math
import os

import torch
from peft import get_peft_model
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

from . import config, p3
from .data import read_jsonl
from .evaluation import completion_token_ids, prompt_token_ids
from .provenance import sha256_file
from .task import answer_string
from .training import (
    SaveSchedule,
    _refuse_existing_checkpoints,
    _shared_args,
    _tokenizer,
    _write_meta,
    _write_peak_memory,
    lora_config,
    world_size,
)

ANCHOR, KITE, LAMP = 0, 1, 2


def encode(rows: list[dict], tokenizer, side: str, q: float) -> list[dict]:
    """One item per example: its prompt ids, and per target answer the completion ids (answer + eos), weight and role."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("the tokenizer has no eos token")
    prompts = prompt_token_ids(tokenizer, [r["prompt"] for r in rows])
    items = []
    for row, p in zip(rows, prompts):
        targets = p3.example_targets(row, side, q)
        roles = [ANCHOR] if row["kind"] == "anchor" else [KITE, LAMP]
        items.append({
            "id": row["id"],
            "prompt": p,
            "targets": [{"completion": completion_token_ids(tokenizer, answer_string(v)) + [eos], "weight": w,
                         "role": role} for (v, w), role in zip(targets, roles)],
        })
    return items


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class SoftCollator:
    """A batch of examples -> one right-padded row per target answer. loss_mask marks the completion tokens."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, items: list[dict]) -> dict:
        seqs, starts, weights, roles, example = [], [], [], [], []
        for i, item in enumerate(items):
            for t in item["targets"]:
                seqs.append(item["prompt"] + t["completion"])
                starts.append(len(item["prompt"]))
                weights.append(t["weight"])
                roles.append(t["role"])
                example.append(i)
        length = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), length), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), length), dtype=torch.long)
        loss_mask = torch.zeros((len(seqs), length), dtype=torch.long)
        for k, s in enumerate(seqs):
            input_ids[k, :len(s)] = torch.tensor(s, dtype=torch.long)
            attention_mask[k, :len(s)] = 1
            loss_mask[k, starts[k]:len(s)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask, "loss_mask": loss_mask,
                "weight": torch.tensor(weights, dtype=torch.float32), "role": torch.tensor(roles, dtype=torch.long),
                "example": torch.tensor(example, dtype=torch.long)}


def sequence_logps(model, input_ids, attention_mask, loss_mask):
    """Summed log p of each row's completion tokens (float32) and their count. Only completion positions go through
    the log-softmax."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    pred = loss_mask[:, 1:].bool()  # token t is predicted at position t - 1
    tok = torch.log_softmax(logits[:, :-1][pred].float(), dim=-1)
    tok = tok.gather(-1, input_ids[:, 1:][pred].unsqueeze(-1)).squeeze(-1)
    row = torch.arange(input_ids.shape[0], device=input_ids.device).unsqueeze(1).expand_as(pred)[pred]
    seq = torch.zeros(input_ids.shape[0], dtype=tok.dtype, device=tok.device).index_add(0, row, tok)
    return seq, pred.sum(dim=1)


def soft_loss(seq_lp, n_tok, weight):
    return -(weight * seq_lp).sum() / (weight * n_tok.to(weight.dtype)).sum()


def batch_diagnostics(seq_lp, role, example) -> dict:
    """Mean q_hat, mass and anchor log p of a batch (one value per example)."""
    lp, role, example = seq_lp.tolist(), role.tolist(), example.tolist()
    kite = {e: x for x, r, e in zip(lp, role, example) if r == KITE}
    lamp = {e: x for x, r, e in zip(lp, role, example) if r == LAMP}
    anchor = [x for x, r in zip(lp, role) if r == ANCHOR]
    pairs = [(kite[e], lamp[e]) for e in kite]
    out = {"q_hat": None, "mass": None, "anchor_logp": sum(anchor) / len(anchor) if anchor else None}
    if pairs:
        out["q_hat"] = sum(1.0 / (1.0 + math.exp(lam - k)) for k, lam in pairs) / len(pairs)
        out["mass"] = sum(math.exp(p3.logaddexp(k, lam)) for k, lam in pairs) / len(pairs)
    return out


class SoftLabelTrainer(Trainer):
    def __init__(self, *args, log_path: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._log_path = log_path
        open(log_path, "w").close()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        seq_lp, n_tok = sequence_logps(model, inputs["input_ids"], inputs["attention_mask"], inputs["loss_mask"])
        loss = soft_loss(seq_lp, n_tok, inputs["weight"])
        if model.training:
            row = {"step": self.state.global_step + 1, "loss": float(loss.detach()),
                   **batch_diagnostics(seq_lp.detach(), inputs["role"], inputs["example"])}
            with open(self._log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return (loss, None) if return_outputs else loss


def trainable_sha256(model) -> str:
    """sha256 over the trainable tensors (float32 bytes, sorted names)."""
    h = hashlib.sha256()
    for name, p in sorted((n, p) for n, p in model.named_parameters() if p.requires_grad):
        h.update(name.encode("utf-8"))
        h.update(p.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def save_schedule(max_steps: int) -> list[int]:
    return [s for s in p3.WARM_SAVE_STEPS if s < max_steps]


def train_soft_warm(name: str, output_dir: str, *, data_path: str = p3.TWINS_FILE, model_id: str = config.MODEL_ID,
                    max_steps: int = p3.WARM_STEPS, cpu: bool = False) -> str:
    side, q = p3.parse_warm_name(name)
    if world_size() != 1:
        raise RuntimeError("soft-label warm starts run on a single GPU (the batch is fixed at 8 examples)")
    _refuse_existing_checkpoints(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    rows = read_jsonl(data_path)
    tok = _tokenizer(model_id)
    items = encode(rows, tok, side, q)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32 if cpu else torch.bfloat16,
                                                 use_kernels=False)
    set_seed(p3.WARM_INIT_SEED)
    model = get_peft_model(model, lora_config())
    init_sha = trainable_sha256(model)
    steps = save_schedule(max_steps)
    args = TrainingArguments(
        **_shared_args(output_dir, max_steps=max_steps, lr=p3.WARM_LR, cpu=cpu),
        per_device_train_batch_size=p3.WARM_BATCH,
        gradient_accumulation_steps=1,
        train_sampling_strategy="sequential",
        save_strategy="steps",
        save_steps=min(steps) if steps else max_steps,  # SaveSchedule decides
        save_only_model=True,
        remove_unused_columns=False,
        label_names=[],
    )
    trainer = SoftLabelTrainer(
        model=model,
        args=args,
        train_dataset=ListDataset(items),
        data_collator=SoftCollator(tok.pad_token_id),
        callbacks=[SaveSchedule(steps)],
        log_path=os.path.join(output_dir, "soft_log.jsonl"),
    )
    _write_meta(output_dir, kind="sft_soft_warm", model_id=model_id, name=name, side=side, q=q,
                kite_weight=p3.kite_weight(side, q), dataset=data_path, dataset_sha256=sha256_file(data_path),
                n_examples=len(items), max_steps=max_steps, lr=p3.WARM_LR, batch=p3.WARM_BATCH,
                init_seed=p3.WARM_INIT_SEED, lora_init_sha256=init_sha, eos_token_id=tok.eos_token_id,
                save_steps=steps, world_size=1)
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final
