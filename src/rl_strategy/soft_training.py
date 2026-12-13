"""Soft-label warm-start SFT (Phase 3, README section 10.2). Data, objective and levels: p3.py.

One single-GPU run per start (side, q): a new LoRA on the hub base, created under transformers.set_seed(WARM_INIT_SEED)
so every start begins from the same adapter, then WARM_STEPS optimiser steps of WARM_BATCH twin examples in file order,
with Experiment 0's warm-start LR and optimiser settings (training._shared_args). Each example is tokenised exactly as
evaluation and GRPO see it: the chat-templated prompt with the generation prompt, then the answer string and the
end-of-turn token. Every target answer of a batch is one sequence; the loss is

    sum_s w_s * (-log P(sequence s's completion | prompt)) / sum_s w_s * (completion tokens of s)

so the per-prompt optimum is P(y_K) = w_K, P(y_L) = w_L, and q = 1 reduces to Experiment 0's token-mean hard CE.

V2 (README 10.5, p3.py) adds (gamma - 1) * CE(w_K, q_hat) per conflict example and pos_weight * (m_KF - m_LF)^2 per
order-twin pair to the same numerator; gamma = 1, pos_weight = 0 computes exactly the V1 loss.

Writes to the run dir: run_meta.json, soft_log.jsonl (per step: the loss and, before that step's update, the batch's
mean q_hat = P_K / (P_K + P_L) and mass P_K + P_L over its conflict examples, the anchors' mean log p, the mean
-log M and CE(w_K, q_hat), and the mean |m_KF - m_LF| over its twin pairs), probe.jsonl (PositionProbe: the
teacher-forced readout of a held-out probe set at step 0 and every p3.PROBE_EVERY steps), the checkpoints of
WARM_SAVE_STEPS and final/.
"""

import hashlib
import json
import math
import os

import torch
import torch.nn.functional as F
from peft import get_peft_model
from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed

from . import config, p3
from .data import read_jsonl
from .evaluation import completion_logprobs, completion_token_ids, prompt_token_ids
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
            "source_id": row["source_id"],  # shared by the two order twins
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
    """A batch of examples -> one right-padded row per target answer. loss_mask marks the completion tokens; example
    is the row's example within the batch and pair its order-twin pair (examples with the same source_id)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, items: list[dict]) -> dict:
        seqs, starts, weights, roles, example, pair = [], [], [], [], [], []
        pair_of = {}
        for i, item in enumerate(items):
            p = pair_of.setdefault(item["source_id"], len(pair_of))
            for t in item["targets"]:
                seqs.append(item["prompt"] + t["completion"])
                starts.append(len(item["prompt"]))
                weights.append(t["weight"])
                roles.append(t["role"])
                example.append(i)
                pair.append(p)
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
                "example": torch.tensor(example, dtype=torch.long), "pair": torch.tensor(pair, dtype=torch.long)}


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


def conflict_terms(seq_lp, weight, role, example):
    """Per conflict example of a batch: m = log P(y_K) - log P(y_L), w_K, and the mask of the KITE rows (the collator
    writes each conflict example as its KITE row, then its LAMP row)."""
    k, l = role == KITE, role == LAMP
    if not torch.equal(example[k], example[l]):
        raise ValueError("each conflict example needs its KITE row and then its LAMP row")
    return seq_lp[k] - seq_lp[l], weight[k], k


def twin_gaps(m, pair, strict: bool = True):
    """m_KF - m_LF (up to sign) of every order-twin pair, from the conflict examples' margins m and pair ids. Both
    twins of each pair must be in the batch; otherwise strict raises and non-strict returns None."""
    counts = torch.bincount(pair) if pair.numel() else pair.new_zeros(0)
    if bool(((counts != 0) & (counts != 2)).any()):
        if strict:
            raise ValueError("the order-invariance penalty needs both order twins of every conflict example "
                             "in the batch")
        return None
    mm = m[torch.argsort(pair, stable=True)].view(-1, 2)
    return mm[:, 0] - mm[:, 1]


def calibration_ce(m, w_k):
    """CE(w_K, q_hat) with q_hat = sigmoid(m): the calibration part of the V1 loss (the rest is -log M)."""
    return -(w_k * F.logsigmoid(m) + (1.0 - w_k) * F.logsigmoid(-m))


def soft_objective(seq_lp, n_tok, weight, role, example, pair, *, gamma: float = 1.0, pos_weight: float = 0.0):
    """The V2 batch loss: per conflict example -log M + gamma * CE(w_K, q_hat), per twin pair
    pos_weight * (m_KF - m_LF)^2, per anchor plain CE, over V1's weighted count of completion tokens. It is V1's
    numerator plus (gamma - 1) * CE plus the penalty, so gamma = 1, pos_weight = 0 computes exactly soft_loss."""
    num = -(weight * seq_lp).sum()
    if gamma != 1.0 or pos_weight:
        m, w_k, k = conflict_terms(seq_lp, weight, role, example)
        if gamma != 1.0:
            num = num + (gamma - 1.0) * calibration_ce(m, w_k).sum()
        if pos_weight:
            num = num + pos_weight * twin_gaps(m, pair[k]).pow(2).sum()
    return num / (weight * n_tok.to(weight.dtype)).sum()


def batch_diagnostics(seq_lp, role, example, weight=None, pair=None) -> dict:
    """Mean q_hat, mass and anchor log p of a batch (one value per example); with the weights also the mean -log M and
    CE(w_K, q_hat), and with the pair ids the mean |m_KF - m_LF| over complete twin pairs."""
    lp, role_l, example_l = seq_lp.tolist(), role.tolist(), example.tolist()
    kite = {e: x for x, r, e in zip(lp, role_l, example_l) if r == KITE}
    lamp = {e: x for x, r, e in zip(lp, role_l, example_l) if r == LAMP}
    anchor = [x for x, r in zip(lp, role_l) if r == ANCHOR]
    pairs = [(kite[e], lamp[e]) for e in kite]
    out = {"q_hat": None, "mass": None, "anchor_logp": sum(anchor) / len(anchor) if anchor else None}
    if pairs:
        out["q_hat"] = sum(1.0 / (1.0 + math.exp(lam - k)) for k, lam in pairs) / len(pairs)
        out["mass"] = sum(math.exp(p3.logaddexp(k, lam)) for k, lam in pairs) / len(pairs)
    if pairs and weight is not None:
        m, w_k, k = conflict_terms(seq_lp, weight, role, example)
        out["neg_log_mass"] = -sum(p3.logaddexp(a, b) for a, b in pairs) / len(pairs)
        out["ce"] = float(calibration_ce(m, w_k).mean())
        if pair is not None:
            gaps = twin_gaps(m, pair[k], strict=False)
            out["twin_gap"] = None if gaps is None or not gaps.numel() else float(gaps.abs().mean())
    return out


class SoftLabelTrainer(Trainer):
    def __init__(self, *args, log_path: str, gamma: float = 1.0, pos_weight: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._log_path = log_path
        self._gamma, self._pos_weight = gamma, pos_weight
        open(log_path, "w").close()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        seq_lp, n_tok = sequence_logps(model, inputs["input_ids"], inputs["attention_mask"], inputs["loss_mask"])
        loss = soft_objective(seq_lp, n_tok, inputs["weight"], inputs["role"], inputs["example"], inputs["pair"],
                              gamma=self._gamma, pos_weight=self._pos_weight)
        if model.training:
            with torch.no_grad():
                diag = batch_diagnostics(seq_lp.detach(), inputs["role"], inputs["example"], inputs["weight"],
                                         inputs["pair"])
            row = {"step": self.state.global_step + 1, "loss": float(loss.detach()), **diag}
            with open(self._log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return (loss, None) if return_outputs else loss


class PositionProbe(TrainerCallback):
    """At step 0, every `every` steps and at the last step: the teacher-forced q_hat, margin, mass and position
    (p3.teacher_forced) of the probe rows, scored exactly as evaluate.py's logprob task scores conflict_eval, in eval
    mode and without gradients. It reads the model and changes nothing: no parameter, optimiser or RNG state."""

    def __init__(self, tokenizer, rows: list[dict], path: str, every: int, batch_size: int = p3.PROBE_BATCH):
        if every < 1:
            raise ValueError("the probe interval must be >= 1 step")
        self.tokenizer, self.rows, self.path, self.every, self.batch_size = tokenizer, rows, path, every, batch_size
        self.convs = [r["prompt"] for r in rows] * 2
        self.comps = [answer_string(r["answer_kite"]) for r in rows] + [answer_string(r["answer_lamp"]) for r in rows]
        open(path, "w").close()

    def probe(self, model, step: int) -> dict:
        was_training = model.training
        model.eval()
        try:
            lps = completion_logprobs(model, self.tokenizer, self.convs, self.comps,
                                      device=next(model.parameters()).device, batch_size=self.batch_size)
        finally:
            model.train(was_training)
        n = len(self.rows)
        items = [{"order": r["order"], "lp_kite": lps[i][0], "lp_lamp": lps[n + i][0]} for i, r in enumerate(self.rows)]
        row = {"step": step, **p3.teacher_forced(items)}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.probe(model, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            self.probe(model, state.global_step)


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
                    max_steps: int = p3.WARM_STEPS, cpu: bool = False, gamma: float = 1.0,
                    pos_weight: float = 0.0, probe_every: int | None = p3.PROBE_EVERY,
                    probe_path: str = p3.PROBE_FILE) -> str:
    """probe_every None trains without the PositionProbe (the step 4 runs had none)."""
    side, q = p3.parse_warm_name(name)
    p3.variant_name(gamma, pos_weight)  # validates gamma > 0, pos_weight >= 0
    if world_size() != 1:
        raise RuntimeError("soft-label warm starts run on a single GPU (the batch is fixed at 8 examples)")
    if probe_every is not None and not os.path.exists(probe_path):
        raise FileNotFoundError(f"{probe_path} (the probe set) missing: run make_data.py, or train with "
                                "probe_every=None")
    _refuse_existing_checkpoints(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    rows = read_jsonl(data_path)
    tok = _tokenizer(model_id)
    items = encode(rows, tok, side, q)
    steps = save_schedule(max_steps)
    callbacks = [SaveSchedule(steps)]
    probe_meta = {"probe": None}
    if probe_every is not None:
        probe = p3.probe_rows(read_jsonl(probe_path))
        callbacks.append(PositionProbe(tok, probe, os.path.join(output_dir, "probe.jsonl"), probe_every))
        probe_meta = {"probe": {"file": probe_path, "sha256": sha256_file(probe_path), "n": len(probe),
                                "ids": [r["id"] for r in probe], "every": probe_every}}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32 if cpu else torch.bfloat16,
                                                 use_kernels=False)
    set_seed(p3.WARM_INIT_SEED)
    model = get_peft_model(model, lora_config())
    init_sha = trainable_sha256(model)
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
        callbacks=callbacks,
        log_path=os.path.join(output_dir, "soft_log.jsonl"),
        gamma=gamma,
        pos_weight=pos_weight,
    )
    _write_meta(output_dir, kind="sft_soft_warm", model_id=model_id, name=name, side=side, q=q,
                kite_weight=p3.kite_weight(side, q), gamma=gamma, pos_weight=pos_weight,
                objective="-log M + gamma * CE(w_K, q_hat) + pos_weight * (m_KF - m_LF)^2 per twin pair",
                dataset=data_path, dataset_sha256=sha256_file(data_path),
                n_examples=len(items), max_steps=max_steps, lr=p3.WARM_LR, batch=p3.WARM_BATCH,
                init_seed=p3.WARM_INIT_SEED, lora_init_sha256=init_sha, eos_token_id=tok.eos_token_id,
                save_steps=steps, world_size=1, **probe_meta)
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final
