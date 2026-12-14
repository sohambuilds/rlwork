"""Soft-label warm-start SFT (Phase 3, README section 10.2). Data, objective and levels: p3.py.

One single-GPU run per start (side, q): a new LoRA on the hub base, created under transformers.set_seed(WARM_INIT_SEED)
so every start begins from the same adapter, then WARM_STEPS optimiser steps of WARM_BATCH twin examples in file order,
with Experiment 0's warm-start LR and optimiser settings (training._shared_args). Each example is tokenised exactly as
evaluation and GRPO see it: the chat-templated prompt with the generation prompt, then the answer string and the
end-of-turn token. Every target answer of a batch is one sequence; the loss is

    sum_s w_s * (-log P(sequence s's completion | prompt)) / sum_s w_s * (completion tokens of s)

so the per-prompt optimum is P(y_K) = w_K, P(y_L) = w_L, and q = 1 reduces to Experiment 0's token-mean hard CE.

V2 (README 10.5, p3.py) adds (gamma - 1) * CE(w_K, q_hat) per conflict example and pos_weight * (m_KF - m_LF)^2 per
order-twin pair to the same numerator; gamma = 1, pos_weight = 0 computes exactly the V1 loss. P3_tradeoff (README
10.6, basin.py) instead weights the two V1 parts as 2 * [(1 - w) * (-log M) + w * CE]; w = 0.5 is V1.

Writes to the run dir: run_meta.json, soft_log.jsonl (per step: the loss and, before that step's update, the batch's
mean q_hat = P_K / (P_K + P_L) and mass P_K + P_L over its conflict examples, the anchors' mean log p, the mean
-log M and CE(w_K, q_hat), and the mean |m_KF - m_LF| over its twin pairs), probe.jsonl (PositionProbe: the
teacher-forced readout of a held-out probe set at step 0 and every p3.PROBE_EVERY steps; or BasinProbe, which adds
agree log-probs and sampled readouts), the checkpoints of WARM_SAVE_STEPS and final/.
"""

import hashlib
import json
import math
import os

import torch
import torch.nn.functional as F
from peft import get_peft_model
from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed

from . import basin, config, p3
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


def soft_objective(seq_lp, n_tok, weight, role, example, pair, *, gamma: float = 1.0, pos_weight: float = 0.0,
                   mass_cal_w: float | None = None):
    """The V2 batch loss: per conflict example -log M + gamma * CE(w_K, q_hat), per twin pair
    pos_weight * (m_KF - m_LF)^2, per anchor plain CE, over V1's weighted count of completion tokens. It is V1's
    numerator plus (gamma - 1) * CE plus the penalty, so gamma = 1, pos_weight = 0 computes exactly soft_loss.

    mass_cal_w = w (P3_tradeoff, basin.py) instead: per conflict example 2 * [(1 - w) * (-log M) + w * CE], i.e. V1's
    numerator plus (1 - 2w) * (-log M) + (2w - 1) * CE. Anchors and the denominator are unchanged; w = 0.5 (or None)
    is V1 exactly. It does not combine with gamma or the penalty."""
    if mass_cal_w is not None and (gamma != 1.0 or pos_weight):
        raise ValueError("mass_cal_w replaces gamma / pos_weight: leave those at 1 and 0")
    if mass_cal_w is not None and not 0.0 < mass_cal_w < 1.0:
        raise ValueError(f"mass_cal_w must be in (0, 1), got {mass_cal_w}")
    num = -(weight * seq_lp).sum()
    reweight = mass_cal_w is not None and mass_cal_w != 0.5
    if gamma != 1.0 or pos_weight or reweight:
        m, w_k, k = conflict_terms(seq_lp, weight, role, example)
        if gamma != 1.0:
            num = num + (gamma - 1.0) * calibration_ce(m, w_k).sum()
        if pos_weight:
            num = num + pos_weight * twin_gaps(m, pair[k]).pow(2).sum()
        if reweight:
            neg_log_mass = -torch.logaddexp(seq_lp[k], seq_lp[role == LAMP])
            num = num + ((1.0 - 2.0 * mass_cal_w) * neg_log_mass
                         + (2.0 * mass_cal_w - 1.0) * calibration_ce(m, w_k)).sum()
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
    def __init__(self, *args, log_path: str, gamma: float = 1.0, pos_weight: float = 0.0,
                 mass_cal_w: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._log_path = log_path
        self._gamma, self._pos_weight, self._mass_cal_w = gamma, pos_weight, mass_cal_w
        open(log_path, "w").close()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        seq_lp, n_tok = sequence_logps(model, inputs["input_ids"], inputs["attention_mask"], inputs["loss_mask"])
        loss = soft_objective(seq_lp, n_tok, inputs["weight"], inputs["role"], inputs["example"], inputs["pair"],
                              gamma=self._gamma, pos_weight=self._pos_weight, mass_cal_w=self._mass_cal_w)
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


def _rng_state():
    import random

    import numpy as np

    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _set_rng_state(state) -> None:
    import random

    import numpy as np

    py, npy, cpu, cuda = state
    random.setstate(py)
    np.random.set_state(npy)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


class BasinProbe(TrainerCallback):
    """P3_basin's training-time readout (basin.py), on probe sets fixed before any result:

    teacher-forced, at step 0, every tf_every steps and the last step: p3.teacher_forced on the conflict rows (q_hat,
        margin, mass, q_hat_pos) and agree_p / agree_logp = mean P / log P of the correct answer on the agree rows;
    sampled, at step 0, every sample_every steps (None: never in between) and the last step: `samples` T = 1
        completions per prompt with fixed seeds (evaluation's SEED_CONFLICT / SEED_AGREE, the same random numbers at
        every step): S, P_pos, parse and classifiable rates on the conflict rows, accuracy and parse on the agree rows.

    Eval mode, no gradients, and every RNG state is restored afterwards, so training is unchanged."""

    def __init__(self, tokenizer, conflict_rows: list[dict], agree_rows: list[dict], path: str, *, tf_every: int,
                 sample_every: int | None, samples: int, gen_batch: int, tf_batch: int = p3.PROBE_BATCH):
        if tf_every < 1 or (sample_every is not None and sample_every < 1) or samples < 1:
            raise ValueError("probe intervals and samples must be >= 1")
        self.tokenizer, self.path = tokenizer, path
        self.conflict_rows, self.agree_rows = conflict_rows, agree_rows
        self.tf_every, self.sample_every, self.samples = tf_every, sample_every, samples
        self.gen_batch, self.tf_batch = gen_batch, tf_batch
        self.convs = [r["prompt"] for r in conflict_rows] * 2
        self.comps = ([answer_string(r["answer_kite"]) for r in conflict_rows]
                      + [answer_string(r["answer_lamp"]) for r in conflict_rows])
        self.agree_comps = [answer_string(r["target"]) for r in agree_rows]
        open(path, "w").close()

    def probe(self, model, step: int, sample: bool) -> dict:
        from .evaluation import task_agree, task_conflict

        was_training, rng = model.training, _rng_state()
        model.eval()
        try:
            device = next(model.parameters()).device
            lps = completion_logprobs(model, self.tokenizer, self.convs, self.comps, device=device,
                                      batch_size=self.tf_batch)
            alps = completion_logprobs(model, self.tokenizer, [r["prompt"] for r in self.agree_rows],
                                       self.agree_comps, device=device, batch_size=self.tf_batch)
            sampled = None
            if sample:
                conflict, _ = task_conflict(model, self.tokenizer, self.conflict_rows, n=self.samples, device=device,
                                            batch_prompts=self.gen_batch)
                agree, _ = task_agree(model, self.tokenizer, self.agree_rows, n=self.samples, device=device,
                                      batch_prompts=self.gen_batch)
                sampled = {"S": conflict["S"], "P_pos": conflict["P_pos"],
                           "conflict_parse": conflict["format_parse_rate"],
                           "classifiable": conflict["strategy_classifiable_rate"], "n_conflict": conflict["n"],
                           "agree_accuracy": agree["accuracy"], "agree_parse": agree["format_parse_rate"],
                           "n_agree": agree["n"]}
        finally:
            _set_rng_state(rng)
            model.train(was_training)
        n = len(self.conflict_rows)
        items = [{"order": r["order"], "lp_kite": lps[i][0], "lp_lamp": lps[n + i][0]}
                 for i, r in enumerate(self.conflict_rows)]
        aitems = [{"order": r["order"], "lp": lp} for r, (lp, _) in zip(self.agree_rows, alps)]
        row = {"step": step, **p3.teacher_forced(items), **basin.agree_teacher_forced(aitems), "sampled": sampled}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.probe(model, 0, sample=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        s, last = state.global_step, state.global_step == state.max_steps
        tf = s % self.tf_every == 0 or last
        sample = (self.sample_every is not None and s % self.sample_every == 0) or last
        if tf or sample:
            self.probe(model, s, sample=sample)


def trainable_sha256(model) -> str:
    """sha256 over the trainable tensors (float32 bytes, sorted names)."""
    h = hashlib.sha256()
    for name, p in sorted((n, p) for n, p in model.named_parameters() if p.requires_grad):
        h.update(name.encode("utf-8"))
        h.update(p.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def save_schedule(max_steps: int) -> list[int]:
    return [s for s in p3.WARM_SAVE_STEPS if s < max_steps]


def train_soft_warm(name: str, output_dir: str, *, probe_every: int | None = p3.PROBE_EVERY,
                    probe_path: str = p3.PROBE_FILE, **kwargs) -> str:
    """One Phase 3 warm start by name (V1 / V2). probe_every None trains without the PositionProbe (the step 4 runs
    had none)."""
    side, q = p3.parse_warm_name(name)
    return train_soft(side, q, output_dir, name=name, probe=None if probe_every is None else "position",
                      probe_every=probe_every, probe_path=probe_path, **kwargs)


def _basin_probe(tok, output_dir: str, sample_every: int | None):
    for path in (basin.PROBE_CONFLICT_FILE, basin.PROBE_AGREE_FILE):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} (a probe set) missing: run make_data.py")
    conflict = p3.probe_rows(read_jsonl(basin.PROBE_CONFLICT_FILE), basin.PROBE_PER_ORDER)
    agree = p3.probe_rows(read_jsonl(basin.PROBE_AGREE_FILE), basin.PROBE_PER_ORDER)
    callback = BasinProbe(tok, conflict, agree, os.path.join(output_dir, "probe.jsonl"),
                          tf_every=basin.PROBE_TF_EVERY, sample_every=sample_every,
                          samples=basin.PROBE_SAMPLES, gen_batch=basin.PROBE_GEN_BATCH)
    meta = {"kind": "basin",
            "conflict": {"file": basin.PROBE_CONFLICT_FILE, "sha256": sha256_file(basin.PROBE_CONFLICT_FILE),
                         "n": len(conflict), "ids": [r["id"] for r in conflict]},
            "agree": {"file": basin.PROBE_AGREE_FILE, "sha256": sha256_file(basin.PROBE_AGREE_FILE),
                      "n": len(agree), "ids": [r["id"] for r in agree]},
            "tf_every": basin.PROBE_TF_EVERY, "sample_every": sample_every, "samples": basin.PROBE_SAMPLES}
    return callback, meta


def load_trainable_adapter(model, path: str, model_id: str):
    """`model` with the LoRA adapter at `path` loaded trainable (Part C continues a finished run). The adapter must
    have been trained on model_id with this project's LoRA configuration."""
    from peft import PeftModel

    with open(os.path.join(path, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    want = lora_config()
    # target_modules is "all-linear" here, which PEFT saves resolved to module names, so it is not compared
    expect = {"base_model_name_or_path": model_id, "r": want.r, "lora_alpha": want.lora_alpha,
              "lora_dropout": want.lora_dropout, "bias": want.bias, "use_rslora": want.use_rslora}
    wrong = {k: (cfg.get(k), v) for k, v in expect.items() if cfg.get(k) != v}
    if wrong:
        raise ValueError(f"{path} is not a LoRA of this setup: {wrong} (have, expected)")
    return PeftModel.from_pretrained(model, path, is_trainable=True)


def train_soft(side: str, q: float, output_dir: str, *, name: str, data_path: str = p3.TWINS_FILE,
               model_id: str = config.MODEL_ID, max_steps: int = p3.WARM_STEPS, cpu: bool = False,
               gamma: float = 1.0, pos_weight: float = 0.0, mass_cal_w: float | None = None,
               init_seed: int = p3.WARM_INIT_SEED, order_seed: int | None = None, probe: str | None = "position",
               probe_every: int | None = p3.PROBE_EVERY, probe_path: str = p3.PROBE_FILE,
               probe_sample_every: int | None = basin.PROBE_SAMPLE_EVERY, init_adapter: str | None = None,
               save_steps: list[int] | None = None) -> str:
    """One soft-label run at (side, q). V1 / V2 / P3_basin / P3_tradeoff differ only in these arguments:

    gamma, pos_weight   V2's objective (README 10.5); mass_cal_w = w: P3_tradeoff's (basin.py). Defaults: V1.
    init_seed           transformers.set_seed before the LoRA is created (default V1's WARM_INIT_SEED)
    init_adapter        instead of a new LoRA, continue this finished run's adapter (Part C), with a fresh optimiser
    order_seed          None: the twin file's order (V1); else its order-twin pairs shuffled (basin.permuted_pairs)
    probe               "position" (PositionProbe every probe_every steps on probe_path), "basin" (BasinProbe) or None
    probe_sample_every  the BasinProbe's sampled readout interval (None: step 0 and the last step only, Part B)
    save_steps          the checkpoint steps (default p3.WARM_SAVE_STEPS before max_steps)
    """
    if init_adapter is not None and init_seed != p3.WARM_INIT_SEED:
        raise ValueError("init_seed makes a new LoRA; init_adapter continues an existing one")
    p3.variant_name(gamma, pos_weight)  # validates gamma > 0, pos_weight >= 0
    if mass_cal_w is not None:
        basin.w_name(mass_cal_w)  # validates 0 < w < 1
        if gamma != 1.0 or pos_weight:
            raise ValueError("mass_cal_w replaces gamma / pos_weight")
    if probe not in ("position", "basin", None):
        raise ValueError(f"unknown probe {probe!r}")
    if world_size() != 1:
        raise RuntimeError("soft-label warm starts run on a single GPU (the batch is fixed at 8 examples)")
    if probe == "position" and not os.path.exists(probe_path):
        raise FileNotFoundError(f"{probe_path} (the probe set) missing: run make_data.py, or train with "
                                "probe_every=None")
    _refuse_existing_checkpoints(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    rows = read_jsonl(data_path)
    if order_seed is not None:
        rows = basin.permuted_pairs(rows, order_seed)
    tok = _tokenizer(model_id)
    items = encode(rows, tok, side, q)
    steps = save_schedule(max_steps) if save_steps is None else sorted(set(save_steps))
    if any(not 1 <= s <= max_steps for s in steps):
        raise ValueError(f"save_steps {steps} must lie in 1 .. {max_steps}")
    callbacks = [SaveSchedule(steps)]
    probe_meta = {"probe": None}
    if probe == "position":
        rows_p = p3.probe_rows(read_jsonl(probe_path))
        callbacks.append(PositionProbe(tok, rows_p, os.path.join(output_dir, "probe.jsonl"), probe_every))
        probe_meta = {"probe": {"file": probe_path, "sha256": sha256_file(probe_path), "n": len(rows_p),
                                "ids": [r["id"] for r in rows_p], "every": probe_every}}
    elif probe == "basin":
        callback, meta = _basin_probe(tok, output_dir, probe_sample_every)
        callbacks.append(callback)
        probe_meta = {"probe": meta}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32 if cpu else torch.bfloat16,
                                                 use_kernels=False)
    set_seed(init_seed)
    if init_adapter is None:
        model = get_peft_model(model, lora_config())
    else:
        model = load_trainable_adapter(model, init_adapter, model_id)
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
        mass_cal_w=mass_cal_w,
    )
    objective = ("2 * [(1 - w) * (-log M) + w * CE(w_K, q_hat)], w = mass_cal_w" if mass_cal_w is not None else
                 "-log M + gamma * CE(w_K, q_hat) + pos_weight * (m_KF - m_LF)^2 per twin pair")
    order = hashlib.sha256("\n".join(r["id"] for r in rows).encode("utf-8")).hexdigest()
    _write_meta(output_dir, kind="sft_soft_warm", model_id=model_id, name=name, side=side, q=q,
                kite_weight=p3.kite_weight(side, q), gamma=gamma, pos_weight=pos_weight, mass_cal_w=mass_cal_w,
                objective=objective, dataset=data_path, dataset_sha256=sha256_file(data_path),
                order_seed=order_seed, example_order_sha256=order,
                n_examples=len(items), max_steps=max_steps, lr=p3.WARM_LR, batch=p3.WARM_BATCH,
                init_seed=None if init_adapter else init_seed, lora_init_sha256=init_sha,
                start_adapter=init_adapter, optimizer_state="fresh",
                start_adapter_sha256=None if init_adapter is None else sha256_file(
                    os.path.join(init_adapter, "adapter_model.safetensors")),
                eos_token_id=tok.eos_token_id, save_steps=steps, world_size=1, **probe_meta)
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final
