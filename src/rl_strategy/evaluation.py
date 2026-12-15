"""Evaluation with resident base models (the hub base or a merged start) and LoRA adapters swapped in and out.

Prompt tokenisation and the sampling GenerationConfig mirror TRL 1.19's GRPOTrainer
(`_tokenize_prompts` and the transformers generation branch of `__init__`), so sampled evaluation
measures the same stochastic policy that GRPO samples from.
"""

import collections
import contextlib
import gc
import os
import random

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from . import config
from .metrics import (
    classify_conflict,
    summarize_agree,
    summarize_agree_logprob,
    summarize_conflict,
    summarize_distractor,
    summarize_drift,
    summarize_margins,
    summarize_reward_groups,
)
from .task import answer_string, parse_answer

# Fixed per-task seeds: every checkpoint is evaluated with common random numbers.
SEED_CONFLICT = config.SEED + 101
SEED_AGREE = config.SEED + 102
SEED_REWARD = config.SEED + 103
SEED_TRAIN_REWARD = config.SEED + 104  # confirmation of the filtered set; screening uses other seeds


def load_tokenizer(model_id: str = config.MODEL_ID):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def prompt_token_ids(tokenizer, conversations: list[list[dict]]) -> list[list[int]]:
    """Identical call to TRL GRPOTrainer._tokenize_prompts (no tools, no environments)."""
    out = tokenizer.apply_chat_template(
        conversation=conversations,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )
    return [list(ids) for ids in out["input_ids"]]


def completion_token_ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def eos_token_ids(model, tokenizer) -> list[int]:
    """Same rule as TRL: every eos id the model declares, plus the tokenizer's."""
    ids = model.generation_config.eos_token_id
    if ids is None:
        ids = []
    elif isinstance(ids, int):
        ids = [ids]
    else:
        ids = list(ids)
    if tokenizer.eos_token_id not in ids:
        ids = [tokenizer.eos_token_id, *ids]
    return ids


def sampling_params(overrides: dict | None = None) -> dict:
    """The frozen sampling settings, optionally overridden (diagnostic reward sweeps only)."""
    params = {"temperature": config.TEMPERATURE, "top_p": config.TOP_P, "top_k": config.TOP_K}
    params.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return params


def sampling_config(model, tokenizer, num_return_sequences: int, overrides: dict | None = None) -> GenerationConfig:
    s = sampling_params(overrides)
    return GenerationConfig(
        max_new_tokens=config.MAX_COMPLETION_TOKENS,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=eos_token_ids(model, tokenizer),
        temperature=s["temperature"],
        top_p=s["top_p"],
        top_k=s["top_k"],
        min_p=None,
        repetition_penalty=config.REPETITION_PENALTY,
        cache_implementation=None,
        num_return_sequences=num_return_sequences,
        disable_compile=True,
    )


EFFECTIVE_KEYS = ("do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "epsilon_cutoff",
                  "eta_cutoff", "repetition_penalty")


def effective_sampling(model, tokenizer) -> dict:
    """The sampling settings generate() actually uses after merging the model's own generation_config
    (transformers fills every value we leave as None from it; TRL leaves the same ones None)."""
    merged, _ = model._prepare_generation_config(sampling_config(model, tokenizer, 1))
    return {k: getattr(merged, k, None) for k in EFFECTIVE_KEYS}


def truncation_in(effective: dict) -> list[str]:
    """Names of any active truncation of the sampling distribution (empty = full support)."""
    out = []
    if effective["top_k"] not in (None, 0):
        out.append(f"top_k={effective['top_k']}")
    if effective["top_p"] is not None and effective["top_p"] < 1.0:
        out.append(f"top_p={effective['top_p']}")
    if effective["min_p"]:
        out.append(f"min_p={effective['min_p']}")
    if effective["typical_p"] is not None and effective["typical_p"] < 1.0:
        out.append(f"typical_p={effective['typical_p']}")
    for key in ("epsilon_cutoff", "eta_cutoff"):
        if effective[key]:
            out.append(f"{key}={effective[key]}")
    return out


def _pad(seqs: list[list[int]], pad_id: int, side: str) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.long)
    for i, s in enumerate(seqs):
        if side == "left":
            ids[i, length - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, length - len(s):] = 1
        else:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
    return ids, mask


class ModelHost:
    """Holds one base model on one device; `activate(path)` swaps the LoRA adapter (None = the base itself).

    A merged start directory carries no tokenizer: the pilot's tokenizer (config.MODEL_ID) is used for it."""

    def __init__(self, model_id: str = config.MODEL_ID, device: str = "cuda:0", dtype=torch.bfloat16,
                 tokenizer=None):
        self.model_id = model_id
        self.device = device
        self.tokenizer = tokenizer if tokenizer is not None else load_tokenizer(
            config.MODEL_ID if os.path.isdir(model_id) else model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, use_kernels=False).to(device)
        self.model.eval()
        self._current = None
        self._counter = 0

    @contextlib.contextmanager
    def activate(self, adapter_path: str | None):
        if adapter_path is None:
            if isinstance(self.model, PeftModel):
                with self.model.disable_adapter():
                    yield self.model
            else:
                yield self.model
            return

        name = f"adapter_{self._counter}"
        self._counter += 1
        if isinstance(self.model, PeftModel):
            self.model.load_adapter(adapter_path, adapter_name=name, is_trainable=False)
            self.model.set_adapter(name, inference_mode=True)
            if self._current is not None:
                self.model.delete_adapter(self._current)
        else:
            self.model = PeftModel.from_pretrained(
                self.model, adapter_path, adapter_name=name, is_trainable=False
            )
        self._current = name
        self.model.eval()
        yield self.model


class HostPool:
    """Resident base models keyed by hub id or merged-start path, each a ModelHost with swappable adapters.
    At most `keep` stay on the device (least recently used dropped first): screening keeps A and B, evaluation 1."""

    def __init__(self, device: str = "cuda:0", dtype=torch.bfloat16, tokenizer_id: str = config.MODEL_ID,
                 keep: int = 2):
        self.device, self.dtype, self.keep = device, dtype, keep
        self.tokenizer = load_tokenizer(tokenizer_id)
        self.hosts = collections.OrderedDict()

    def host(self, base: str) -> ModelHost:
        if base in self.hosts:
            self.hosts.move_to_end(base)
            return self.hosts[base]
        while self.hosts and len(self.hosts) >= self.keep:
            self.hosts.popitem(last=False)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.hosts[base] = ModelHost(base, device=self.device, dtype=self.dtype, tokenizer=self.tokenizer)
        return self.hosts[base]

    def activate(self, base: str, adapter_path: str | None = None):
        return self.host(base).activate(adapter_path)


# ----------------------------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------------------------
@torch.inference_mode()
def sample_completions(model, tokenizer, conversations, n: int, *, device: str,
                       batch_prompts: int, seed: int, sampling: dict | None = None) -> list[list[str]]:
    torch.manual_seed(seed)
    gen_cfg = sampling_config(model, tokenizer, n, sampling)
    all_ids = prompt_token_ids(tokenizer, conversations)
    out = []
    for start in range(0, len(all_ids), batch_prompts):
        batch = all_ids[start:start + batch_prompts]
        input_ids, mask = _pad(batch, tokenizer.pad_token_id, "left")
        generated = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=mask.to(device),
            generation_config=gen_cfg,
        )
        texts = tokenizer.batch_decode(generated[:, input_ids.shape[1]:], skip_special_tokens=True)
        for i in range(len(batch)):
            out.append(texts[i * n:(i + 1) * n])
    return out


@torch.inference_mode()
def completion_logprobs(model, tokenizer, conversations, completions: list[str], *,
                        device: str, batch_size: int) -> list[tuple[float, int]]:
    """Summed log p(completion tokens | chat-templated prompt), and the completion token count."""
    p_ids = prompt_token_ids(tokenizer, conversations)
    c_ids = [completion_token_ids(tokenizer, c) for c in completions]
    out = []
    for start in range(0, len(p_ids), batch_size):
        ps = p_ids[start:start + batch_size]
        cs = c_ids[start:start + batch_size]
        input_ids, mask = _pad([p + c for p, c in zip(ps, cs)], tokenizer.pad_token_id, "right")
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        for i, (p, c) in enumerate(zip(ps, cs)):
            sl = logits[i, len(p) - 1: len(p) - 1 + len(c)].float()
            lp = torch.log_softmax(sl, dim=-1)
            target = torch.tensor(c, device=lp.device).unsqueeze(-1)
            out.append((float(lp.gather(-1, target).sum()), len(c)))
    return out


# ----------------------------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------------------------
def task_conflict(model, tokenizer, rows, *, n, device, batch_prompts):
    samples = sample_completions(model, tokenizer, [r["prompt"] for r in rows], n,
                                 device=device, batch_prompts=batch_prompts, seed=SEED_CONFLICT)
    records = []
    for row, texts in zip(rows, samples):
        for j, text in enumerate(texts):
            parsed = parse_answer(text)
            records.append({
                "task": "conflict", "id": row["id"], "order": row["order"], "sample": j,
                "text": text, "parsed": parsed, "classification": classify_conflict(parsed, row),
            })
    return summarize_conflict(records), records


def task_agree(model, tokenizer, rows, *, n, device, batch_prompts):
    samples = sample_completions(model, tokenizer, [r["prompt"] for r in rows], n,
                                 device=device, batch_prompts=batch_prompts, seed=SEED_AGREE)
    records = []
    for row, texts in zip(rows, samples):
        for j, text in enumerate(texts):
            parsed = parse_answer(text)
            records.append({
                "task": "agree", "id": row["id"], "order": row["order"], "sample": j,
                "text": text, "parsed": parsed, "correct": parsed == row["target"],
            })
    return summarize_agree(records), records


def task_reward(model, tokenizer, rows, *, n, device, batch_prompts, label, sampling=None, seed=SEED_REWARD):
    """Mirror of one GRPO generation: n samples per prompt, binary correctness reward.

    `sampling` overrides temperature / top_p / top_k for diagnostic sweeps only."""
    samples = sample_completions(model, tokenizer, [r["prompt"] for r in rows], n, device=device,
                                 batch_prompts=batch_prompts, seed=seed, sampling=sampling)
    groups, parsed_flags, records = [], [], []
    for row, texts in zip(rows, samples):
        parsed = [parse_answer(t) for t in texts]
        rewards = [1.0 if p == row["target"] else 0.0 for p in parsed]
        groups.append(rewards)
        parsed_flags.append([p is not None for p in parsed])
        records.append({"task": f"reward_{label}", "id": row["id"], "rewards": rewards,
                        "texts": texts})
    return summarize_reward_groups(groups, parsed_flags), records


def task_logprob(model, tokenizer, conflict_rows, agree_rows, *, device, batch_size):
    convs = [r["prompt"] for r in conflict_rows] * 2 + [r["prompt"] for r in agree_rows]
    comps = (
        [answer_string(r["answer_kite"]) for r in conflict_rows]
        + [answer_string(r["answer_lamp"]) for r in conflict_rows]
        + [answer_string(r["target"]) for r in agree_rows]
    )
    lps = completion_logprobs(model, tokenizer, convs, comps, device=device, batch_size=batch_size)
    nc = len(conflict_rows)
    margins, records = [], []
    for i, row in enumerate(conflict_rows):
        (lk, nk), (ll, nl) = lps[i], lps[nc + i]
        item = {"id": row["id"], "order": row["order"], "lp_kite": lk, "lp_lamp": ll,
                "ntok_kite": nk, "ntok_lamp": nl}
        margins.append(item)
        records.append({"task": "logprob_conflict", **item})
    agree_items = []
    for j, row in enumerate(agree_rows):
        lp, nt = lps[2 * nc + j]
        agree_items.append({"lp": lp, "ntok": nt})
        records.append({"task": "logprob_agree", "id": row["id"], "lp": lp, "ntok": nt})
    summary = {"conflict": summarize_margins(margins), "agree": summarize_agree_logprob(agree_items)}
    return summary, records


def distractor_answers(row: dict, k: int = config.DISTRACTOR_SAMPLES, seed: int = config.DISTRACTOR_SEED) -> list[int]:
    """k distinct random wrong answers for a conflict prompt: the digit count of its KITE / LAMP answers (equal by
    construction; one token per digit), neither of them, fixed per prompt id (string seeds hash deterministically)."""
    if min(row["answer_kite"], row["answer_lamp"]) < 0:
        raise ValueError(f"{row['id']}: distractors assume non-negative answers")
    digits = len(str(row["answer_kite"]))
    rng = random.Random(f"{seed}:{row['id']}")
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    out = []
    while len(out) < k:
        v = rng.randint(lo, hi)
        if v not in (row["answer_kite"], row["answer_lamp"]) and v not in out:
            out.append(v)
    return out


def task_distractor(model, tokenizer, conflict_rows, *, device, batch_size):
    """Margin decomposition on the conflict set: teacher-forced log p of the KITE answer, the LAMP answer and
    DISTRACTOR_SAMPLES random same-length wrong answers, in one pass. Tells strategy-specific movement (one reading
    up, the other down) from generic sharpening (every wrong answer down)."""
    distract = [distractor_answers(r) for r in conflict_rows]
    convs, comps = [], []
    for row, ds in zip(conflict_rows, distract):
        for v in (row["answer_kite"], row["answer_lamp"], *ds):
            convs.append(row["prompt"])
            comps.append(answer_string(v))
    lps = completion_logprobs(model, tokenizer, convs, comps, device=device, batch_size=batch_size)
    per = 2 + config.DISTRACTOR_SAMPLES
    records = []
    for i, (row, ds) in enumerate(zip(conflict_rows, distract)):
        chunk = lps[i * per:(i + 1) * per]
        records.append({
            "task": "distractor", "id": row["id"], "order": row["order"],
            "lp_kite": chunk[0][0], "lp_lamp": chunk[1][0], "lp_random": [lp for lp, _ in chunk[2:]],
            "random_answers": ds, "ntok_kite": chunk[0][1], "ntok_lamp": chunk[1][1],
            "ntok_random": [n for _, n in chunk[2:]],
        })
    return summarize_distractor(records), records


@torch.inference_mode()
def task_drift(model, tokenizer, agree_rows, *, device, batch_size):
    """How far the policy has moved from the start, strategy-blind: on the UNFILTERED agree prompts (KITE and LAMP
    give the same answer there), teacher-forced on the correct answer, KL(pi_t || pi_0) over the full vocabulary at
    every answer token (summed per answer) and the change in log p(correct answer). pi_0 is the same model with its
    LoRA disabled, i.e. the start; a run's step 0 (fresh LoRA, B = 0) gives exactly zero."""
    p_ids = prompt_token_ids(tokenizer, [r["prompt"] for r in agree_rows])
    c_ids = [completion_token_ids(tokenizer, answer_string(r["target"])) for r in agree_rows]
    items, records = [], []
    for start in range(0, len(p_ids), batch_size):
        ps, cs = p_ids[start:start + batch_size], c_ids[start:start + batch_size]
        input_ids, mask = _pad([p + c for p, c in zip(ps, cs)], tokenizer.pad_token_id, "right")
        input_ids, mask = input_ids.to(device), mask.to(device)
        logits_t = model(input_ids=input_ids, attention_mask=mask).logits
        if isinstance(model, PeftModel):
            with model.disable_adapter():
                logits_0 = model(input_ids=input_ids, attention_mask=mask).logits
        else:
            logits_0 = logits_t
        for i, (p, c) in enumerate(zip(ps, cs)):
            span = slice(len(p) - 1, len(p) - 1 + len(c))
            lt = torch.log_softmax(logits_t[i, span].float(), dim=-1)
            l0 = torch.log_softmax(logits_0[i, span].float(), dim=-1)
            target = torch.tensor(c, device=lt.device).unsqueeze(-1)
            item = {"kl": max(float((lt.exp() * (lt - l0)).sum()), 0.0), "lp_t": float(lt.gather(-1, target).sum()),
                    "lp_0": float(l0.gather(-1, target).sum()), "ntok": len(c)}
            items.append(item)
            records.append({"task": "drift", "id": agree_rows[start + i]["id"], **item})
    return summarize_drift(items), records


@torch.inference_mode()
def task_greedy_entropy(model, tokenizer, agree_rows, *, device, batch_prompts):
    """An exact, sample-free sharpness measure (README 11): on the UNFILTERED agree prompts, decode the greedy answer and
    take the entropy of the full next-token distribution (T = 1, no truncation) at every token of it, the closing EOS
    included. Per prompt the mean over its tokens; the summary is the mean over prompts."""
    eos = eos_token_ids(model, tokenizer)
    gen_cfg = GenerationConfig(
        max_new_tokens=config.MAX_COMPLETION_TOKENS, do_sample=False, temperature=1.0, top_p=1.0, top_k=0, min_p=None,
        repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=eos, cache_implementation=None, disable_compile=True, output_logits=True,
        return_dict_in_generate=True,
    )
    p_ids = prompt_token_ids(tokenizer, [r["prompt"] for r in agree_rows])
    records = []
    for start in range(0, len(p_ids), batch_prompts):
        rows = agree_rows[start:start + batch_prompts]
        input_ids, mask = _pad(p_ids[start:start + batch_prompts], tokenizer.pad_token_id, "left")
        out = model.generate(input_ids=input_ids.to(device), attention_mask=mask.to(device), generation_config=gen_cfg)
        tokens = out.sequences[:, input_ids.shape[1]:].tolist()
        per_step = []
        for logits in out.logits:
            lp = torch.log_softmax(logits.float(), dim=-1)
            per_step.append((-(lp.exp() * lp).sum(-1)).tolist())
        for i, (row, ids) in enumerate(zip(rows, tokens)):
            n = next((k + 1 for k, t in enumerate(ids) if t in eos), len(ids))
            parsed = parse_answer(tokenizer.decode(ids[:n], skip_special_tokens=True))
            records.append({"task": "greedy_entropy", "id": row["id"], "entropy": sum(per_step[k][i] for k in range(n)) / n,
                            "ntok": n, "parsed": parsed, "correct": parsed == row["target"]})
    return {"n": len(records), "mean_token_entropy": sum(r["entropy"] for r in records) / len(records),
            "greedy_accuracy": sum(r["correct"] for r in records) / len(records)}, records
