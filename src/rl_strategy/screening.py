"""Boundary screening of the RL pool (README section 4).

Why: the policy's per-prompt outcomes are bimodal (almost always right or almost always wrong), so a
random agree prompt usually gives a GRPO group with identical rewards and no advantage signal. GRPO
therefore trains on prompts at the boundary of BOTH warm starts.

The pool (data/<d>/rl_pool.jsonl: agree prompts in a fixed random order, alternating KL/LK) is processed
in chunks of SCREEN_CHUNK prompts. For chunk k:

    cheap   SCREEN_CHEAP_SAMPLES samples per prompt under A and under B
            -> survivors: outcomes mixed (0 < correct < n) under A OR B
    strict  SCREEN_STRICT_SAMPLES samples per survivor under A and under B
            -> in the boundary set iff SCREEN_BAND[0] <= correct <= SCREEN_BAND[1] under BOTH

The training set is the first N_RL_TRAIN/2 boundary prompts of each cue order in pool order, interleaved
KL, LK, KL, ... It depends only on the pool order and the per-chunk results: screening more chunks than
needed, or spreading chunks over a different number of GPUs, cannot change it. Seeds are fixed per
(stage, chunk) and shared by A and B (common random numbers).

The starts are the two MERGED start models (results/<d>/rl_starts.json, README section 2c), both resident.

Selection happens once. The confirmation (evaluate.py --tasks train_reward, a different seed) judges the
frozen set as a whole and is never used to drop individual prompts.
"""

import hashlib
import json
import os
import time

from . import config
from .task import parse_answer

SIDES = ("A", "B")
STAGES = ("cheap", "strict")
# Per chunk: base * 1000 + chunk index, shared by both starts. Distinct from every evaluation seed.
SEED_SCREEN = {"cheap": config.SEED + 201, "strict": config.SEED + 202}


# ----------------------------------------------------------------------------------------
# Pure helpers (unit-tested on CPU)
# ----------------------------------------------------------------------------------------
def chunk_slices(n_pool: int, size: int = config.SCREEN_CHUNK) -> list[tuple[int, int]]:
    return [(s, min(s + size, n_pool)) for s in range(0, n_pool, size)]


def rows_fingerprint(rows: list[dict]) -> str:
    """Identity of a list of prompts (ids, prompt text and target)."""
    payload = json.dumps([[r["id"], r["prompt"][0]["content"], r["target"]] for r in rows])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_seed(stage: str, k: int) -> int:
    return SEED_SCREEN[stage] * 1000 + k


def mixed(count: int, n: int) -> bool:
    return 0 < count < n


def in_band(count: int, band: tuple[int, int] = config.SCREEN_BAND) -> bool:
    return band[0] <= count <= band[1]


def survivors(ids: list[str], cheap_a: list[int], cheap_b: list[int], n: int) -> list[str]:
    return [i for i, ca, cb in zip(ids, cheap_a, cheap_b) if mixed(ca, n) or mixed(cb, n)]


def start_identity(rl: dict) -> dict:
    """{'A': {'path', 'sha256'}, 'B': ...}: the merged start models and their weights identity, from
    results/<d>/rl_starts.json."""
    return {side: {"path": rl[side]["model"], "sha256": rl[side]["weights_sha256"]} for side in SIDES}


def expected_header(k: int, chunk_rows: list[dict], starts: dict, sampling: dict) -> dict:
    """Everything a stored chunk result must match to be reused."""
    return {
        "chunk": k,
        "rows_sha256": rows_fingerprint(chunk_rows),
        "start_sha256": {side: starts[side]["sha256"] for side in SIDES},
        "sampling": sampling,
        "cheap": {"n": config.SCREEN_CHEAP_SAMPLES, "seed": chunk_seed("cheap", k)},
        "strict": {"n": config.SCREEN_STRICT_SAMPLES, "seed": chunk_seed("strict", k)},
    }


def matches(payload: dict, header: dict) -> bool:
    return all(payload.get(key) == value for key, value in header.items())


def chunk_path(screen_dir: str, k: int) -> str:
    return os.path.join(screen_dir, f"chunk_{k:04d}.json")


def load_chunk(screen_dir: str, k: int, header: dict) -> dict | None:
    path = chunk_path(screen_dir, k)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return payload if matches(payload, header) else None


def stale_chunks(screen_dir: str, headers: list[dict]) -> list[int]:
    """Chunk files on disk that do not match the current pool / starts / settings."""
    out = []
    for k, header in enumerate(headers):
        if os.path.exists(chunk_path(screen_dir, k)) and load_chunk(screen_dir, k, header) is None:
            out.append(k)
    return out


def collect(pool: list[dict], payloads: list[dict | None], n_target: int = config.N_RL_TRAIN) -> dict:
    """Walk the contiguous prefix of completed chunks in pool order; gather boundary prompts per order.

    Returns kl/lk lists (pool rows, pool order), whether n_target/2 of each were reached, the chunks
    walked, and yield statistics over the walked prefix."""
    need = n_target // 2
    by_id = {r["id"]: r for r in pool}
    kl, lk = [], []
    stats = {"chunks_complete_prefix": 0, "prompts_screened": 0, "survivors": 0,
             "band_A": 0, "band_B": 0, "band_both": 0,
             "strict_hist_A": [0] * (config.SCREEN_STRICT_SAMPLES + 1),
             "strict_hist_B": [0] * (config.SCREEN_STRICT_SAMPLES + 1),
             "cheap_parse": [0, 0], "strict_parse": [0, 0]}
    last_chunk = None
    for k, p in enumerate(payloads):
        if p is None:
            break
        stats["chunks_complete_prefix"] = k + 1
        stats["prompts_screened"] += len(p["ids"])
        stats["survivors"] += len(p["survivors"])
        for stage in STAGES:
            for side in SIDES:
                parsed = p["results"][stage][side]["parsed"]
                stats[f"{stage}_parse"][0] += sum(parsed)
                stats[f"{stage}_parse"][1] += p[stage]["n"] * len(parsed)
        strict = p["results"]["strict"]
        for j, pid in enumerate(p["survivors"]):
            ca, cb = strict["A"]["correct"][j], strict["B"]["correct"][j]
            stats["strict_hist_A"][ca] += 1
            stats["strict_hist_B"][cb] += 1
            stats["band_A"] += in_band(ca)
            stats["band_B"] += in_band(cb)
            stats["band_both"] += in_band(ca) and in_band(cb)
            if in_band(ca) and in_band(cb):
                target = kl if by_id[pid]["order"] == "KL" else lk
                if len(target) < need:
                    target.append(by_id[pid])
                    last_chunk = k
    stats["cheap_parse_rate"] = _rate(*stats.pop("cheap_parse"))
    stats["strict_parse_rate"] = _rate(*stats.pop("strict_parse"))
    screened = stats["prompts_screened"]
    stats["survivor_rate"] = _rate(stats["survivors"], screened)
    stats["boundary_yield"] = _rate(stats["band_both"], screened)
    return {"kl": kl, "lk": lk, "need_per_order": need,
            "enough": len(kl) >= need and len(lk) >= need,
            "last_chunk_used": last_chunk, "stats": stats}


def _rate(num, den):
    return num / den if den else None


# ----------------------------------------------------------------------------------------
# Sampling (torch)
# ----------------------------------------------------------------------------------------
def _correct_counts(model, tokenizer, rows, n, *, seed, device, batch_prompts):
    from .evaluation import sample_completions

    samples = sample_completions(model, tokenizer, [r["prompt"] for r in rows], n, device=device,
                                 batch_prompts=batch_prompts, seed=seed)
    correct, parsed = [], []
    for row, texts in zip(rows, samples):
        answers = [parse_answer(t) for t in texts]
        correct.append(sum(a == row["target"] for a in answers))
        parsed.append(sum(a is not None for a in answers))
    return correct, parsed


def screen_chunk(hosts, k: int, chunk_rows: list[dict], starts: dict, header: dict, *,
                 device: str, batch_prompts: int) -> dict:
    """Cheap stage under A and B, then the strict stage on the survivors. Returns the chunk payload.
    `hosts` is an evaluation.HostPool holding both merged start models."""
    t0 = time.time()
    tok = hosts.tokenizer
    ids = [r["id"] for r in chunk_rows]
    results = {"cheap": {}, "strict": {}}
    # Cheap stage A then B; strict stage B then A. Batches hold ~512 sequences.
    for side in SIDES:
        with hosts.activate(starts[side]["path"]) as model:
            c, p = _correct_counts(model, tok, chunk_rows, header["cheap"]["n"], seed=header["cheap"]["seed"],
                                   device=device, batch_prompts=batch_prompts)
        results["cheap"][side] = {"correct": c, "parsed": p}
    kept = survivors(ids, results["cheap"]["A"]["correct"], results["cheap"]["B"]["correct"],
                     header["cheap"]["n"])
    by_id = {r["id"]: r for r in chunk_rows}
    kept_rows = [by_id[i] for i in kept]
    for side in ("B", "A"):
        c, p = [], []
        if kept_rows:
            with hosts.activate(starts[side]["path"]) as model:
                c, p = _correct_counts(model, tok, kept_rows, header["strict"]["n"],
                                       seed=header["strict"]["seed"], device=device,
                                       batch_prompts=max(1, batch_prompts // 2))
        results["strict"][side] = {"correct": c, "parsed": p}
    return {
        **header,
        "ids": ids,
        "survivors": kept,
        "results": results,
        "starts": starts,
        "batch_prompts": batch_prompts,
        "seconds": round(time.time() - t0, 1),
    }


def write_chunk(screen_dir: str, payload: dict) -> str:
    """Atomic write, so an interrupted run never leaves a half-written chunk behind."""
    os.makedirs(screen_dir, exist_ok=True)
    path = chunk_path(screen_dir, payload["chunk"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f)
    os.replace(tmp, path)
    return path
