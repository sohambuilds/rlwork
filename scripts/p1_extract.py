"""Phase 1 extraction (docs/P1_spec.md): teacher-forced log-probabilities on the frozen Experiment 0 checkpoints.
Run from the repo root; split over GPUs with --shard / --num-shards like evaluate.py.

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p1_extract.py --shard 0 --num-shards 3

For each of the spec's 14 runs and 13 checkpoints (step 0 = the merged start with the run's zero LoRA), on the 512
conflict prompts, writes results/P1/runs/<run>/step_<t>.npz:
    kl_ids [P, 2, L]       token ids of the KITE (0) and LAMP (1) answers `<answer>N</answer>` (-1 padded)
    kl_tok [P, 2, L]       log p of each of those tokens (teacher-forced; NaN padded)
    kl_v   [P, 2, L, 11]   log p of every token of V = digits + "</" at each of those positions
    cand_prompt [N], cand_value [N], cand_ids [N, Lc], cand_tok [N, Lc]   the P1-A2 candidates
and a .json next to it (written last: its presence marks a complete step) with the base / adapter identity, the data
and candidate hashes, the spec's sha256 and the git state. A step is skipped when its .json matches all of those;
--overwrite redoes it. Nothing under data/L3, runs/L3 or results/L3 is written.
"""

import argparse
import os
import time

import numpy as np
import torch

from rl_strategy import p1
from rl_strategy.data import read_jsonl
from rl_strategy.evaluation import HostPool, _pad, completion_token_ids, distractor_answers, prompt_token_ids
from rl_strategy.provenance import git_state, now_iso, package_versions, read_json, sha256_file, write_json
from rl_strategy.starts import identity
from rl_strategy.task import answer_string

CONFLICT = os.path.join("data", p1.EXP0_DIFFICULTY, "conflict_eval.jsonl")


@torch.inference_mode()
def score(model, tok, rows, cands, v_ids, *, device: str, batch_size: int) -> dict:
    """Teacher-forced per-token log p of y_K, y_L and every candidate; log p over V along y_K and y_L."""
    p_ids = prompt_token_ids(tok, [r["prompt"] for r in rows])
    seqs = []  # (row, kind, completion ids); kind 0 = y_K, 1 = y_L, 2 = candidate
    for i, r in enumerate(rows):
        seqs.append((i, 0, completion_token_ids(tok, answer_string(r["answer_kite"]))))
        seqs.append((i, 1, completion_token_ids(tok, answer_string(r["answer_lamp"]))))
        seqs += [(i, 2, completion_token_ids(tok, answer_string(v))) for v in cands[i]]
    n_p = len(rows)
    L = max(len(c) for _, k, c in seqs if k < 2)
    Lc = max(len(c) for _, k, c in seqs if k == 2)
    n_c = sum(k == 2 for _, k, _ in seqs)
    out = {
        "kl_ids": np.full((n_p, 2, L), -1, np.int32), "kl_tok": np.full((n_p, 2, L), np.nan, np.float32),
        "kl_v": np.full((n_p, 2, L, len(v_ids)), np.nan, np.float32),
        "cand_prompt": np.zeros(n_c, np.int32), "cand_value": np.zeros(n_c, np.int64),
        "cand_ids": np.full((n_c, Lc), -1, np.int32), "cand_tok": np.full((n_c, Lc), np.nan, np.float32),
    }
    v_index = torch.tensor(v_ids, device=device)
    cand_row = [(i, v) for i in range(n_p) for v in cands[i]]  # the candidates in sequence order
    ci = 0
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start:start + batch_size]
        input_ids, mask = _pad([p_ids[i] + c for i, _, c in batch], tok.pad_token_id, "right")
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        for b, (i, kind, c) in enumerate(batch):
            n_prompt = len(p_ids[i])
            lp = torch.log_softmax(logits[b, n_prompt - 1:n_prompt - 1 + len(c)].float(), dim=-1)
            tok_lp = lp.gather(-1, torch.tensor(c, device=lp.device).unsqueeze(-1))[:, 0].cpu().numpy()
            if kind < 2:
                out["kl_ids"][i, kind, :len(c)] = c
                out["kl_tok"][i, kind, :len(c)] = tok_lp
                out["kl_v"][i, kind, :len(c)] = lp[:, v_index].cpu().numpy()
            else:
                row_i, value = cand_row[ci]
                assert row_i == i
                out["cand_prompt"][ci] = i
                out["cand_value"][ci] = value
                out["cand_ids"][ci, :len(c)] = c
                out["cand_tok"][ci, :len(c)] = tok_lp
                ci += 1
    assert ci == n_c
    return out


def is_done(json_path: str, expect: dict) -> bool:
    if not os.path.exists(json_path):
        return False
    old = read_json(json_path)
    npz = json_path[:-len(".json")] + ".npz"
    return (all(old.get(k) == v for k, v in expect.items()) and os.path.exists(npz)
            and sha256_file(npz) == old.get("npz_sha256"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=list(p1.RUNS), choices=list(p1.RUNS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = read_jsonl(CONFLICT)
    spec_sha = sha256_file(p1.SPEC_PATH)
    cands = [p1.candidate_values(r, distractor_answers(r)) for r in rows]
    common = {"spec_sha256": spec_sha, "conflict_sha256": sha256_file(CONFLICT),
              "candidates_sha256": p1.candidates_fingerprint(cands)}

    jobs = [(run, t, base, path) for run in args.runs for t, base, path in p1.run_models(run)]
    jobs = jobs[args.shard::args.num_shards]
    todo = []
    for run, t, base, path in jobs:
        out_json = os.path.join(p1.OUT_DIR, "runs", run, f"step_{t}.json")
        expect = {**common, **identity(base, path), "run": run, "step": t}
        if args.overwrite or not is_done(out_json, expect):
            todo.append((run, t, base, path, out_json, expect))
    bases = list(dict.fromkeys(j[2] for j in todo))
    todo.sort(key=lambda j: bases.index(j[2]))
    print(f"{len(todo)} of {len(jobs)} step(s) to extract on shard {args.shard}/{args.num_shards}; "
          f"{sum(map(len, cands))} candidates on {len(rows)} prompts", flush=True)
    if not todo:
        return

    hosts = HostPool(device=args.device, keep=1)
    tok = hosts.tokenizer
    v_ids = p1.v_token_ids(tok)
    for run, t, base, path, out_json, expect in todo:
        t0 = time.time()
        with hosts.activate(base, path) as model:
            arrays = score(model, tok, rows, cands, v_ids, device=args.device, batch_size=args.batch_size)
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        npz = out_json[:-len(".json")] + ".npz"
        tmp = npz + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, npz)
        write_json(out_json, {**expect, "v_ids": v_ids, "n_candidates": int(len(arrays["cand_value"])),
                              "npz_sha256": sha256_file(npz), "evaluated": now_iso(), "git": git_state(),
                              "packages": package_versions(), "seconds": round(time.time() - t0, 1)})
        lk = np.nansum(arrays["kl_tok"][:, 0], axis=1).mean()
        ll = np.nansum(arrays["kl_tok"][:, 1], axis=1).mean()
        print(f"[{run} step {t}] {time.time() - t0:.0f}s  mean log p KITE {lk:.3f}  LAMP {ll:.3f}", flush=True)


if __name__ == "__main__":
    main()
