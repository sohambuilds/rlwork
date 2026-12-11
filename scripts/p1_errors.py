"""Phase 1, B2 (docs/P1_spec.md): the error taxonomy of sampled answers on a fixed subset of the training prompts.
Run from the repo root; split over GPUs with --shard / --num-shards.

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/p1_errors.py --shard 0 --num-shards 3

The first KITE-first and the first LAMP-first prompt of every GRPO step (240), 16 samples each at the frozen sampling
settings with one fixed seed (common random numbers across checkpoints), at B2_CHECKPOINTS for the spec's 14 runs.
Each sample is labelled with the spec's first-match category hierarchy. Writes results/P1/errors/<run>/step_<t>.json.
"""

import argparse
import collections
import os
import time

from rl_strategy import p1
from rl_strategy.data import FILTERED_FILE, read_jsonl
from rl_strategy.evaluation import HostPool, sample_completions
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json
from rl_strategy.starts import identity

FILTERED = os.path.join("data", p1.EXP0_DIFFICULTY, FILTERED_FILE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=list(p1.RUNS), choices=list(p1.RUNS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-prompts", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = p1.b2_rows(read_jsonl(FILTERED))
    common = {"spec_sha256": sha256_file(p1.SPEC_PATH), "filtered_sha256": sha256_file(FILTERED),
              "samples": p1.B2_SAMPLES, "seed": p1.SEED_B2}
    jobs = [(run, t, base, path) for run in args.runs for t, base, path in p1.run_models(run, p1.B2_CHECKPOINTS)]
    jobs = jobs[args.shard::args.num_shards]
    todo = []
    for run, t, base, path in jobs:
        out = os.path.join(p1.OUT_DIR, "errors", run, f"step_{t}.json")
        expect = {**common, **identity(base, path), "run": run, "step": t}
        if args.overwrite or not os.path.exists(out) or any(read_json(out).get(k) != v for k, v in expect.items()):
            todo.append((run, t, base, path, out, expect))
    bases = list(dict.fromkeys(j[2] for j in todo))
    todo.sort(key=lambda j: bases.index(j[2]))
    print(f"{len(todo)} of {len(jobs)} step(s) to sample on shard {args.shard}/{args.num_shards}", flush=True)
    if not todo:
        return

    hosts = HostPool(device=args.device, keep=1)
    for run, t, base, path, out, expect in todo:
        t0 = time.time()
        with hosts.activate(base, path) as model:
            samples = sample_completions(model, hosts.tokenizer, [r["prompt"] for r in rows], p1.B2_SAMPLES,
                                         device=args.device, batch_prompts=args.batch_prompts, seed=p1.SEED_B2)
        records, counts = [], collections.Counter()
        for r, texts in zip(rows, samples):
            labels = [p1.sample_category(x, r) for x in texts]
            counts.update(labels)
            records.append({"id": r["id"], "trained_at_step": r["_step"], "order": r["order"],
                            "texts": texts, "labels": labels})
        write_json(out, {**expect, "counts": dict(counts), "records": records, "evaluated": now_iso(),
                         "git": git_state(), "seconds": round(time.time() - t0, 1)})
        total = sum(counts.values())
        print(f"[{run} step {t}] {time.time() - t0:.0f}s  correct {counts['correct'] / total:.3f}  "
              + "  ".join(f"{k} {v}" for k, v in counts.most_common() if k != "correct"), flush=True)


if __name__ == "__main__":
    main()
