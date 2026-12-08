"""Boundary screening of the RL pool under both warm starts (README section 4). Run from the repo root.

    # one process per GPU; chunks k = shard, shard+3, ... ; stops once the screened prefix suffices
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/screen.py run --difficulty L3 --shard 0 --num-shards 3
    uv run python scripts/screen.py status --difficulty L3
    uv run python scripts/screen.py select --difficulty L3      # writes the filtered set, once

Reads the starts from results/<d>/selected_starts.json. Each chunk is written atomically to
results/<d>/screen/chunk_NNNN.json and reused only if it matches the current pool chunk, both start
adapters (sha256), the sample counts, the seeds and the sampling settings, so the run is resumable and
a changed start is never mixed with old results. See src/rl_strategy/screening.py for the rule.
"""

import argparse
import os
import sys
import time

from rl_strategy import config
from rl_strategy.data import (
    FILTERED_FILE,
    POOL_FILE,
    experiment_dir,
    interleave_orders,
    read_jsonl,
    verify_filtered_files,
    write_filtered,
)
from rl_strategy.evaluation import sampling_params
from rl_strategy.provenance import now_iso, read_json, sha256_file, write_json
from rl_strategy.screening import (
    chunk_slices,
    collect,
    expected_header,
    in_band,
    load_chunk,
    screen_chunk,
    stale_chunks,
    start_identity,
    write_chunk,
)


def setup(difficulty):
    pool = read_jsonl(os.path.join(experiment_dir(difficulty), POOL_FILE))
    sel_path = os.path.join("results", difficulty, "selected_starts.json")
    if not os.path.exists(sel_path):
        sys.exit(f"{sel_path} missing: run choose.py starts first")
    starts = start_identity(read_json(sel_path))
    sampling = sampling_params()
    slices = chunk_slices(len(pool))
    headers = [expected_header(k, pool[s:e], starts, sampling) for k, (s, e) in enumerate(slices)]
    screen_dir = os.path.join("results", difficulty, "screen")
    return pool, starts, slices, headers, screen_dir


def load_all(screen_dir, headers):
    return [load_chunk(screen_dir, k, h) for k, h in enumerate(headers)]


def fmt_rate(x):
    return "  -  " if x is None else f"{x:.3f}"


def report(c, n_chunks):
    s = c["stats"]
    done = s["chunks_complete_prefix"]
    print(f"contiguous screened prefix: {done}/{n_chunks} chunks = {s['prompts_screened']} prompts")
    print(f"  cheap survivors (mixed under A or B, of {config.SCREEN_CHEAP_SAMPLES}): {s['survivors']} "
          f"({fmt_rate(s['survivor_rate'])})   parse rate cheap {fmt_rate(s['cheap_parse_rate'])} "
          f"strict {fmt_rate(s['strict_parse_rate'])}")
    lo, hi = config.SCREEN_BAND
    print(f"  in band {lo}..{hi} of {config.SCREEN_STRICT_SAMPLES}: A {s['band_A']}  B {s['band_B']}  "
          f"both {s['band_both']}  (boundary yield {fmt_rate(s['boundary_yield'])} of screened prompts)")
    for side in ("A", "B"):
        print(f"  strict correct-count histogram {side}: "
              + " ".join(f"{i}:{v}" for i, v in enumerate(s[f"strict_hist_{side}"])))
    print(f"  collected KL {len(c['kl'])}/{c['need_per_order']}  LK {len(c['lk'])}/{c['need_per_order']}")
    if c["enough"]:
        print(f"ENOUGH: the selection is fixed by chunks 0..{c['last_chunk_used']}")
    elif s["boundary_yield"]:
        missing = max(c["need_per_order"] - len(c["kl"]), c["need_per_order"] - len(c["lk"]))
        per_chunk = s["band_both"] / done / 2  # per cue order
        est = done + int(missing / per_chunk) + 1 if per_chunk else None
        print(f"not enough yet; at this yield about {est} of {n_chunks} chunks are needed")
        if est is not None and est > n_chunks:
            print("WARNING: the pool is too small at this yield. Raise N_RL_POOL in config.py and rerun "
                  "make_data.py (the existing pool rows and screened chunks stay valid).")


def cmd_run(args):
    pool, starts, slices, headers, screen_dir = setup(args.difficulty)
    stale = stale_chunks(screen_dir, headers)
    if stale:
        print(f"chunks {stale} on disk do not match the current pool/starts/settings; they will be redone")
    host = None
    mine = list(range(args.shard, len(slices), args.num_shards))
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} chunks of {config.SCREEN_CHUNK} prompts")
    t_start, n_done = time.time(), 0
    for k in mine:
        c = collect(pool, load_all(screen_dir, headers))
        if c["enough"] and k > c["last_chunk_used"]:
            print(f"selection already fixed by chunks 0..{c['last_chunk_used']}; stopping")
            break
        if load_chunk(screen_dir, k, headers[k]) is not None:
            continue
        if host is None:
            from rl_strategy.evaluation import ModelHost

            host = ModelHost(device=args.device)
        s, e = slices[k]
        payload = screen_chunk(host, k, pool[s:e], starts, headers[k], device=args.device,
                               batch_prompts=args.batch_prompts)
        write_chunk(screen_dir, payload)
        n_done += 1
        per = (time.time() - t_start) / n_done
        strict = payload["results"]["strict"]
        both = sum(in_band(a) and in_band(b) for a, b in zip(strict["A"]["correct"], strict["B"]["correct"]))
        print(f"[chunk {k}] {payload['seconds']}s  survivors {len(payload['survivors'])}/{e - s}  "
              f"in band under both {both}   (~{per / 60:.1f} min/chunk on this GPU)", flush=True)
    report(collect(pool, load_all(screen_dir, headers)), len(slices))


def cmd_status(args):
    pool, _, slices, headers, screen_dir = setup(args.difficulty)
    payloads = load_all(screen_dir, headers)
    done = [k for k, p in enumerate(payloads) if p is not None]
    stale = stale_chunks(screen_dir, headers)
    print(f"chunks complete: {len(done)}/{len(slices)}" + (f"   STALE on disk: {stale}" if stale else ""))
    report(collect(pool, payloads), len(slices))


def cmd_select(args):
    pool, starts, slices, headers, screen_dir = setup(args.difficulty)
    c = collect(pool, load_all(screen_dir, headers))
    report(c, len(slices))
    if not c["enough"]:
        sys.exit("\nNot enough boundary prompts yet: finish (or extend) screening first.")
    out = experiment_dir(args.difficulty)
    if os.path.exists(os.path.join(out, FILTERED_FILE)) and not args.overwrite:
        sys.exit(f"\n{out}/{FILTERED_FILE} already exists. Selection happens once; pass --overwrite only if "
                 "the starts or the pool changed.")
    rows = interleave_orders(c["kl"], c["lk"])
    paths = write_filtered(args.difficulty, rows)
    print()
    for line in verify_filtered_files(args.difficulty):
        print("PASS:", line)
    hashes = {os.path.basename(p): sha256_file(p) for p in paths}
    write_json(os.path.join("results", args.difficulty, "screen", "selection.json"), {
        "difficulty": args.difficulty,
        "selected": now_iso(),
        "rule": {"cheap_samples": config.SCREEN_CHEAP_SAMPLES, "strict_samples": config.SCREEN_STRICT_SAMPLES,
                 "band": list(config.SCREEN_BAND), "chunk": config.SCREEN_CHUNK,
                 "cheap_keep": "mixed under A or B", "strict_keep": "in band under A and B"},
        "starts": starts,
        "sampling": sampling_params(),
        "pool_sha256": sha256_file(os.path.join(out, POOL_FILE)),
        "chunks_used": c["last_chunk_used"] + 1,
        "stats": c["stats"],
        "sha256": hashes,
    })
    for name, h in hashes.items():
        print(f"  {h}  {out}/{name}".replace(os.sep, "/"))
    print(f"wrote results/{args.difficulty}/screen/selection.json")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--shard", type=int, default=0)
    p_run.add_argument("--num-shards", type=int, default=1)
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--batch-prompts", type=int, default=64,
                       help="prompts per generate() call in the 8-sample stage (half that in the 16-sample stage)")
    p_status = sub.add_parser("status")
    p_select = sub.add_parser("select")
    p_select.add_argument("--overwrite", action="store_true")
    for p in (p_run, p_status, p_select):
        p.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    args = parser.parse_args()
    {"run": cmd_run, "status": cmd_status, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    main()
