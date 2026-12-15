"""SFT data-order seeds for Experiment 0's control: 5 GRPO seeds against 5 SFT seeds (README 10.8, where the rule was
written down before any run; src/rl_strategy/sft_seeds.py). Run from the repo root.

    train      every run of a shard, each in its own process on the visible GPU (logs runs/E0_sft_seeds/<run>.log;
               finished runs are skipped): sftctl_<A|B>_o<k>, k = 0 .. 5. k = 0 is the original order (a reproduction
               check of the frozen control), k = 1 .. 5 are the data-order seeds
    train-one  one run (what `train` launches)
    verify     after training, before evaluation: provenance, start, init, LR, steps, data, the order seed, the prompts
               fed at every step, the checkpoints, and whether k = 0 reproduces the frozen control's final adapter;
               writes results/E0_sft_seeds/verified.json; CPU
    report     the pre-specified comparison and the margin-vs-sharpness curves; needs `e0_sharpness.py collect`'s table;
               writes results/E0_sft_seeds/report.json and plots/E0_sft_seeds/sft_seeds.png; CPU

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/e0_sft_seeds.py train --shard 0 --num-shards 2
    uv run python scripts/e0_sft_seeds.py verify
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 \
        --run-dir runs/E0_sft_seeds/sftctl_[AB]_o[1-5] --tasks logprob agree distractor drift --shard 0 --num-shards 2
    uv run python scripts/e0_sft_seeds.py report
"""

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import e0_sharpness as e0  # noqa: E402
from freeze import FROZEN_MANIFEST_SHA256  # noqa: E402

from rl_strategy import config, sft_seeds  # noqa: E402
from rl_strategy.data import CONTROL_FILE, FILTERED_FILE, read_jsonl  # noqa: E402
from rl_strategy.metrics import matched_difference, time_average  # noqa: E402
from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json  # noqa: E402

D = sft_seeds.DIFFICULTY
DATA = os.path.join("data", D)
VERIFIED = os.path.join(sft_seeds.RESULTS, "verified.json")
CURVE_X = ("agree_h2", "kl", "agree_p")  # the two sharpness axes of README 10.7, and competence for contrast
STEP0_TOL = 1e-3  # nats: step 0 is the same model in every run of a start
ADAPTER = "adapter_model.safetensors"


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def finished(name: str) -> bool:
    return os.path.exists(os.path.join(sft_seeds.RUNS, name, "final", ADAPTER))


def cmd_train(args, parser):
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= --shard < --num-shards")
    names = sft_seeds.all_runs()[args.shard::args.num_shards]
    os.makedirs(sft_seeds.RUNS, exist_ok=True)
    failed = []
    for name in names:
        if finished(name):
            print(f"[{name}] already trained, skipping", flush=True)
            continue
        log = os.path.join(sft_seeds.RUNS, f"{name}.log")
        print(f"[{name}] training, log {log}", flush=True)
        with open(log, "w") as fh:
            code = subprocess.run([sys.executable, __file__, "train-one", "--name", name], stdout=fh,
                                  stderr=subprocess.STDOUT).returncode
        if code:
            print(f"[{name}] FAILED (exit {code}); last lines of {log}:", flush=True)
            with open(log) as fh:
                print("".join("    " + line for line in fh.readlines()[-25:]), flush=True)
            failed.append(name)
        else:
            print(f"[{name}] finished", flush=True)
    if failed:
        raise SystemExit(f"failed: {failed}. Delete their run dirs and re-run this shard; finished runs are skipped.")
    print(f"shard {args.shard}/{args.num_shards} done: {names}")


def cmd_train_one(args, parser):
    try:
        side, k = sft_seeds.parse_run(args.name)
    except ValueError as e:
        parser.error(str(e))
    from rl_strategy.starts import load_rl_starts
    from rl_strategy.training import train_sft_control

    dataset = os.path.join(DATA, CONTROL_FILE)
    filtered = read_jsonl(os.path.join(DATA, FILTERED_FILE))
    if [r["prompt"] for r in read_jsonl(dataset)] != [r["prompt"] for r in filtered]:
        raise SystemExit(f"{dataset} is not the prompts of {FILTERED_FILE} in the same order")
    seed = sft_seeds.order_seed(k)
    rl = load_rl_starts(D)
    start, init = rl[side], rl["lora_init"]
    print("saved", train_sft_control(
        start["model"], init["path"], dataset, os.path.join(sft_seeds.RUNS, args.name),
        row_ids=[r["id"] for r in filtered], max_steps=config.CONTROL_STEPS, lr=config.CONTROL_LR,
        purpose=sft_seeds.PURPOSE, order_seed=seed,
        row_order=None if seed is None else sft_seeds.row_order([r["order"] for r in filtered], seed),
        expected_start_sha256=start["weights_sha256"], expected_init_sha256=init["sha256"]))


# --------------------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------------------
def verify_run(name: str, ref: dict) -> tuple[list[dict], dict]:
    """(checks, info) of one run; ref: the frozen manifest, the starts, the filtered rows and the main runs' init."""
    from verify_runs import checkpoints

    from rl_strategy.runlogs import prompt_ids
    from rl_strategy.training import checkpoint_steps

    side, k = sft_seeds.parse_run(name)
    run_dir = os.path.join(sft_seeds.RUNS, name)
    checks = []

    def check(what, ok, detail=""):
        checks.append({"check": what, "ok": bool(ok), "detail": str(detail)})

    meta_path = os.path.join(run_dir, "run_meta.json")
    if not os.path.exists(meta_path):
        check("trained", False, f"{meta_path} missing")
        return checks, {}
    meta, frozen, rl = read_json(meta_path), ref["manifest"]["config"], ref["starts"]
    git = meta.get("git") or {}
    check("clean tree", git.get("dirty") is False, f"{git.get('commit')} dirty={git.get('dirty')}")
    check("kind and purpose", (meta.get("kind"), meta.get("purpose")) == ("sft_control", sft_seeds.PURPOSE),
          f"{meta.get('kind')} / {meta.get('purpose')}")
    check("gated start", meta.get("start_weights_sha256") == rl[side]["weights_sha256"], meta.get("start_model"))
    check("shared LoRA init file", meta.get("lora_init_sha256") == rl["lora_init"]["sha256"], meta.get("lora_init"))
    loaded = meta.get("lora_init_loaded_sha256")
    check("same fresh LoRA as the main runs", loaded is not None and loaded == ref["lora_init_loaded_sha256"], loaded)
    lr, steps = meta.get("lr"), frozen["CONTROL_STEPS"]
    check("frozen LR", lr is not None and math.isclose(lr, frozen["CONTROL_LR"], rel_tol=1e-9), lr)
    check("frozen steps", meta.get("max_steps") == steps, meta.get("max_steps"))
    check("one process", meta.get("world_size") == 1, meta.get("world_size"))
    check("frozen data", meta.get("dataset_sha256") == ref["manifest"]["data_sha256"].get(CONTROL_FILE), CONTROL_FILE)
    seed = sft_seeds.order_seed(k)
    check("order seed", meta.get("order_seed") == seed, f"{meta.get('order_seed')} (expected {seed})")

    begin_path = os.path.join(run_dir, "train_begin.json")
    begin = read_json(begin_path) if os.path.exists(begin_path) else {}
    check("fresh state at train begin", begin.get("global_step") == 0 and begin.get("optimizer_state_entries") == 0
          and begin.get("trainable_sha256") == loaded, begin or f"{begin_path} missing")

    ids = [r["id"] for r in ref["filtered"]]
    if seed is not None:
        ids = [ids[i] for i in sft_seeds.row_order([r["order"] for r in ref["filtered"]], seed)]
    n = frozen["PROMPTS_PER_STEP"]
    by_step, _ = prompt_ids(run_dir)
    want = {s: ids[(s - 1) * n:s * n] for s in range(1, steps + 1)}
    bad = [s for s in want if by_step.get(s) != want[s]]
    check("the expected prompts at every step", not bad and set(by_step) == set(want),
          f"{len(want) - len(bad)}/{len(want)} steps as expected; first bad {bad[:5]}")

    schedule = checkpoint_steps(steps)
    have = checkpoints(run_dir)
    check("scheduled checkpoints", have == schedule, have)
    state = os.path.join(run_dir, "trainer_state.json")
    reached = read_json(state).get("global_step") if os.path.exists(state) else None
    check("reached the last step", reached == steps and finished(name), f"global_step {reached}")
    info = {"start": side, "k": k, "order_seed": seed, "steps": [0, *schedule], "commit": git.get("commit")}
    if have == schedule and finished(name):
        info["adapters"] = {str(s): sha256_file(os.path.join(run_dir, f"checkpoint-{s}", ADAPTER)) for s in schedule}
        info["final_sha256"] = sha256_file(os.path.join(run_dir, "final", ADAPTER))
    return checks, info


def cmd_verify(args, parser):
    from rl_strategy.starts import load_rl_starts

    frozen = e0.FrozenInputs()
    d = os.path.join("results", D)
    ref = {"manifest": read_json(frozen.path(os.path.join(d, "manifest.json"))), "starts": load_rl_starts(D),
           "filtered": read_jsonl(frozen.path(os.path.join(DATA, FILTERED_FILE))),
           "lora_init_loaded_sha256": read_json(frozen.path(os.path.join(d, "runs_verified.json")))[
               "lora_init_loaded_sha256"]}
    frozen.path(os.path.join(DATA, CONTROL_FILE))
    report = {}
    for name in sft_seeds.all_runs():
        checks, info = verify_run(name, ref)
        ok = all(c["ok"] for c in checks)
        report[name] = {"passed": ok, "checks": checks, **info}
        print(f"{name:<14} {'PASS' if ok else 'FAIL'}")
        for c in checks:
            if not c["ok"]:
                print(f"    FAIL {c['check']}: {c['detail']}")
    finals = {}
    for name, r in report.items():
        if r.get("k", 0) and r.get("final_sha256"):
            finals.setdefault(r["final_sha256"], []).append(name)
    distinct = all(len(v) == 1 for v in finals.values())
    print(f"every seed ends at its own adapter: {'PASS' if distinct else 'FAIL'}")
    reproduction = {}
    for side in sft_seeds.STARTS:
        want = frozen.files[f"runs/{D}/sftctl_{side}/final/{ADAPTER}"]["sha256"]
        got = report[sft_seeds.run_name(side, 0)].get("final_sha256")
        reproduction[side] = got == want
        print(f"k = 0 reproduces the frozen sftctl_{side}: "
              + ("yes, the final adapter is byte-identical" if got == want else
                 "NO. The setup is not numerically the one of 2026-12-10; say so wherever the seeds are used"))
    passed = distinct and all(r["passed"] for r in report.values())
    write_json(VERIFIED, {"created": now_iso(), "git": git_state(), "passed": passed, "reproduction": reproduction,
                          "frozen_manifest_sha256": frozen.manifest_sha256, "runs": report})
    print(f"\n{'ALL RUNS VERIFIED' if passed else 'VERIFICATION FAILED'}; wrote {VERIFIED}")
    if not passed:
        sys.exit(1)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
class EvaluatedRun:
    """The evaluations of one verified seed run; stands in for e0_sharpness.FrozenInputs: each step_N.json must come
    from the verified checkpoint (step 0: the shared fresh LoRA)."""

    def __init__(self, name: str, adapters: dict, init_sha256: str):
        self.name, self.want = name, {"0": init_sha256, **adapters}

    def path(self, p):
        if not os.path.exists(p):
            raise SystemExit(f"{p} missing: evaluate every checkpoint first (evaluate.py --run-dir, README 10.8)")
        if p.endswith(".json"):
            step = os.path.basename(p)[len("step_"):-len(".json")]
            if read_json(p).get("adapter_sha256") != self.want[step]:
                raise SystemExit(f"{p} is not an evaluation of the verified checkpoint: re-run evaluate.py")
        return p


def load_runs(table: str) -> tuple[dict, dict]:
    """(trajectories of the 14 frozen runs and the 10 seed runs, verified.json)."""
    if not os.path.exists(table):
        raise SystemExit(f"{table} missing: run e0_sharpness.py collect first")
    with gzip.open(table, "rb") as fh:
        doc = json.loads(fh.read().decode("utf-8"))
    if doc["frozen_manifest_sha256"] != FROZEN_MANIFEST_SHA256["exp0"]:
        raise SystemExit(f"{table} was not collected from the frozen Experiment 0")
    if not os.path.exists(VERIFIED):
        raise SystemExit(f"{VERIFIED} missing: run `verify` first")
    verified = read_json(VERIFIED)
    if not verified.get("passed"):
        raise SystemExit(f"{VERIFIED}: not every seed run is verified")
    d = os.path.join("results", D)
    frozen_data = read_json(os.path.join(d, "manifest.json"))["data_sha256"]
    init_sha = read_json(os.path.join(d, "rl_starts.json"))["lora_init"]["sha256"]
    for name in sft_seeds.all_runs(include_reproduction=False):
        r = verified["runs"][name]
        doc["runs"][name] = {"method": "sftctl", "start": r["start"], "seed": f"o{r['k']}", "steps": e0.collect_run(
            name, r["steps"], EvaluatedRun(name, r["adapters"], init_sha), frozen_data, doc["ids"],
            root=sft_seeds.RESULTS)}
    return e0.trajectories(doc), verified


def late(rows: list[dict]) -> float:
    return time_average([r["step"] for r in rows], [r["own_change"] for r in rows], *config.ROLLOUT_LATE)


def spread(xs) -> dict:
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs)} if xs else {"n": 0}


def compare_start(trajs: dict, start: str) -> dict:
    """The pre-specified late comparison and the curves of one start."""
    g = {f"r{k}": trajs[f"grpo_{start}_r{k}"]["rows"] for k in range(1, config.N_ROLLOUT_SEEDS + 1)}
    s = {f"o{k}": trajs[sft_seeds.run_name(start, k)]["rows"] for k in range(1, sft_seeds.N_SEEDS + 1)}
    main_g, main_s = trajs[f"grpo_{start}"]["rows"], trajs[f"sftctl_{start}"]["rows"]
    for name, rows in s.items():
        if abs(rows[0]["own_margin"] - main_s[0]["own_margin"]) > STEP0_TOL:
            raise SystemExit(f"sftctl_{start}_{name}: step 0 margin {rows[0]['own_margin']:.4f}, the frozen control's "
                             f"is {main_s[0]['own_margin']:.4f} (the same model)")
    lates = {"grpo": {k: late(r) for k, r in g.items()}, "sft": {k: late(r) for k, r in s.items()},
             "main_grpo": late(main_g), "main_sft": late(main_s)}
    out = {"late": lates, "separation": sft_seeds.separation([*lates["grpo"].values()], [*lates["sft"].values()]),
           "final_change": {"grpo": {k: r[-1]["own_change"] for k, r in g.items()},
                            "sft": {k: r[-1]["own_change"] for k, r in s.items()}},
           "sft_step_120": {k: {m: r[-1][m] for m in ("lp_pref", "lp_alt", "alt_per_1000", "agree_p", "agree_h2", "kl")}
                            for k, r in s.items()},
           "curves": {}}

    def matched(a, b, x):
        res = matched_difference(e0.path_xy(a, x), e0.path_xy(b, x), config.MATCHED_ACC_LEVELS)
        return None if res is None else res["mean_difference"]

    for x in CURVE_X:
        out["curves"][x] = {
            "grpo_minus_sft": spread(matched(a, b, x) for a in g.values() for b in s.values()),
            "abs_sft_minus_sft": spread(None if (m := matched(a, b, x)) is None else abs(m)
                                        for a, b in combinations(s.values(), 2)),
            "share_beyond": spread(e0.further_along(a, b, x)["share_beyond"] for a in g.values() for b in s.values()),
        }
    return out


def print_report(res: dict, verified: dict) -> str:
    lo, hi = config.ROLLOUT_LATE
    f = e0.f
    print(f"E0 SFT SEEDS (README 10.8): change of the start's own margin, time-average over steps {lo}-{hi} [nats]; "
          "5 GRPO rollout seeds against 5 SFT data-order seeds")
    if not all(verified["reproduction"].values()):
        print(f"WARNING: k = 0 did not reproduce the frozen control: {verified['reproduction']}")
    for start, r in res.items():
        sep = r["separation"]
        print(f"\nstart {start}")
        for label, key, main in (("GRPO", "grpo", "main_grpo"), ("SFT", "sft", "main_sft")):
            print(f"  {label:<5}" + "".join(f" {k} {f(v, signed=True)}" for k, v in r["late"][key].items())
                  + f"   (main, not counted {f(r['late'][main], signed=True)})")
        print(f"  GRPO mean - SFT mean {f(sep['mean_difference'], signed=True)}; lowest GRPO - highest SFT "
              f"{f(sep['gap'], signed=True)}; {sep['pairs_above']}/{sep['pairs']} pairs GRPO above SFT; "
              f"permutation p {sep['permutation_p']:.4f}")
    clean = all(r["separation"]["clean"] for r in res.values())
    decision = ("CLEAN: at both starts every GRPO seed is above every SFT seed" if clean else
                "NOT CLEAN at start " + " and ".join(s for s, r in res.items() if not r["separation"]["clean"])
                + ": some SFT seed reaches a GRPO seed")
    print(f"\nDECISION (pre-specified): {decision}")
    print("\nTHE CURVES (descriptive): own-margin change at matched x [nats], mean over "
          f"{config.MATCHED_ACC_LEVELS} levels")
    print(f"{'x':<9} {'start':<5} {'GRPO - SFT, 25 pairs: mean [range]':>36} {'|SFT - SFT|, 10 pairs: mean, max':>34} "
          f"{'GRPO change beyond SFT range':>30}")
    for x in CURVE_X:
        for start, r in res.items():
            c = r["curves"][x]
            a, b, sh = c["grpo_minus_sft"], c["abs_sft_minus_sft"], c["share_beyond"]
            cells = (f"{f(a.get('mean'), signed=True)} "
                     f"[{f(a.get('min'), signed=True)}, {f(a.get('max'), signed=True)}]",
                     f"{f(b.get('mean'))}, {f(b.get('max'))}", f"{f(sh.get('min'))}-{f(sh.get('max'))}")
            print(f"{x:<9} {start:<5} {cells[0]:>36} {cells[1]:>34} {cells[2]:>30}")
    return decision


def plot(trajs: dict) -> str:
    sys.argv = sys.argv[:1]
    from analyze import AXIS, COLOR, GRID, INK2, method_style, plt  # noqa: E402 (house style, Agg backend)

    grey = "#9aa0a6"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), sharey="row")
    for col, start in enumerate(sft_seeds.STARTS):
        c = COLOR[start]
        for row, x in enumerate(("step", "agree_h2")):
            ax = axes[row][col]
            for k in range(1, sft_seeds.N_SEEDS + 1):
                xs, ys = e0.path_xy(trajs[sft_seeds.run_name(start, k)]["rows"], x)
                ax.plot(xs, ys, **method_style("sftctl", grey, markersize=2.5), linewidth=1.2, zorder=3)
            for k in range(1, config.N_ROLLOUT_SEEDS + 1):
                xs, ys = e0.path_xy(trajs[f"grpo_{start}_r{k}"]["rows"], x)
                ax.plot(xs, ys, **method_style("grpo", c, markersize=2.5), linewidth=1.2, zorder=2)
            ax.axhline(0.0, color=AXIS, linewidth=1, linestyle=":")
            ax.set_title(f"{start}-start", loc="left", fontsize=9)
            ax.tick_params(labelleft=True)
            if x == "step":
                ax.axvspan(*config.ROLLOUT_LATE, color=GRID, alpha=0.45, linewidth=0)
                ax.set_xlabel("optimizer step (shaded: the pre-specified window)")
            else:
                ax.set_xlabel(e0.X_LABEL[x] + ", falls with training")
    for ax in axes[:, 0]:
        ax.set_ylabel("change of the start's own margin [nats]")
    handles = [plt.Line2D([], [], **method_style("grpo", INK2, markersize=3),
                          label="GRPO rollout seeds r1–r5 (colour)"),
               plt.Line2D([], [], **method_style("sftctl", grey, markersize=3), label="SFT data-order seeds o1–o5")]
    fig.legend(handles=handles, loc="upper right", ncol=2, labelcolor=INK2, fontsize=8)
    fig.suptitle("5 GRPO seeds against 5 SFT seeds: over training, and against sharpness", x=0.01, ha="left",
                 fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=0.92, wspace=0.12, hspace=0.27)
    os.makedirs(sft_seeds.PLOTS, exist_ok=True)
    path = os.path.join(sft_seeds.PLOTS, "sft_seeds.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def cmd_report(args, parser):
    trajs, verified = load_runs(args.table)
    res = {start: compare_start(trajs, start) for start in sft_seeds.STARTS}
    decision = print_report(res, verified)
    out = os.path.join(sft_seeds.RESULTS, "report.json")
    write_json(out, {"created": now_iso(), "git": git_state(), "table_sha256": sha256_file(args.table),
                     "late_window": list(config.ROLLOUT_LATE), "decision": decision,
                     "reproduction": verified["reproduction"], "starts": res,
                     "trajectories": {n: trajs[n] for n in sft_seeds.all_runs(include_reproduction=False)}})
    print(f"\nwrote {out}")
    if not args.no_plots:
        print(f"wrote {plot(trajs)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--shard", type=int, default=0)
    t.add_argument("--num-shards", type=int, default=1)
    o = sub.add_parser("train-one")
    o.add_argument("--name", required=True)
    sub.add_parser("verify")
    r = sub.add_parser("report")
    r.add_argument("--table", default=e0.TABLE)
    r.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    {"train": cmd_train, "train-one": cmd_train_one, "verify": cmd_verify, "report": cmd_report}[args.cmd](args, parser)


if __name__ == "__main__":
    main()
