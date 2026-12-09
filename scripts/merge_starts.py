"""Fold the chosen A/B pair into the base weights and create the shared fresh LoRA (README section 2c). CPU only.

    uv run python scripts/merge_starts.py --difficulty L3 --from blend            # the pair chosen by choose.py blend
    uv run python scripts/merge_starts.py --difficulty L3 --from blend --w 0.75   # another w that passed the blend gate
    uv run python scripts/merge_starts.py --difficulty L3 --from grid             # fallback: the committed pair, w = 1.00

For each side: the exact update s B A (float64) is added to the bf16 base weights and rounded to bf16 once, the
model is saved to runs/<d>/starts/A|B (~8 GB each), reloaded and compared bit for bit. Then the fresh LoRA that
every GRPO / SFT-control run loads is created once (runs/<d>/starts/lora_init, seed config.LORA_INIT_SEED,
lora_B = 0). Writes results/<d>/rl_starts.json, NOT gated yet: next evaluate.py --starts, then choose.py merged.
Peak RAM about 16 GB.
"""

import argparse
import os
import sys

from rl_strategy import config
from rl_strategy.provenance import read_json, sha256_file
from rl_strategy.starts import SIDES, build_starts, norm, rl_starts_path


def blend_sides(difficulty, w):
    from rl_strategy.blend import load_index

    path = os.path.join("results", difficulty, "blend_choice.json")
    if not os.path.exists(path):
        sys.exit(f"{path} missing: run choose.py blend first")
    choice = read_json(path)
    if w is None:
        w = choice["selected_w"]
        if w is None:
            sys.exit("no blended pair passed the blend gate (choose.py blend). Use the committed pair: --from grid")
    verdict = choice["verdicts"].get(f"{w:.2f}")
    if w >= 1 or verdict is None or verdict["fails"]:
        sys.exit(f"w = {w:.2f} is not a blended pair that passed the blend gate"
                 + ("; for w = 1.00 use --from grid" if w >= 1 else ""))
    by_name = {m["name"]: m for m in load_index(difficulty)["models"]}
    results_dir = choice.get("blend_results") or os.path.join("results", difficulty, "blend")
    sides = {}
    for side in SIDES:
        m = by_name[verdict[side]]
        sides[side] = {"name": m["name"], "path": m["path"], "sha256": m["sha256"],
                       "percent_A_source": m["percent_A_source"],
                       "results": norm(os.path.join(results_dir, f"{m['name']}.json"))}
    return sides, w


def grid_sides(difficulty):
    path = os.path.join("results", difficulty, "selected_starts.json")
    if not os.path.exists(path):
        sys.exit(f"{path} missing: run choose.py starts first")
    sel = read_json(path)
    mix = sel["mixture"]
    sides = {}
    for side in SIDES:
        adapter = sel[f"{side}_START"]
        sides[side] = {"name": f"{side}{mix}", "path": adapter,
                       "sha256": sha256_file(os.path.join(adapter, "adapter_model.safetensors")),
                       "percent_A_source": 100 if side == "A" else 0,
                       "results": norm(os.path.join("results", difficulty, "sft_grid", f"{side}{mix}.json"))}
    return sides, 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    parser.add_argument("--from", dest="source", choices=["blend", "grid"], required=True)
    parser.add_argument("--w", type=float, help="--from blend: another w that passed the blend gate")
    parser.add_argument("--overwrite", action="store_true", help="replace existing merged starts")
    args = parser.parse_args()

    out = rl_starts_path(args.difficulty)
    if os.path.exists(out) and not args.overwrite:
        sys.exit(f"{out} already exists. Everything after it (gate, screening, runs) depends on these starts; "
                 "pass --overwrite only if the chosen pair changed.")
    if args.w is not None and args.source != "blend":
        parser.error("--w goes with --from blend")
    sides, w = blend_sides(args.difficulty, args.w) if args.source == "blend" else grid_sides(args.difficulty)

    rl = build_starts(args.difficulty, args.source, sides, w)
    print()
    for side in SIDES:
        st, f = rl[side], rl[side]["fidelity"]
        print(f"{side} = {st['source_adapter']['name']} merged -> {st['model']}  ({rl['dtype']}, reload bit-identical)")
        print(f"    update carried by the {rl['dtype']} weights: relative error {f['relative_error']:.2e} over "
              f"{f['modules']} modules (worst {f['worst_module_relative_error']:.2e} in {f['worst_module']}); "
              f"{f['update_lost_fraction']:.2%} of updated entries unchanged by rounding")
        print(f"    weights sha256 {st['weights_sha256']}")
    init = rl["lora_init"]
    print(f"fresh LoRA r={init['r']} alpha={init['lora_alpha']} seed={init['seed']} (lora_B = 0) -> {init['path']}")
    print(f"    sha256 {init['sha256']}")
    print(f"\nsource {rl['source']}, w = {w:.2f}; question: {rl['question']}")
    print(f"written {norm(out)} (not gated yet). Next: evaluate.py --starts, then choose.py merged (README §2c).")


if __name__ == "__main__":
    main()
