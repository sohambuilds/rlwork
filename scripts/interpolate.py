"""Exact weight-space blends of the selected A/B warm starts (README §2b). CPU only, about a minute.

    uv run python scripts/interpolate.py build --difficulty L3

Sources: the mirrored pair chosen by `choose.py starts` (results/<d>/selected_starts.json). Builds the midpoint
Cw50 = (A + B)/2 and, for every w in config.BLEND_PERCENTS, Aw<w> = w A + (1-w) B and its exact mirror
Bw<w> = (1-w) A + w B (see rl_strategy.blend). Writes runs/<d>/blend/<name>/ and runs/<d>/blend/index.json,
which `evaluate.py --blend` and `choose.py blend` read.
"""

import argparse
import os

from rl_strategy import config
from rl_strategy.blend import blend_dir, build_all
from rl_strategy.provenance import read_json

MAX_RELATIVE_ERROR = 1e-5


def build(difficulty):
    sel_path = os.path.join("results", difficulty, "selected_starts.json")
    if not os.path.exists(sel_path):
        raise SystemExit(f"{sel_path} missing: run choose.py starts first")
    sel = read_json(sel_path)
    path_a, path_b = sel["A_START"], sel["B_START"]
    print(f"sources: A = {path_a}, B = {path_b} (mixture {sel.get('mixture')})")
    index = build_all(difficulty, path_a, path_b, config.BLEND_PERCENTS, mixture=sel.get("mixture"))
    worst = 0.0
    for m in index["models"]:
        worst = max(worst, m["relative_error"])
        print(f"  {m['name']:<6} = {m['percent_A_source'] / 100:.2f} A + {1 - m['percent_A_source'] / 100:.2f} B"
              f"   rank {m['r']}   |error| / |delta| = {m['relative_error']:.1e}   {m['path']}")
    if worst > MAX_RELATIVE_ERROR:
        raise SystemExit(f"FAILED: blend not exact (relative error {worst:.1e} > {MAX_RELATIVE_ERROR})")
    print(f"PASS {len(index['models'])} exact blends (max relative error {worst:.1e}); "
          f"written {blend_dir(difficulty)}/index.json")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--difficulty", choices=list(config.DIFFICULTIES), required=True)
    args = parser.parse_args()
    build(args.difficulty)


if __name__ == "__main__":
    main()
