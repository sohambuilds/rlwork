"""Freeze a finished experiment: the sha256 of every file under its roots, and a check against that list.

    uv run python scripts/freeze.py write exp0     # -> results/freeze/exp0.json, prints the manifest's sha256
    uv run python scripts/freeze.py check exp0     # re-hashes everything: changed, missing or new files FAIL
    uv run python scripts/freeze.py write p3warm   # the closed warm-start search: data/P3, runs/P3, results/P3

The manifest lives outside the frozen roots (results/freeze/), so it can be written before they are made read-only.
Its own sha256 is committed in FROZEN_MANIFEST_SHA256 below once it exists, and `check` then also verifies the
manifest itself. `check` warns about anything still writable (README section 10: the roots are made read-only).
"""

import argparse
import os
import sys

from rl_strategy.provenance import git_state, now_iso, read_json, sha256_file, write_json

# Experiment 0 = the L3 pilot: main runs (db605e6), rollout seeds (e18a586), analyses (871a638). README section 10.
FREEZES = {
    "exp0": ("data/L3", "data/calibration", "runs/L3", "results/L3", "plots/L3"),
    # the closed Phase 3 warm-start construction search (README 10.5 / 10.6): V1, V2 gamma-only, the gamma x lambda grid
    "p3warm": ("data/P3", "runs/P3", "results/P3"),
}
# sha256 of results/freeze/<name>.json, recorded here (committed) after `write` ran on the server
FROZEN_MANIFEST_SHA256 = {
    "exp0": "396d1191a52631c8eb110220f4945e942ba4297a1399df35c8c0a84feb3a78ea",
    "p3warm": "11d5462053b15557a107de48e73d86bcaee24fef1b192b2d3ba03469c70b8880",
}


def manifest_path(name: str) -> str:
    return os.path.join("results", "freeze", f"{name}.json")


def walk_files(roots) -> list[str]:
    """Every regular file under the existing roots, as sorted forward-slash paths relative to the repo root."""
    out = []
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs.sort()
            out += [os.path.join(d, f).replace("\\", "/") for f in files]
    return sorted(out)


def hash_files(paths, log=print) -> dict:
    out, done, total = {}, 0, sum(os.path.getsize(p) for p in paths)
    step, next_report = 10 * 2**30, 10 * 2**30
    for p in paths:
        size = os.path.getsize(p)
        out[p] = {"sha256": sha256_file(p), "bytes": size}
        done += size
        if done >= next_report:
            log(f"  hashed {done / 2**30:.0f} / {total / 2**30:.0f} GiB")
            next_report += step
    return out


def build_manifest(name: str, roots, log=print) -> dict:
    present = [r for r in roots if os.path.isdir(r)]
    files = walk_files(present)
    log(f"{name}: hashing {len(files)} files under {present}")
    return {
        "name": name,
        "created": now_iso(),
        "git": git_state(),
        "roots": list(roots),
        "roots_present": present,
        "n_files": len(files),
        "total_bytes": sum(os.path.getsize(p) for p in files),
        "files": hash_files(files, log),
    }


def compare(manifest: dict, current: dict) -> dict:
    """{'changed', 'missing', 'new'}: lists of paths."""
    old = manifest["files"]
    return {
        "changed": sorted(p for p in old if p in current and current[p]["sha256"] != old[p]["sha256"]),
        "missing": sorted(p for p in old if p not in current),
        "new": sorted(p for p in current if p not in old),
    }


def writable(roots) -> list[str]:
    """Roots, directories and files under them that the current user can still write to."""
    out = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        if os.access(root, os.W_OK):
            out.append(root)
        for d, dirs, files in os.walk(root):
            out += [os.path.join(d, x).replace("\\", "/") for x in dirs + files if os.access(os.path.join(d, x), os.W_OK)]
    return sorted(set(out))


def cmd_write(name: str) -> None:
    path = manifest_path(name)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: a freeze is written once. Use `check {name}`.")
    manifest = build_manifest(name, FREEZES[name])
    if manifest["git"]["dirty"]:
        print("WARN: the working tree has uncommitted changes to tracked files")
    write_json(path, manifest)
    print(f"wrote {path}: {manifest['n_files']} files, {manifest['total_bytes'] / 2**30:.1f} GiB")
    print(f"manifest sha256 {sha256_file(path)}")


def cmd_check(name: str) -> bool:
    path = manifest_path(name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run `write {name}` first")
    ok = True
    expected = FROZEN_MANIFEST_SHA256[name]
    actual = sha256_file(path)
    if expected is None:
        print(f"WARN: no committed sha256 for {path} yet (it is {actual}); record it in FROZEN_MANIFEST_SHA256")
    elif actual != expected:
        print(f"FAIL: {path} has sha256 {actual}, the committed value is {expected}")
        ok = False
    manifest = read_json(path)
    current = hash_files(walk_files(manifest["roots_present"]))
    diff = compare(manifest, current)
    for kind, paths in diff.items():
        if paths:
            ok = False
            print(f"FAIL: {len(paths)} {kind} file(s): {paths[:10]}{' ...' if len(paths) > 10 else ''}")
    absent = [r for r in manifest["roots_present"] if not os.path.isdir(r)]
    if absent:
        ok = False
        print(f"FAIL: roots gone: {absent}")
    still = writable(manifest["roots_present"])
    if still:
        print(f"WARN: {len(still)} path(s) still writable (README section 10: make the roots read-only): {still[:5]}")
    print(f"{'PASS' if ok else 'FAIL'}: {name}, {manifest['n_files']} files checked against {path}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["write", "check"])
    parser.add_argument("name", choices=list(FREEZES))
    args = parser.parse_args()
    if args.command == "write":
        cmd_write(args.name)
    elif not cmd_check(args.name):
        sys.exit(1)


if __name__ == "__main__":
    main()
