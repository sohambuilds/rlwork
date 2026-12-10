"""Readers for what a training run logs (training.py): per-step prompt ids, GRPO reward groups, trainer logs.
No torch / TRL imports, so analysis and verification stay light."""

import glob
import json
import os
import re


def _rows(run_dir):
    for path in sorted(glob.glob(os.path.join(run_dir, "prompts_rank*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def prompt_ids(run_dir):
    """({step: ids merged over the per-process logs}, number of log files)."""
    by_step = {}
    for row in _rows(run_dir):
        by_step.setdefault(row["step"], []).extend(row["ids"])
    return by_step, len(glob.glob(os.path.join(run_dir, "prompts_rank*.jsonl")))


def reward_groups(run_dir):
    """{step: {prompt id: [reward of each completion]}} merged over the processes; {} if the run logged no rewards
    (runs trained before reward logging existed)."""
    out = {}
    for row in _rows(run_dir):
        for pid, r in row.get("rewards", []):
            out.setdefault(row["step"], {}).setdefault(pid, []).append(r)
    return out


def active_prompts(groups):
    """{step: {prompt id: True if its reward group has non-zero variance (the prompt carried a GRPO gradient)}}."""
    return {step: {pid: len(set(rs)) > 1 for pid, rs in g.items()} for step, g in groups.items()}


def group_stats(groups):
    """{step: {"frac_zero_std", "reward"}} recomputed from the logged groups; TRL logs the same two numbers."""
    out = {}
    for step, g in groups.items():
        rewards = [r for rs in g.values() for r in rs]
        out[step] = {"frac_zero_std": sum(len(set(rs)) == 1 for rs in g.values()) / len(g),
                     "reward": sum(rewards) / len(rewards)}
    return out


def train_log(run_dir):
    """Per-step trainer log entries (log_history) of the run: from <run>/trainer_state.json if training finished,
    else from its latest checkpoint."""
    path = os.path.join(run_dir, "trainer_state.json")
    if not os.path.exists(path):
        ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoint-*", "trainer_state.json")),
                       key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
        if not ckpts:
            return []
        path = ckpts[-1]
    with open(path, encoding="utf-8") as f:
        history = json.load(f).get("log_history", [])
    return [h for h in history if "step" in h and "train_runtime" not in h]
