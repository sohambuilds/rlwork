"""SFT data-order seeds for Experiment 0's control (README 10.8): names, the permutation and the pre-specified rule.

Experiment 0 compares 5 GRPO rollout seeds with ONE SFT control run per start. Here the control is repeated with
data-order seeds k = 1 .. 5: the same merged start, shared fresh LoRA, 1440 prompts, LR and 120 steps; only the order
in which the prompts are fed changes. k = 0 is the original order: it must reproduce the frozen control's final adapter
byte for byte (a check that the setup has not drifted; it is not evaluated and not counted).

Everything is written to runs/E0_sft_seeds, results/E0_sft_seeds and plots/E0_sft_seeds: Experiment 0's roots are
frozen. Nothing here needs torch.
"""

import os
import random
from itertools import combinations

from . import config

DIFFICULTY = "L3"
RUNS = os.path.join("runs", "E0_sft_seeds")
RESULTS = os.path.join("results", "E0_sft_seeds")
PLOTS = os.path.join("plots", "E0_sft_seeds")
STARTS = ("A", "B")
N_SEEDS = 5  # as many as config.N_ROLLOUT_SEEDS
ORDER_SEED_BASE = config.SEED + 9300  # data-order seed k = ORDER_SEED_BASE + k
PURPOSE = "sft_seed"


def run_name(side: str, k: int) -> str:
    """sftctl_A_o1, ...; k = 0 is the reproduction of the frozen control."""
    if side not in STARTS or not 0 <= k <= N_SEEDS:
        raise ValueError(f"no SFT seed run for start {side!r}, k = {k}")
    return f"sftctl_{side}_o{k}"


def parse_run(name: str) -> tuple[str, int]:
    for side in STARTS:
        for k in range(N_SEEDS + 1):
            if run_name(side, k) == name:
                return side, k
    raise ValueError(f"not an SFT seed run: {name!r} (e.g. sftctl_A_o1)")


def all_runs(include_reproduction: bool = True) -> list[str]:
    """Seed by seed, A then B, so that with two shards each GPU trains one start."""
    return [run_name(side, k) for k in range(0 if include_reproduction else 1, N_SEEDS + 1) for side in STARTS]


def order_seed(k: int) -> int | None:
    return None if k == 0 else ORDER_SEED_BASE + k


def row_order(cue_orders: list[str], seed: int) -> list[int]:
    """The permuted row indices of the filtered set. Its rows alternate KL, LK, so each 12-prompt batch holds 6 of each
    cue order; the KL rows and the LK rows are shuffled separately and interleaved again, so that stays true."""
    n = len(cue_orders)
    if n % 2 or any(o != ("KL", "LK")[i % 2] for i, o in enumerate(cue_orders)):
        raise ValueError("the filtered set does not alternate KL, LK")
    rng = random.Random(seed)
    kl, lk = list(range(0, n, 2)), list(range(1, n, 2))
    rng.shuffle(kl)
    rng.shuffle(lk)
    return [i for pair in zip(kl, lk) for i in pair]


def separation(grpo: list[float], sft: list[float]) -> dict:
    """One start's late own-margin changes, GRPO seeds against SFT seeds. clean: every GRPO seed above every SFT seed.
    p: the exact one-sided permutation probability of a mean difference at least this large if the labels were
    exchangeable (5 vs 5: 1/252 at best)."""
    pooled, n = [*grpo, *sft], len(grpo)
    diff = sum(grpo) / n - sum(sft) / len(sft)
    total, hits, count = sum(pooled), 0, 0
    for idx in combinations(range(len(pooled)), n):
        g = sum(pooled[i] for i in idx)
        count += 1
        hits += g / n - (total - g) / len(sft) >= diff - 1e-12
    return {"clean": min(grpo) > max(sft), "gap": min(grpo) - max(sft), "mean_difference": diff,
            "pairs_above": sum(g > s for g in grpo for s in sft), "pairs": len(grpo) * len(sft),
            "permutation_p": hits / count}
