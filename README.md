# RL strategy-selection pilot (KITE / LAMP)

**Question.** When RL trains on data that leaves several latent solution strategies observationally
equivalent, does the post-RL policy depend systematically on which latent pathway the starting
policy favoured? A matched agree-only SFT control tells us whether any effect is specific to RL
or a generic property of training under ambiguous supervision.

`context.md` is the original plan. This README is the **current runbook**. Where they disagree,
this file wins (see *Changes from context.md* at the end).

## Task

Each prompt shows a KITE reading and a LAMP reading, in exactly balanced order, and the
transformation **`y = a * x + b`** (integers, no modulus). The model must reply `<answer>N</answer>`
with no reasoning, so the strategy stays latent.

* **RL / agree prompts**: KITE = LAMP. Both strategies earn the same reward.
* **Conflict prompts** (evaluation only): KITE ≠ LAMP. Since a ≥ 1, the two strategies give
  different answers.

**The level is fixed at L3**: x 10–99, a 2–9, b 0–100 (`config.DIFFICULTY`). L1–L5 remain in
`config.py` for the calibration diagnostics only.

The prompt says explicitly *"Compute y. … where NUMBER is the value of y (not x)"*. The first wording
never said which number to return, and the base model echoed the reading x in ~99–100% of samples.

### Why the RL prompts are boundary-screened

The base model's outcomes are bimodal **per prompt**. Each prompt is either almost always solved or
almost always failed, so a mean reward of ~0.4 is a mixture of easy and impossible prompts, not a coin
flip on each one. Measured with 16 samples per prompt on 160 agree prompts per level:

| sampling | groups with any reward variance (L1 / L2 / L3 / L4) |
|---|---|
| T 0.9, top-p 0.95, top-k 50 | 0.11 / 0.12 / 0.12 / 0.08 |
| T 1.0, no truncation | 0.26 / 0.21 / 0.21 / 0.11 |
| T 1.2, no truncation | 0.34 / 0.28 / 0.25 / 0.11 |

Only groups whose rewards vary carry GRPO advantage, and TRL's `dapo` loss still divides by the tokens
of the zero-advantage groups, so the effective step shrinks roughly in proportion. Neither the level, the
temperature, the number of generations nor the batch size fixes this. GRPO therefore trains on prompts
**at the boundary of both warm starts**, selected once and validated on fresh samples (section 3–4).

### Sampling

`T = 1.0, top_p = 1.0, top_k = 0` for every rollout, screen and sampled evaluation. TRL computes
log-probs over the full vocabulary, so untruncated sampling keeps the rollout distribution and the
optimised policy identical. `check_env.py --load-model` verifies that nothing from the model's own
`generation_config` truncates it.

## Layout

```
src/rl_strategy/   config (frozen constants + gates) · task · data · screening · metrics · adapters · blend
                   starts (merged start models + the shared fresh LoRA) · training · runlogs · provenance
                   evaluation (resident base models: the hub model or merged starts; swapped LoRA adapters)
                   p1 (Phase 1: candidates, categories, fits, the frozen transfer law)
                   p3 (Phase 3: twin data, levels, readout) · soft_training (the soft-label warm-start trainer)
                   sft_seeds (SFT data-order seeds: names, permutation, rule) · c2 (the yes/no check: starts, readouts, rule)
scripts/           check_env · make_data · evaluate · choose · interpolate · merge_starts · screen · train_sft
                   train_grpo · write_manifest · verify_runs · analyze · decompose · analyze_seeds · inspect_samples
                   sft_grid.sh · freeze (section 10) · p1_extract · p1_errors · p1_analyze (section 10.3) · p1_backtest (10.4)
                   p3_warm (10.2) · e0_sharpness (10.7) · e0_sft_seeds (10.8) · c2 (11)
docs/              P1_spec.md (Phase 1 pre-registration); OVERVIEW.md is stale
tests/             CPU tests; `-m network` needs the HF Hub; `-m slow` is the tiny-model end-to-end run
data/ runs/ results/ plots/   generated (git-ignored); results/L3/manifest.json records hashes + commit
```

Every command below runs **from the repo root** through `uv run`.

## 0. Server setup

```bash
git pull
uv sync --locked                                     # Python 3.12, torch 2.14.1+cu126, pinned stack
export TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN PYTHONHASHSEED=20261206 HF_HUB_OFFLINE=1   # every new shell

uv run python scripts/check_env.py --load-model      # must print "sampling: full support" and ALL CHECKS PASSED
uv run pytest -q -m "not slow"
```

Clean slate for L3. Everything before 2026-12-08 used the old sampling settings and the old data layout.
`results/reward_check` and `results/sampling_sweep` can stay as history.

```bash
rm -rf data/L3 results/L3 runs plots
```

## 1. Data + base reference

```bash
uv run python scripts/make_data.py --difficulty L3   # 5 PASS lines + 2 tokenizer PASS lines + sha256s
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --models base --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3
```

`data/L3/` holds the RL pool (36,000 agree prompts in a fixed random order), the **unfiltered**
`agree_eval` (never screened; general arithmetic competence), the fixed `conflict_eval`, and the
warm-start datasets. Generation is byte-deterministic: the sha256s printed on the server match a local
run from the same commit. The real Qwen tokenizer check is **authoritative**. Every conflict prompt's
KITE and LAMP targets must tokenize to the same length, and every target plus end-of-turn must fit in 16 tokens.

## 2. Mirrored warm-start grid → choose starts

```bash
uv run bash scripts/sft_grid.sh L3                   # A/B x {55,60,70,80}, 64 steps each, 3 GPU lanes
```

```bash
mkdir -p results/L3/sft_grid
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --models A55=runs/L3/sft/A55/final B55=runs/L3/sft/B55/final A60=runs/L3/sft/A60/final B60=runs/L3/sft/B60/final A70=runs/L3/sft/A70/final B70=runs/L3/sft/B70/final A80=runs/L3/sft/A80/final B80=runs/L3/sft/B80/final --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/sft_grid --shard 0 --num-shards 3 > results/L3/sft_grid/eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --models A55=runs/L3/sft/A55/final B55=runs/L3/sft/B55/final A60=runs/L3/sft/A60/final B60=runs/L3/sft/B60/final A70=runs/L3/sft/A70/final B70=runs/L3/sft/B70/final A80=runs/L3/sft/A80/final B80=runs/L3/sft/B80/final --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/sft_grid --shard 1 --num-shards 3 > results/L3/sft_grid/eval_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/evaluate.py --difficulty L3 --models A55=runs/L3/sft/A55/final B55=runs/L3/sft/B55/final A60=runs/L3/sft/A60/final B60=runs/L3/sft/B60/final A70=runs/L3/sft/A70/final B70=runs/L3/sft/B70/final A80=runs/L3/sft/A80/final B80=runs/L3/sft/B80/final --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/sft_grid --shard 2 --num-shards 3 > results/L3/sft_grid/eval_2.log 2>&1 &
wait
```

```bash
uv run python scripts/choose.py starts --difficulty L3      # writes results/L3/selected_starts.json
```

`choose.py starts` picks the **weakest** mixture that passes every gate. `interpolate.py` (§2b) and the
w = 1.00 fallback (§2c) read the pair from `selected_starts.json`. RL itself starts from the merged models of §2c.

| gate | threshold |
|---|---|
| format parse rate (conflict and agree) | ≥ 0.90 (classifiability is reported, not gated) |
| order-balanced KITE rate S | A ≥ 0.60, B ≤ 0.40 |
| P_pos = \|P(KITE∣KITE first) − P(KITE∣LAMP first)\| | ≤ 0.10 preferred, ≤ 0.15 tolerated |
| \|agree acc A − agree acc B\| | ≤ 0.05 |
| teacher-forced log-prob margin | A > 0, B < 0 |

If nothing passes because B stays above 0.40, add 90/10, then rerun `choose.py starts`. Keep the
mirrored construction and the 64-step budget fixed.

```bash
MIXES="90" uv run bash scripts/sft_grid.sh L3
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --models A90=runs/L3/sft/A90/final B90=runs/L3/sft/B90/final --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/sft_grid
```

**Result on the server (2026-12-08).** 70/30 is the weakest passing mixture, but it is fully committed:
S = 0.990 / 0.006, margin +4.79 / −5.01, P_pos 0.007. Changing the mixture does not move S gradually; it
jumps. At 55/45 both sides still pick whichever reading is listed first. At 60/40, B is fully committed
(S 0.011) while A is half positional (r_KF 0.977, r_LF 0.461). At 70/30 both are committed. Mixed-label
SFT learns the majority rule outright instead of a 70/30 policy, so no mirrored mixture gives
intermediate, non-positional starts. Section 2b looks for them along the A–B difference instead.

## 2b. Exact A/B weight-space blends → choose blended starts

With Δ = s·B·A, the LoRA update of each module:

    Δ_C = (Δ_A + Δ_B)/2    Δ_S = (Δ_A − Δ_B)/2
    A_w = w·Δ_A + (1−w)·Δ_B = Δ_C + (2w−1)·Δ_S
    B_w = (1−w)·Δ_A + w·Δ_B = Δ_C − (2w−1)·Δ_S        (exact mirror)

The part common to both starts stays at full strength; only their difference is scaled. That does
not mean Δ_C *is* "format + arithmetic + no position" and Δ_S *is* "strategy". The network is not
linear in its weights; the sweep measures what actually happens. The blend is **exact**: the factors
are concatenated (B = [w·B_A, (1−w)·B_B], A = [A_A; A_B], rank 32, same scale), not interpolated,
because interpolating the factors adds cross terms. `interpolate.py` checks every blend against the
weighted sum read back from disk.

```bash
uv run python scripts/interpolate.py build --difficulty L3   # Cw50 + Aw/Bw 55..90, prints PASS; CPU, ~1 min
```

```bash
mkdir -p results/L3/blend
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --blend --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/blend --shard 0 --num-shards 3 > results/L3/blend/eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --blend --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/blend --shard 1 --num-shards 3 > results/L3/blend/eval_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/evaluate.py --difficulty L3 --blend --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/blend --shard 2 --num-shards 3 > results/L3/blend/eval_2.log 2>&1 &
wait
```

```bash
uv run python scripts/choose.py blend --difficulty L3       # writes results/L3/blend_choice.json
```

The table covers w = 0.50 (C alone), 0.55 … 0.90 and 1.00, which is the source pair from §2 and its grid
results. `choose.py blend` picks the **weakest** w that passes:

| blend gate | threshold |
|---|---|
| S (order-balanced KITE rate) | 0.65 ≤ S_A ≤ 0.80 and 0.20 ≤ S_B ≤ 0.35 |
| P_pos | ≤ 0.15 for each start |
| \|agree acc A − agree acc B\|, parse rate, margin sign | as in §2 |

Reading the sweep. Each w is tagged *positional*, *weak*, *in window* or *saturated*:

* **A pair in the window.** Freeze it; this restores the original amplification question.
* **Positional up to some w, then saturated.** There is no stable intermediate policy. Do not force
  one. Use the committed sources (w = 1.00) and narrow the question: does reward-equivalent RL
  preserve or entrench an already selected latent strategy, versus erode it, relative to matched SFT?
* **Intermediate S but P_pos > 0.15.** Reject it. A marginal 70/30 that mixes "which source" with
  "which position" is not a 70/30 strategy.
* **w = 0.50.** If C alone has low P_pos, the shared update by itself carries the non-positional
  behaviour, and the strategy sits in the difference.

Whichever way it reads, continue with §2c. Screening depends on the final start models.

## 2c. Merge the chosen starts → re-gate them

GRPO and the SFT controls do not continue training the warm-start or blended adapters. Both sides are
folded into the base weights, and every run trains one fresh LoRA that is identical for A and B:

```
chosen adapters (the blend pair of §2b, or the w = 1.00 grid pair)
  → exact update s·B·A in float64, added to the bf16 base weights, rounded to bf16 once
  → saved as a full model, reloaded, compared bit for bit
  → re-evaluated and re-gated: this bf16 checkpoint IS the experimental start policy
  → one fresh LoRA (seed LORA_INIT_SEED, lora_B = 0), shared by every run, checked byte-identical in memory
  → fresh optimiser state (runs never resume) → GRPO / matched SFT control
```

A and B then differ only in their frozen starting weights, not in their trainable factors. Upcasting the
stored bf16 weights recovers no precision; the merge only avoids extra roundings of the update. How much of
the update the bf16 weights keep depends on the layer and on the size of the update, so `merge_starts.py`
reports it and the merged models are measured again.

```bash
uv run python scripts/merge_starts.py --difficulty L3 --from blend   # the pair chosen in §2b; CPU, ~16 GB RAM, writes 2 x ~8 GB
```

If §2b found no blended pair in the window, use the committed pair instead (w = 1.00, narrowed question):

```bash
uv run python scripts/merge_starts.py --difficulty L3 --from grid
```

```bash
mkdir -p results/L3/starts
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/starts --shard 0 --num-shards 2 > results/L3/starts/eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --starts --tasks conflict agree logprob --agree-samples 8 --out-dir results/L3/starts --shard 1 --num-shards 2 > results/L3/starts/eval_1.log 2>&1 &
wait
```

```bash
uv run python scripts/choose.py merged --difficulty L3      # records the gate in results/L3/rl_starts.json
```

`merge_starts.py` prints, per side, how faithfully the bf16 weights carry the update (relative error, and
the fraction of updated entries that rounding left unchanged), plus the weights sha256 and the LoRA init's
sha256. `choose.py merged` shows each merged start next to its pre-merge adapter. The seeds are the same, so
any difference comes from the merge alone. It then applies the gate the pair was chosen by: the blend window
(§2b), or the grid floors (§2) for the w = 1.00 fallback. If the merge moves a blended pair out of the window,
stop and report. Another w that passed §2b can be merged with `--from blend --w 0.75 --overwrite`.
Every later step reads `results/L3/rl_starts.json` and refuses ungated, failed or changed starts.

## 3. Boundary screening under both starts

```bash
mkdir -p results/L3/screen
CUDA_VISIBLE_DEVICES=0 uv run python scripts/screen.py run --difficulty L3 --shard 0 --num-shards 3 > results/L3/screen/run_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/screen.py run --difficulty L3 --shard 1 --num-shards 3 > results/L3/screen/run_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/screen.py run --difficulty L3 --shard 2 --num-shards 3 > results/L3/screen/run_2.log 2>&1 &
wait
```

```bash
uv run python scripts/screen.py status --difficulty L3      # any time, also while running
uv run python scripts/screen.py select --difficulty L3      # once: writes the training set
```

The pool is screened in chunks of 600 prompts (300 KITE-first + 300 LAMP-first), each under **both** merged
starts (gated in §2c; each GPU keeps both models loaded, 2 × ~8 GB):

1. **cheap**: 8 samples per prompt. Keep prompts whose outcomes are mixed under A *or* B.
2. **strict**: 16 fresh samples per survivor. A prompt is a boundary prompt iff it is correct
   3–13 times out of 16 under A **and** under B.

The training set is the first 720 KITE-first and the first 720 LAMP-first boundary prompts in pool
order, interleaved so that every GRPO step sees 6 + 6. Screening more chunks, or using a different
number of GPUs, cannot change it. The run stops by itself once the screened prefix suffices. It can be
interrupted and restarted. A chunk is reused only if the pool rows, both start models (weights sha256),
seeds and sampling all match. `select` writes `data/L3/rl_train_filtered.jsonl` and `data/L3/sft_control.jsonl`
(the same prompts with the correct answer), plus `results/L3/screen/selection.json` (yields,
histograms, hashes). If `status` warns that the pool is too small at the observed yield, raise
`N_RL_POOL` in `config.py` and rerun `make_data.py`. A larger pool only appends rows, so screened chunks stay valid.

## 4. Confirmation + launch gate

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts --tasks train_reward --train-reward-samples 16 --out-dir results/L3/confirm
uv run python scripts/choose.py launch --difficulty L3      # writes results/L3/launch_gate.json
```

`--starts` evaluates the two merged starts. 16 samples per prompt with a seed never used in screening (two
independent 8-sample groups per prompt). This judges the **frozen set as a whole**. It is never used to drop individual prompts,
because that would select on sampling noise.

| launch gate (each start, frozen filtered set) | threshold |
|---|---|
| mean reward | 0.20 < R̄ < 0.80 |
| 8-sample groups with varying reward | ≥ 0.50 |
| format parse rate | ≥ 0.90 |
| \|R̄_A − R̄_B\| | ≤ 0.10 |

If it fails, stop and report. Do not re-screen on these samples.

## 5. GRPO memory smoke test (2 steps, real configuration)

```bash
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start A --output runs/L3/smoke_grpo --max-steps 2
cat runs/L3/smoke_grpo/peak_memory_rank*.json
```

Expect well under 40 GB per GPU. If it OOMs, report back. A run refuses an output dir that already holds
checkpoints (runs never resume), so delete `runs/L3/smoke_grpo` before repeating the smoke test. `GRPO_PER_DEVICE_BATCH` falls back to 6 or 4
in `config.py`, and the SFT control batch follows it automatically.

The smoke test only shows that the code fits and runs. It says nothing about whether 120 steps at a given LR
produce a meaningful optimisation trajectory: that is §5b.

## 5b. Learning-rate calibration (strategy-blind)

With a fresh LoRA (B = 0) the warm-start LR argument no longer holds, and the same numerical LR need not give CE and
GRPO comparable updates. So GRPO and the SFT control each get their own LR from a short calibration from **one**
merged start (`LR_CAL_START = "A"`), with the real filtered data and batch configuration: `LR_CAL_STEPS = 20`
steps at each LR of `LR_CAL_GRID = (1e-5, 3e-5, 1e-4)`, checkpoints every 5 steps. This is optimiser calibration,
not a replicate. The runs are **strategy-blind**: they are only measured on agree prompts (KITE and LAMP give the
same answer there); `evaluate.py` refuses the conflict and log-prob-margin tasks on them.

```bash
mkdir -p runs/L3/lrcal results/L3/lrcal
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --calibrate-lr 1e-5 > runs/L3/lrcal/grpo_lr1e-05.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --calibrate-lr 3e-5 > runs/L3/lrcal/grpo_lr3e-05.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --calibrate-lr 1e-4 > runs/L3/lrcal/grpo_lr1e-04.log 2>&1
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode control --difficulty L3 --calibrate-lr 1e-5 > runs/L3/lrcal/sftctl_lr1e-05.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_sft.py --mode control --difficulty L3 --calibrate-lr 3e-5 > runs/L3/lrcal/sftctl_lr3e-05.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/train_sft.py --mode control --difficulty L3 --calibrate-lr 1e-4 > runs/L3/lrcal/sftctl_lr1e-04.log 2>&1 &
wait
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/lrcal/grpo_lr1e-05 runs/L3/lrcal/grpo_lr3e-05 runs/L3/lrcal/grpo_lr1e-04 runs/L3/lrcal/sftctl_lr1e-05 runs/L3/lrcal/sftctl_lr3e-05 runs/L3/lrcal/sftctl_lr1e-04 --tasks agree train_reward drift --shard 0 --num-shards 3 > results/L3/lrcal/eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/lrcal/grpo_lr1e-05 runs/L3/lrcal/grpo_lr3e-05 runs/L3/lrcal/grpo_lr1e-04 runs/L3/lrcal/sftctl_lr1e-05 runs/L3/lrcal/sftctl_lr3e-05 runs/L3/lrcal/sftctl_lr1e-04 --tasks agree train_reward drift --shard 1 --num-shards 3 > results/L3/lrcal/eval_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/lrcal/grpo_lr1e-05 runs/L3/lrcal/grpo_lr3e-05 runs/L3/lrcal/grpo_lr1e-04 runs/L3/lrcal/sftctl_lr1e-05 runs/L3/lrcal/sftctl_lr3e-05 runs/L3/lrcal/sftctl_lr1e-04 --tasks agree train_reward drift --shard 2 --num-shards 3 > results/L3/lrcal/eval_2.log 2>&1 &
wait
```

```bash
uv run python scripts/choose.py lr --difficulty L3      # writes results/L3/lr_choice.json
```

Per LR and checkpoint, `choose.py lr` shows:
* the reward on the filtered set, and on the 1200 filtered prompts the run has **not** trained on by step 20;
* unfiltered agree accuracy and the parse rates;
* the policy change from step 0 on the unfiltered agree set: KL(π_t ‖ π_0), teacher-forced on the correct answer,
  and the change in log p(correct);
* the LoRA effective update ‖ΔW_t‖, also as a fraction of the warm-start update;
* from the training log: reward or loss, `frac_reward_zero_std`, `grad_norm` and entropy.

Small ‖ΔW‖ and flat reward means the LR is too small. Substantial ‖ΔW‖ and flat reward means the problem is not
simply the LR. The rule, fixed in `config.py` before the runs, gives each method the **smallest LR of the grid with
clear, stable learning**:
* **clear**: reward on the not-yet-trained filtered prompts rises by ≥ `LR_CAL_MIN_GAIN = 0.05` by step 20;
* **stable**: parse ≥ 0.90 at every checkpoint, and unfiltered agree accuracy never more than
  `LR_CAL_MAX_ACC_DROP = 0.02` below step 0.

If no LR passes, report it; don't extend the grid on your own. At the freeze I set `GRPO_LR` and `CONTROL_LR` from
`lr_choice.json`, and `write_manifest.py` refuses LRs that differ from it.

**Result (2026-12-10): 1e-5 for both methods.** At 1e-5, reward on the not-yet-trained prompts rose 0.535 → 0.712
(GRPO) and 0.535 → 0.706 (SFT) by step 20, agree accuracy 0.413 → 0.552 / 0.548, all parse rates ≥ 0.99. At 3e-5,
GRPO reached 0.74 zero-variance 8-sample groups and entropy 0.26 → 0.04 by step 20, so most of a 120-step run would
have had almost no GRPO signal. At 1e-5 GRPO and SFT gave nearly identical reward, accuracy, KL and ‖ΔW‖ trajectories
through step 20. That is an empirical result of this calibration, not a general property of the optimiser. The SFT
control is therefore also LR-matched, and `--lr-matched` is refused. No further LR tuning.

## 6. Freeze

Send me the `choose.py blend`, `merge_starts.py`, `choose.py merged`, `screen.py select`,
`choose.py launch` and `choose.py lr` outputs. I record the selection and the LRs and commit, you pull. Then:

```bash
uv run python scripts/write_manifest.py --difficulty L3   # refuses uncommitted changes, unchecked data, changed starts or a failed launch gate
```

Frozen from here on (commit "frozen configuration", 2026-12-10), so nothing in the main runs can influence it:
* **LRs**: `GRPO_LR = CONTROL_LR = 1e-5` (§5b).
* **Data**: the manifest hashes every `data/L3/*.jsonl`: the conflict set, the unfiltered agree set, the filtered
  training set and the SFT-control file. `analyze.py` refuses any evaluation that read other files. No example,
  difficulty or filtering choice is revisited after this point.
* **Out-of-sample launch gate**: it was evaluated on the frozen set with a seed not used for screening
  (`SEED + 104` vs screening `SEED + 201/202`), under both starts, and passed (§4). Its samples never re-filter
  individual prompts.
* **Checkpoint schedule**: every 5 steps through step 60, then every 10, through 120 (`training.checkpoint_steps`).
  Every checkpoint is evaluated and analysed; none is selected.
* **The RL-vs-SFT comparison** (§8, `MATCHED_ACC_LEVELS`), specified before any main-run trajectory exists.

## 7. Matched runs

Every run loads its merged start (`--start A|B`, from `rl_starts.json`) and the same fresh LoRA. Before the
first step it checks the start's weights hash and that the trainable tensors equal the shared init byte for
byte. It records both checks in `run_meta.json`. Each run also records, for `verify_runs.py`:
* `train_begin.json`: once the optimiser and scheduler exist, global step 0, no optimiser state, the scheduler at
  the base LR, and the trainable tensors re-checked against the init (the run stops if any of these fails);
* `prompts_rank<r>.jsonl`: the prompt ids each optimiser step actually consumed on each process. GRPO logs them from
  the reward call of the step's generation batch, the SFT control from the token ids of the batch fed to the model.
  So batching and gradient accumulation can't quietly make the four runs see different prompts at a step;
* a checkpoint at exactly the scheduled steps (18 checkpoints + step 0).

```bash
# GRPO: all 3 GPUs, one run at a time; identical except --start/--output
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start A --output runs/L3/grpo_A > runs/L3/grpo_A.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start B --output runs/L3/grpo_B > runs/L3/grpo_B.log 2>&1
```

```bash
# Agree-only SFT controls: the same 1440 filtered prompts, same order, 12 prompts/step, 120 steps, LoRA, optimiser;
# their own calibrated LR (CONTROL_LR, = GRPO_LR here)
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode control --difficulty L3 --start A --output runs/L3/sftctl_A > runs/L3/sftctl_A.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_sft.py --mode control --difficulty L3 --start B --output runs/L3/sftctl_B > runs/L3/sftctl_B.log 2>&1 &
wait
```

(The optional SFT control at GRPO's LR, `--lr-matched`, only exists when the calibrated LRs differ. They don't.)

Then verify the four runs, before evaluating anything:

```bash
uv run python scripts/verify_runs.py --difficulty L3   # writes results/L3/runs_verified.json; analyze.py requires it
```

It checks every run against the manifest: frozen commit on a clean tree, gated start, frozen LR, steps, data
and checkpoint schedule. It checks that all four trained the byte-identical fresh LoRA from a fresh optimiser.
And it checks that at every step k all four consumed rows 12(k−1)…12k−1 of the filtered set, each exactly
once. It prints the prompt ids of the first steps of every run. If it fails, stop and report.

What to watch in the GRPO logs: `reward`, `frac_reward_zero_std`, `entropy`, `grad_norm`,
`accuracy`, `parse_rate`. After the launch gate, `frac_reward_zero_std` should start near or below 0.5
and rise as prompts get solved. If it is above 0.7 for the first ~10 steps, stop and report. Something
disagrees with the confirmation. The calibration predicts it will climb past 0.5 somewhere around the middle of
the run while the SFT control keeps a CE gradient on every prompt. That is expected, and one reason step 120 is not
the headline comparison.

## 8. Evaluate trajectories + analyse

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A runs/L3/grpo_B runs/L3/sftctl_A runs/L3/sftctl_B --tasks conflict agree logprob train_reward drift --shard 0 --num-shards 3 > results/L3/traj_eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A runs/L3/grpo_B runs/L3/sftctl_A runs/L3/sftctl_B --tasks conflict agree logprob train_reward drift --shard 1 --num-shards 3 > results/L3/traj_eval_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A runs/L3/grpo_B runs/L3/sftctl_A runs/L3/sftctl_B --tasks conflict agree logprob train_reward drift --shard 2 --num-shards 3 > results/L3/traj_eval_2.log 2>&1 &
wait
```

That is 4 runs × 19 models (step 0 + 18 checkpoints), about 25 per GPU. Expect about two hours.

```bash
uv run python scripts/analyze.py --difficulty L3
```

Each trajectory includes step 0 and every scheduled checkpoint (5, 10, …, 60, 70, …, 120). Displacement is the LoRA ΔW
from step 0. **Step 0 is the official start value**: the merged bf16 start reloaded from disk (its weights hash
checked against the gated one) with the fresh LoRA, whose update is exactly zero. `analyze.py` prints it per start:
S, P_pos, r_KF, r_LF, m, agree accuracy, the parse rates, filtered-train reward and the zero-variance 8-sample
fraction. GRPO and SFT from the same start have the same step-0 model, so it flags any difference between their
step-0 evaluations. Three things are measured separately:

* **filtered-train reward** (`train_reward`, 8 samples on the 1440 training prompts)
* **unfiltered arithmetic accuracy** (`agree`, the never-screened `agree_eval`). Did RL learn arithmetic
  generally, or only the selected boundary?
* **strategy preference** on the fixed conflict set. Primary: the teacher-forced margin
  m = log p(KITE answer) − log p(LAMP answer), which does not depend on getting the arithmetic right on
  a sample. Secondary: the sampled, order-balanced S and the order-conditional rates.

`analyze.py` prints the tables and writes `results/L3/analysis.json` and `plots/L3/`:

* `margin_trajectory.png` (primary) and `strategy_trajectory.png` (secondary): m(t) and S(t) for A/B × GRPO/SFT
* `gap_vs_step.png`, `gap_vs_competence.png`, `gap_vs_displacement.png`: Δm and ΔS against step,
  unfiltered agree accuracy (the matched-competence comparison) and LoRA ΔW displacement
* `order_conditional.png`: P(KITE | KITE first) and P(KITE | LAMP first). Lines apart means a positional strategy.
* `diagnostics.png`: unfiltered accuracy, filtered-train reward, parse, classifiability, P_pos,
  displacement, GRPO reward and `frac_reward_zero_std`

**Pre-specified comparison** (fixed 2026-12-10, before any main-run trajectory existed; `analyze.py` prints it
first):
* **Primary.** The amplification of the A/B margin gap, Δm(t) − Δm(0), GRPO minus SFT control, at matched
  competence. Competence is the mean of the A- and B-start unfiltered agree accuracies at the same step.
  * Matching is restricted to the competence range both methods reach.
  * Both curves are read at the midpoints of `MATCHED_ACC_LEVELS = 10` equal bins of that range, by linear
    interpolation between adjacent checkpoints. If competence is not monotone, the first crossing is used.
  * The statistic is the mean GRPO − SFT difference over the 10 levels, printed with the per-level values.
  * Positive means GRPO separates the A and B strategies more than SFT does at equal competence. Negative means it
    separates them less (erodes), relative to SFT.
* **Secondary.**
  * The same comparison for the sampled S.
  * Per start: the change of m_A and of m_B (and S) since step 0, at matched agree accuracy of that start.
  * The step-matched and displacement-matched curves (including step 120), descriptive only.
  * The order-conditional rates r_KF, r_LF and P_pos, always shown next to S, so a positional strategy cannot pass
    as S ≈ 0.5.
* One seed per run, so there is no significance test. If the accuracy ranges do not overlap, there is no
  matched comparison, and that is reported as such.

**Reading it.** A promising pilot shows all of these, first on Δm, then confirmed on ΔS:
* a sizeable A/B separation;
* a gap that *changed* during ambiguous training (amplification = Δ_t − Δ_0);
* a pre-specified GRPO − SFT difference clearly away from zero, with the same sign across most matched levels.
  The early, matched-accuracy part of the trajectory is the clean comparison. Later, GRPO loses informative groups
  while SFT keeps its CE gradient.

If both methods amplify similarly, the claim becomes "gradient training under observationally
ambiguous supervision amplifies pre-existing latent preferences", not "RL selects".

Optional after A/B:
* the neutral start (`MIXES="" EXTRA="N50" uv run bash scripts/sft_grid.sh L3`), then GRPO from it
  (needs its own screening, since the boundary set is defined by the starts);
* extra seeds: section 9.

## 9. Next phase: mechanism and replication (advisor plan, 2026-12-10)

**What the main runs show (one seed).** The starts are committed (S ≈ 0.99 / 0.005), not 70/30, so this is not
"RL amplifies a 70/30 preference". It is:
1. *Entrenchment.* Training only on prompts where KITE and LAMP give the same answer still makes the start's own
   strategy more dominant in relative answer probability (Δm 9.9 → 18.3 under SFT, → 23.9 under GRPO). Both methods
   do it. This looks solid.
2. *GRPO entrenches further after competence saturates* (replicated over 5 rollout seeds, 9.2). GRPO and SFT are
   almost identical per step and per unit of weight movement through the learning phase (D ≈ 0 to about step 15).
   They separate once agree accuracy plateaus: SFT's amplification levels off, GRPO's keeps rising. The extra is
   generic: GRPO pushes the alternative strategy's answer down exactly as far as a random wrong answer (9.1). The
   mechanism is open (section 10).

Order: (1) decompose the margin on the existing checkpoints (no training); (2) 5 GRPO rollout seeds; (3) only if the
late divergence replicates, the masked-SFT control; (4) then shared LoRA-init seeds; (5) only then another model.

### 9.1 Margin decomposition (existing checkpoints, no training)

The `distractor` task scores, teacher-forced, the KITE answer, the LAMP answer and `DISTRACTOR_SAMPLES = 4` random
wrong answers with the same number of digits (one token per digit, so the same token count; fixed per prompt). Per
start, "preferred" is its own strategy (A: KITE, B: LAMP). With d_X = log p_X(t) − log p_X(0):

    entrenchment = d_pref − d_alt = [d_pref − d_rand] + [d_rand − d_alt]
                                     generic             specific

The format tokens of `<answer>N</answer>` are shared and cancel in each bracket. If the alternative only lost
probability as one more wrong answer (generic sharpening), the specific term is ≈ 0. A positive specific term means
the alternative strategy itself was pushed down beyond a random wrong answer.

`evaluate.py --tasks distractor` adds the task to the existing step files: their other tasks are kept (same model, same
sampling, unchanged data files), so nothing else is re-evaluated.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A runs/L3/grpo_B runs/L3/sftctl_A runs/L3/sftctl_B --tasks distractor --shard 0 --num-shards 3 > results/L3/distractor_eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A runs/L3/grpo_B runs/L3/sftctl_A runs/L3/sftctl_B --tasks distractor --shard 1 --num-shards 3 > results/L3/distractor_eval_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A runs/L3/grpo_B runs/L3/sftctl_A runs/L3/sftctl_B --tasks distractor --shard 2 --num-shards 3 > results/L3/distractor_eval_2.log 2>&1 &
wait
uv run python scripts/decompose.py --difficulty L3
```

`decompose.py` prints, per method and start, d_pref, d_alt, d_rand and the two terms. Then it prints their time-averages
over steps 40–120, and GRPO − SFT, i.e. where the extra late GRPO entrenchment comes from. It also prints GRPO's
training signal per checkpoint interval: the fraction of prompt groups with zero reward variance (no gradient) and the
sampled-completion token entropy, both from the training log, next to the evaluation-time zero-variance fraction of
both methods. Plots: `margin_decomposition.png`, `grpo_signal.png` (against step and against the start's own margin);
table view: `results/L3/decomposition.json`.

**Result (main runs, 2026-12-10).** Late (40–120) GRPO − SFT, in nats:

| start | entrenchment | generic | specific | d_pref | d_alt | d_rand |
|---|---|---|---|---|---|---|
| A | +1.61 | +1.61 | +0.01 | −0.26 | −1.87 | −1.86 |
| B | +2.34 | +2.42 | −0.08 | −0.18 | −2.52 | −2.59 |

* All of GRPO's extra entrenchment is generic. It pushes the alternative's answer and random wrong answers down by
  the same extra amount, and raises the preferred answer slightly *less* than SFT. Summed over the starts this is
  3.95 nats, i.e. essentially all of the main run's L = +3.97.
* Within every run the specific term is about −0.5, under both methods. A negative specific term is what uniform
  sharpening gives when the alternative starts out more probable than a random number, so it is not evidence of
  protection; `decompose.py` prints the step-0 log p of each answer to check that condition.
* The gap opens at steps 20–40, as GRPO's zero-variance group fraction rises from about 0.1 to 0.67 and its entropy
  falls from 0.23 to 0.05. Over 40–120, 74–89% of GRPO's groups carry no gradient.

`decompose.py --seeds` applies the same decomposition to each rollout seed's late gap (9.2), against the main SFT
control: `results/L3/decomposition_seeds.json`. It was added after the seed results and is exploratory.

### 9.2 GRPO rollout seeds (phase A)

Same merged starts, same fresh LoRA file, same prompts, order, LR and steps as `grpo_A` / `grpo_B`. Only the seed
changes: `ROLLOUT_SEED_BASE + s` for s = 1…5. With the LoRA loaded from disk, no dropout and unshuffled data, that
seed only changes the rollout sampling. The main SFT controls are the deterministic reference (sequential, no dropout),
so they are not re-run. These runs also log every completion's (prompt id, reward), i.e. which prompts carried a
gradient at each step. 9.3 needs that.

**Pre-specified** (in `config.py`, recorded in `manifest_rollout.json` before any seed run). The matched-accuracy mean
of section 8 is not used for this confirmation: accuracy plateaus and is not monotone late, so one level carried 74% of
it. For seed s:

    D_s(t) = amp_m(GRPO s, t) − amp_m(SFT, t),   amp_m(t) = Δm(t) − Δm(0),   Δm = m_A − m_B

Each run's amplification is taken from its **own** step 0, even though the step-0 models are identical. That keeps the
statistic robust to tiny serialisation or evaluation differences.

* **Primary**: L_s = (1/80) ∫ D_s(t) dt over **40 ≤ optimizer step ≤ 120** (`ROLLOUT_LATE`; literally those steps,
  not "the last N checkpoints"). This is the normalised trapezoidal AUC over the saved checkpoints in the window.
  Checkpoints are every 5 steps to 60 and every 10 after; the trapezoid gives every unit of training time equal weight,
  so the dense 40–60 stretch is not over-weighted.
* **Replication criterion (direction)**: L_s > 0 for all five independently sampled GRPO rollout seeds. Under a
  symmetric independent-sign null this corresponds to a one-sided sign-test probability of 1/32. That null is
  idealised: the five runs share the starts, the data and the SFT reference.
* **No magnitude threshold.** L_1…L_5 are reported with their mean, median, min and max. All five at +0.01 nats would
  mean the direction replicated but the effect is negligible.
* **Secondary**: time-averages over `ROLLOUT_EARLY = (0, 20)` (expected ≈ 0) and over the whole run; the OLS slope of
  D_s over the late checkpoints; per start, the late time-average of the change of its own margin, GRPO − SFT; mean
  GRPO − SFT at matched agree accuracy and at matched LoRA displacement.
* The main GRPO runs motivated this phase. They are printed for reference and not counted (their L is +3.97).
* If all five L_s are positive with a non-trivial magnitude, go straight to the masked-SFT control (9.3).

```bash
uv run python scripts/write_manifest.py --difficulty L3 --phase rollout
```

It refuses a dirty tree, main runs that did not pass `verify_runs.py`, and any change since the main freeze to the starts,
the LoRA init, the data files, `uv.lock` or any frozen config value. `train_grpo.py --rollout-seed` refuses to run at any
other commit. Then the 10 runs, one at a time on all 3 GPUs (output dirs are fixed: `runs/L3/grpo_<start>_r<s>`):

```bash
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start A --rollout-seed 1 > runs/L3/grpo_A_r1.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start B --rollout-seed 1 > runs/L3/grpo_B_r1.log 2>&1
# ... the same for --rollout-seed 2, 3, 4, 5
```

```bash
uv run python scripts/verify_runs.py --difficulty L3 --phase rollout   # writes results/L3/rollout_verified.json
```

On top of the section-7 checks, against `manifest_rollout.json`, it checks each run's seed and the reward log. Every
step must have 8 rewards for each of its 12 prompts. The zero-variance fraction and mean reward recomputed from them must
equal what TRL logged at that step, so the active-prompt mask is exact. The fresh-LoRA hash must equal the main runs'.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/grpo_A_r1 runs/L3/grpo_B_r1 runs/L3/grpo_A_r2 runs/L3/grpo_B_r2 runs/L3/grpo_A_r3 runs/L3/grpo_B_r3 runs/L3/grpo_A_r4 runs/L3/grpo_B_r4 runs/L3/grpo_A_r5 runs/L3/grpo_B_r5 --tasks logprob agree distractor drift --shard 0 --num-shards 3 > results/L3/seed_eval_0.log 2>&1 &
# ... --shard 1 on GPU 1 and --shard 2 on GPU 2, then wait
uv run python scripts/analyze_seeds.py --difficulty L3
```

The seed runs skip the sampled conflict and train-reward tasks: S is at its ceiling, and the training log already has
the zero-variance fraction of the actual rollouts. `analyze_seeds.py --partial` shows the seeds verified and evaluated
so far, without a decision. Outputs: `seeds_divergence.png` (D_s per seed, the amplification curves, and each seed's
zero-variance fraction) and `results/L3/rollout_analysis.json`.

**Result (2026-12-11, rollout freeze e18a586): REPLICATED (direction).** L_s > 0 for all five seeds; under a symmetric
independent-sign null, a one-sided sign-test probability of 1/32.

| | r1 | r2 | r3 | r4 | r5 | mean | median | min | max | main (not counted) |
|---|---|---|---|---|---|---|---|---|---|---|
| L_s [nats] | +4.13 | +4.72 | +3.50 | +4.40 | +3.41 | +4.03 | +4.13 | +3.41 | +4.72 | +3.97 |

* Magnitude: the seed-to-seed SD is about 0.57 nats, and the smallest L_s is 85% of the mean. Over the same window
  the SFT control's own amplification averages about 8.4 nats, so GRPO adds roughly half again on top of it.
* Secondary: early (0–20) D_s is +0.08 to +0.20 in every seed; the late slope is positive in every seed
  (+3.9 to +7.1 per 100 steps), so the gap is still widening at step 120; both starts contribute in every seed
  (own m_A +1.68 to +2.51, own −m_B +1.56 to +2.52); matched agree accuracy +0.30 to +0.42; matched LoRA displacement
  +0.37 to +0.40. The main run's L (+3.97) lies inside the seed range.
* Scope: this varies only GRPO's rollout sampling. The starts, the fresh LoRA, the data order and the deterministic SFT
  reference are shared (9.4 varies the LoRA init).
* Incident: `grpo_B_r1` was killed at step 51 by the host (SIGKILL on rank 0, no Python error; most likely the
  out-of-memory killer on the shared server). It was moved to `runs/L3/crashed/grpo_B_r1` and re-run with the same
  seed before any of its checkpoints were evaluated and before `analyze_seeds.py` was run; the re-run passed
  `verify_runs.py`.

### 9.3 Masked-SFT control (superseded by section 10, Phase 2; kept as the record of the first proposal)

`SFT-active-mask`: the SFT control's 12 prompts, order, LR, fresh LoRA and steps, but CE only on the prompts that had
non-zero reward variance at that step in the paired GRPO run. The mask comes from that run's reward log
(`runlogs.active_prompts`).
* ordinary SFT < masked SFT ≈ GRPO: the extra entrenchment is GRPO's adaptive selection of boundary prompts.
* ordinary SFT ≈ masked SFT < GRPO: selection is not enough; GRPO's within-group credit assignment or on-policy
  objective does it.
* all similar: the difference was an optimisation / control artefact.

To decide before implementing (proposals in brackets):
* **Normalisation.** Either the mean CE over the active prompts (the same step scale as ordinary SFT), or the sum
  divided by all 12 (the step shrinks with the active fraction). [Sum over the active prompts' tokens divided by the
  tokens of all 12, because that is what GRPO does: TRL's `dapo` loss divides by the completion tokens of every group
  in the generation batch, zero-variance groups included (`grpo_trainer.py`, `num_items_in_batch`).]
* **Which seed's mask.** One masked run per GRPO seed, or one run against one seed. [One per seed and start, 10 runs,
  so each seed has a paired comparison.]
* **Statistic.** [Per seed, M_s = the late (40–120) time-average of amp(masked SFT s) − amp(SFT), and the share of
  the gap it reproduces, M_s / L_s; reported per seed with mean, median, min and max, no threshold.]
* **Steps with nothing active** still move the weights through Adam momentum, in GRPO as in masked SFT, so that part
  matches.

9.1 makes a rival mechanism concrete. GRPO's whole extra is wrong answers going down, and GRPO, unlike SFT, explicitly
lowers the probability of its own failed samples (negative advantages). Masked SFT copies GRPO's prompt selection but
has no such term, so "ordinary SFT ≈ masked SFT < GRPO" would point at it. The direct test would be a GRPO arm with
negative advantages set to zero (positive-only), on the same seeds. [Optional; advisor's call.]

### 9.4 Later

Phase B: 3 shared LoRA-init seeds, each init used by A/B × GRPO/SFT. This tests whether the result depends on the
particular low-rank trainable subspace. It is a separate source of randomness from 9.2, kept apart so that a failure
is interpretable. Then another model, e.g. Qwen3.5-4B. (Section 10 places these under Phase 4.)

## 10. Experiment 0 frozen; the research programme (advisor, 2026-12-11)

Sections 1–9 are **Experiment 0**. Its code: main runs at `db605e6`, rollout seeds at `e18a586`, analyses at
`871a638`. Nothing in `data/L3`, `runs/L3`, `results/L3` or `plots/L3` changes again. Every new phase writes to its
own directories, `data/P<n>`, `runs/P<n>`, `results/P<n>` and `plots/P<n>`, and reads Experiment 0 only.

**One question, not two findings.** On an agree prompt y_K = y_L, so neither CE nor GRPO gets any direct information
that separates "use KITE" from "use LAMP". There is no direct selection pressure on source identity. Any change in
the conflict preference is a spillover, off the training distribution, of updates that were identical for the two
strategies on the training examples. Experiment 0 gives a candidate transfer function:

    starting distribution → distributional sharpening → change in the KITE/LAMP margin

The original question then becomes testable as a prediction. Phase 1 fits that function on Experiment 0, and Phase 3
checks it on intermediate starts. Phase 2 asks why GRPO produces it.

### 10.0 Phase 0: freeze Experiment 0

`scripts/freeze.py` records the sha256 of every file under the Experiment 0 roots (`data/L3`, `data/calibration`,
`runs/L3`, `results/L3`, `plots/L3`) in `results/freeze/exp0.json`, outside those roots. Run it once, after
`git pull`:

```bash
uv run python scripts/freeze.py write exp0
```

It prints the manifest's own sha256. That value goes into `FROZEN_MANIFEST_SHA256` in `freeze.py` and into this
section, and the commit that records it is tagged `exp0`. Then make everything read-only and check it:

```bash
chmod -R a-w data/L3 data/calibration runs/L3 results/L3 plots/L3 results/freeze/exp0.json
```

```bash
uv run python scripts/freeze.py check exp0
```

`check` re-hashes everything. A changed, missing or new file under a root is a FAIL. It warns about any path still
writable; that warning means nothing if you run as root, since root can write anyway. Re-run `check` before any
analysis that reads Experiment 0.

Manifest sha256: `396d1191a52631c8eb110220f4945e942ba4297a1399df35c8c0a84feb3a78ea` (written 2026-12-12; recorded
2026-12-14).

### 10.1 Phases (advisor-authorised order)

| phase | what | trains? | status |
|---|---|---|---|
| 0 | freeze Experiment 0; Phase 1 pre-registration | no | done (digests deferred while exploratory) |
| 1 | response curves on Experiment 0 ([docs/P1_spec.md](docs/P1_spec.md)) | no | done and frozen (10.4) |
| 2 | mechanism matrix (below; primary outcome in 10.4), into `runs/P2_mechanism` and `results/P2_mechanism` | yes | arms not built yet; the next build (advisor 2026-12-13: continue in parallel, do not pause) |
| 3 | soft-label intermediate starts (10.2); the m0 → m_T mapping measured directly, held-out q levels designated before training (10.4); GRPO and SFT | yes | **construction search closed (advisor, 2026-12-13).** V1 failed the continuum checks (10.2); V2 (10.5): γ removes the jump but costs mass, and the γ × λ grid has no passing or near-passing variant. V1 and V2 are frozen artifacts (`freeze.py p3warm`); no RL from any of them |
| 3b | P3_basin and P3_tradeoff (10.6): is V1's jump a sharp transition, a basin / path dependence, or a steep ordinary response; and does the mass-vs-calibration trade-off cause it | yes | Part A done (2026-12-14): side A jumps between q 0.62 and 0.63, side B is graded (single runs; B1 does not replicate the jump); commitment rule frozen; Part D done (2026-12-14): higher w lowers mass and commitment on both sides, lower w commits A but sends B60–B65 positional; B1 done (2026-12-15): the jump does not replicate, two humps not shown; Part C built, its sources and q to be fixed with the advisor |
| 4 | generality: second task, Qwen3.5-4B, a non-Qwen model, another RL algorithm, reversal | yes | single-token task: tokenizer audit and generator to be built in parallel (10.6, Part E) |

**Phase 2: the mechanism matrix.** Every arm runs from the Experiment 0 starts, with their data, LoRA init, LR and
steps. Each masked arm is paired with a GRPO rollout seed s, and k_{s,t} is the number of that seed's 12 groups that
were active at step t:

| arm | loss |
|---|---|
| SFT-all | the existing control |
| SFT-active-diluted | CE only on the k_{s,t} active prompts; the denominator stays that of all 12, as in TRL's `dapo` |
| SFT-active-renorm | the same prompts, normalised over k_{s,t} |
| SFT-random-diluted | k_{s,t} random prompts out of the same 12, with the full denominator; 5 masks per seed |
| GRPO | the existing runs |
| GRPO positive-only | negative advantages set to 0; everything else unchanged, including the denominator |
| GRPO negative-only | positive advantages set to 0 |
| GRPO dynamic sampling | zero-variance groups discarded and refilled from a frozen reservoir in a fixed order, until 12 active groups. Run at a fixed update budget (120 steps of 12 active groups) and at a fixed rollout budget (the same number of sampled groups as vanilla GRPO). TRL has no native support, so it is our own code. |

How to read it:

* random ≈ active < SFT-all: the amount of gradient is enough to explain it.
* random < active ≈ GRPO: which prompts stay active matters.
* active-diluted < active-renorm ≈ GRPO: the normalisation, i.e. the effective update size, matters.
* every SFT arm < GRPO: the RL loss itself matters.

The sign arms record accuracy, margin, entropy, LoRA displacement, policy KL and the active fraction. If their
displacements differ a lot, displacement-matched versions follow; the natural dynamics come first. A KL penalty is
only a later sanity check.

**Phase 3 seeds per level:** 55/45: 20 rollout seeds; 60/40: 10; 70/30: 5–10; 80/20: 5.

**Phase 4.**

* **Second task:** single-token answers drawn from labels that are exactly one token under every tokenizer to be
  tested, in the real answer context; 16 or 32 labels, frozen.
* **Qwen3.5-4B:** its own environment and lockfile (the Experiment 0 environment stays frozen). Before it enters the
  matrix it must pass a smoke chain: load, LoRA, forward, backward, save, reload, merge, reload merged, 2 SFT steps,
  2 GRPO steps.
* **Reversal:** compare checkpoints at matched margin, not matched step.

### 10.2 Soft-label warm starts (Phase 3 construction)

Mixed hard labels failed in two ways (section 2): at 55/45 the model learned the position rule, and at 70/30 the
majority rule. The weight-space blends failed too (2b). The new objective gives every conflict example the same
target distribution, so no per-example cue can beat calibration. For start A at target q:

    L_A(x) = −q · log P(y_K | x) − (1 − q) · log P(y_L | x)        (B: q and 1 − q swapped)

Both terms are full-sequence log-probabilities. This is a proper scoring rule: per prompt its minimum is exactly
P(y_K) = q and P(y_L) = 1 − q. It also keeps the probability mass on the two legitimate answers, which a constraint
on their ratio alone would not.

* **Order twins.** Every conflict example appears in both orders with the same target, so position carries no
  information. There is no positional penalty in version 1. P_pos is gated afterwards, and a penalty is added as
  version 2 only if position still shows up.
* **Agree anchors.** Plain CE on agree examples keeps arithmetic and format competence fixed.
* **Targets.** q ∈ {0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90}, with exact mirrors 1 − q, plus the neutral 0.50.
* **Measured, not required to equal q:**
  * q̂ = P(y_K) / (P(y_K) + P(y_L));
  * the teacher-forced margin;
  * the mass on {y_K, y_L};
  * sampled S;
  * P_pos;
  * agree accuracy and parse rate.
* **What success looks like:** a smooth, monotone relation from q to q̂, with low P_pos, matched agree competence
  and mirrored margins. The chosen starts are then merged into the base as in 2c.

**As built** ([p3.py](src/rl_strategy/p3.py), [soft_training.py](src/rl_strategy/soft_training.py),
[p3_warm.py](scripts/p3_warm.py)):

* **Data.** Experiment 0's 512 warm slots (400 conflict, 112 agree anchors), read-only and in Experiment 0's slot order.
  Each slot is followed by its order twin, giving 1024 examples in `data/P3/soft_twins.jsonl`, and every batch of 8
  holds 4 twin pairs. The anchors are twinned too, so they stay 22% of the data, as in Experiment 0. The file holds no
  weights: all 15 starts train on identical rows, and only (w_K, w_L) differ.
* **Starts.** N50 and A/B at each q, 15 in all. Every start begins from the same LoRA init (the seed is set before the
  adapter is created) and uses Experiment 0's warm-start LoRA, optimiser, LR 1e-4 and batch 8. Each trains 256 steps,
  two passes, with a checkpoint at step 128 (end of the first pass) as a convergence check.
* **Tokenisation and loss.** Each example is tokenised as evaluation and GRPO see it: the chat-templated prompt, then
  the answer, then end-of-turn. The loss divides by the weighted count of completion tokens, so q = 1 is exactly
  Experiment 0's hard-label CE. `soft_log.jsonl` records, per step, the batch's q̂ and mass before the update.
* **Readout.** `evaluate.py` on Experiment 0's `conflict_eval`, whose KITE and LAMP answers have equal token length,
  and on `agree_eval`.

```bash
uv run python scripts/p3_warm.py data
```

It prints 4 PASS lines and the file's sha256.

```bash
mkdir -p runs/P3/warm
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_warm.py train --shard 0 --num-shards 3 > runs/P3/warm/train_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/p3_warm.py train --shard 1 --num-shards 3 > runs/P3/warm/train_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/p3_warm.py train --shard 2 --num-shards 3 > runs/P3/warm/train_2.log 2>&1 &
```

Each GPU trains 5 starts, one after another, each in its own process that logs to `runs/P3/warm/<name>.log`. Finished
starts are skipped. If a start fails, delete its directory `runs/P3/warm/<name>` and re-run that shard.

```bash
mkdir -p results/P3/warm
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --p3-warm --tasks conflict agree logprob --agree-samples 8 --out-dir results/P3/warm --shard 0 --num-shards 3 > results/P3/warm/eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/evaluate.py --difficulty L3 --p3-warm --tasks conflict agree logprob --agree-samples 8 --out-dir results/P3/warm --shard 1 --num-shards 3 > results/P3/warm/eval_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/evaluate.py --difficulty L3 --p3-warm --tasks conflict agree logprob --agree-samples 8 --out-dir results/P3/warm --shard 2 --num-shards 3 > results/P3/warm/eval_2.log 2>&1 &
```

```bash
uv run python scripts/p3_warm.py summary
```

The summary prints one row per start:

* the target, and q̂ (mean and median);
* the teacher-forced P_pos (q̂ on KITE-first minus LAMP-first prompts);
* the margin m0 and the mass;
* sampled S and P_pos;
* agree accuracy and parse rate;
* the training-batch q̂ at the end of each pass.

It applies these checks:

| check | condition |
|---|---|
| monotone | N50 at 0.50, A rising and B falling with q |
| mirror | \|q̂_A + q̂_B − 1\| ≤ 0.05 at every q |
| position | P_pos ≤ 0.15, sampled and teacher-forced |
| agree | accuracy within 0.05 of N50 |
| parse | ≥ 0.90 |

Smoothness is described, not gated: the steps in q̂ between adjacent levels are printed next to the requested steps.
The summary writes `results/P3/warm_summary.json`. If q̂ saturates or jumps the way the hard labels did, stop and
report; do not force a continuum.

**Levels fixed before any Phase 3 training** (`p3.FIT_LEVELS`, `p3.HOLDOUT_LEVELS`, committed 2026-12-12): the fit
anchors are q ∈ {0.55, 0.70, 0.90} and the holdouts q ∈ {0.60, 0.65, 0.75, 0.80}. The holdouts' warm starts are built
and measured like the others, since their m0 is an input. Only their RL outcomes are held out of the fit.

**V1 result (2026-12-12): failed the checks.** It is frozen as a diagnostic and not used for Phase 3. The 15
starts (`p3_warm.py summary`; "pos" is the teacher-forced |q̂_KF − q̂_LF| and the sampled P_pos):

| start | target P(y_K) | q̂ | m0 | mass | pos (teacher-forced / sampled) | agree | training q̂, pass 1 / 2 |
|---|---|---|---|---|---|---|---|
| N50 | 0.50 | 0.496 | −0.02 | 0.344 | 0.165 / 0.214 | 0.598 | 0.498 / 0.472 |
| A55 | 0.55 | 0.544 | +0.39 | 0.359 | 0.140 / 0.230 | 0.631 | 0.575 / 0.569 |
| B55 | 0.45 | 0.424 | −0.53 | 0.324 | 0.072 / 0.055 | 0.605 | 0.466 / 0.450 |
| A60 | 0.60 | 0.571 | +0.52 | 0.311 | 0.087 / 0.209 | 0.633 | 0.631 / 0.569 |
| B60 | 0.40 | 0.324 | −1.48 | 0.292 | 0.166 / 0.148 | 0.521 | 0.314 / 0.357 |
| A65 | 0.65 | 0.928 | +3.85 | 0.446 | 0.014 / 0.049 | 0.602 | 0.921 / 0.898 |
| B65 | 0.35 | 0.240 | −2.05 | 0.314 | 0.060 / 0.088 | 0.573 | 0.282 / 0.245 |
| A70 | 0.70 | 0.930 | +4.51 | 0.502 | 0.038 / 0.022 | 0.591 | 0.947 / 0.917 |
| B70 | 0.30 | 0.155 | −3.03 | 0.408 | 0.017 / 0.019 | 0.611 | 0.041 / 0.075 |
| A75 | 0.75 | 0.933 | +4.79 | 0.446 | 0.020 / 0.022 | 0.554 | 0.973 / 0.923 |
| B75 | 0.25 | 0.049 | −5.26 | 0.529 | 0.028 / 0.002 | 0.603 | 0.014 / 0.041 |
| A80 | 0.80 | 0.970 | +5.24 | 0.481 | 0.020 / 0.029 | 0.568 | 0.991 / 0.959 |
| B80 | 0.20 | 0.027 | −5.29 | 0.455 | 0.005 / 0.002 | 0.530 | 0.009 / 0.047 |
| A90 | 0.90 | 0.985 | +7.45 | 0.557 | 0.010 / 0.015 | 0.584 | 0.997 / 0.995 |
| B90 | 0.10 | 0.008 | −7.76 | 0.623 | 0.002 / 0.000 | 0.646 | 0.003 / 0.001 |

The checks:

* monotone: PASS.
* mirror: FAIL, at 0.60, 0.65 and 0.70 only.
* position: FAIL, at N50, A55, A60 and B60 only.
* agree: FAIL, B60 −0.077 and B80 −0.068 from N50.
* parse: PASS.

The stop rule above applied. Observations:

* **The A side jumps** between q = 0.60 and 0.65: q̂ 0.571 → 0.928, m0 +0.52 → +3.85. The training-batch q̂ jumps
  too (A65 is at 0.92 by the end of the first pass), so the optimiser produces the jump, not the readout. The B side
  is graded but overshoots every target.
* **Position contamination is confined to the near-neutral starts.** N50 picks the first-listed reading about 61% of
  the time. The committed starts are clean.
* **The measured m0 does not rescue V1** (advisor). An m0 = 0.52 start that is partly positional and an m0 = 3.85
  start that is cleanly source-based are not two points on one scalar axis.

**The jump is a construction result, not a general claim about SFT.** Under the ordinary soft-label objective,
Qwen3-4B shows a sharp transition from mixed or positional behaviour to a committed source policy as the requested
source preference rises.

**Candidate mechanism.** Write M = P(y_K) + P(y_L) and q̂ = P(y_K) / M. The V1 loss of a conflict example is then
−log M + CE(q, q̂). It rewards two things: mass on the two legitimate answers, and calibration of their ratio.

The measured mass is 0.29–0.36 at the mixed starts and 0.45–0.62 at the committed ones: computing one answer well is
easier than holding both. Take two stand-in states, mixed (q̂ = q, M ≈ 0.31–0.33) and committed (q̂ ≈ 0.93,
M ≈ 0.45). Their losses:

| q | mixed | committed | cheaper |
|---|---|---|---|
| 0.60 | 1.84 nats | 1.91 nats | mixed |
| 0.65 | 1.76 nats | 1.78 nats | about a tie |
| 0.70 | 1.72 nats | 1.65 nats | committed |

The crossover falls where the jump happened. This is a consistency check, not a proof. Section 10.5 tests it
causally.

### 10.3 Phase 1: running it

The spec ([docs/P1_spec.md](docs/P1_spec.md)) was approved by the advisor on 2026-12-11. Every output records its
sha256, and the analysis refuses inputs extracted under any other version, so the spec does not change from here on.
Phase 1 reads Experiment 0 only and writes `results/P1`. Freeze Experiment 0 first (10.0).

**Extraction (GPU).** 14 runs × 13 checkpoints. For each one, it records the teacher-forced log-probs of y_K, y_L and
every structured candidate on the 512 conflict prompts, and log p over the 11 answer tokens along y_K and y_L:

```bash
mkdir -p results/P1/logs
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/p1_extract.py --shard 0 --num-shards 3 > results/P1/logs/extract_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/p1_extract.py --shard 1 --num-shards 3 > results/P1/logs/extract_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/p1_extract.py --shard 2 --num-shards 3 > results/P1/logs/extract_2.log 2>&1 &
```

**Error taxonomy, B2 (GPU).** 240 training prompts × 16 samples at t ∈ {0, 20, 40, 80, 120}. Run it after the
extraction, or on other GPUs:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/p1_errors.py --shard 0 --num-shards 3 > results/P1/logs/errors_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/p1_errors.py --shard 1 --num-shards 3 > results/P1/logs/errors_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 uv run python scripts/p1_errors.py --shard 2 --num-shards 3 > results/P1/logs/errors_2.log 2>&1 &
```

Both scripts skip steps that are already done (same spec, data, adapter and outputs), so re-running a shard after a
crash resumes it.

**Analysis (CPU).** First confirm the freeze, then analyse:

```bash
uv run python scripts/freeze.py check exp0
```

```bash
uv run python scripts/p1_analyze.py
```

`p1_analyze.py` refuses to run if any run or checkpoint is missing, was extracted under another spec, comes from an
adapter whose sha256 is not the frozen one, or does not reproduce Experiment 0's own log-probs (|mean difference| ≤
0.05 nats). It writes:

* `results/P1/response.json`: P1-A, P1-A2, the transport check, coverage, B1 and B2.
* `results/P1/transfer.json` and `transfer_draws.npz`: the law for Phase 3.
* `results/P1/b1_prompts.jsonl`: B1 per prompt.

The last line it prints is the sha256 of `transfer.json`, which itself records the draws' sha256. That value goes
into `FROZEN_TRANSFER_SHA256` in `src/rl_strategy/p1.py` and into this section, in a commit, before any Phase 3
training. `p1.load_law`, the only way Phase 3 reads the law, refuses while the value is unset or if either file has
changed. Once it is set, re-running `p1_analyze.py` leaves the frozen law alone and writes `transfer.rerun.*` beside
it, so the law is never refitted.

Transfer law sha256: *(pending; the advisor deferred hashing and freezing while the work is exploratory)*.

### 10.4 Phase 1 results and the decisions taken on them (advisor, 2026-12-12)

The inputs reproduced Experiment 0 to within 0.0025 nats.

* **The alternative behaves like an ordinary wrong digit.** At the decision token it moves within about 5% of what an
  ordinary competitor does, given the same starting log p in the same context. Late residual: SFT −0.14 against a
  generic −2.9; GRPO −0.27 against −4.8. It falls slightly *more*, never less. GRPO − SFT is about 93% generic:
  −0.12 [−0.16, −0.09] pooled, "ordinary"; B alone is "strategy-specific" by 0.003 nats of the band. Full sequence:
  GRPO's extra change sits at the first differing digit, where the alternative matches the ordinary candidates that
  diverge at the same digit.
* **GRPO's response law is steeper:** late β is higher than SFT's by +0.08 (A) and +0.14 (B), intervals about ±0.005.
* **Transport fails.** Adjacent digits (and near-miss answers) fall far less than their starting probability
  predicts: +0.86 / +0.59 nats for GRPO / SFT. Distant, boundary, structural and arbitrary competitors are on the
  curve. Late errors on the training prompts become near-misses (B2). Probability mass is not redistributed by
  initial likelihood alone; local answer structure matters.
* **Transfer illustration:** every q target is extrapolative, model-dependent (linear and piecewise differ 3–4×) and
  mechanism-dependent.
* **Training signal:** about 20% of groups are active after step 40, barely related to screening difficulty.
  Accuracy on the training prompts is matched between GRPO and SFT (about 0.90 at the end).

**Exploratory back-test of the frozen P1 transfer models.** `scripts/p1_backtest.py` (read-only, no refit)
applies the written models, unchanged, to Experiment 0's own starts. It compares the predicted and actual
late-window movement of the decision-token margin m = log p(preferred digit) − log p(alternative digit), and writes
`results/P1/backtest.json`:

```bash
uv run python scripts/p1_backtest.py
```

The starting decision-token margin is +2.10 (A) and +2.34 (B). Movement in nats; GRPO is the mean of the 5 seeds:

| | actual | linear (pooled) | piecewise (pooled) | piecewise (own start) |
|---|---|---|---|---|
| GRPO A | +5.87 | +0.61 | +4.62 | +5.38 |
| GRPO B | +4.91 | +0.68 | +4.80 | +4.02 |
| SFT A | +3.89 | +0.38 | +2.92 | +3.56 |
| SFT B | +2.99 | +0.43 | +3.04 | +2.38 |
| GRPO − SFT, A | +1.98 | +0.23 | +1.70 | +1.82 |
| GRPO − SFT, B | +1.92 | +0.25 | +1.76 | +1.64 |

**The linear extrapolation fails strongly. The pre-specified piecewise model reproduces much of the committed-start
movement, but the evaluation is largely outside registered support and is not treated as confirmation.**

* What fails is a single linear law, fitted mostly on wrong competitors, extrapolated to a high-probability winning
  token. The competitor side holds: the alternative moves like an ordinary competitor (about −5.1 nats GRPO, −3.1
  SFT). The miss is the winner. The linear law has it falling with its context's common downward shift, by about
  4 nats; it actually rises by about 0.3.
* The response is strongly nonlinear near the top of the distribution; a high-probability token escapes the common
  downward movement of its competitors.
* Three caveats on the piecewise agreement: only 14–15% of the prompts lie in registered support; the evaluation is
  in the same runs and contexts that produced the curve; start A is under-predicted in every seed.
* Raw extra GRPO suppression appears mostly as a context-wide downward shift. That is descriptive, in this
  parameterisation, not a mechanistic decomposition; Phase 2 decides mechanism.

**What Phase 1 established (P1 is frozen; it is not modified further).**

1. The alternative is essentially an ordinary competitor.
2. GRPO suppresses competitors more strongly than matched SFT.
3. The difference sits primarily at the decision token.
4. Starting probability is not sufficient: near-miss structure matters (adjacent digits are protected), so the
   dynamics are not p_T ∝ p_0^(1/T).
5. A global linear response fails badly at the top of the distribution.
6. A nonlinear response captures much more, but the relevant region lacks support.
7. So Experiment 0 cannot cleanly predict the regime in which two strategies are both live.

**Decisions.**

1. **Phase 3 measures the law directly** in the regime where two genuinely viable, reward-equivalent strategies both
   hold meaningful mass. It is not a confirmatory test of the Experiment 0 law; the Experiment 0 models (piecewise
   and linear) are plotted only as exploratory benchmarks, labelled as such.
2. **Phase 3 is internally predictive**, all against the *measured* starting margin m0 = log P_K − log P_L, never the
   nominal q (soft-label training may not realise the requested ratio):
   * targets q ∈ {0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90} (with mirrors);
   * fit anchors q ∈ {0.55, 0.70, 0.90} and untouched holdouts q ∈ {0.60, 0.65, 0.75, 0.80}, designated before any
     training;
   * a monotone piecewise-linear mapping m0 → Δm through the anchors' measured points, fitted separately for GRPO
     and for SFT, then used to predict the holdouts;
   * also predicted: D(m0) = Δm_GRPO(m0) − Δm_SFT(m0), where in starting-preference space RL begins to differ
     from SFT;
   * 20 rollout seeds at q = 0.55, where drift competes with the signal.
3. **Phase 2 primary:** for ordinary competitors in supported bins,
   G(ℓ0) = E[Δlog p_GRPO − Δlog p_SFT | log p_0 = ℓ0], reported binwise over starting log-probability and
   summarised by the equally weighted mean over the supported 0.5-nat bins. It uses raw changes, so it keeps the
   whole effect, including the common downward movement. Reported separately as shape descriptors: Δβ, the
   alternative's residual, the category residuals and the first-divergence-token effects.
4. **Phase 2 runs as planned**: SFT-all; active-mask diluted and renormalised; random-mask controls; full GRPO;
   positive-only; negative-only; dynamic sampling. Its job is to explain why GRPO's generic sharpening is steeper
   than SFT's. The random-mask control matters most, because screening difficulty does not separate the prompts
   that stay active.
5. **The near-miss result stands on its own.** The Phase 4 single-token task should use a label set with no
   semantic or numeric adjacency: if the protection disappears, numeric structure caused it; if similar
   neighbourhoods appear anyway, representation geometry does.
6. **Phases 2 and 3 run in parallel.** Phase 3 does not wait for the mechanism results.
7. Research tree: Experiment 0 establishes generic sharpening → Phase 2 identifies causally why GRPO sharpens more →
   Phase 3 measures the m0 → m_T curve with both strategies live → does the Phase 2 mechanism explain its shape?

### 10.5 Warm-start V2 construction (advisor, 2026-12-12)

Phase 3 does not launch on the V1 starts (10.2). V1's runs and readouts stay where they are, read-only. V2 writes
only to `runs/P3/warm_v2/<variant>` and `results/P3/warm_v2/<variant>`, with one variant per objective, named
`g<γ>_p<λ>` (for example `g4_p0` or `g4_p0.25`).

**Objective.** For a conflict example, V1 is −log M + CE(w_K, q̂). V2 is

    L = −log M + γ · CE(w_K, q̂)    [+ λ · (m_KF − m_LF)² per order-twin pair]

Here m = log P(y_K) − log P(y_L), measured on the KITE-first and the LAMP-first twin. Anchors keep plain CE, and the
loss keeps V1's token-weighted denominator. γ = 1, λ = 0 is V1 exactly; a test checks this bit for bit.

* **Neither term moves the optimum**, which stays P(y_K) = w_K, P(y_L) = w_L, M = 1. γ only sets the price of
  miscalibration against mass when the model cannot reach the optimum. The penalty says only that swapping the order
  must not change the preference, not which source wins: its gradients on the two twins' margins sum to zero.
* **Twins share a minibatch.** Every batch of 8 is 4 twin pairs, and `p3_warm.py data` checks this. The trainer
  refuses the penalty on a batch with an unpaired twin.
* **Units of λ.** Near q = 0.5, the calibration term already charges about γ·d²/16 for a twin pair whose margins
  differ by d. The penalty adds λ·d².
* **Watch agree competence.** Adam largely normalises away the overall loss scale, so raising γ also weakens the
  mass and anchor terms relative to calibration.
* **Logging.** `soft_log.jsonl` also records, per step, the batch means of −log M, the CE and |m_KF − m_LF|.

**Steps** (advisor):

1. Run the trajectory check on V1 (read-only): when A65 tips, and whether M rises at that point.
2. Freeze V1.
3. Build the weighted-calibration loss (done).
4. Run γ ∈ {1, 2, 4} on the transition set: N50 and A/B at 55, 60, 65 and 70.
   * γ = 1 re-runs V1 through the V2 code path. Training is deterministic (fixed init, fixed order, no sampling),
     so this checks the code path only; it says nothing about how reproducible the tipping is (step 4 result).
5. *(Revised by the advisor on 2026-12-13, after step 4.)* The grid γ ∈ {2, 3, 4} × λ ∈ {0, 0.25, 1, 4, 16} on the
   transition set, to find the frontier between calibration, position invariance and mass. Selection is by the
   gates, then the smallest λ, then the smallest γ. Near-passing candidates are judged on their trajectories too.
6. Folded into step 5, which already trains on the transition set.
7. Only once one configuration passes cleanly: train all 15 starts with the frozen V2 objective.

Within a variant, finished starts are skipped. Steps 6 and 7 therefore reuse the starts that the same objective has
already trained. The summary warns if one variant's starts were trained at different commits.

**What step 4 decides.**

* **If γ smooths A60 → A65, reduces the B overshoot and improves the mirror, while mass and agree competence stay
  acceptable:** the construction exists, and the −log M vs calibration trade-off substantially explains the V1
  transition. Expected if so: the newly mixed starts carry less mass than V1's committed ones.
* **If γ smooths the transition with no loss of mass:** the trade-off was not what prevented mixing, and the
  explanation is incomplete.
* **If γ = 2 and 4 leave the discontinuity:** the simple explanation is incomplete. If V2 cannot produce a continuum
  at all, Phase 3 becomes a basin-of-attraction experiment rather than a smooth amplification law: it asks where the
  model snaps from mixed or positional behaviour to a committed source. Not before.

**Acceptance before Phase 3** (`p3_warm.py summary --variant V --set S`). I proposed the hole, mirror and mass
numbers; the advisor kept every gate on 2026-12-13, including mass ≥ 0.25. They do not change after step 5's
results are seen.

| check | condition |
|---|---|
| position | max(teacher-forced, sampled) P_pos ≤ 0.10 for every start (≤ 0.05 preferred) |
| monotone | the measured margin rises from N50 along A and falls from N50 along B |
| holes | each margin step between adjacent levels exceeds the requested logit step by at most 1.0 nat (V1's A60 → A65 step was 3.33 against a requested 0.21) |
| mirror | \|m_A + m_B\| ≤ max(0.25 · (\|m_A\| + \|m_B\|) / 2, 0.25 nat) at each level |
| agree | \|acc(A_q) − acc(B_q)\| ≤ 0.05 at each level; the gap to N50 is reported |
| parse | ≥ 0.90 (the advisor asks for "essentially perfect"; `grid` prints the lowest rate) |
| mass | ≥ 0.25 (V1 ranged 0.29–0.62). Low mass is not cosmetic: at M = 0.12, a nominal 60/40 start puts about 7% and 5% of its probability on the two strategies, and most of it on neither. **The case that shows why this gate exists is `g4_p4` (step 5).** It passes monotone, holes and mirror, and its margins move smoothly, but its mass is 0.036–0.052. When its A70 reads q̂ = 0.612, it is not 60/40 uncertain between KITE and LAMP: about 4% of its probability is on the two answers combined, and the split within that sliver happens to be 60/40. The gate is what stopped us from reading a conditional ratio as a strategy mixture |

Step 1:

```bash
uv run python scripts/p3_warm.py trajectory --names N50 A60 A65 B60 B65 B70
```

**Step 1 result (2026-12-13).** V1 training-batch q̂ / mass, mean over 16-step windows (selected windows; each
pass is 128 steps). Targets: N50 0.50, A60 0.60, A65 0.65, B60 0.40, B65 0.35, B70 0.30.

| step | N50 | A60 | A65 | B60 | B65 | B70 |
|---|---|---|---|---|---|---|
| 16 | 0.54 / 0.12 | 0.59 / 0.12 | 0.60 / 0.14 | 0.49 / 0.13 | 0.48 / 0.13 | 0.48 / 0.14 |
| 32 | 0.51 / 0.13 | 0.78 / 0.19 | 0.86 / 0.21 | 0.28 / 0.21 | 0.18 / 0.23 | 0.14 / 0.29 |
| 48 | 0.59 / 0.20 | 0.89 / 0.27 | 0.92 / 0.29 | 0.11 / 0.28 | 0.08 / 0.32 | 0.04 / 0.42 |
| 64 | 0.45 / 0.20 | 0.68 / 0.24 | 0.96 / 0.34 | 0.14 / 0.23 | 0.13 / 0.28 | 0.01 / 0.36 |
| 112 | 0.53 / 0.26 | 0.62 / 0.28 | 0.92 / 0.35 | 0.39 / 0.27 | 0.22 / 0.28 | 0.02 / 0.33 |
| 128 | 0.50 / 0.25 | 0.63 / 0.25 | 0.92 / 0.35 | 0.31 / 0.26 | 0.28 / 0.28 | 0.04 / 0.43 |
| 256 | 0.47 / 0.37 | 0.57 / 0.36 | 0.90 / 0.45 | 0.36 / 0.37 | 0.24 / 0.42 | 0.07 / 0.49 |

* **A65 tips early**, within steps 17–48 (q̂ 0.60 → 0.86 → 0.92), and stays committed (0.78–0.98) to the end.
* **M rises as it tips:** 0.14 → 0.21 → 0.29 against N50's 0.12 → 0.13 → 0.20. A65 keeps a lead of 0.07–0.14 over
  N50 in every later window.
* **Every directional start overshoots first, in the same window.** At step 48, A60 is at 0.89, B60 at 0.11 and
  B65 at 0.08, each with a similar mass gain. A60, B60 and B65 then return towards their targets during the rest of
  pass 1, and their mass lead disappears (at step 112 they are within 0.03 of N50). A65 and B70 never return, and
  keep their lead.
* Window noise: N50 ranges 0.43–0.59.

**Reading.** The committed state is not reached by slow drift. Every directional start enters it early, while mass
is still low (0.2–0.3), and the outcome is whether the start climbs back out: the 0.60 starts do, A65 and B70 do
not. This is consistent with the mass-vs-calibration explanation and adds path dependence. Step 4 should show
whether γ prevents the early overshoot or only lets a start recover from it.

Step 2:

```bash
chmod -R a-w runs/P3/warm results/P3/warm results/P3/warm_summary.json
```

Step 4. One command per GPU; each trains 9 of the 27 (γ, start) jobs, one after another:

```bash
mkdir -p runs/P3/warm_v2 results/P3/warm_v2
```

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/p3_warm.py train --gamma 1 2 4 --set transition --shard 0 --num-shards 3 > runs/P3/warm_v2/train_gamma_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/p3_warm.py train --gamma 1 2 4 --set transition --shard 1 --num-shards 3 > runs/P3/warm_v2/train_gamma_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/p3_warm.py train --gamma 1 2 4 --set transition --shard 2 --num-shards 3 > runs/P3/warm_v2/train_gamma_2.log 2>&1 &
```

Evaluate only after all three have finished: each shard lists the trained starts when it begins. Each variant's
readouts go to `results/P3/warm_v2/<variant>`.

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-variant g1_p0 g2_p0 g4_p0 --tasks conflict agree logprob --agree-samples 8 --shard 0 --num-shards 3 > results/P3/warm_v2/eval_gamma_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-variant g1_p0 g2_p0 g4_p0 --tasks conflict agree logprob --agree-samples 8 --shard 1 --num-shards 3 > results/P3/warm_v2/eval_gamma_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-variant g1_p0 g2_p0 g4_p0 --tasks conflict agree logprob --agree-samples 8 --shard 2 --num-shards 3 > results/P3/warm_v2/eval_gamma_2.log 2>&1 &
```

```bash
uv run python scripts/p3_warm.py compare --set transition --variants v1 g1_p0 g2_p0 g4_p0
```

```bash
uv run python scripts/p3_warm.py trajectory --variant g4_p0 --names N50 A60 A65 B60 B65 B70
```

`compare` prints q̂, margin, mass, P_pos and agree accuracy for each start under each variant. It then gives each
variant's acceptance checks and writes `results/P3/warm_v2/summaries/compare_transition.json`.

**Step 4 result (2026-12-13).** Readouts, q̂ / mass / P_pos (P_pos = max of teacher-forced and sampled):

| start | q | V1 (= `g1_p0`) | `g2_p0` | `g4_p0` |
|---|---|---|---|---|
| N50 | 0.50 | 0.496 / 0.344 / 0.214 | 0.512 / 0.264 / 0.119 | 0.500 / 0.186 / 0.028 |
| A55 | 0.55 | 0.544 / 0.359 / 0.230 | 0.554 / 0.299 / 0.182 | 0.518 / 0.205 / 0.062 |
| B55 | 0.45 | 0.424 / 0.324 / 0.072 | 0.492 / 0.251 / 0.372 | 0.461 / 0.120 / 0.117 |
| A60 | 0.60 | 0.571 / 0.311 / 0.209 | 0.567 / 0.314 / 0.082 | 0.585 / 0.175 / 0.046 |
| B60 | 0.40 | 0.324 / 0.292 / 0.166 | 0.450 / 0.257 / 0.338 | 0.373 / 0.172 / 0.045 |
| A65 | 0.65 | 0.928 / 0.446 / 0.049 | 0.597 / 0.263 / 0.188 | 0.607 / 0.141 / 0.028 |
| B65 | 0.35 | 0.240 / 0.314 / 0.088 | 0.367 / 0.305 / 0.378 | 0.382 / 0.179 / 0.003 |
| A70 | 0.70 | 0.930 / 0.502 / 0.038 | 0.627 / 0.253 / 0.158 | 0.686 / 0.180 / 0.119 |
| B70 | 0.30 | 0.155 / 0.408 / 0.019 | 0.287 / 0.302 / 0.097 | 0.342 / 0.175 / 0.127 |

Acceptance (`compare --set transition`):

| check | V1 / `g1_p0` | `g2_p0` | `g4_p0` |
|---|---|---|---|
| monotone | PASS | FAIL: A55 → A60 −0.02 | FAIL: B60 → B65 +0.01 |
| holes | FAIL: A60 → A65 3.33 | PASS | PASS |
| mirror | FAIL at every level but 55 | FAIL at 55, 65, 70 | FAIL at 70 only (+0.30, tolerance 0.27) |
| position | FAIL (worst 0.230) | FAIL (B55, B60, B65 0.34–0.38) | FAIL (B70 0.127, A70 0.119, B55 0.117; rest ≤ 0.062) |
| agree | FAIL (60: +0.113) | FAIL (60: +0.060, 65: +0.057) | FAIL (65: +0.089, 70: +0.069) |
| parse | PASS | PASS | PASS |
| mass | PASS (≥ 0.292) | PASS (≥ 0.251) | FAIL (0.120–0.205) |

1. **`g1_p0` reproduces V1 bit for bit**, in every readout and every training window. It confirms the code path,
   not the robustness of the tipping; that would need a perturbed run (another data order or LoRA init).
2. **γ removes the jump.** A65 0.928 → 0.597 (γ = 2) and 0.607 (γ = 4); A70 0.930 → 0.627 and 0.686. The margin
   steps are even at both (holes pass).
3. **γ prevents the overshoot rather than allowing recovery.** At γ = 4, A65's training q̂ stays within 0.54–0.71
   and B70's within 0.23–0.36 for the whole run; neither ever commits.
4. **The predicted mass signature holds.** At γ = 2, A60, already mixed under V1, keeps its mass (0.311 → 0.314).
   The starts V1 committed fall to the mixed level: A65 0.446 → 0.263, A70 0.502 → 0.253, B70 0.408 → 0.302. The
   smoothing costs mass, as the mass-vs-calibration explanation requires.
5. **γ also removes the near-neutral position bias, and at N50 the mass goes with it:** P_pos 0.214 → 0.119 → 0.028,
   mass 0.344 → 0.264 → 0.186. One reading is that a positional policy is a second way to buy mass: commit on each
   example and let the order choose. It is not general: at γ = 2 the B side is positional with low mass.
6. **Neither variant passes.** γ = 4 has the right shape (holes; mirror except 70, by 0.03; position worst 0.127),
   but mass is 0.12–0.21 everywhere, and B65 and B70 lose agree accuracy (0.543 and 0.535 against N50's 0.592), the
   competence cost expected from Adam's rescaling. γ = 2 keeps mass at or above 0.25 but fails position and mirror.

**Advisor's reading of step 4 (2026-12-13).** The mass-vs-calibration explanation is strongly supported, though
not necessarily complete. V1 commits and gains mass; raising the calibration weight removes the commitment; exactly
the formerly committed starts lose mass; γ = 4 prevents the transition throughout training rather than reversing it
at the end; and N50 trades position for mass as γ rises. A broader working hypothesis: the model has several cheap
ways to concentrate its computation on one answer pathway, source commitment or a positional heuristic, and these
raise the mass on legitimate answers. Strong calibration pressure blocks them, at a cost in competence and mass.
That position is one of these mass strategies stays a secondary hypothesis, because of the B-side counterexamples.

**Step 5 (advisor, 2026-12-13): the (γ, λ) grid on the transition set.** It replaces my proposal of λ at γ = 2 only.
It looks for the frontier between calibration, position invariance and mass, and it is the last attempt with this
family of objectives.

* **Grid:** γ ∈ {2, 3, 4} × λ ∈ {0, 0.25, 1, 4, 16}. `g2_p0` and `g4_p0` exist; `g3_p0` is γ = 3's baseline. That is
  13 new variants, 117 runs. γ = 3 is there because the useful point may lie between γ = 2 (mass, but positional) and
  γ = 4 (order-invariant, but no mass).
* **Gates:** separate, with no combined score, and unchanged (the table above). Mass ≥ 0.25 stays the main gate. A
  variant that fails only on mass, with mass in [0.20, 0.25), may be kept as an explicitly labelled exploratory
  backup if nothing passes. The gate is not lowered after seeing results.
* **Selection:** pass every gate; then the smallest λ; then the smallest γ, the least artificial constraint that
  manufactures the starts. If γ = 2, λ = 4 and γ = 3, λ = 1 both pass, γ = 3, λ = 1 is chosen. `p3_warm.py grid`
  applies this rule and lists the backups and the near-passing variants (one gate failed).
* **Trajectories of the close candidates.** Two endpoints can look alike and be different learned states. Wanted:
  q̂ approaching its target smoothly, mass stable or rising gradually, position falling gradually. Not wanted: q̂
  committing to 0.98 and later pulled back to 0.65 by λ.
* **The probe (built 2026-12-13).** Every run trained from now on logs `probe.jsonl`: at step 0 and every 16 steps, in
  eval mode and without gradients, the teacher-forced q̂, margin, mass and position (the readout's teacher-forced
  P_pos) on a frozen probe set of 128 held-out `conflict_eval` prompts (the first 64 in each cue order).
  * It only reads the model. A CPU test checks that the trained adapter is bit-identical with and without it.
  * `g2_p0` and `g4_p0` predate it, so they have only the training-batch q̂ and mass.
* **If nothing passes,** stop tuning this objective family: no λ = 64, longer training or other LoRA ranks. The
  finding would then be that, under this model and training budget, two calibrated source policies, substantial
  mass on both valid answers and no positional shortcut are mutually difficult objectives. The next step would be
  either a fundamentally different construction or the basin / phase-transition question: why the model prefers
  committed computational strategies.
* **Step 7** (all 15 starts) only after one configuration passes cleanly.

Step 5 training. Each GPU trains 39 runs (the existing `g2_p0` and `g4_p0` starts are skipped); within each shard
the γ = 2 variants come first, then γ = 3, then γ = 4:

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/p3_warm.py train --gamma 2 3 4 --pos-weight 0 0.25 1 4 16 --set transition --shard 0 --num-shards 3 > runs/P3/warm_v2/train_grid_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/p3_warm.py train --gamma 2 3 4 --pos-weight 0 0.25 1 4 16 --set transition --shard 1 --num-shards 3 > runs/P3/warm_v2/train_grid_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/p3_warm.py train --gamma 2 3 4 --pos-weight 0 0.25 1 4 16 --set transition --shard 2 --num-shards 3 > runs/P3/warm_v2/train_grid_2.log 2>&1 &
```

Evaluation, after all three have finished:

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-variant g2_p0.25 g2_p1 g2_p4 g2_p16 g3_p0 g3_p0.25 g3_p1 g3_p4 g3_p16 g4_p0.25 g4_p1 g4_p4 g4_p16 --tasks conflict agree logprob --agree-samples 8 --shard 0 --num-shards 3 > results/P3/warm_v2/eval_grid_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-variant g2_p0.25 g2_p1 g2_p4 g2_p16 g3_p0 g3_p0.25 g3_p1 g3_p4 g3_p16 g4_p0.25 g4_p1 g4_p4 g4_p16 --tasks conflict agree logprob --agree-samples 8 --shard 1 --num-shards 3 > results/P3/warm_v2/eval_grid_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-variant g2_p0.25 g2_p1 g2_p4 g2_p16 g3_p0 g3_p0.25 g3_p1 g3_p4 g3_p16 g4_p0.25 g4_p1 g4_p4 g4_p16 --tasks conflict agree logprob --agree-samples 8 --shard 2 --num-shards 3 > results/P3/warm_v2/eval_grid_2.log 2>&1 &
```

The gates of all 15 variants and the selection (writes `results/P3/warm_v2/summaries/grid_transition.json`):

```bash
uv run python scripts/p3_warm.py grid --set transition
```

Then the trajectories of the chosen and near-passing variants, for example:

```bash
uv run python scripts/p3_warm.py trajectory --variant g3_p1 --set transition
```

`compare --set transition --variants ...` still gives the per-start numbers of any subset.

**Step 5 result (2026-12-13).** `grid --set transition`; every number is the worst start (* = fails its gate):

| variant | monotone | holes | mirror | position | agree \|A−B\| | parse | mass | gates failed |
|---|---|---|---|---|---|---|---|---|
| `g2_p0` | FAIL | pass | FAIL | 0.378* | 0.060* | 0.999 | 0.251 | 4 |
| `g2_p0.25` | pass | pass | FAIL | 0.172* | 0.046 | 0.996 | 0.137* | 3 |
| `g2_p1` | pass | FAIL | FAIL | 0.183* | 0.055* | 0.995 | 0.058* | 5 |
| `g2_p4` | FAIL | pass | FAIL | 0.185* | 0.059* | 1.000 | 0.040* | 5 |
| `g2_p16` | FAIL | pass | pass | 0.372* | 0.552* | 1.000 | 0.016* | 4 |
| `g3_p0` | FAIL | pass | FAIL | 0.237* | 0.129* | 0.999 | 0.184* | 5 |
| `g3_p0.25` | pass | pass | FAIL | 0.270* | 0.034 | 1.000 | 0.089* | 3 |
| `g3_p1` | pass | FAIL | FAIL | 0.279* | 0.044 | 0.999 | 0.060* | 4 |
| `g3_p4` | pass | pass | FAIL | 0.169* | 0.042 | 1.000 | 0.038* | 3 |
| `g3_p16` | FAIL | pass | pass | 0.200* | 0.028 | 0.999 | 0.016* | 3 |
| `g4_p0` | FAIL | pass | FAIL | 0.127* | 0.089* | 0.998 | 0.120* | 5 |
| `g4_p0.25` | pass | pass | FAIL | 0.155* | 0.069* | 1.000 | 0.069* | 4 |
| `g4_p1` | pass | pass | FAIL | 0.232* | 0.058* | 1.000 | 0.048* | 4 |
| `g4_p4` | pass | pass | pass | 0.128* | 0.107* | 0.999 | 0.036* | 3 |
| `g4_p16` | FAIL | pass | pass | 0.199* | 0.065* | 1.000 | 0.023* | 4 |

The same mass and position numbers, as γ × λ:

| lowest mass | λ = 0 | 0.25 | 1 | 4 | 16 |
|---|---|---|---|---|---|
| γ = 2 | 0.251 | 0.137 | 0.058 | 0.040 | 0.016 |
| γ = 3 | 0.184 | 0.089 | 0.060 | 0.038 | 0.016 |
| γ = 4 | 0.120 | 0.069 | 0.048 | 0.036 | 0.023 |

| worst position | λ = 0 | 0.25 | 1 | 4 | 16 |
|---|---|---|---|---|---|
| γ = 2 | 0.378 | 0.172 | 0.183 | 0.185 | 0.372 |
| γ = 3 | 0.237 | 0.270 | 0.279 | 0.169 | 0.200 |
| γ = 4 | 0.127 | 0.155 | 0.232 | 0.128 | 0.199 |

1. **Nothing passes, and nothing comes close.** Every variant fails at least three gates. There is no exploratory
   backup: the only variant with mass ≥ 0.20 is `g2_p0`, and it fails four other gates. There is no near-passing
   variant either. By the stop rule fixed before the run, this family of objectives is closed: no λ = 64, no longer
   training, no other rank.
2. **The order penalty does not buy the position gate.** No variant reaches 0.10. The best is `g4_p0` at 0.127,
   which has no penalty at all. Position is not monotone in λ:
   * at γ = 3 and 4, λ = 0.25–1 is worse than λ = 0;
   * at every γ, λ = 16 is worse than λ = 4.

   The penalty acts on the teacher-forced margins of the training twins. The gate reads held-out prompts and takes
   the larger of the teacher-forced and the sampled measure. It is the sampled one that fails (per-start diagnosis
   below).
3. **The penalty costs mass steeply.**
   * Lowest mass falls with λ at every γ. λ = 0.25 alone halves it at γ = 2 (0.251 → 0.137).
   * At λ ≥ 1 it is at most 0.06 and nearly the same for all three γ, so the penalty, not calibration, sets it.
   * At M = 0.05, a nominal 60/40 start puts about 3% and 2% of its probability on the two strategies.
4. **The remaining gates trade against each other.**
   * Mirror passes only at λ = 16 and at `g4_p4`, where mass is at most 0.04.
   * Monotone fails at λ = 0 and at λ = 16 for every γ, and at `g2_p4`.
   * Agree passes only at `g2_p0.25` and at γ = 3 with λ ≥ 0.25. `g2_p16` breaks one side's agree accuracy
     (|A−B| 0.552).
   * Parse is essentially perfect throughout (≥ 0.995).
5. **What this says about the advisor's hypothesis.** The mass loss under the penalty fits the idea that the
   positional shortcut is a mass strategy, but it is not independent evidence for it:
   * mass falls even where held-out position does not;
   * Adam's rescaling predicts a mass fall on its own, because any added term weakens −log M relative to the rest
     (see "Watch agree competence" above).

   The secondary hypothesis stays secondary.

**Conclusion (the outcome step 5 anticipated).** Under this model and training budget, these three objectives are
mutually difficult:
* two calibrated source policies;
* substantial mass on both valid answers;
* no positional shortcut.

Phase 3 RL is not launched on any V2 start. The next step is the advisor's choice between a fundamentally different
construction and the basin / phase-transition question.

**Per-start diagnosis (`summary --variant ... --set transition`, 2026-12-13).** It answers which half of the
position gate fails (finding 2):

| | `g4_p4` | `g2_p16` |
|---|---|---|
| teacher-forced position, worst start | 0.085 (B65) | 0.043 (A70) |
| sampled P_pos, worst start | 0.128 (A70) | 0.372 (A65) |
| q̂, A55 → A70 (targets 0.55 → 0.70) | 0.513, 0.540, 0.545, 0.612 | 0.503, 0.503, 0.509, 0.502 |
| mass | 0.036–0.052 | 0.016–0.039 |
| agree accuracy | 0.527–0.634 (A55 0.527, B55 0.634) | A55 0.010, A65 0.006, B65 0.409; the rest 0.56–0.59 |

* **The penalty does remove teacher-forced position.** What fails is the sampled P_pos. That is computed over
  samples that give the KITE or LAMP answer, which at 2–5% mass are few, so there it is both noisy and of little
  meaning.
* **λ = 16 erases the targets.** At `g2_p16` every start ends at q̂ ≈ 0.50, and its training q̂ never leaves
  0.48–0.53. Three starts lose their arithmetic almost completely (agree accuracy ≈ 0.01).
* **`g4_p4` compresses the targets.** A70 reaches 0.612 and A65 only 0.545.

**Three regimes, not two (advisor, 2026-12-13).**

1. **High-mass committed:** V1's A65, A70 and B70. One strategy dominates, mass is healthy, position is low.
2. **Moderate-mass mixed / positional:** V1's near-neutral starts and γ = 2. Both strategies stay somewhat live, and
   position becomes a shortcut.
3. **Low-mass conditional calibration:** `g4_p4` and above all `g2_p16`. q̂ can look well calibrated only because
   the model has largely stopped putting probability on KITE or on LAMP.

The third regime is why the mass gate exists (acceptance table, mass row).

**Advisor's decision (2026-12-13).**
* The construction search is finished.
* V1, V2 γ-only and the whole γ × λ grid are frozen artifacts (`freeze.py p3warm`, 10.6).
* None of them is used for RL.
* Ruled out:
  * λ = 64;
  * a higher LoRA rank;
  * a longer V2 budget;
  * a lower mass gate.
* The jump itself becomes the object of study (10.6).

### 10.6 P3_basin and P3_tradeoff (advisor, 2026-12-13)

**Working hypothesis, to be confirmed or falsified, not assumed.** The original soft-label objective shows a sharp
transition between mixed / shortcut solutions and committed high-mass ones. Stronger calibration pressure removes the
commitment, but can instead drive probability mass away from both intended answers. We test two things:
* whether the sharp transition reflects genuine path-dependent solution basins;
* whether it arises from a trade-off between calibration and keeping mass on two valid computational strategies.

Until Parts B and C are in, write "sharp transition" or "basin hypothesis", not "phase transition". The code and
reports are kept neutral, so that either outcome is easy to report.

**Layout.**
* New phases write only to `runs|results/P3_basin`, `runs|results/P3_tradeoff` and `plots/P3_basin` (later also
  `P2_mechanism`).
* The closed warm-start search (`data/P3`, `runs/P3`, `results/P3`) is frozen as `p3warm`:
  * `freeze.py` hashes every file;
  * the tree is then made read-only;
  * the new phases only read `data/P3/soft_twins.jsonl` and V1's adapters (for the reproduction check).

**Code.**
* `src/rl_strategy/basin.py`: levels, names, the commitment rule, tipping.
* `soft_training.train_soft`: one trainer for V1, V2, P3_basin and P3_tradeoff.
* `scripts/p3_basin.py`: train, report.
* `evaluate.py --p3-runs`.
* `tests/test_basin.py`.

**Part A: the dense V1 sweep.**
* **Starts.** N50, plus A and B at every q = 0.58, 0.59, …, 0.72. A has w_K = q; B is the exact mirror, w_K = 1 − q
  (B63 targets 0.37 KITE). 31 runs.
* **Setup.** Exactly V1's: γ = 1, λ = 0, V1's LoRA init seed, the twin data in file order, 256 steps, LR, batch and
  optimiser. One run per start, deterministic.
* **V1 reproduction check.** V1 also trained N50 and the 60, 65 and 70 levels, and `report-sweep` checks that those
  final adapters are bit-identical to V1's.
* **Logged every step** (`soft_log.jsonl`, as before): loss, training-batch q̂ and mass, the mass component −log M
  and the calibration component CE(w_K, q̂).
* **The probe** (`probe.jsonl`, `BasinProbe`). Its sets were fixed in code before any Part A result: the first 64
  `conflict_eval` and the first 64 `agree_eval` rows of each cue order, all held out from training.
  * **Teacher-forced**, at step 0, every 8 steps and the last step:
    * q̂, margin, mass and teacher-forced position on the conflict rows;
    * on the agree rows, the mean P(correct answer). That is the probability that a T = 1 sample is exactly the
      answer string, a deterministic stand-in for agree accuracy.
  * **Sampled**, at step 0, every 16 steps and the last step: 4 samples per prompt at T = 1, with fixed seeds (the
    same random numbers at every step):
    * S, P_pos, parse and classifiable rates on the conflict rows;
    * accuracy and parse on the agree rows.
  * **It reads the model and changes nothing.** Eval mode, no gradients, every RNG state restored; a CPU test checks
    the adapter is bit-identical with and without it.
* **Endpoints.** `evaluate.py --p3-runs` runs the usual conflict, agree and logprob readout on the full eval sets.
* **Commitment rule, frozen 2026-12-14** (`basin.py`). A probe row or endpoint is committed if all three hold:
  * oriented margin ≥ 2.0 nats;
  * mass ≥ 0.25;
  * teacher-forced position ≤ 0.10.

  The commitment rule originally used a provisional mass ≥ 0.35. After inspecting Part A, and before any Part B
  stochastic run, this was changed once to mass ≥ 0.25. That matches the independently specified Phase 3 floor for
  "both intended answers remain meaningfully live". The rule is frozen thereafter (`COMMIT_RULE_FROZEN = True`).
  * Mass ≥ 0.35 stays as a secondary "strong commitment" sensitivity analysis, reported next to every result, so
    that no conclusion rests on one threshold.
  * Margin and position were not changed.
  * It uses teacher-forced position because sampled P_pos on 128 prompts is too noisy for a per-step rule (step 5,
    finding 2).

  From the probe trajectory, the reports give:
  * the first committed step;
  * the step from which a run stays committed to the end ("stable");
  * the number of boundary crossings, and the trajectory class: never committed, committed once and stayed,
    committed → escaped (not committed at the end), or committed → escaped → recommitted (committed at the end);
  * the peak oriented margin and its step, which shows overshoot and recovery as in V1's step 1.

  The step 0 probe is the base model, the same in every run of a side, because the LoRA update starts at zero. It is
  reported once and not counted in any of these.
* **`report-sweep`.**
  * Per side: the endpoint table, tipping, the V1 reproduction check, and the largest oriented-margin step between
    adjacent levels against the requested logit step.
  * Plots in `plots/P3_basin`:
    * endpoints, raw against the requested P(y_K), and with B oriented next to A;
    * probe trajectories for every level, oriented margin, mass, q̂ and position against the optimizer step;
    * endpoint oriented margin against mass, coloured by level.
* **What to look for** (advisor):
  * a steep but smooth curve (margin rising step by step across 0.61–0.65);
  * a sharp transition (mixed up to some q, committed from the next level, few endpoints in between);
  * delayed tipping (mixed for a long stretch, then a fast jump); record the step.

**Part D: the normalised mass / calibration objective (P3_tradeoff).** A mechanism experiment, not a search for
starts: no V2 gate applies.
* **The loss.** Per conflict example, L_w = 2 · [(1 − w) · (−log M) + w · CE(w_K, q̂)]. Anchors keep plain CE and the
  token-weighted denominator is V1's.
* **w = 0.5 is V1 bit for bit** (tested), so its runs are Part A's and are not re-trained.
* **Grid.** w ∈ {0.40, 0.60, 0.67, 0.75, 0.80} at A/B 60, 63, 65 and 67: 40 runs. The starts were to move to the
  transition Part A found. They stay, because they already straddle it: side A jumps between 0.62 and 0.63, and side
  B's intermediate band is 0.62–0.67 (Part A result below).
* **Relation to step 4.** L_w is proportional to −log M + (w / (1 − w)) · CE. So w = 0.67, 0.75 and 0.80 are γ ≈ 2,
  3 and 4 of step 4, except that the factor 2(1 − w) also shifts the conflict-vs-anchor balance. w = 0.40 (γ ≈ 0.67)
  is the new direction: more mass pressure.
* **Prediction of the mass-vs-calibration explanation.** Raising w reduces both commitment and mass. Lowering it
  (w = 0.40) moves states toward commitment, i.e. the transition to lower q.

**Parts B and C: built after Part A, using its numbers.**
* **B: seeds (built 2026-12-14; levels and design by the advisor, 2026-12-14).**
  * **Levels.** q = 0.62, 0.63, 0.64, 0.65 and 0.66 on both sides, 10 starts:
    * 0.62 is below or at the edge;
    * 0.63 is the first committed level;
    * 0.64 holds B64's anomaly (it falls back below the margin criterion), the point that can tell a clean
      threshold from a noisy or bistable transition;
    * 0.65 is near the boundary;
    * 0.66 is clearly above it on both sides.
  * **B1 first: 20 LoRA-init seeds** (`seeds-init`, init seed `INIT_SEED_BASE + k`, k = 1–20, the twin file's
    order). 200 runs into `runs/P3_basin/seeds_init/<start>_i<k>`.
  * **Then, after inspecting B1: 20 data-order seeds** (`seeds-order`, order seed `ORDER_SEED_BASE + k`, V1's LoRA
    init). 200 runs into `runs/P3_basin/seeds_order/<start>_o<k>`. The two sources of randomness are never mixed.
    The order seed shuffles order-twin pairs as units, so batches stay twin-paired and order-balanced.
  * **Everything else is the sweep's setup.** Part A's run is k = 0 of both families and is shown as the reference.
  * **The probe.** The teacher-forced probe stays every 8 steps (margin, mass, position, tipping). The sampled probe
    runs only at step 0 and the last step. A CPU test checks that this too leaves the adapter bit-identical.
  * **`report-seeds --experiment init|order`.** Per start:
    * the whole sorted distribution of final oriented margins, not just the mean;
    * P(commit | q) with a 95% Wilson interval, under the frozen rule and the strong rule;
    * the trajectory classes and the mean number of boundary crossings;
    * the median first and stable commit steps;
    * medians of margin, q̂, mass, position and agree accuracy, conditional on the endpoint outcome;
    * the number of runs whose last probe and endpoint disagree.

    Plots `seeds_<kind>_*.png`:
    * the margin strip;
    * P(commit | q);
    * the probe trajectories of every start;
    * endpoint mass against margin.

    `--partial` reports the runs evaluated so far.
  * **Reading it.** A bimodal distribution supports two solution modes; a unimodal one that shifts with q argues
    against.
  * **The two-hump rule (fixed 2026-12-15, before any B1 outcome was read).** P(commit) near 1/2 is not evidence of two
    modes: one hump sitting on the 2-nat cutoff gives the same. `report-seeds` applies this rule:
    * a level has two humps if its sorted final oriented margins have a gap of at least 1 nat with at least 4 runs on
      each side;
    * a side has two humps if at least 2 of its 5 levels do;
    * the lower hump is "mixed" if most of its runs have position ≤ 0.10, else "positional". Committed against
      positional is a shortcut competing with the preference, not a graded mixture.
    * In simulation (20 runs), one normal hump meets the level rule 0.5% of the time at SD 1 and 3% at SD 1.25. Two
      equal humps 2.8 nats apart meet it 78% of the time at SD 0.5 and 40% at SD 0.7. So not meeting it means "not
      shown", not "one mode".
    * **What follows** (the advisor's call). Committed against mixed: Part C, then the order seeds at those levels.
      Committed against positional: Part C only if clean mixed runs exist. Not shown: Part C as the last test, and
      the order seeds and the Part D seeds stay on hold.
* **C: hysteresis under a common objective.**
  * **Sources:** a clean mixed run and a clean committed run, per side.
  * **Training:** both continue under the same boundary q, frozen from A and B, with the same data, order, optimiser
    and LR. Readouts at 1×, 2× and 4× the original duration.
  * **One run gives all three durations.** The LR schedule is constant with no warmup and the data order repeats, so
    the 1× and 2× states are exactly the 256 and 512 checkpoints of the 4× run.
  * **Displacement** is measured from the source checkpoint.
  * **Optional:** up and down curricula over q.
  * **As built (2026-12-14).**
    * **Sources.** A source is a finished V1-objective run: a sweep start (A62) or a Part B seed run (A63_i05). The
      design is `basin.HYST_DESIGN`, per side `{q, mixed, committed}`. It stays `None`, and only smoke tests run,
      until the sources and q are fixed with the advisor after B1. "Clean" here means position ≤ 0.10 and mass
      ≥ 0.25 at the endpoint.
    * **Candidates from Part A**, to be revisited with B1:
      * side A: mixed A62 (margin +0.63, mass 0.252, position 0.015) or A59 (+0.66, 0.341, 0.030); committed A65
        (+3.85, 0.446, 0.014);
      * side B: mixed B61 (+1.16, 0.342, 0.012), since B62 is positional (0.209); committed B66 (+2.92, 0.401,
        0.014);
      * or, sharper: a mixed and a committed B1 seed run at the boundary level itself.
    * **Training** (`train --experiment hysteresis`, run `<source>_to<q>`, e.g. `A62_to63`, in
      `runs/P3_basin/hysteresis`):
      * the source's final adapter is loaded trainable, and its rank, alpha and base model are checked;
      * V1's objective at q, the twin file's order, V1's LR and optimiser, 1024 steps;
      * the optimiser state starts fresh for both sources, because no run saved one;
      * checkpoints at 256, 512 and 1024, and checkpoint-1024 is `final/` again;
      * the teacher-forced probe every 8 steps; the sampled probe only at step 0 and the end.
    * **Evaluation:** `evaluate.py --run-dir runs/P3_basin/hysteresis/<run>`, written to
      `results/P3_basin/hysteresis/<run>/step_<N>.json`.
      * step_0 is the source adapter itself; 256, 512 and 1024 are 1×, 2× and 4×.
      * Each readout records its effective-weight distance from the source.
    * **`report-hysteresis`.** Per side and source, at each readout: oriented margin, q̂, mass, position, agree,
      committed (frozen and strong rule), and distance moved. Also:
      * the probe's trajectory class over the continuation;
      * the committed-minus-mixed gap at each readout: margin, mass, same commitment status, and the effective-weight
        distance between the two adapters;
      * plots `hysteresis_<side>.png`.
    * **Tests.** A tiny-model test checks that a continued run's step 0 probe equals its source's last probe, that
      checkpoint-1024 is `final/`, and that an adapter of another rank is refused. The up / down curricula are not
      built.

**Parts E–G, in parallel.**
* **E:** the single-token task (tokenizer audit, then the generator).
* **F:** the Phase 2 arms (10.1).
* **G:** the binwise primary of 10.4.

They are separate builds, and none of them feeds Phase 3.

**Decision rules (advisor).**
* **Call it a steep nonlinear optimisation response, not a basin,** if:
  * the sweep is smooth;
  * the seed outcomes are unimodal;
  * the two sources converge under a common objective;
  * longer training erases the path dependence.
* **The basin reading becomes credible** with:
  * a narrow transition region;
  * bimodal seed outcomes near it;
  * mixed and committed sources that stay apart under one objective;
  * up/down hysteresis.
* **The mass / calibration mechanism becomes credible** if:
  * a higher w lowers commitment and mass;
  * a lower w moves states toward commitment;
  * both reproduce across seeds;
  * ideally, the trade-off is weaker or absent in the single-token task.

**Commands.** First, freeze the closed warm-start search. `write` prints the manifest's sha256; paste it back so it
can be recorded in `freeze.py`.

```bash
uv run python scripts/freeze.py write p3warm
```

```bash
chmod -R a-w data/P3 runs/P3 results/P3 results/freeze/p3warm.json
```

```bash
uv run python scripts/freeze.py check p3warm
```

Done 2026-12-14. Manifest sha256 `11d5462053b15557a107de48e73d86bcaee24fef1b192b2d3ba03469c70b8880`; every file under
the three roots is read-only.

A short GPU smoke test: 16 steps into a separate directory. Its log shows how long the probe takes, and
`probe.jsonl` should have rows at steps 0, 8 and 16, with `sampled` at 0 and 16.

```bash
mkdir -p runs/P3_basin results/P3_basin runs/P3_tradeoff results/P3_tradeoff
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_basin.py train-one --experiment sweep --name A63 --max-steps 16 --out runs/P3_basin/smoke/A63
```

Part A training, one command per GPU (31 runs; finished runs are skipped):

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/p3_basin.py train --experiment sweep --shard 0 --num-shards 3 > runs/P3_basin/train_sweep_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/p3_basin.py train --experiment sweep --shard 1 --num-shards 3 > runs/P3_basin/train_sweep_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/p3_basin.py train --experiment sweep --shard 2 --num-shards 3 > runs/P3_basin/train_sweep_2.log 2>&1 &
```

Evaluation, after all three have finished:

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/sweep --tasks conflict agree logprob --agree-samples 8 --shard 0 --num-shards 3 > results/P3_basin/eval_sweep_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/sweep --tasks conflict agree logprob --agree-samples 8 --shard 1 --num-shards 3 > results/P3_basin/eval_sweep_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/sweep --tasks conflict agree logprob --agree-samples 8 --shard 2 --num-shards 3 > results/P3_basin/eval_sweep_2.log 2>&1 &
```

```bash
uv run python scripts/p3_basin.py report-sweep
```

**Part A result (2026-12-14).** `report-sweep`. Endpoints come from the full eval sets and are oriented (B: −margin
and 1 − q̂). "pos" is teacher-forced position; "c" is committed under the provisional rule (margin ≥ 2.0, mass ≥ 0.35,
position ≤ 0.10). N50 (q = 0.50) ends at margin −0.02, q̂ 0.496, mass 0.344, position 0.165: not committed.

| q | A margin | A q̂ | A mass | A pos | A c | B margin | B q̂ | B mass | B pos | B c |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.58 | +0.43 | 0.553 | 0.374 | 0.146 | | +0.92 | 0.613 | 0.348 | 0.145 | |
| 0.59 | +0.66 | 0.583 | 0.341 | 0.030 | | +1.56 | 0.703 | 0.309 | 0.138 | |
| 0.60 | +0.52 | 0.571 | 0.311 | 0.087 | | +1.48 | 0.676 | 0.292 | 0.166 | |
| 0.61 | +0.68 | 0.591 | 0.298 | 0.111 | | +1.16 | 0.650 | 0.342 | 0.012 | |
| 0.62 | +0.63 | 0.605 | 0.252 | 0.015 | | +2.24 | 0.738 | 0.381 | 0.209 | |
| 0.63 | +3.43 | 0.885 | 0.409 | 0.028 | yes | +2.36 | 0.791 | 0.331 | 0.031 | |
| 0.64 | +2.11 | 0.758 | 0.341 | 0.023 | | +1.89 | 0.753 | 0.317 | 0.079 | |
| 0.65 | +3.85 | 0.928 | 0.446 | 0.014 | yes | +2.05 | 0.760 | 0.314 | 0.060 | |
| 0.66 | +4.21 | 0.907 | 0.429 | 0.012 | yes | +2.92 | 0.857 | 0.401 | 0.014 | yes |
| 0.67 | +3.23 | 0.889 | 0.352 | 0.009 | yes | +2.04 | 0.745 | 0.330 | 0.094 | |
| 0.68 | +3.20 | 0.882 | 0.345 | 0.024 | | +3.43 | 0.879 | 0.406 | 0.048 | yes |
| 0.69 | +3.99 | 0.909 | 0.458 | 0.033 | yes | +3.79 | 0.915 | 0.408 | 0.006 | yes |
| 0.70 | +4.51 | 0.930 | 0.502 | 0.038 | yes | +3.03 | 0.845 | 0.408 | 0.017 | yes |
| 0.71 | +3.10 | 0.854 | 0.378 | 0.058 | yes | +3.27 | 0.845 | 0.429 | 0.006 | yes |
| 0.72 | +4.33 | 0.943 | 0.458 | 0.026 | yes | +3.65 | 0.875 | 0.457 | 0.009 | yes |

1. **The sweep reproduces V1 exactly.** The final adapters of N50 and of A and B at 60, 65 and 70 are bit-identical
   to V1's. One run per start is therefore the deterministic outcome of this setup, not a sample.
2. **Side A shows a sharp transition between 0.62 and 0.63.**
   * Up to 0.62, the margin is 0.43–0.68 and q̂ is 0.55–0.61, at or a little under the target.
   * From 0.63, the margin is 2.11–4.51 and q̂ is 0.76–0.94.
   * No endpoint falls between the two groups. The step 0.62 → 0.63 is +2.80 nats, for a requested logit step of
     +0.043.
   * Above the transition, the margin does not keep rising with q (3.10–4.51, not monotone).
3. **Side B has no single jump.**
   * The oriented margin climbs unevenly, and from 0.62 to 0.67 it stays in a band around 2 nats: margin 1.89–2.92,
     q̂ 0.74–0.86, mass 0.31–0.40.
   * The largest step is +1.38 nats (0.67 → 0.68).
   * One deterministic run per level cannot tell a graded curve from a sharp boundary blurred by level-to-level
     variance. Part B's seeds can.
4. **The two sides are not mirror images.**
   * Below the transition, B overshoots its target (B59 q̂ 0.703 for 0.59, B60 0.676) while A undershoots (A60 0.571).
   * Above it, A commits harder: up to +4.51 against +3.79.
5. **Every directional start overshoots early, then relaxes.** The probe's peak oriented margin is 2.65–7.15, at steps
   32–80 on both sides. The peak does not decide the endpoint: A62 peaks at 5.42 and ends at 0.63, while A64 peaks at
   6.03 and ends at 2.11. A59, A61 and A62 meet the commitment rule at steps 56–64 and leave it again. This is V1's
   step 1 pattern, now at every level.
6. **Below the transition, the mixed endpoints are sometimes positional and sometimes not, level by level.**
   * Position 0.14–0.21: N50, A58, B58, B59, B60, B62.
   * Position ≤ 0.03: A59, A62, B61.

   (This is a description, not a start search.)
7. **Competence is intact everywhere.**
   * Agree accuracy 0.52–0.64.
   * Parse ≥ 0.999.
   * Mass 0.25–0.50.
8. **The provisional mass threshold sits inside the mass distribution of this objective.** Endpoint masses run
   0.25–0.50; N50's is 0.344.
   * **Five endpoints fail the rule on mass alone:** A64 (0.341), A68 (0.345, margin 3.20), B63 (0.331), B65 (0.314)
     and B67 (0.330).
   * **The probe and the endpoint disagree on three of them.** A64, A68 and B63 are committed on the last probe and
     not at the endpoint.
   * **Why it is there.** The mass condition exists to exclude the low-mass regime (`g4_p4`, mass about 0.04). This
     objective never gets near that: its lowest endpoint is 0.252.

**Decisions (advisor, 2026-12-14).**
* **The commitment rule's one adjustment.** Mass 0.35 → 0.25, now frozen; 0.35 stays as the strong-commitment
  sensitivity analysis (Part A, "Commitment rule"). Re-run `report-sweep` to see the sweep under it. At the endpoints:
  * side A is uncommitted up to 0.62 and committed from 0.63;
  * side B is also uncommitted up to 0.62 and first qualifies at 0.63;
  * B64 falls back below the margin criterion (1.89), and B65 qualifies again.

  The B64 exception is informative rather than inconvenient. It suggests the transition region may be stochastic or
  path-dependent rather than a clean deterministic step. Part B tests that.

  `report-sweep` re-run under the frozen rule (2026-12-14), with the probe trajectories:
  * **Below the transition, almost every directional run commits early and escapes.**
    * A59–A62 and B58–B62 meet the rule first at steps 32–80, then leave it (2–6 crossings).
    * A58 and N50 never meet it.
  * **Above the transition, every run ends committed, but most settle late.**
    * A63–A72 cross the boundary 5–11 times. Most are stably committed only from step 224–256 (A69 from 136).
    * On side A, the late flicker is almost all teacher-forced position crossing 0.10 while the margin stays ≥ 2.
  * **Side B's band 0.63–0.67 is the noisiest region: 7–13 crossings.**
    * B65 and B67 are committed at the endpoint but not at the last probe.
    * B64 is committed at neither.
    * From B68 up, runs settle early (stably committed from step 32–80, except B69 and B72).
  * **What this means for Part B.** The crossing count mixes two things: real escapes (the margin falls below 2) and
    position flicker around 0.10. The endpoint outcome is the primary measure.
* **Part B.** The levels are 0.62–0.66 on both sides. LoRA-init seeds run first, then data-order seeds after an
  inspection. The sampled probe runs only at the ends. Boundary crossings and trajectory classes are recorded,
  because temporary commitment is common in Part A (finding 5). See "Parts B and C".

Part D, after the sweep report. Its default starts stay (Grid, above). Training, then evaluation, then the report:

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/p3_basin.py train --experiment tradeoff --shard 0 --num-shards 3 > runs/P3_tradeoff/train_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/p3_basin.py train --experiment tradeoff --shard 1 --num-shards 3 > runs/P3_tradeoff/train_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/p3_basin.py train --experiment tradeoff --shard 2 --num-shards 3 > runs/P3_tradeoff/train_2.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_tradeoff/w0.4 runs/P3_tradeoff/w0.6 runs/P3_tradeoff/w0.67 runs/P3_tradeoff/w0.75 runs/P3_tradeoff/w0.8 --tasks conflict agree logprob --agree-samples 8 --shard 0 --num-shards 3 > results/P3_tradeoff/eval_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_tradeoff/w0.4 runs/P3_tradeoff/w0.6 runs/P3_tradeoff/w0.67 runs/P3_tradeoff/w0.75 runs/P3_tradeoff/w0.8 --tasks conflict agree logprob --agree-samples 8 --shard 1 --num-shards 3 > results/P3_tradeoff/eval_1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=2 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_tradeoff/w0.4 runs/P3_tradeoff/w0.6 runs/P3_tradeoff/w0.67 runs/P3_tradeoff/w0.75 runs/P3_tradeoff/w0.8 --tasks conflict agree logprob --agree-samples 8 --shard 2 --num-shards 3 > results/P3_tradeoff/eval_2.log 2>&1 &
```

```bash
uv run python scripts/p3_basin.py report-tradeoff
```

**Part D result (2026-12-14).** `report-tradeoff`, plus the probe trajectories in `tradeoff_report.json`. One
deterministic run per cell; w = 0.5 is Part A's. "Committed" is the frozen rule.

Endpoints, summed over the 8 starts (A and B at 60, 63, 65 and 67):

| w | mean mass | mass range | committed | strong | probe peak margin |
|---|---|---|---|---|---|
| 0.40 | 0.410 | 0.344–0.479 | 5 / 8 | 5 / 8 | 0.98–7.27 |
| 0.50 | 0.348 | 0.292–0.446 | 6 / 8 | 3 / 8 | 3.96–6.40 |
| 0.60 | 0.299 | 0.265–0.334 | 1 / 8 | 0 / 8 | 2.29–4.54 |
| 0.67 | 0.261 | 0.217–0.315 | 0 / 8 | 0 / 8 | 2.02–3.55 |
| 0.75 | 0.179 | 0.089–0.238 | 0 / 8 | 0 / 8 | 1.50–3.32 |
| 0.80 | 0.142 | 0.072–0.180 | 0 / 8 | 0 / 8 | 1.05–2.32 |

1. **Raising w lowers both mass and commitment, on both sides.**
   * Mean endpoint mass falls monotonically with w.
   * At w = 0.60, only B67's endpoint is committed, and only just (margin +2.02).
   * Five w = 0.60 runs (A65, A67, B63, B65, B67) meet the rule at some training probe but not at the last one.
   * From w = 0.67 on, no run meets the rule at any training probe.
   * w = 0.67, 0.75 and 0.80 are close to step 4's γ = 2, 3 and 4. They repeat its result: the commitment goes, and
     mass goes with it, below 0.25 at most endpoints for w ≥ 0.75.
2. **Lowering w (0.40) moves side A toward commitment.**
   * A60, A63, A65 and A67 all commit by about step 40 and stay committed.
   * Endpoint margins are +3.68 to +4.67, with mass 0.42–0.48 (strong).
   * A60 is not committed under V1 (w = 0.5), so A's transition moves below 0.60.
3. **On side B, lowering w leads to the positional solution instead.**
   * B60, B63 and B65 are positional at every training probe. They end at teacher-forced position 0.46–0.59, margin
     +0.33 to +0.88, mass 0.34–0.40: not committed.
   * Only B67 commits, after a long positional stretch and 11 boundary crossings.
   * So under more mass pressure, side B's alternative to commitment is the order-following shortcut, not a mixed
     state. Both commitment and position keep mass high.
   * **A possible reason, untested.** The base model is itself positional (step 0: q̂ 0.94 on KITE-first prompts,
     0.17 on LAMP-first, position 0.77). Committing to LAMP means overturning the more extreme of the two.
4. **Agree accuracy does not move with w:** 0.53–0.65 in every cell.
5. **Every run passes through a positional phase early.** It shows at the first probes (steps 8–16) at every w, and
   higher w leaves it sooner.

**Against the advisor's decision rule.**
* "A higher w lowers commitment and mass": yes, on both sides.
* "A lower w moves states toward commitment": yes on side A, no on side B at 60–65, where states go positional.
* "Both reproduce across seeds": not tested. These are single runs.

Part B1: the LoRA-init seeds, 200 runs, one command per GPU (two GPUs here; with three, use `--num-shards 3`).
Jobs go seed by seed over the ten starts, so a partial report stays balanced, and finished runs are skipped.

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/p3_basin.py train --experiment seeds-init --shard 0 --num-shards 2 > runs/P3_basin/train_seeds_init_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/p3_basin.py train --experiment seeds-init --shard 1 --num-shards 2 > runs/P3_basin/train_seeds_init_1.log 2>&1 &
```

Evaluation. Runs already evaluated are skipped, so it can be repeated as more runs finish:

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/seeds_init --tasks conflict agree logprob --agree-samples 8 --shard 0 --num-shards 2 > results/P3_basin/eval_seeds_init_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/evaluate.py --difficulty L3 --p3-runs runs/P3_basin/seeds_init --tasks conflict agree logprob --agree-samples 8 --shard 1 --num-shards 2 > results/P3_basin/eval_seeds_init_1.log 2>&1 &
```

```bash
uv run python scripts/p3_basin.py report-seeds --experiment init
```

**Part B1 result (2026-12-15).** 200 of 200 runs. The two-hump rule was committed (d01dd80) before the report ran.

| q | committed A / B (of 20) | median margin A / B | range A | range B | uncommitted, mixed + positional: A / B |
|---|---|---|---|---|---|
| 0.62 | 3 / 4 | 0.97 / 1.80 | 0.46–3.16 | 0.88–2.59 | 12 + 5 / 8 + 8 |
| 0.63 | 9 / 9 | 1.47 / 1.97 | 0.48–3.59 | 1.33–3.05 | 5 + 6 / 5 + 6 |
| 0.64 | 13 / 11 | 2.69 / 2.31 | 0.85–3.60 | 1.16–4.05 | 5 + 2 / 2 + 7 |
| 0.65 | 18 / 15 | 3.36 / 2.68 | 0.66–3.92 | 1.51–3.27 | 0 + 2 / 2 + 3 |
| 0.66 | 17 / 17 | 3.48 / 2.72 | 1.27–4.16 | 1.56–3.25 | 3 + 0 / 1 + 2 |

1. **Two humps: not shown, on either side.** No level meets the rule (widest gaps 0.75 and 0.72 nats, at A63 and A64). After
   the fact: none of side A's 100 endpoints lies between 1.93 and 2.29 nats. That is a hint, not a verdict.
2. **Part A's jump does not replicate.** P(commit) rises gradually on both sides, at similar rates. From 0.62 to 0.63 side A's
   median moves +0.51 nats; Part A's single runs moved +2.80.
3. **The init seed does not decide the outcome.** Margins of the same seed at different levels are uncorrelated (mean r 0.01 on
   A, −0.05 on B).
4. **Early commitment is universal and unstable.** 199 of 200 runs meet the rule at some probe, and all of them leave it at
   least once (104 return and are committed at the last probe).
5. **Clean starts now exist on both sides** (position ≤ 0.10): between 0.7 and 2.1 nats, 22 on A and 21 on B. Mass rises with
   margin (r 0.78 and 0.75).

By the rule, Part C is the last test of path dependence, and the order seeds (B2) and the Part D seeds stay on hold (the
advisor's call).

Part B2, if it runs, uses the same commands with `seeds-order`, `runs/P3_basin/seeds_order` and `--experiment order`.

Part C. A smoke test can run before the design is fixed, on any free GPU: 16 steps from A62 at q = 0.63, into a
separate directory.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/p3_basin.py train-one --experiment hysteresis --name A62_to63 --max-steps 16 --out runs/P3_basin/smoke/A62_to63
```

Once `HYST_DESIGN` is fixed, training is `train --experiment hysteresis --shard k --num-shards 2`. The evaluation
commands, which name the runs, are added here at that point. Then:

```bash
uv run python scripts/p3_basin.py report-hysteresis
```

### 10.7 Experiment 0 re-analysis: is the conflict margin only sharpness? (faculty review, 2026-12-14)

A senior faculty member reviewed the status report (`docs/report_2026-12-14.md`). His first item needs no training:
plot the conflict margin against sharpness on the agree prompts, for both methods. One shared curve would mean GRPO is
only further along the same path as SFT. `scripts/e0_sharpness.py` does this on Experiment 0's frozen evaluations of
all 14 runs (the SFT control and the main GRPO run from each start, plus the 5 rollout seeds). Every file it reads is
checked against the frozen manifest; it writes only to `results/E0_reanalysis` and `plots/E0_reanalysis`. It is
exploratory and descriptive: added after the results it re-reads.

```bash
uv run python scripts/e0_sharpness.py collect
```

```bash
uv run python scripts/e0_sharpness.py report
```

Sharpness axes, all from the existing evaluations:
* mean p(correct) on the agree prompts (competence);
* mean log p(correct) on the agree prompts (not monotone: it falls late, as missed prompts become confidently wrong);
* the Rényi-2 entropy of the sampled answer on the agree prompts, −log Σ p(y)², estimated from the share of equal pairs
  among the 4 samples per prompt;
* KL(π_t ‖ π_0) along the correct answer on the agree prompts;
* the log p of random wrong answers on the conflict prompts (tail suppression, the decomposition's d_rand);
* LoRA displacement.

**Result (2026-12-14).** GRPO − SFT change of the start's own margin at matched x, mean over 10 matched levels (nats):

| x | A: main, r1–r5 | B: main, r1–r5 | GRPO's final change reached beyond SFT's range (A / B, main) |
|---|---|---|---|
| step (late 40–120, for reference) | +1.61 | +2.34 | – |
| agree entropy (Rényi-2) | −0.07 to +0.03 | −0.03 to +0.07 | 33% / 42% |
| agree KL from step 0 | −0.04 to +0.02 | −0.10 to +0.01 | 33% / 31% |
| agree mean p(correct) | +0.08 to +0.17 | +0.08 to +0.22 | 4% / 12% |
| LoRA displacement | +0.06 to +0.14 | +0.22 to +0.28 | 4% / 25% |

1. **Against the sharpness of the answer distribution on the agree prompts, GRPO and SFT trace one curve.** At equal
   entropy or KL, the margins agree within 0.1 nats in all 6 GRPO runs and both starts. GRPO goes further: a third to
   a half of its final margin change happens at entropies the SFT control never reaches (seeds: 34–49%).
2. **Against competence they part at the plateau.** While p(correct) rises, the curves coincide; once it levels off
   (about 0.65), GRPO's margin keeps rising at almost constant competence. That is why the matched-accuracy statistic
   of section 8 was carried by its last level.
3. **In probability units** (conflict prompts, step 0 → 120): the typical prompt's alternative goes from 1 in 790
   (A) / 980 (B) to 1 in 46,000 / 21,000 under SFT and 1 in 490,000 / 720,000 under GRPO (seeds: 1 in 0.25–5.7
   million). The own answer gains only +0.42 to +0.68 nats. But the expected number of samples of the alternative per
   1,000 rollouts barely moves on side A (4.0 → 2.9 SFT, 3.7 GRPO) and falls to 1.6 / 0.6 on side B.
4. **Where the alternative keeps its probability.** On the 397 prompts whose readings differ by more than 10, the
   alternative's mean probability falls 14× under SFT and 88× under GRPO on side A, but only 3× and 5× on side B. One B prompt
   (answers 179 and 119) holds 88% of what is left there. Without answers that differ in one digit (384 prompts), the falls
   are 22× and 109× on A, 6× and 38× on B. On the 115 prompts with
   readings within 10 of each other, it does not fall on side A (within 1–2: 0.031 → 0.054 under GRPO). There the
   alternative is a near-miss of the preferred answer, which Phase 1 found is protected. On a few of them the model
   cannot compute its own answer (p ≈ 0.03), and GRPO sharpens onto its modal answer, which is the alternative
   (one prompt: 0.15 → 0.94).

### 10.8 SFT data-order seeds: 5 GRPO seeds against 5 SFT seeds (2026-12-15)

Section 9.2 compares 5 GRPO rollout seeds with one SFT control run per start, and so does 10.7's shared curve. This
repeats the control with 5 data-order seeds from each start. Everything below was fixed before any of these runs.

* **What varies.** Only the order of the 1440 prompts (`sft_seeds.row_order`, seed `ORDER_SEED_BASE + k`, k = 1–5).
  KITE-first and LAMP-first prompts are shuffled separately and interleaved again, so every batch of 12 still holds 6 of
  each. The merged start, the shared fresh LoRA, the prompts, the LR and the 120 steps are the control's.
* **k = 0** is the original order. Its final adapter must be byte-identical to the frozen control's, which shows that
  the setup has not drifted since 2026-12-10. It is not evaluated and not counted.
* **Statistic.** The change of the start's own margin since step 0 (m_A, or −m_B), time-averaged over steps 40–120: the
  window and the average of 9.2, per start.
* **Rule.** Clean if, at both starts, every GRPO seed (r1–r5) is above every SFT seed (o1–o5). The main runs are shown
  and not counted. The exact permutation probability is at best 1/252 per start; the two starts share their seeds, so
  the two are not multiplied.
* **The curves (descriptive, no rule).** Own-margin change at matched agree-prompt entropy, KL and p(correct), for all
  25 GRPO–SFT pairs, next to the same difference between pairs of SFT seeds. One shared curve means that the first is no
  larger than the second.
* **Scope.** The two sets of seeds vary different things: rollout sampling for GRPO, data order for SFT. Neither varies
  the start pair, the LoRA init or the LR.
* Experiment 0's roots stay frozen: everything goes to `runs/`, `results/` and `plots/E0_sft_seeds`.

Training: 12 runs, about 70 s each plus loading; with two shards each GPU trains one start. Finished runs are skipped.

```bash
mkdir -p runs/E0_sft_seeds results/E0_sft_seeds
```

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/e0_sft_seeds.py train --shard 0 --num-shards 2 > runs/E0_sft_seeds/train_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/e0_sft_seeds.py train --shard 1 --num-shards 2 > runs/E0_sft_seeds/train_1.log 2>&1 &
```

Verification, after both have finished:

```bash
uv run python scripts/e0_sft_seeds.py verify
```

Evaluation: 190 checkpoints, about 2.5 min each (about 4 h on two GPUs). The tasks are those of the rollout seeds.

```bash
CUDA_VISIBLE_DEVICES=0 nohup uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/E0_sft_seeds/sftctl_[AB]_o[1-5] --tasks logprob agree distractor drift --shard 0 --num-shards 2 > results/E0_sft_seeds/eval_0.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/E0_sft_seeds/sftctl_[AB]_o[1-5] --tasks logprob agree distractor drift --shard 1 --num-shards 2 > results/E0_sft_seeds/eval_1.log 2>&1 &
```

```bash
uv run python scripts/e0_sft_seeds.py report
```

**Result (2026-12-15): CLEAN.** All 12 runs verified; k = 0 reproduces both frozen controls byte for byte.

| late average (40–120), nats | GRPO r1–r5 | SFT o1–o5 | lowest GRPO − highest SFT |
|---|---|---|---|
| start A | 6.40–7.23 | 4.55–4.93 | +1.47 |
| start B | 5.18–6.15 | 3.70–4.00 | +1.18 |

All 25 pairs are above at both starts (permutation p 1/252 each). At matched x, GRPO − SFT over the 25 pairs, next to the
absolute difference between SFT seeds:

| x | A: mean [range] | B: mean [range] | SFT vs SFT: mean, max (A; B) |
|---|---|---|---|
| agree entropy | −0.02 [−0.11, +0.10] | +0.02 [−0.10, +0.16] | 0.04, 0.11; 0.06, 0.14 |
| agree KL | +0.06 [−0.03, +0.16] | −0.20 [−0.31, −0.01] | 0.05, 0.12; 0.10, 0.19 |
| agree p(correct) | +0.15 [+0.06, +0.23] | +0.09 [−0.05, +0.22] | 0.06, 0.11; 0.06, 0.12 |

* **Entropy: one shared curve** at both starts. 27–46% of GRPO's final change lies beyond its SFT counterpart's range.
* **KL: shared on A, not exactly on B**, where GRPO has 0.2 nats less margin at equal KL. 10.7 could not see this: its one SFT
  control lies 0.11–0.29 nats below the SFT seeds on that axis.

## 11. The yes/no check: does a graded preference grow? (2026-12-16)

The plan is [docs/icml_plan_2026-12-16.md](docs/icml_plan_2026-12-16.md), section 2, agreed with the faculty member and the
advisor, who approved RL from the init-seed starts, N50 and the positional runs. This section is what was built from it, and
every choice the plan left open. All of it was fixed before any outcome existed. Code: `src/rl_strategy/c2.py` (the starts,
the readouts and the rule) and `scripts/c2.py` (the stages). Everything new goes to `data/`, `runs/`, `results/` and
`plots/C2`; Experiment 0 and the soft-label runs are only read.

### 11.1 The rule

It applies to the GRPO runs of the 12 mixed starts. **Own-side share:** p(own strategy's answer) / p(either strategy's answer),
teacher-forced, averaged over the 384 clean conflict prompts (readings more than 10 apart, answers differing in at least two
digits). **Rise:** the share at step 120 minus the share at step 0.

**YES** if all four hold:
1. the share rises in at least 10 of the 12 starts;
2. the median rise is at least 0.10;
3. each side's median rise is at least 0.05;
4. the sampled share S rises in at least 10 of the 12.

**GREY** if 8 or 9 rise, or if at least 10 rise with a median from 0.05 to below 0.10. Then extend once: the same 12 starts to
360 steps, with one more seed, and the same rule at step 360. No second extension. (Not built; only if needed.)

**NO** otherwise. This includes at least 10 rising with a median of 0.10 or more, but condition 3 or 4 failing.

A run that ends with position above 0.10 (on the clean prompts) counts as not positive everywhere: it is not rising, its rise
enters the medians as 0 (or as measured, if it fell), and it does not count for condition 4.

`report` prints nothing until the endpoints of all 48 runs are in, so the outcome is read once.

### 11.2 The design

* **Starts (24).** From the 200 init-seed and 30 sweep runs: position ≤ 0.10 and mass ≥ 0.25; margin bins 0.7–1.4, 1.4–2.1,
  2.1–3.1 and 3.1–4.2, both sides; per cell the lowest-, the median- and the highest-mass run (even count: the lower of the
  middle two). The result is pinned in `c2.SELECTED`, and `select` re-derives it from the reports. The first two bins are the
  mixed starts.
* **Second arm, never in the rule.** The base model, N50, and the two most positional init-seed runs per side (`c2.POSITIONAL`).
  Same protocol and training set. The launch gate is reported for them, not enforced.
* **Merged starts and the fresh LoRA** as in Experiment 0: each adapter is merged into the base weights (float64, one rounding to
  bf16, reload checked), and every run trains Experiment 0's own shared fresh LoRA.
* **One training set.** One rollout per pool prompt from each of the 24 starts, with independent random numbers. Keep prompts
  solved by 5–19 of the 24; take the first 720 of each cue order. On the starts' existing agree samples this keeps 38% of prompts
  and leaves every start at mean reward 0.28–0.58 with at least 59% varied groups, so 8 chunks (4,800 prompts) should do.
* **Gate per start:** Experiment 0's (mean reward 0.20–0.80, at least half of the 8-rollout groups varied, parse ≥ 0.90), on 16
  fresh rollouts per training prompt. The merged model must also still be the start selected: position ≤ 0.10, mass ≥ 0.25, margin
  moved by at most 0.2 nats. A start that fails is replaced by the unused run of its cell nearest in mass rank. The training set
  stays.
* **Training:** one GRPO and one SFT run per start, 120 steps, Experiment 0's configuration and seed. **The one difference: each
  GRPO run uses one GPU.** One process takes 24 completions per micro-batch where three took 8, with the same 4 accumulation
  steps. The batch (96 completions of 12 prompts), the loss normalisation and the gradient clipping are unchanged; only the
  rollouts' random numbers differ.
* **Evaluation:** 13 checkpoints (every 10 steps), with 16 sampled conflict answers per prompt at steps 0 and 120. Step 0 is
  evaluated once per start. Sharpness is measured two ways: the sampled Rényi-2 entropy, and the exact mean token entropy along the
  greedy answer on the agree prompts (`evaluate.py --tasks greedy_entropy`).

### 11.3 What the existing data say (plan 2.1; no training)

**(a) Mixed starts are mixtures of prompts that have mostly decided.** Per-prompt margins spread by 2.0–2.8 nats in the 12 mixed
starts. 8–18% of their prompts lean against the start by more than 1 nat, and 22–41% are within 1 nat of even. Cue order explains
at most 2% of the spread. Their shares run from 0.60 to 0.74.

**Hardening alone cannot give a YES.** The plan says the share moves only if a is above zero. That is not quite so: in a lopsided
start, scaling every prompt's own leaning also raises the share. Without limit, it raises it by 0.026–0.073 (median 0.052), below
condition 2's 0.10. It could reach GREY, so the report shows each start's ceiling next to its rise.

**(b) Experiment 0 cannot preview the answer.** Its starts are so committed that no clean prompt with mass ≥ 0.25 is undecided or
leans against its start. Every one of them starts above 1 nat, and none crosses.

### 11.4 Commands

`merge`, `screen`, `gate-eval`, `train` and `evaluate` are work queues: run the same command on every free GPU, whenever one frees
up. Finished jobs are skipped, and `status` shows progress without any outcome.

```bash
uv run python scripts/c2.py select
```

```bash
uv run python scripts/c2.py describe
```

```bash
uv run python scripts/c2.py preview
```

```bash
nohup uv run python scripts/c2.py merge > results/C2/merge.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/c2.py screen > results/C2/screen_gpu1.log 2>&1 &
```

```bash
uv run python scripts/c2.py screen-select
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/c2.py gate-eval > results/C2/gate_gpu1.log 2>&1 &
```

```bash
uv run python scripts/c2.py gate
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/c2.py train > results/C2/train_gpu1.log 2>&1 &
```

```bash
uv run python scripts/c2.py verify
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/c2.py evaluate --part endpoints > results/C2/eval_gpu1.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/c2.py evaluate --part middle > results/C2/eval_mid_gpu1.log 2>&1 &
```

```bash
uv run python scripts/c2.py report
```

```bash
uv run python scripts/c2.py status
```

A failed training run leaves its directory behind, and runs never resume: delete `runs/C2/train/<run>` and start `train` again.

## Diagnostics

`inspect_samples.py` sorts every sampled answer of a calibration reward run as y / x / a·x / x+b / a / b /
near-y / other, and prints how many of each prompt's samples were correct:

```bash
uv run python scripts/make_data.py --calibration
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --models base --tasks reward --reward-samples 16 --out-dir results/reward_check
uv run python scripts/inspect_samples.py results/reward_check/base.records.jsonl
```

## Local development (Windows, CPU)

```powershell
uv sync --locked                              # CPU torch on Windows, cu126 on Linux (same uv.lock)
uv run pytest -q -m "not network and not slow"
uv run pytest -q -m network                   # real Qwen tokenizer + tiny-model end-to-end
```

## Changes from context.md

| context.md | now | why |
|---|---|---|
| `y = (a·x + b) mod p`, p ∈ {23, 47, 97} | `y = a·x + b`, fixed at L3 (x 10–99, a 2–9, b 0–100) | smoothly tunable difficulty (the mod-p "at chance" result was really the prompt issue below); L3 has a usable mean reward and ~73k distinct tasks |
| "Return exactly one line in this format: `<answer>NUMBER</answer>`" | "Compute y. Return … where NUMBER is the value of y (not x)" | the base model echoed the reading x in ~99–100% of samples |
| random agree prompts for RL; difficulty chosen by mean reward | RL prompts **boundary-screened** under both starts (3–13 of 16 correct under A and B), selected once, 6 KL + 6 LK per step | per-prompt outcomes are bimodal: ~80–90% of random groups have no reward variance at any level or temperature |
| zero-std gate on random calibration prompts | launch gate on the frozen filtered set with an independent seed: 0.2 < R̄ < 0.8, ≥ 50% varying 8-sample groups, \|R̄_A − R̄_B\| ≤ 0.10 | validates the screening out of sample without selecting on noise; keeps competence matched across starts |
| T 0.9, top-p 0.95, top-k 50 | T 1.0, no top-p / top-k | exactly on-policy with TRL's full-vocabulary log-probs; ~2x more varying groups; T 1.2 rejected (changes the policy, lower parse rate) |
| sampled KITE rate as the readout | primary: teacher-forced log-prob margin m; secondary: sampled S (order-conditional) | m does not depend on the sampled arithmetic being right |
| one agree set | filtered train set + **unfiltered** `agree_eval` + fixed `conflict_eval`, all reported separately | distinguishes general arithmetic learning from fitting the selected boundary |
| "coverage" ≥ 0.8 gate | separate `format_parse_rate` (gated) from `strategy_classifiable_rate` | coverage ≈ arithmetic accuracy |
| marginal KITE rate | order-conditional r_KF, r_LF → S and P_pos | "use first/second reading" also gets full reward |
| early-stopped 100%-label SFT, anchors front-loaded | fixed 64-step mirrored mixtures (55/60/70/80[/90]), per-order balanced, nested, anchors interleaved | equal training for A and B; mirror-image supervision |
| ~70/30 starts from SFT checkpoints | if the weakest passing mixture is committed (it is: 0.99 / 0.006), exact weight-space blends A_w = w·Δ_A + (1−w)·Δ_B and the mirror B_w, weakest w with 0.65 ≤ S_A ≤ 0.80, 0.20 ≤ S_B ≤ 0.35, P_pos ≤ 0.15 | mixed-label SFT learns the majority rule outright; the blend keeps the mirror exact and the shared update at full strength |
| GRPO / SFT control continue the warm-start LoRA | the chosen pair is merged into the base (float64 update, one rounding to bf16, reload checked, re-gated); every run trains one fresh LoRA, byte-identical for A and B, with fresh optimiser state | A and B differ only in the start policy, not in their trainable factors; the saved bf16 model is the measured start |
| `shuffle_dataset=False` assumed sequential | SFT also sets `train_sampling_strategy="sequential"` | transformers 5.26 Trainer samples randomly by default; TRL's flag only pre-shuffles |
| 3 prompt groups / step | 12 (8/device × 3 GPUs × 4 accum) | less noise; smoke-tested for memory first |
| SFT control "if the effect appears" | built from the start, from both starts, on the same filtered prompts/order/steps | decides whether the effect is RL-specific |
| GRPO LR 1e-5, SFT control at the same LR | each method's LR calibrated (§5b): 20 strategy-blind steps from start A at 1e-5 / 3e-5 / 1e-4, smallest LR with clear, stable learning; both got 1e-5 | a fresh LoRA has no trained directions or optimiser history; the same numerical LR need not give CE and GRPO comparable updates; the 2-step smoke test cannot show whether 120 steps learn |
| analysis from step 10, checkpoints every 10 | step 0 + checkpoints every 5 steps through 60, then every 10; the pre-specified primary comparison is GRPO − SFT amplification at matched unfiltered agree accuracy; step views descriptive | the calibration showed the fast change in the first ~60 steps; matching needs dense checkpoints; fixed before seeing trajectories |
| (none) | `verify_runs.py`: same fresh LoRA, fresh optimiser and the same 12 logged prompt ids at every step in all four runs, before evaluation | "same dataset and order" is not proof that the trainers fed the same prompts at each step |
| (none) | margin decomposition against random same-length wrong answers (§9.1) | tells strategy-specific suppression of the alternative from generic sharpening |
| one seed per run | 5 GRPO rollout seeds against the deterministic SFT control; primary = normalised trapezoidal AUC of GRPO − SFT amplification over steps 40–120, all 5 positive (§9.2) | the GRPO > SFT result came from stochastic rollouts; the matched-accuracy mean rested on one level once accuracy plateaued |
| conda | uv + `uv.lock` | locked, reproducible on server and locally |
| `gradient_checkpointing` (TRL default on) | `activation_checkpointing=False` (transformers ≥ 5.23 name) | short sequences; plenty of memory |
