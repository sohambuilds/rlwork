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
                   evaluation (one resident base model, swapped LoRA adapters) · training · provenance
scripts/           check_env · make_data · evaluate · choose · interpolate · screen · train_sft · train_grpo
                   write_manifest · analyze · inspect_samples · sft_grid.sh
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

`choose.py starts` picks the **weakest** mixture that passes every gate. Every later step reads the
two adapters from `selected_starts.json` (`--start A|B`, `--starts`).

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

**Next, not yet implemented:** the chosen pair, or the w = 1.00 fallback, is merged into the base
weights, and GRPO and the SFT controls each attach a fresh, identically initialised LoRA. A and B then
differ only in their starting policy, not in their trainable factors. **Do not run §3 until then.**
Screening depends on the final start models.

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

The pool is screened in chunks of 600 prompts (300 KITE-first + 300 LAMP-first), each under **both** starts:

1. **cheap**: 8 samples per prompt. Keep prompts whose outcomes are mixed under A *or* B.
2. **strict**: 16 fresh samples per survivor. A prompt is a boundary prompt iff it is correct
   3–13 times out of 16 under A **and** under B.

The training set is the first 720 KITE-first and the first 720 LAMP-first boundary prompts in pool
order, interleaved so that every GRPO step sees 6 + 6. Screening more chunks, or using a different
number of GPUs, cannot change it. The run stops by itself once the screened prefix suffices. It can be
interrupted and restarted. A chunk is reused only if the pool rows, both adapters (sha256), seeds and
sampling all match. `select` writes `data/L3/rl_train_filtered.jsonl` and `data/L3/sft_control.jsonl`
(the same prompts with the correct answer), plus `results/L3/screen/selection.json` (yields,
histograms, hashes). If `status` warns that the pool is too small at the observed yield, raise
`N_RL_POOL` in `config.py` and rerun `make_data.py`. A larger pool only appends rows, so screened chunks stay valid.

## 4. Confirmation + launch gate

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty L3 --starts --tasks train_reward --train-reward-samples 16 --out-dir results/L3/confirm
uv run python scripts/choose.py launch --difficulty L3      # writes results/L3/launch_gate.json
```

16 samples per prompt with a seed never used in screening (two independent 8-sample groups per
prompt). This judges the **frozen set as a whole**. It is never used to drop individual prompts,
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

Expect well under 40 GB per GPU. If it OOMs, report back. `GRPO_PER_DEVICE_BATCH` falls back to 6 or 4
in `config.py`, and the SFT control batch follows it automatically.

## 6. Freeze

Send me the `choose.py starts`, `screen.py select` and `choose.py launch` outputs. I record the selection
and commit, you pull. Then:

```bash
uv run python scripts/write_manifest.py --difficulty L3   # refuses uncommitted changes, unchecked data or a failed launch gate
```

## 7. Matched runs

```bash
# GRPO: all 3 GPUs, one run at a time; identical except --start/--output
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start A --output runs/L3/grpo_A > runs/L3/grpo_A.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py --difficulty L3 --start B --output runs/L3/grpo_B > runs/L3/grpo_B.log 2>&1
```

```bash
# Agree-only SFT controls: the same 1440 filtered prompts, same order, 12 prompts/step, 120 steps, LoRA, optimiser, LR
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode control --difficulty L3 --start A --output runs/L3/sftctl_A > runs/L3/sftctl_A.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_sft.py --mode control --difficulty L3 --start B --output runs/L3/sftctl_B > runs/L3/sftctl_B.log 2>&1 &
wait
```

What to watch in the GRPO logs: `reward`, `frac_reward_zero_std`, `entropy`, `grad_norm`,
`accuracy`, `parse_rate`. After the launch gate, `frac_reward_zero_std` should start near or below 0.5
and rise as prompts get solved. If it is above 0.7 for the first ~10 steps, stop and report. Something
disagrees with the confirmation.

## 8. Evaluate trajectories + analyse

```bash
for i in 0 1 2; do
  ( for RUN in grpo_A grpo_B sftctl_A sftctl_B; do
      CUDA_VISIBLE_DEVICES=$i uv run python scripts/evaluate.py --difficulty L3 --run-dir runs/L3/$RUN \
        --tasks conflict agree logprob train_reward --shard $i --num-shards 3
    done ) > results/L3/traj_eval_$i.log 2>&1 &
done; wait

uv run python scripts/analyze.py --difficulty L3
```

Each trajectory includes step 0 (the warm start, from `run_meta.json`) and every checkpoint (10…120).
Three things are measured separately:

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

**Reading it.** A promising pilot shows all of these, first on Δm, then confirmed on ΔS:
* a sizeable final A/B separation;
* a gap that *changed* during ambiguous training (amplification = Δ_t − Δ_0);
* a GRPO gap that differs from the SFT control's gap **at matched unfiltered agree accuracy**, not only
  at matched step.

If both methods amplify similarly, the claim becomes "gradient training under observationally
ambiguous supervision amplifies pre-existing latent preferences", not "RL selects".

Optional after A/B:
* the neutral start (`MIXES="" EXTRA="N50" uv run bash scripts/sft_grid.sh L3`), then GRPO from it
  (needs its own screening, since the boundary set is defined by the starts);
* a **secondary** SFT control with a tuned LR, only if the primary never overlaps GRPO's
  competence range (`--lr ... --output runs/L3/sftctl_A_secondary_lr...`);
* extra seeds.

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
| `shuffle_dataset=False` assumed sequential | SFT also sets `train_sampling_strategy="sequential"` | transformers 5.26 Trainer samples randomly by default; TRL's flag only pre-shuffles |
| 3 prompt groups / step | 12 (8/device × 3 GPUs × 4 accum) | less noise; smoke-tested for memory first |
| SFT control "if the effect appears" | built from the start, from both starts, on the same filtered prompts/order/steps/LR | decides whether the effect is RL-specific |
| analysis from step 10 | step 0 included; Δ(t), amplification, matched competence, displacement | interpret trajectories, not endpoints |
| conda | uv + `uv.lock` | locked, reproducible on server and locally |
| `gradient_checkpointing` (TRL default on) | `activation_checkpointing=False` (transformers ≥ 5.23 name) | short sequences; plenty of memory |
