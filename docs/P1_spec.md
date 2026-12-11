# Phase 1 — response curves on Experiment 0 (pre-registration)

Status: **draft for advisor sign-off, 2026-12-11.** No Phase 1 number has been computed. Once signed off, this file is
committed, and the analysis outputs record its sha256 and the git commit. Anything changed after sign-off is listed
under *Amendments* at the end, with the date and whether any Phase 1 result had been seen.

Phase 1 trains nothing. It reads the frozen Experiment 0 checkpoints (README section 10) and writes only to
`results/P1/`.

## Questions

1. **Response law.** How do GRPO and the matched SFT control change the log-probability of an ordinary wrong output,
   as a function of its starting log-probability, within the same decision context?
2. **Is the alternative strategy ordinary?** Relative to that law, does the alternative-strategy answer move like an
   ordinary wrong output with the same starting probability at the same decision point (residual ≈ 0), or does it
   deviate consistently?
3. **Transfer prediction.** What does the fitted law predict for the KITE/LAMP margin of an *intermediate* start
   (Phase 3), before any Phase 3 start exists?
4. **Where does GRPO's surviving signal sit?** (descriptive) Which training prompts stay active late, and what do the
   errors look like over training?

## Inputs

* **Runs** (14): `grpo_A`, `grpo_B`, `sftctl_A`, `sftctl_B` (main), and `grpo_{A,B}_r{1..5}` (rollout seeds).
  As in README 9.2, the seed runs are the confirmation set; the main GRPO runs are reported but not counted.
  The deterministic main SFT controls are the reference for every GRPO run of the same start.
* **Checkpoints**: t ∈ {0, 20, 40, 45, 50, 55, 60, 70, 80, 90, 100, 110, 120}. t = 0 is each run's own step 0 (the
  merged start with the zero LoRA).
* **Prompts**: `data/L3/conflict_eval.jsonl` (512; 256 KITE-first, 256 LAMP-first; KITE and LAMP answers have equal
  digit counts).
* **Preferred / alternative.** For start A runs the preferred answer is y* = y_K = a·x_K + b and the alternative is
  y_L; for start B runs they swap.

### Tokens

Every answer is scored as the completion `<answer>N</answer>` (no end-of-turn token), exactly as in Experiment 0.
The Qwen tokenizer splits it into `<`, `answer`, `>`, one token per digit, `</`, `answer`, `>` (checked locally on
the real tokenizer). So the answer is decided at the digit positions and at the closing position, where the model
chooses between `</` (stop) and another digit. The **closed set** is V = {`0`…`9`, `</`}: 11 single tokens. The
extraction script asserts these ids on the server.

## P1-A Decision-point response curve (primary)

**Contexts.** Teacher-force y* for every run and checkpoint. Each answer position k of y* (each digit, then the
closing position) is a context c = (prompt, k), with the prefix of y* before k. At every context, record log p of all
11 tokens of V, and the mass outside V.

**Items.** In context c the preferred token is y*_k. The **alternative's context** is the first position j where
y_alt's tokens differ from y*'s; there, the alternative's token is the alternative item. Every other non-preferred
token of V in every context is an **ordinary item**: 10 per context, 9 in the alternative's context. ℓ0 is an item's
log p at step 0 of the same run; ℓt is its log p at checkpoint t; Δℓ = ℓt − ℓ0.

**Fit range.** Ordinary items with ℓ0 ∈ [−20, 0]. Sensitivity analyses: [−12, 0] and no floor.

**Model.** For each run and checkpoint, OLS with context fixed effects on the ordinary items:

    Δℓ_i = α_c(i) + β_t · ℓ0_i + ε_i

Equivalently, demean Δℓ and ℓ0 within each context, then regress through the origin. Contexts with fewer than two
ordinary items in range are dropped. With a_t = 1 + β_t this is the advisor's model log p_t(y) = α_c + a_t · log p_0(y)
within a context: a > 1 means temperature-like sharpening, and a = 1 means no change in relative odds. The context
effect α_c absorbs everything common to a context, including learning that pushes all wrong tokens of a prompt down.

**Secondary model.** The same with a continuous piecewise-linear function of ℓ0 (knots at −2, −5, −10) in place of
β·ℓ0.

**Residual of the alternative.** For each prompt x in each run and checkpoint:

    r_alt(x, t) = Δℓ_alt − α̂_c − β̂_t · ℓ0_alt,

* α̂_c is the mean of (Δℓ_i − β̂_t·ℓ0_i) over the ordinary items of the alternative's context.
* β̂_t comes from the fit above, which never includes the alternative.
* R(t) is the mean of r_alt over the 512 prompts.

**Late-window statistics.** R̄ and β̄ are the time averages of R(t) and β̂_t over 40 ≤ t ≤ 120. Each is a normalised
trapezoid (1/80 × the area), exactly like L_s in README 9.2.

**Reported, per start (A, B) and as the mean of A and B:**

1. **Within-run residual R̄** of each run. Does the alternative behave like an ordinary wrong token with the same ℓ0
   in the same context?
2. **GRPO − SFT contrast** ΔR̄_s = R̄(GRPO seed s) − R̄(SFT), for s = 1..5, with its seed mean. The main GRPO run is
   reported, not counted.
3. **Scale.** G is the same contrast for the plain mean Δℓ of the ordinary items in the alternative's context: the
   generic GRPO − SFT shift at the alternative's own decision point.
4. **β̄** per run, and GRPO − SFT, ΔSlope_s = β̄(GRPO s) − β̄(SFT).

**Inference.**

* **Prompt bootstrap.** 2000 resamples of the 512 prompts. The same resample is applied to every run and
  checkpoint, so contrasts are paired, and β is refitted in every resample. Each statistic gets a 95% percentile
  interval.
* **Seeds.** The five per-seed values, their mean, and how many share a sign, as in README 9.2.

**Pre-stated reading** (descriptive labels, not gates), applied to the seed-mean ΔR̄ for each start and for the A/B
mean:

* **ordinary**: the 95% interval contains 0 and lies inside ±0.10·|G|;
* **strategy-specific**: all five seeds share a sign and the 95% interval excludes 0;
* **inconclusive**: neither.

The same labels apply to the within-run R̄ (with the within-run generic shift in place of G).

## P1-A2 Full-sequence candidates (secondary)

**Candidates.** A fixed set of wrong answers per conflict prompt, the same for A and B runs. For each reading
r ∈ {K, L}, with y_r = a·x_r + b:

| family | values |
|---|---|
| echo | x_r |
| dropped b | a·x_r |
| dropped a | x_r + b |
| wrong multiplier | (a−1)·x_r + b, (a+1)·x_r + b |
| near miss | y_r ± 1, ± 2, ± 10, ± 100 |
| transposition | y_r with two adjacent, unequal digits swapped (no leading zero) |

Plus the operands a and b, and the 4 random same-digit-count distractors of Experiment 0 (`DISTRACTOR_SEED`). Rules:
negative values are dropped; y_K and y_L are excluded; duplicates keep the first family in the order above and
record every family that produced them. About 35 candidates per prompt.

**Measures.** Each candidate's full-sequence ℓ, split against y* into three parts:

* **prefix P**: the tokens shared with y*;
* **divergence D**: the first token that differs;
* **continuation C**: everything after it.

**Model.** Per run and checkpoint, OLS on the ordinary candidates with ℓ0 ≥ −30:

    Δℓ = α_x + β·ℓ0 + γ_j + δ·1[digit count ≠ y*'s] + ε,

with prompt fixed effects α_x and fixed effects γ_j for the divergence position j (1st, 2nd or 3rd digit, or the
closing position).

**Reported.**

* The alternative's residual, late-window, the GRPO − SFT contrast, and the bootstrap, all as in P1-A.
* The late-window GRPO − SFT changes ΔP, ΔD, ΔC of the alternative, against the ordinary candidates with the same
  divergence position. This answers whether GRPO's extra suppression sits at the first differing token or is spread
  over the later tokens.

## P1-T Transfer prediction for Phase 3 (pre-registered)

The P1-A law is frozen as a function and saved to `results/P1/transfer.json`: β̂_t for every checkpoint, and the
piecewise f̂_t. Both come from GRPO (the mean over seeds 1..5) and from SFT, per start and pooled over A and B.

**Prediction.** For a Phase 3 start, at the KITE/LAMP decision token of each conflict prompt (the first digit where
y_K and y_L differ), with m0 = ℓ0_K − ℓ0_L:

    m̂_t = (1 + β̂_t) · m0                               (primary, linear)
    m̂_t = m0 + f̂_t(ℓ0_K) − f̂_t(ℓ0_L)                    (secondary, piecewise)

The context effect cancels in a within-context difference, so the prediction needs no estimate of how far each
token is pushed down overall.

**Binding prediction.** The prediction that will be tested is computed per prompt from the measured ℓ0 of the
actual Phase 3 starts. It is compared with the observed decision-token margin as a late-window average over
40 ≤ t ≤ 120, for GRPO and for SFT. The full-sequence margin is a secondary comparison. Phase 1 also prints an
illustrative table for target pairs q ∈ {0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90}, taking ℓ0_K = log q and
ℓ0_L = log(1 − q).

**Coverage.** Each ordinary item is placed in a bin of width 0.5 over [−3, 0], counted per start. A target q is
marked **interpolated** if log q and log(1 − q) both fall in bins holding at least 200 ordinary items for both starts;
otherwise it is marked **extrapolated**. If the linear and piecewise predictions of the late-window m̂ differ by more
than 25% at some q, that q is marked **model-dependent**.

**Assumption stated up front.** The prediction treats Phase 3's KITE/LAMP choice like two ordinary competing tokens
at one decision point of Experiment 0. Two things could break that:

* In Experiment 0 most competing tokens are arithmetic errors, which learning pushes down. Phase 3's two candidates
  are both correct under some reading.
* The Phase 3 starts are different models.

P1-A's residual tests the first point at the 99/1 level.

## P1-B Training signal (descriptive only)

**B1. Late-active prompts.** For every GRPO run, give each training prompt its step, its 8 logged rewards, whether
its group was active (reward variance > 0), and its strict screening count (correct out of 16 under A and under B,
from `results/L3/screen/`). Report the active fraction by screening difficulty (|count/16 − 0.5| in bins) × training
stage (steps 1–20, 21–40, 41–120), per start, with seeds pooled and per seed.

**B2. Error taxonomy.**

* **Prompts:** a fixed subset of the training prompts, the first KITE-first and the first LAMP-first prompt of every
  step, 240 in all.
* **Sampling:** 16 samples per prompt at t ∈ {0, 20, 40, 80, 120} for all 14 runs, with one fixed sampling seed
  (common random numbers across checkpoints).
* **Labelling:** each sample gets the first label that applies, in this order: unparseable; correct; echo (x);
  operand (a or b); dropped b (a·x); dropped a (x + b); wrong multiplier ((a ± 1)·x + b); units slip
  (0 < |ŷ − y| ≤ 9); carry slip (ŷ − y = ±10k for k = 1..9, or ±100); transposition (two adjacent digits of y
  swapped); other.
* **Reported:** category shares by run and checkpoint, prompts seen vs not yet seen by step t, and GRPO − SFT.

## Code and outputs (to be built after sign-off)

| script | runs on | writes |
|---|---|---|
| `p1_extract.py` | GPU, sharded like `evaluate.py` | `results/P1/runs/<run>/step_<t>.npz` + `.json` (V log-probs per context, full-sequence candidate log-probs with the P/D/C split, adapter sha256, data hashes, git) |
| `p1_errors.py` | GPU | `results/P1/errors/<run>/step_<t>.json` (B2 samples and labels) |
| `p1_analyze.py` | CPU | `results/P1/response.json`, `results/P1/transfer.json`, `plots/P1/*.png`, printed tables (B1 from the training logs) |

`p1_analyze.py` refuses to run unless all 14 runs × 13 checkpoints are present, with adapter hashes that match the
Experiment 0 freeze manifest (`results/freeze/exp0.json`).

## Amendments

(none)
