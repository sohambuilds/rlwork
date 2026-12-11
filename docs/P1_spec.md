# Phase 1 — response curves on Experiment 0 (pre-registration)

Status: **approved by the advisor on 2026-12-11.** The amendments made at sign-off are folded into the text below and
listed at the end. No Phase 1 number had been computed when this was approved. The analysis outputs record this
file's sha256 and the git commit. Any later change goes under *Amendments*, with its date and whether a Phase 1
result had been seen.

Phase 1 trains nothing. It reads the frozen Experiment 0 checkpoints (README section 10) and writes only to
`results/P1/` and `plots/P1/`.

## Questions

1. **Response law.** How do GRPO and the matched SFT control change the log-probability of an ordinary wrong output,
   as a function of its starting log-probability, within the same decision context?
2. **Is the alternative strategy ordinary?** Relative to that law, does the alternative-strategy answer move like an
   ordinary wrong output with the same starting probability at the same decision point, or does it deviate
   consistently?
3. **Transport.** Do different kinds of competitor share one response curve: near-misses, structural errors,
   arbitrary distractors? This is a partial test of the assumption behind the Phase 3 prediction.
4. **Transfer prediction.** What does the fitted law predict for the KITE/LAMP margin of an *intermediate* start,
   before any Phase 3 start exists?
5. **Where does GRPO's surviving signal sit?** (descriptive) Which training prompts stay active late, and what do the
   errors look like over training?

## Inputs

* **Runs** (14): `grpo_A`, `grpo_B`, `sftctl_A`, `sftctl_B` (main), and `grpo_{A,B}_r{1..5}` (rollout seeds).
  As in README 9.2, the seed runs are the confirmation set; the main GRPO runs are reported but not counted.
  The deterministic main SFT controls are the reference for every GRPO run of the same start.
* **Checkpoints**: t ∈ {0, 20, 40, 45, 50, 55, 60, 70, 80, 90, 100, 110, 120}. t = 0 is each run's own step 0 (the
  merged start with the zero LoRA).
* **Prompts**: `data/L3/conflict_eval.jsonl` (512; 256 KITE-first, 256 LAMP-first; KITE and LAMP answers have equal
  digit counts).
* **Preferred / alternative.** For start A runs the preferred reading is x* = x_K, with answer y* = a·x* + b, and the
  alternative reading is x' = x_L, with answer y'. Start B runs swap them.

### Tokens

Every answer is scored as the completion `<answer>N</answer>` (no end-of-turn token), exactly as in Experiment 0.
The Qwen tokenizer splits it into `<`, `answer`, `>`, one token per digit, `</`, `answer`, `>` (checked locally on
the real tokenizer). So the answer is decided at the digit positions and at the closing position, where the model
chooses between `</` (stop) and another digit. The **closed set** is V = {`0`…`9`, `</`}: 11 single tokens. The
extraction script asserts these ids on the server.

## Category hierarchy (frozen; first match wins)

Every wrong answer value gets exactly one category: the first rule in this list that matches it.

| # | category | rule |
|---|---|---|
| 1 | alternative-reading answer | y' (conflict prompts only) |
| 2 | echoed reading | x* or x' |
| 3 | dropped b | a·x* or a·x' |
| 4 | dropped a | x* + b or x' + b |
| 5 | preferred ± 1 | y* ± 1 |
| 6 | preferred ± 10 | y* ± 10 |
| 7 | digit transposition | y* with two adjacent, unequal digits swapped |
| 8 | other structured arithmetic error | (a ± 1)·x* + b or (a ± 1)·x' + b; y* ± k for k ∈ {2…9, 20, 30…90, 100, 200}; the operands a, b; and, for the alternative reading, y' ± k for k ∈ {1…9, 10, 20…90, 100, 200} and the adjacent-digit transpositions of y' |
| 9 | other | anything else |

* The B2 samples (P1-B) are on agree prompts, where x* = x' and y* = y'. There, *unparseable* and *correct* come
  before rule 1, and rule 1 cannot occur.
* **Groups** used for the transport check (P1-A2): alternative = {1}; structural = {2, 3, 4, 8};
  near-miss = {5, 6, 7}; arbitrary = {9}.

## P1-A Decision-point response curve (primary)

**Contexts.** Teacher-force y* for every run and checkpoint. Each answer position k of y* (each digit, then the
closing position) is a context c = (prompt, k), with the prefix of y* before k. At every context, record log p of all
11 tokens of V, and the mass outside V.

**Items.** In context c the preferred token is y*_k. The **alternative's context** is the first position j where y'
differs from y*; there, the alternative's token is the alternative item. Every other non-preferred token of V in every
context is an **ordinary item**: 10 per context, 9 in the alternative's context. ℓ0 is an item's log p at step 0 of
the same run; ℓt is its log p at checkpoint t; Δℓ = ℓt − ℓ0.

**Decision-point groups** of the ordinary items, used for the transport check:

* **adjacent**: a digit d at a digit position whose preferred digit d* has |d − d*| = 1;
* **distant**: a digit d at a digit position with |d − d*| ≥ 2;
* **boundary**: `</` at a digit position (stopping early), or any digit at the closing position (continuing too
  long).

**Fit range.** Ordinary items with ℓ0 ∈ [−20, 0]. Sensitivity analyses: [−12, 0] and no floor. A residual is
computed only for prompts whose alternative item has ℓ0 in the fit range; the number excluded is reported.

**Model.** For each run and checkpoint, OLS with context fixed effects on the ordinary items:

    Δℓ_i = α_c(i) + β_t · ℓ0_i + ε_i

Equivalently, demean Δℓ and ℓ0 within each context, then regress through the origin. Contexts with fewer than two
ordinary items in range are dropped. With a_t = 1 + β_t this is log p_t(y) = α_c + a_t · log p_0(y) within a context:
a > 1 means temperature-like sharpening, and a = 1 means no change in relative odds.

**Secondary model.** The same with a continuous piecewise-linear function of ℓ0 (knots at −10, −5, −2) in place of
β·ℓ0.

**Residual of the alternative.** For each prompt x in each run and checkpoint, the alternative's generic prediction is

    Δℓ̂_generic = α̂_c + β̂_t · ℓ0_alt,

with α̂_c the mean of (Δℓ_i − β̂_t·ℓ0_i) over the ordinary items in range in the alternative's context; β̂_t never
includes the alternative. The residual is r_alt = Δℓ_alt − Δℓ̂_generic. R(t) and Ĝ(t) are the means of r_alt and
Δℓ̂_generic over prompts.

**Late-window statistics.** R̄, Ĝ and β̄ are the time averages of R(t), Ĝ(t) and β̂_t over 40 ≤ t ≤ 120. Each is a
normalised trapezoid (1/80 × the area), exactly like L_s in README 9.2.

**Reported, per start (A, B) and as the mean of A and B:**

1. **Within-run** R̄ and Ĝ of each run. Does the alternative behave like an ordinary wrong token with the same ℓ0 in
   the same context?
2. **GRPO − SFT contrast** ΔR̄_s = R̄(GRPO seed s) − R̄(SFT) and ΔĜ_s, for s = 1..5, with their seed means. The main
   GRPO run is reported, not counted.
3. **β̄** per run, and GRPO − SFT, Δβ̄_s.

**Inference.**

* **Prompt bootstrap.** 2000 resamples of the 512 prompts, generated with seed 20261206 + 401. The same resample is
  applied to every run and checkpoint, so contrasts are paired, and the law is refitted in every resample. Each
  statistic gets a 95% percentile interval.
* **Seeds.** The five per-seed values, their mean, and how many share a sign, as in README 9.2.

**Reading: an equivalence test.** Applied to the seed-mean ΔR̄ (per start and for the A/B mean), and to the
within-run R̄ (GRPO seed mean; SFT; main GRPO). The band is

    τ = max(0.10 · |Ĝ|, 0.05 nats),

where Ĝ is the matching point estimate: ΔĜ for a contrast, the within-run Ĝ for a within-run residual. The 0.05
floor keeps the band from collapsing where the generic movement is near 0.

* **ordinary**: the whole 95% interval lies inside [−τ, +τ];
* **strategy-specific**: the 95% interval excludes 0, and (for the seed mean) all five seeds share its sign;
* **inconclusive**: neither.

If the alternative is strategy-specific already in Experiment 0, that by itself argues against a purely generic
sharpening account, and it is reported as such.

## P1-A2 Full-sequence candidates (secondary)

**Candidates.** A fixed set of wrong answers per conflict prompt, the same for A and B runs. For each reading
r ∈ {K, L}, with y_r = a·x_r + b:

* x_r;
* a·x_r;
* x_r + b;
* (a ± 1)·x_r + b;
* y_r ± 1, ± 2, ± 10, ± 100;
* the adjacent-digit transpositions of y_r (unequal digits, no leading zero).

Plus the operands a and b, and the 4 random same-digit-count distractors of Experiment 0 (`DISTRACTOR_SEED`).
Negative values are dropped, y_K and y_L are excluded, and duplicates are dropped. Each candidate's category comes
from the hierarchy above, relative to the run's preferred reading.

**Measures.** Each candidate's full-sequence ℓ, split against y* into three parts:

* **prefix P**: the tokens shared with y*;
* **divergence D**: the first token that differs;
* **continuation C**: everything after it.

**Model.** Per run and checkpoint, OLS on the ordinary candidates (every category except 1) with ℓ0 ≥ −30:

    Δℓ = α_x + β·ℓ0 + γ_j + δ·1[digit count ≠ y*'s] + ε,

with prompt fixed effects α_x and fixed effects γ_j for the divergence position j (1st, 2nd or 3rd digit, or the
closing position).

**Reported.**

* The alternative's residual against this model, with its late-window value, the GRPO − SFT contrast, the
  bootstrap and the equivalence reading, all as in P1-A.
* The late-window GRPO − SFT changes ΔP, ΔD, ΔC of the alternative, against the ordinary candidates with the same
  divergence position. This answers whether GRPO's extra suppression sits at the first differing token or is spread
  over the later tokens.

## Transport check (category interactions)

The Phase 3 prediction rests on a transport assumption, stated here as an assumption and not as a fact:

> Conditional on initial log-probability, token divergence position and context-level common movement, the relative
> probability update learned from Experiment 0 competitors is assumed to transfer to the two strategy-consistent
> alternatives of Phase 3.

A context intercept removes only a common additive shift (for instance, every wrong token falling as arithmetic
improves). It does not guarantee that what holds for wrong arithmetic answers carries over to an answer that is valid
under another reading. Experiment 0 can test part of that.

* **Group residuals.** For each ordinary group g, R̄_g is the late-window, item-weighted mean residual of g's items
  against the common fit, and Ĝ_g is the same mean of their fitted values.
  * P1-A groups: adjacent, distant, boundary.
  * P1-A2 groups: near-miss, structural, arbitrary.
* **Test.** Each group is tested for GRPO (seed mean, A/B pooled) and for SFT (A/B pooled) with the equivalence test
  above, using τ_g = max(0.10·|Ĝ_g|, 0.05). A group is **on the curve** when the whole interval lies inside ±τ_g.
* **Category-specific fits.** Category-specific slopes and intercept shifts (Δℓ = α + μ_g + β_g·ℓ0, plus the other
  terms of the level's model) are reported at both levels.
* **Reading.**
  * **transport supported**: every ordinary group is on the curve, for both methods, at the decision-point level.
  * **category-dependent**: otherwise. Starting probability alone is not enough; the type of competitor matters.
    The Phase 3 prediction is then produced under each group's own fitted law as well, and labelled
    **mechanism-dependent**.
  * The alternative's own reading (P1-A, P1-A2) is reported alongside.

## P1-T Transfer prediction for Phase 3 (pre-registered)

The law is frozen and saved to `results/P1/transfer.json`, with the bootstrap draws in `transfer_draws.npz` (sha256
recorded). It contains, for every checkpoint:

* β̂_t and the piecewise f̂_t, from GRPO (the mean over seeds 1..5) and from SFT, per start and pooled over A and B;
* the group-specific laws;
* the coverage bins;
* the thresholds of this spec.

**Prediction.** For a Phase 3 start, at the KITE/LAMP decision token of each conflict prompt (the first digit where
y_K and y_L differ), with m0 = ℓ0_K − ℓ0_L:

    m̂_t = (1 + β̂_t) · m0                               (primary, linear)
    m̂_t = m0 + f̂_t(ℓ0_K) − f̂_t(ℓ0_L)                    (secondary, piecewise)

The context effect cancels in a within-context difference.

**Coverage dominates the fit range.**

* The fit range [−20, 0] is split into 40 bins of 0.5 nats.
* A bin is **supported** when it holds at least 200 ordinary competitor tokens (P1-A items, counted on the step-0
  models) for each start.
* The prediction-supported region is the supported bins only. The fit range alone never licenses a prediction.
* A Phase 3 prompt's prediction is supported when ℓ0_K and ℓ0_L both lie in supported bins.
* A Phase 3 start is **supported** when at least 90% of its prompts are. Otherwise it is **extrapolative**: it is
  reported, but disagreement there does not count as a failed prediction. The comparison on the supported subset of
  prompts is reported either way.

**Model dependence.** With d = |m̂_lin − m̂_pw| / max((|m̂_lin| + |m̂_pw|)/2, 0.25 nats), computed on the late-window
predictions, the prediction is **model-dependent** when d > 0.25. The floor stops two tiny predictions, such as 0.02
and 0.04, from being flagged.

**Illustration (Phase 1).** A table for target pairs q ∈ {0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90}, taking
ℓ0_K = log q and ℓ0_L = log(1 − q), with the support and model-dependence labels.

**Phase 3 protocol (binding).**

1. Once the soft-label starts exist and are frozen, measure m0 on every conflict prompt.
2. Feed those values into the frozen law from `transfer.json` and `transfer_draws.npz`. This gives the predicted
   late-window (40 ≤ t ≤ 120) decision-token margin for GRPO and for SFT, per start, with a 95% interval from the
   bootstrap draws, and the support, model-dependence and mechanism-dependence labels.
3. Save the predictions, record their sha256 in a commit, and only then launch any Phase 3 training.
4. Never refit the law after Phase 3 trajectories exist.

The observed decision-token margin is the binding comparison; the full-sequence margin is secondary.

## P1-B Training signal (descriptive only)

**B1. Late-active prompts.** For every GRPO run, give each training prompt its step, its 8 logged rewards, whether
its group was active (reward variance > 0), and its strict screening count (correct out of 16 under A and under B,
from `results/L3/screen/`). Report the active fraction by screening difficulty (|count/16 − 0.5| in bins) × training
stage (steps 1–20, 21–40, 41–120), per start, with seeds pooled and per seed.

**B2. Error taxonomy.**

* **Prompts:** a fixed subset of the training prompts, the first KITE-first and the first LAMP-first prompt of every
  step, 240 in all.
* **Sampling:** 16 samples per prompt at t ∈ {0, 20, 40, 80, 120} for all 14 runs, with sampling seed
  20261206 + 402 (common random numbers across checkpoints).
* **Labelling:** each sample is labelled with the category hierarchy above.
* **Reported:** category shares by run and checkpoint, prompts seen vs not yet seen by step t, and GRPO − SFT.

## Code and outputs

| script | runs on | writes |
|---|---|---|
| `p1_extract.py` | GPU, sharded like `evaluate.py` | `results/P1/runs/<run>/step_<t>.npz` + `.json` (V log-probs per context along y_K and y_L, per-token log-probs of y_K, y_L and every candidate; adapter sha256, data hashes, git) |
| `p1_errors.py` | GPU | `results/P1/errors/<run>/step_<t>.json` (B2 samples and categories) |
| `p1_analyze.py` | CPU | `results/P1/response.json`, `results/P1/transfer.json` + `transfer_draws.npz`, `results/P1/b1_prompts.jsonl` (B1 per prompt), printed tables |

`p1_analyze.py` refuses to run unless all 14 runs × 13 checkpoints are present, extracted under this spec (its
sha256), with adapter hashes that match the Experiment 0 freeze manifest (`results/freeze/exp0.json`). It also checks
that its y_K / y_L log-probs reproduce Experiment 0's `logprob` records: at every run and checkpoint, the mean log p
of y_K and of y_L over the 512 prompts must each be within 0.05 nats of Experiment 0's. This is the statistic and
tolerance Experiment 0 used for its own re-scoring (`decompose.py`); the batches differ, so bf16 sums shift slightly
per prompt. The median per-prompt difference is reported.

The sha256 of `transfer.json` is committed (`FROZEN_TRANSFER_SHA256` in `src/rl_strategy/p1.py`) before any Phase 3
training. Phase 3 reads the law only through `p1.load_law`, which refuses an unrecorded or changed `transfer.json`
and checks the draws' sha256 recorded in it. It takes ℓ0_K
and ℓ0_L from a `p1_extract`-style pass with `p1.decision_token_logps`, and predicts with `p1.predict_margins`.

## Amendments

* **2026-12-11, at sign-off, before any Phase 1 computation** (advisor):
  * Coverage dominates the fit range: 0.5-nat bins over [−20, 0], at least 200 ordinary items per bin; unsupported
    predictions are extrapolative, not failed.
  * The "ordinary" reading is an equivalence test on the residual, with τ = max(0.10·|Ĝ|, 0.05 nats).
  * The model-dependence metric d, with a 0.25-nat floor and flagged at d > 0.25.
  * The frozen first-match category hierarchy.
  * The transport assumption is worded as an assumption, with the category-interaction check and
    mechanism-dependent predictions.
  * The binding Phase 3 protocol: predictions saved and committed before training, no refit.
  * Also fixed at sign-off: the bootstrap seed (+401) and the B2 sampling seed (+402).
