# What has been built so far: KITE/LAMP RL strategy-selection pilot

*Status as of 2026-12-07. Code is at commit `f03350a` on `origin/main`
(github.com/sohambuilds/rlwork); its file tree is identical to the local scaffold commit `b74514f`.*

---

## 1. Status at a glance

| | |
|---|---|
| Code | Complete scaffold: data generation, three training modes, evaluation, gate-applying selection, freeze manifest, trajectory analysis and figures. |
| Local verification | 67 tests pass on Windows/CPU, including real-tokenizer checks and a tiny-model end-to-end run through every TRL code path. |
| Server progress | `check_env.py` passed. Calibration data generated; its hashes match the local run byte for byte. Base-model reward check done. |
| **Blocker** | The base model is **at chance on the arithmetic at every difficulty** (§12). No difficulty passes the reward-variance gate, so the pipeline is stopped before step 2 by design. |
| Nothing yet run | Warm starts, GRPO, SFT control, trajectory evaluation, analysis. No GPU training has happened. |

---

## 2. The experiment as implemented

**Question.** When RL trains on data that leaves several latent solution strategies
observationally equivalent, does the post-RL policy depend systematically on which latent pathway
the starting policy favoured? Is that effect specific to RL, or shared by supervised training on the
same ambiguous data?

**Task.** Each prompt shows two instrument readings, KITE and LAMP (in random but exactly balanced
order), plus a transformation `y = (a·x + b) mod p`. The model must answer `<answer>N</answer>` with
no reasoning, so the strategy is never written out (it stays *latent*).

* **Agree prompts** (all RL training data): KITE = LAMP. Both strategies give the same correct
  answer, so the reward carries **zero** information about strategy.
* **Conflict prompts** (evaluation only): KITE ≠ LAMP. Since `a ≠ 0 mod p` and p is prime, the map is
  one-to-one, so the two strategies give different answers and a correct answer reveals which reading
  was used.

**Arms.** Two warm starts built by LoRA SFT on mirror-image labels: A favours KITE, B favours LAMP.
Each is then trained by
1. **GRPO** with a binary correctness reward on agree prompts, and
2. the **agree-only SFT control**: same prompts, order, steps, LoRA, optimiser and learning rate;
   only the objective differs.

The main comparison is the A/B strategy gap Δ = S_A − S_B over training, for GRPO vs SFT,
**at matched agree-task competence**.

---

## 3. Pipeline and gates

```
 0 check_env ─► 1 calibration data ─► base reward check ─► choose difficulty D        [gate: 0.2 ≤ reward ≤ 0.8, zero-std ≤ 0.5]
                                                              │
 2 make_data D ─► base eval (conflict / agree / log-prob)     ▼
                                                              │
 3 warm-start grid A/B × {55,60,70,80}% ─► eval grid ─► choose starts                   [gates in §5.4]
                                                              │
 4 reward check on A-start and B-start ─► ONE common difficulty (else back to 2)       [same reward gate, both starts]
                                                              │
 5 GRPO 2-step memory smoke test (3 GPUs)                     ▼
 6 FREEZE: commit + write_manifest (refuses an uncommitted tree)
 7 GRPO A, GRPO B (3 GPUs each, sequential) · SFT control A, B (GPUs 0 and 1 in parallel)
 8 evaluate every checkpoint (step 0 … 120) ─► analyze ─► tables + figures
```

The README is the command-by-command runbook for this sequence.

---

## 4. Repository layout

```
pyproject.toml, uv.lock   uv project: Python 3.12, pinned stack; torch cu126 on Linux, CPU on Windows
.gitattributes            LF everywhere (shell scripts run on Linux; data is hashed byte for byte)
README.md                 runbook (supersedes context.md where they differ)
context.md                original plan
docs/OVERVIEW.md          this file
src/rl_strategy/          the package (all logic; tested)
scripts/                  thin CLIs run from the repo root
tests/                    67 tests
data/ runs/ results/ plots/   generated, git-ignored
```

Pinned stack (resolved by `uv lock`, confirmed by `check_env.py` on the server): torch 2.14.1
(+cu126 / +cpu), transformers 5.26.0, trl 1.19.0, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0,
safetensors 0.8.0, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, rich 15.0.0.

---

## 5. The package: `src/rl_strategy/`

### 5.1 `config.py`: every frozen value in one place

Scripts expose no command-line overrides for these values, except step counts for smoke tests.

| group | values |
|---|---|
| model / seed / hardware | `Qwen/Qwen3-4B-Instruct-2507`, seed 20261206, 3 GPUs |
| difficulty presets | easy p=23, a∈[2,9] · medium p=47, a∈[2,19] · hard p=97, a∈[2,31]; b, x uniform in [0, p−1] |
| dataset sizes | calibration 160/difficulty · RL train 2048 (first 1440 used) · agree eval 512 · conflict eval 512 · warm conflict pool 400 · warm anchors 112 |
| warm mixtures | A gets {55, 60, 70, 80, 90}% KITE labels; B is the per-example complement; neutral 50% |
| sampling (GRPO and every sampled eval) | T 0.9, top-p 0.95, top-k 50, repetition penalty 1.0, max 16 new tokens |
| LoRA | r 16, α 32, dropout 0, all-linear |
| optimiser (explicit in every config) | adamw_torch, β (0.9, 0.999), ε 1e-8, weight decay 0, grad-norm clip 1.0, constant LR, 0 warm-up |
| warm-start SFT | 64 steps (exactly one pass over 512 rows), batch 8, 1 GPU, LR 1e-4, max length 256 |
| GRPO | 120 steps, 8 completions/device × 3 GPUs × 4 accumulation = **96 completions = 12 prompt groups per step**, 8 generations/prompt, LR 1e-5, β (KL) 0, ε 0.2, 1 iteration, loss `dapo`, `scale_rewards="none"`, truncated completions masked, checkpoint every 10 steps |
| SFT control | 120 steps, 12 examples/step (one per prompt), LR 1e-5, checkpoint every 10 steps |
| evaluation | 4 samples/conflict prompt, 4 (8 for start selection) per agree prompt, 8 per reward-check prompt |
| gates | reward ∈ [0.20, 0.80]; zero-std fraction ≤ 0.50; format parse ≥ 0.90; S_A ≥ 0.60, S_B ≤ 0.40; P_pos ≤ 0.10 preferred, ≤ 0.15 tolerated; agree-accuracy gap ≤ 0.05 |

### 5.2 `task.py`
The prompt text (unchanged from context.md), the transform, the answer string `<answer>N</answer>`,
the parser (last `<answer>` tag wins, case-insensitive) and extraction of text from TRL's completion
formats.

### 5.3 `data.py`: byte-deterministic datasets (`data/<difficulty>/`)

| file | content | key properties |
|---|---|---|
| `rl_train.jsonl` | 2048 agree prompts | source order alternates KL, LK, … so **every GRPO step's 12 prompts are exactly 6/6** |
| `agree_eval.jsonl` | 512 agree prompts | competence measure |
| `conflict_eval.jsonl` | 512 conflict prompts | 256/256 order split; KITE and LAMP answers have **equal digit count** (so equal token count; verified with the real tokenizer) |
| `sft_control.jsonl` | rl_train prompts + correct answer | identical prompts and order to GRPO |
| `sft_warm_{A,B}{55…90}.jsonl`, `sft_warm_N50.jsonl` | 512 rows each | see below |
| `sft_warm_slots.jsonl`, `warm_pool.jsonl`, `warm_anchors.jsonl` | metadata | used by the verifier |
| `data_meta.json` | sha256 of every file | |

Uniqueness: no task appears twice within or across RL / agree-eval / conflict-eval / warm sets. The
identity ignores which reading is which, so (KITE 3, LAMP 7) and (KITE 7, LAMP 3) count as the same task.

**Warm-start construction**
* One shared pool of 400 conflict prompts (200 KITE-first, 200 LAMP-first) plus 112 agree anchors.
* All warm datasets have the **same prompt in the same slot**. Anchors are evenly spaced (1–2 per
  batch of 8) and carry identical labels everywhere. Datasets differ *only* in which answer a
  conflict slot is labelled with.
* Each pool prompt gets a random rank within its order stratum. Mixture m labels the top m% of each
  stratum KITE in A, and B is the exact complement. As a result:
  * labels are exactly balanced across source orders, so position predicts nothing;
  * subsets are nested (N50 ⊂ A55 ⊂ A60 ⊂ A70 ⊂ A80 ⊂ A90).
* `verify_experiment_files()` re-reads the written files and checks all of the above. `make_data.py`
  prints 6 PASS lines.

### 5.4 `metrics.py`: pure-Python definitions

Each conflict sample is classified as UNPARSED, KITE, LAMP or OTHER (parsed, but an arithmetic error).

| quantity | definition | role |
|---|---|---|
| `format_parse_rate` | parsed / n | **gated** (format) |
| `strategy_classifiable_rate` | (KITE + LAMP) / n | competence; reported, not gated |
| r_KF, r_LF | KITE / (KITE + LAMP) on KITE-first / LAMP-first prompts | |
| **S** | (r_KF + r_LF) / 2 | cue preference (selection metric) |
| **P_pos** | \|r_KF − r_LF\| | positional contamination |
| first_rate | (r_KF + 1 − r_LF) / 2 | P(choose the first-listed reading) |
| log-prob margin | log p(KITE answer) − log p(LAMP answer), total and per token; q = σ(margin) | low-noise diagnostic; sign check on starts |
| reward groups | mean reward, zero-std fraction, all-correct and all-wrong fractions | GRPO signal check |
| Δ(t), amplification(t) | S_A − S_B; Δ(t) − Δ(0) | trajectory |
| matched competence | Δ interpolated at common agree-accuracy levels for GRPO and SFT | RL-vs-SFT comparison |

Latent rule → (r_KF, r_LF): always KITE (1, 1) · always LAMP (0, 0) · always first (1, 0) · always second (0, 1).

### 5.5 `evaluation.py`
* `ModelHost` loads Qwen **once** (bf16, one GPU) and swaps LoRA adapters in and out. "base" means
  adapters disabled, and a test confirms this exactly reproduces the base model.
* Prompt tokenisation and the sampling `GenerationConfig` are copied from TRL 1.19's GRPOTrainer:
  same `apply_chat_template` call, same stop-token rule. Evaluation therefore measures the same
  stochastic policy that GRPO samples from.
* Tasks:
  * `conflict` and `agree`: sampled;
  * `logprob`: teacher-forced margin on conflict_eval plus log p(correct) on agree_eval;
  * `reward`: 8 samples per calibration prompt, scored like a GRPO group.
* Fixed per-task seeds give every checkpoint the same random draws (common random numbers).

### 5.6 `training.py`
* **Warm SFT**: new LoRA on the base model, prompt-completion data, loss on the completion only, single GPU.
* **SFT control**: continues the warm-start adapter. Same 1440 prompts in GRPO order, 12 per step,
  120 steps. Runs on 1 GPU, or splits the 12 across processes.
* **GRPO**: continues the warm-start adapter. Refuses to run unless launched on exactly 3 processes.
  The reward is 1 if the parsed answer equals the unique correct answer, else 0; it also logs parsed
  answers, accuracy and parse rate.
* Ordering:
  * both SFT modes set `train_sampling_strategy="sequential"` (see §9);
  * GRPO uses TRL's sampler with `shuffle_dataset=False`, which a test confirms walks prompts
    0–11, 12–23, ….
* Every run writes `run_meta.json` (start adapter, dataset hash, git state, package versions, full
  config) and `peak_memory_rank*.json`. Checkpoints keep the adapter and trainer state but no
  optimiser state.

### 5.7 `adapters.py`
LoRA distance from the warm start, measured on the *effective* weight change
‖s(B_tA_t − B_0A_0)‖_F summed over modules. It is computed from small 2r×2r Gram matrices, in a
form with no large terms cancelling (needed because 10-step changes are tiny relative to ‖BA‖).
Raw parameter L2 is also reported.

### 5.8 `provenance.py`
sha256, git commit and dirty flag, package versions, config snapshot, UTC timestamps.

---

## 6. Scripts (`scripts/`, run from the repo root)

| script | does | writes |
|---|---|---|
| `check_env.py [--load-model] [--cpu]` | pinned versions, 3 GPUs, builds the real TRL configs, renders a prompt, shows answer tokens, optionally samples 4 answers | stdout |
| `make_data.py --calibration \| --difficulty D [--verify-only]` | generate + verify + hash | `data/calibration/*`, `data/D/*` |
| `evaluate.py` | `--models base NAME=PATH …` and/or `--run-dir runs/D/RUN` (step 0 from `run_meta.json` + every checkpoint, with displacement); `--tasks conflict agree logprob reward`; `--shard i --num-shards n`; skips finished outputs | `<out>/<name>.json`, `<name>.records.jsonl` |
| `sft_grid.sh D` | warm-start grid in 3 GPU lanes, skipping finished models (`MIXES`, `EXTRA` env vars) | `runs/D/sft/<name>/final`, logs |
| `choose.py difficulty <results…>` | one **common** difficulty for all models given; the one whose worst-case reward is closest to 0.5 | stdout |
| `choose.py starts --difficulty D` | table plus every gate per mixture; picks the **weakest passing** mixture | `results/D/selected_starts.json` |
| `train_sft.py --mode warm\|control` | warm start or SFT control; a non-primary LR is only allowed into an output directory named `…secondary…` | `runs/D/sft/<name>/`, `runs/D/sftctl_X/` |
| `train_grpo.py` | GRPO (`torchrun`, 3 processes) | `runs/D/grpo_X/checkpoint-{10…120}` |
| `write_manifest.py --difficulty D` | freeze record; refuses an uncommitted tree | `results/D/manifest.json` |
| `analyze.py --difficulty D` | tables, matched-competence comparison, pilot-heuristic flags, 6 figures | `plots/D/*.png`, `results/D/analysis.json` |

**Figures:** S(t) for A/B × GRPO/SFT · Δ vs step · Δ vs agree accuracy · Δ vs LoRA displacement ·
order-conditional rates (shows any positional strategy) · an 8-panel diagnostics sheet (accuracy,
parse, classifiable, P_pos, margin, displacement, GRPO reward, `frac_reward_zero_std`). Colours come
from the validated dataviz palette (A = blue, B = orange; GRPO solid, SFT dashed), with
de-collided direct labels.

---

## 7. Changes from context.md (all agreed in review)

| context.md | implemented | reason |
|---|---|---|
| "coverage" ≥ 0.8 gate | separate parse rate (gated) and classifiable rate | coverage ≈ arithmetic accuracy (~0.5 by design) |
| marginal KITE rate | order-conditional r_KF, r_LF → S, P_pos | "use the first/second reading" is also reward-equivalent |
| early-stopped 100%-label warm starts, anchors front-loaded | fixed-step mirrored mixtures, balanced by order, nested, anchors interleaved | equal training for A and B; the only difference is the label flip |
| 3 prompt groups / step | 12 | lower noise; memory smoke test first |
| SFT control only "if the effect appears" | built from the start, matched hyperparameters | decides whether the effect is RL-specific |
| sampled behaviour only | + teacher-forced log-prob margin | low-noise continuous diagnostic |
| base-only calibration | + reward check on the actual starts; one common difficulty | SFT changes accuracy; difficulty must not become part of the treatment |
| analysis from step 10 | step 0, Δ(t), amplification, matched competence, displacement | interpret trajectories, not endpoints |
| conda | uv + `uv.lock` | reproducible on both machines |
| selection by eye | `choose.py` applies the gates | |

Choices I made within those decisions (all in `config.py`): the 64-step / LR 1e-4 warm budget,
pool sizes 400 + 112, 160 calibration prompts, evaluation sample counts, and generating 90/10 data
without training it by default.

---

## 8. Not changed from context.md

Model, prompt text, answer format, max 16 completion tokens, sampling settings, LoRA r/α, GRPO LR
1e-5, β = 0, `dapo`, `scale_rewards="none"`, truncation masking, 120 GRPO steps, single seed
20261206, binary correctness reward with no strategy information.

---

## 9. Library behaviour verified against the installed source

| finding | consequence |
|---|---|
| transformers 5.26 Trainer samples training batches **randomly** by default (`train_sampling_strategy="random"`). TRL's `SFTConfig.shuffle_dataset` only controls a dataset pre-shuffle. | Without the fix, warm-start order and the SFT control's prompt order would have been random. Fixed and tested. |
| `GRPOConfig.shuffle_dataset` defaults to **True**. With False, TRL's sampler walks prompts in file order. | Set False; prompt order tested. |
| TRL turns activation checkpointing on by default; transformers ≥ 5.23 renamed it `activation_checkpointing`. | Disabled under the new name. |
| `scale_rewards="none"`, `loss_type="dapo"`, `log_extra` / `log_metric` reward arguments all exist in TRL 1.19. | Used as planned. |
| GRPO stops on every EOS id the model declares plus the tokenizer's, and overrides the model's generation defaults. | Evaluation copies both rules. |
| `trainer_state.json` is saved with every checkpoint even when only the model is saved. | `analyze.py` reads GRPO reward curves from it. |
| Qwen3-4B-Instruct-2507: digits are single tokens, there is no `<think>` block, and the prompt + completion tokens are exactly what SFT trains on. | Teacher-forced scoring is aligned with training and generation. |

---

## 10. Tests (67, all passing locally)

| file | n | covers |
|---|---|---|
| `test_task.py` | 12 | transform one-to-one for every allowed a; prompt order; parser cases |
| `test_data.py` | 15 | verifier passes for all difficulties; byte-determinism and LF endings; sizes; identical slots and anchors; anchors in every batch; exact per-order mixtures; mirror and nesting; label independent of order; equal-length conflict answers; verifier catches a broken mirror and a conflict row hidden in rl_train |
| `test_metrics.py` | 13 | latent-rule decomposition; parse vs classifiable; reward groups; margins; Δ / amplification; interpolation |
| `test_adapters.py` | 3 | low-rank formula vs dense; accuracy for tiny changes; from saved files |
| `test_training_config.py` | 7 | real TRL configs: sequential SFT, GRPO settings, no checkpointing, control matches GRPO's optimiser exactly, batch arithmetic, GRPO prompt order, reward function |
| `test_tokenizer.py` | 6 | real Qwen tokenizer: equal token lengths for every difficulty, single-digit tokens, alignment between teacher forcing and SFT, no think block |
| `test_e2e_cpu.py` | 1 | tiny random Qwen3: warm SFT → GRPO → SFT control → adapter swapping → all four eval tasks → displacement |
| `test_analyze.py` | 1 | synthetic trajectories → tables, matched competence, 6 figures |
| `test_scripts.py` | 9 | every script runs `--help` as a subprocess; no script name shadows the standard library |

Defects caught by this verification and fixed before the commit:
* the random SFT sampler (§9);
* the displacement formula returning cancellation noise;
* `scripts/select.py` shadowing Python's `select` module, which broke every script importing `socket`.

---

## 11. Verified vs not verified

**Verified:** all data invariants; config construction against the real libraries; prompt order;
tokenizer alignment; the full CPU pipeline with a tiny model; server environment and versions;
server data matching local data.

**Not verified yet (needs the server):**
* GPU / 3-process `torchrun` behaviour and GRPO memory (step 5 smoke test);
* GRPO actually learning: with the tiny model every completion hits the 16-token limit and is
  masked, so its gradient is legitimately zero;
* whether the warm-start mixtures reach the A ≥ 0.60 / B ≤ 0.40 window within 64 steps;
* evaluation throughput.

---

## 12. Server results so far and the open problem

`check_env.py`: ALL CHECKS PASSED. Calibration hashes match the local run exactly
(easy `28e2b124…`, medium `0f08a8ee…`, hard `49377fa4…`).

Base-model reward check (160 prompts × 8 samples per difficulty):

| difficulty | mean reward | chance (1/p) | zero-std fraction | parse rate |
|---|---|---|---|---|
| easy (p = 23) | 0.027 | 0.043 | 0.988 | 1.000 |
| medium (p = 47) | 0.031 | 0.021 | 1.000 | 1.000 |
| hard (p = 97) | 0.002 | 0.010 | 0.994 | 1.000 |

Formatting is perfect, but answers are at chance. Without reasoning tokens the 4B model cannot do
the modular step. Nearly every 8-sample group is all wrong, so GRPO would get almost no signal,
and a 64-step warm start is very unlikely to teach modular arithmetic. Under the plan's own rule the
task difficulty must change before anything else runs.

Options identified so far (decision pending):

1. **Drop "mod p": `y = a·x + b` over the integers**, with difficulty set by operand size (several
   levels). Still one-to-one, so conflict answers always differ. Still no reasoning, so the strategy
   stays latent. The equal-length filter and uniqueness carry over.
2. **Allow a short worked solution** (longer completions). The model would then state which reading it
   uses, turning the latent strategy into an explicit sampled choice. That changes the research question.
3. **Keep mod p with tiny primes.** Too few distinct tasks for the uniqueness requirement (p = 13 gives
   < 700 agree tasks against 2,688 needed). Wrong answers would also often coincide with the other
   strategy's answer.

Any task change alters `task.py`, the presets in `config.py`, the data hashes and some tests. The
rest of the pipeline is unaffected.

---

## 13. Other limitations and open points worth weighing

* **Single seed.** Pilot by design; the README lists extra seeds as optional.
* **Accidental matches.** A wrong answer that happens to equal the other strategy's answer is
  counted as that strategy. This pulls S slightly toward 0.5, about 1/(answer-space size) of the
  error rate. It is small for large answer spaces and matters more for small ones.
* **Scoring scope.** The log-prob margin scores the answer string only (`<answer>N</answer>`), not
  the end-of-turn token.
* **Reward-check prompts.** The check uses calibration prompts, which come from the same distribution
  as the RL prompts but are independent of them.
* **No policy-KL distance.** Only LoRA ΔW displacement is implemented; policy KL to step 0 is not.
* **Competence axis.** The matched-competence axis is the mean of A's and B's agree accuracy.
  Interpolation uses the first crossing and flags paths that are not monotone.
* **Neutral start and secondary SFT LR.** Fully supported but not part of the minimal run.
* **Figures** are light-mode PNGs.
