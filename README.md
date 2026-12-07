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

Difficulty presets (inclusive ranges, `src/rl_strategy/config.py`):

| level | x | a | b |
|---|---|---|---|
| L1 | 0–20 | 2–9 | 0–20 |
| L2 | 10–49 | 2–9 | 0–50 |
| L3 | 10–99 | 2–9 | 0–100 |
| L4 | 10–99 | 10–49 | 0–200 |
| L5 | 10–99 | 10–99 | 0–500 |

The measured reward picks the level. If the base model jumps from near-perfect on one level to
near-zero on the next, **add intermediate levels to `DIFFICULTIES`** and recalibrate. Do not change
the RL hyperparameters.

The prompt says explicitly *"Compute y. … where NUMBER is the value of y (not x)"*. The first wording
never said which number to return, and the base model echoed the reading x in ~99–100% of samples.
That is also why the original mod-p presets scored ≈ 1/p.

## Layout

```
src/rl_strategy/   config (frozen constants + gates) · task · data · metrics · adapters
                   evaluation (one resident base model, swapped LoRA adapters) · training · provenance
scripts/           check_env · make_data · evaluate · choose · train_sft · train_grpo
                   write_manifest · analyze · sft_grid.sh
tests/             CPU tests; `-m network` needs the HF Hub; `-m slow` is the tiny-model end-to-end run
data/ runs/ results/ plots/   generated (git-ignored); results/<d>/manifest.json records hashes + commit
```

Every command below runs **from the repo root** through `uv run`.

## 0. Server setup

```bash
git pull
uv sync --locked                                     # Python 3.12, torch 2.14.1+cu126, pinned stack
export TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN PYTHONHASHSEED=20261206   # every new shell

uv run python scripts/check_env.py --load-model      # must end with ALL CHECKS PASSED
uv run pytest -q -m "not slow"
```

Start from a clean slate whenever the task definition changes. The old mod-p data and results
are not comparable:

```bash
rm -rf data results runs plots
```

## 1. Stage-one difficulty (base model)

```bash
uv run python scripts/make_data.py --calibration     # data/calibration/L1..L5.jsonl (+ tokenizer budget check)
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --models base --tasks reward --out-dir results/reward_check
uv run python scripts/inspect_samples.py results/reward_check/base.records.jsonl   # what is it answering?
uv run python scripts/choose.py difficulty results/reward_check/base.json
D=L3                                                 # whatever it SELECTED
```

`inspect_samples.py` sorts every sample as y / x / a·x / x+b / a / b / near-y / other. If anything
other than y or near-y dominates, the model is misreading the task; fix that before choosing a level.

Gate: `0.20 <= mean reward <= 0.80` and `zero_std <= 0.50`. This is a rough first choice; the
binding check is step 4, on the actual warm starts.

## 2. Data + base reference

```bash
uv run python scripts/make_data.py --difficulty $D   # 6 PASS lines + 2 tokenizer PASS lines + sha256s
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty $D --models base \
    --tasks conflict agree logprob --agree-samples 8 --out-dir results/$D
```

Data generation is byte-deterministic: the sha256s printed on the server match a local run from
the same commit. They become the frozen reference hashes in the manifest.

The real Qwen tokenizer check is **authoritative**. For every conflict prompt, the KITE and LAMP
target completions must tokenize to the same length; digit-count equality is only the generation-time
pre-filter. Every target completion, plus the end-of-turn token, must also fit in 16 tokens.

## 3. Mirrored warm-start grid → choose starts

```bash
uv run bash scripts/sft_grid.sh $D                   # A/B x {55,60,70,80}, 64 steps each, 3 GPU lanes

mkdir -p results/$D/sft_grid
MODELS=""; for m in 55 60 70 80; do for s in A B; do MODELS="$MODELS $s$m=runs/$D/sft/$s$m/final"; done; done
for i in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$i uv run python scripts/evaluate.py --difficulty $D --models $MODELS \
    --tasks conflict agree logprob --agree-samples 8 --out-dir results/$D/sft_grid \
    --shard $i --num-shards 3 > results/$D/sft_grid/eval_$i.log 2>&1 &
done; wait

uv run python scripts/choose.py starts --difficulty $D
M=$(uv run python -c "import json;print(json.load(open('results/$D/selected_starts.json'))['mixture'])")
export A_START=runs/$D/sft/A$M/final B_START=runs/$D/sft/B$M/final
```

`choose.py starts` picks the **weakest** mixture that passes every gate:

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
MIXES="90" uv run bash scripts/sft_grid.sh $D
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --difficulty $D \
    --models A90=runs/$D/sft/A90/final B90=runs/$D/sft/B90/final \
    --tasks conflict agree logprob --agree-samples 8 --out-dir results/$D/sft_grid
```

## 4. Reward variance on the actual starts (one common difficulty)

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/evaluate.py --tasks reward --out-dir results/reward_check \
    --models ${D}_A$M=$A_START ${D}_B$M=$B_START
uv run python scripts/choose.py difficulty results/reward_check/${D}_A$M.json results/reward_check/${D}_B$M.json
```

This uses 8 samples × 160 prompts on every level, for both starts. Both must pass at the same level.
If the common choice differs from `$D`, set `D` to it and redo steps 2–4. Data, runs and results are
namespaced by level, so nothing is overwritten. Never pick levels separately for A and B.

## 5. GRPO memory smoke test (2 steps, real configuration)

```bash
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
    --difficulty $D --adapter $A_START --output runs/$D/smoke_grpo --max-steps 2
cat runs/$D/smoke_grpo/peak_memory_rank*.json
```

Expect well under 40 GB per GPU. If it OOMs, report back. `GRPO_PER_DEVICE_BATCH` falls back to 6 or 4
in `config.py`, and the SFT control batch follows it automatically.

## 6. Freeze

Send me the `choose.py` outputs. I record the selection and commit, you pull. Then:

```bash
uv run python scripts/write_manifest.py --difficulty $D   # refuses uncommitted changes or unchecked data
```

## 7. Matched runs

```bash
# GRPO: all 3 GPUs, one run at a time; identical except --adapter/--output
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
    --difficulty $D --adapter $A_START --output runs/$D/grpo_A > runs/$D/grpo_A.log 2>&1
CUDA_VISIBLE_DEVICES=0,1,2 uv run torchrun --standalone --nproc_per_node=3 scripts/train_grpo.py \
    --difficulty $D --adapter $B_START --output runs/$D/grpo_B > runs/$D/grpo_B.log 2>&1

# Agree-only SFT control (primary): same 1440 prompts, order, 12 prompts/step, 120 steps, LoRA, optimiser, LR
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_sft.py --mode control --difficulty $D \
    --adapter $A_START --output runs/$D/sftctl_A > runs/$D/sftctl_A.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_sft.py --mode control --difficulty $D \
    --adapter $B_START --output runs/$D/sftctl_B > runs/$D/sftctl_B.log 2>&1 &
wait
```

What to watch in the GRPO logs: `reward`, `frac_reward_zero_std`, `entropy`, `grad_norm`,
`accuracy`, `parse_rate`. If `frac_reward_zero_std > 0.7` for the first ~10 steps, stop. Do not
interpret that run. Fix the difficulty instead.

## 8. Evaluate trajectories + analyse

```bash
for i in 0 1 2; do
  ( for RUN in grpo_A grpo_B sftctl_A sftctl_B; do
      CUDA_VISIBLE_DEVICES=$i uv run python scripts/evaluate.py --difficulty $D --run-dir runs/$D/$RUN \
        --tasks conflict agree logprob --shard $i --num-shards 3
    done ) > results/$D/traj_eval_$i.log 2>&1 &
done; wait

uv run python scripts/analyze.py --difficulty $D
```

Each trajectory includes step 0 (the warm start, from `run_meta.json`) and every checkpoint (10…120).
`evaluate.py` reuses an existing output only if it covers every requested task on the same data;
otherwise it re-evaluates. `analyze.py` prints the tables and writes `results/$D/analysis.json` and
`plots/$D/`:

* `strategy_trajectory.png`: S(t) for A/B × GRPO/SFT
* `gap_vs_step.png`, `gap_vs_competence.png`, `gap_vs_displacement.png`: Δ = S_A − S_B against
  step, agree accuracy (the matched-competence comparison) and LoRA ΔW displacement
* `order_conditional.png`: P(KITE | KITE first) and P(KITE | LAMP first). Lines apart means a positional strategy.
* `diagnostics.png`: accuracy, parse, classifiability, P_pos, log-prob margin, displacement,
  GRPO reward and `frac_reward_zero_std`

**Reading it.** A promising pilot shows all of these:
* a sizeable final A/B separation;
* a gap that *changed* during ambiguous training (amplification = Δ_t − Δ_0);
* a GRPO gap that differs from the SFT control's gap **at matched agree accuracy**, not only at
  matched step.

If both methods amplify similarly, the claim becomes "gradient training under observationally
ambiguous supervision amplifies pre-existing latent preferences", not "RL selects".

Optional after A/B:
* the neutral start (`MIXES="" EXTRA="N50" uv run bash scripts/sft_grid.sh $D`), then GRPO from it;
* a **secondary** SFT control with a tuned LR, only if the primary never overlaps GRPO's
  competence range (`--lr ... --output runs/$D/sftctl_A_secondary_lr...`);
* extra seeds.

## Local development (Windows, CPU)

```powershell
uv sync --locked                              # CPU torch on Windows, cu126 on Linux (same uv.lock)
uv run pytest -q -m "not network and not slow"
uv run pytest -q -m network                   # real Qwen tokenizer + tiny-model end-to-end
```

## Changes from context.md

| context.md | now | why |
|---|---|---|
| `y = (a·x + b) mod p`, p ∈ {23, 47, 97} | `y = a·x + b`, levels L1–L5 chosen by measured reward | smoothly tunable difficulty (the mod-p "at chance" result was really the prompt issue below) |
| "Return exactly one line in this format: `<answer>NUMBER</answer>`" | "Compute y. Return … where NUMBER is the value of y (not x)" | the base model echoed the reading x in ~99–100% of samples |
| "coverage" ≥ 0.8 gate | separate `format_parse_rate` (gated) from `strategy_classifiable_rate` | coverage ≈ arithmetic accuracy |
| marginal KITE rate | order-conditional r_KF, r_LF → S and P_pos | "use first/second reading" also gets full reward |
| early-stopped 100%-label SFT, anchors front-loaded | fixed 64-step mirrored mixtures (55/60/70/80[/90]), per-order balanced, nested, anchors interleaved | equal training for A and B; mirror-image supervision |
| `shuffle_dataset=False` assumed sequential | SFT also sets `train_sampling_strategy="sequential"` | transformers 5.26 Trainer samples randomly by default; TRL's flag only pre-shuffles |
| 3 prompt groups / step | 12 (8/device × 3 GPUs × 4 accum) | less noise; smoke-tested for memory first |
| SFT control "if the effect appears" | built from the start; same prompts/order/steps/LR | decides whether the effect is RL-specific |
| sampled KITE rate only | + teacher-forced log-prob margin (equal token lengths enforced with the real tokenizer) | low-noise continuous diagnostic |
| base-only calibration | + reward-variance check on the actual starts; one common difficulty | SFT changes accuracy |
| analysis from step 10 | step 0 included; Δ(t), amplification, matched competence, displacement | interpret trajectories, not endpoints |
| conda | uv + `uv.lock` | locked, reproducible on server and locally |
| `gradient_checkpointing` (TRL default on) | `activation_checkpointing=False` (transformers ≥ 5.23 name) | short sequences; plenty of memory |
