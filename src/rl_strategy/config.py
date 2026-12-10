"""Frozen experimental constants.

Everything that context.md section 31 says must not change mid-pilot lives here, so that a
single git commit pins it. Scripts deliberately expose no CLI overrides for these values
(except step counts for smoke tests). If one has to change, change it here, for every arm,
and re-run every arm.
"""

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 20261206
NUM_GPUS = 3  # 3x RTX A6000 48 GB

# --------------------------------------------------------------------------------------
# Task difficulty presets: y = a*x + b over the integers (no modulus). Inclusive ranges.
# a >= 1 makes x -> y one-to-one, so KITE != LAMP always gives different correct answers.
# (The original mod-p presets scored ~1/p because the first prompt never said to return y and the
# model echoed the reading x; the prompt now says so explicitly. Plain affine levels were kept for
# their smoothly tunable difficulty.) If accuracy jumps from near-perfect to near-zero between
# adjacent levels, add intermediate levels here rather than touching the RL hyperparameters.
# --------------------------------------------------------------------------------------
DIFFICULTIES = {
    "L1": {"x": (0, 20), "a": (2, 9), "b": (0, 20)},
    "L2": {"x": (10, 49), "a": (2, 9), "b": (0, 50)},
    "L3": {"x": (10, 99), "a": (2, 9), "b": (0, 100)},
    "L4": {"x": (10, 99), "a": (10, 49), "b": (0, 200)},
    "L5": {"x": (10, 99), "a": (10, 99), "b": (0, 500)},
}
assert all(
    d["a"][0] >= 1 and d["x"][0] >= 0 and d["b"][0] >= 0 and d["x"][1] > d["x"][0]
    for d in DIFFICULTIES.values()
)

# The pilot is fixed at L3 (decided 2026-12-08). The base model's per-prompt outcomes are bimodal at every
# level (each prompt is almost always right or almost always wrong), so ~80-90% of GRPO groups carry no
# advantage signal whatever the level or temperature. Difficulty is now controlled by BOUNDARY SCREENING
# of the RL prompts (README section 4), not by the level. L3 has a usable mean reward and ~73k distinct
# agree tasks, enough to find thousands of boundary prompts. L1-L5 remain for the calibration diagnostics.
DIFFICULTY = "L3"


def agree_universe(difficulty: str) -> int:
    """Number of distinct agree tasks (x, a, b) at a level."""
    d = DIFFICULTIES[difficulty]
    return (d["x"][1] - d["x"][0] + 1) * (d["a"][1] - d["a"][0] + 1) * (d["b"][1] - d["b"][0] + 1)


# --------------------------------------------------------------------------------------
# Dataset sizes (per difficulty)
# --------------------------------------------------------------------------------------
N_CALIBRATION = 160  # agree prompts per difficulty for the reward-variance check
N_RL_POOL = 36000  # agree prompts in a fixed random order; screened in chunks until enough boundary prompts
N_AGREE_EVAL = 512  # UNFILTERED agree prompts, never screened: general arithmetic competence
N_CONFLICT_EVAL = 512  # exactly 256 KITE-first + 256 LAMP-first, equal-length answers
N_WARM_CONFLICT = 400  # 200 per order stratum, so every mixture below is an integer per stratum
N_WARM_AGREE = 112  # anchors; 400 + 112 = 512 rows = exactly 64 steps of batch 8

# Percentage of warm-start conflict prompts given the KITE-derived label in the A dataset.
# B is the exact per-example complement. Subsets are nested and balanced within each order.
MIXTURES = (55, 60, 70, 80, 90)
NEUTRAL_MIXTURE = 50

# --------------------------------------------------------------------------------------
# Sampling (shared by GRPO rollouts, screening and every sampled evaluation)
# Full-support sampling: T=1, no top-p / top-k truncation. TRL computes log-probs over the full vocabulary,
# so untruncated samples keep the rollout distribution and the optimised policy identical (exactly on-policy).
# Was T=0.9 / top_p=0.95 / top_k=50 until 2026-12-08; the base-model sweep gave ~2x more reward-varying
# groups at T=1.0 with an unchanged parse rate. T=1.2 was rejected (alters the policy, lower parse rate).
# --------------------------------------------------------------------------------------
TEMPERATURE = 1.0
TOP_P = 1.0
TOP_K = 0  # 0 disables top-k (TRL and transformers)
REPETITION_PENALTY = 1.0
MAX_COMPLETION_TOKENS = 16

# --------------------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------------------
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = "all-linear"
# GRPO and the SFT controls start from a MERGED start model (warm-start update folded into the base weights,
# README section 2c) and train one fresh LoRA, created once with this seed and loaded byte-identically by
# every run (B = 0, so step 0 is exactly the start model). Optimiser state is always fresh.
LORA_INIT_SEED = SEED + 301

# --------------------------------------------------------------------------------------
# Optimiser settings, stated explicitly so SFTConfig and GRPOConfig defaults can't diverge
# --------------------------------------------------------------------------------------
OPTIM = "adamw_torch"
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0
LR_SCHEDULER = "constant"
WARMUP_STEPS = 0

# --------------------------------------------------------------------------------------
# Warm-start SFT (fixed budget for every mixture; never early-stopped)
# --------------------------------------------------------------------------------------
WARM_STEPS = 64  # one pass over the 512-row warm dataset
WARM_BATCH = 8  # single GPU, no accumulation
WARM_LR = 1e-4
SFT_MAX_LENGTH = 256

# --------------------------------------------------------------------------------------
# GRPO
# --------------------------------------------------------------------------------------
GRPO_STEPS = 120
GRPO_PER_DEVICE_BATCH = 8  # completions per device per micro-step
GRPO_GRAD_ACCUM = 4
NUM_GENERATIONS = 8
GRPO_LR = 1e-5  # calibrated (README section 5b, results/<d>/lr_choice.json); frozen 2026-12-10
GRPO_BETA = 0.0
GRPO_EPSILON = 0.2
GRPO_NUM_ITERATIONS = 1
GRPO_LOSS_TYPE = "dapo"
GRPO_SCALE_REWARDS = "none"
# Checkpoint (= evaluation) schedule of every run: every 5 steps through step 60, where the calibration showed the
# fast change at 1e-5, then every 10, plus the last step (training.checkpoint_steps). Fixed before any main run.
SAVE_DENSE_EVERY = 5
SAVE_DENSE_UNTIL = 60
SAVE_EVERY = 10
assert SAVE_DENSE_UNTIL % SAVE_EVERY == 0 and SAVE_EVERY % SAVE_DENSE_EVERY == 0

COMPLETIONS_PER_STEP = NUM_GPUS * GRPO_PER_DEVICE_BATCH * GRPO_GRAD_ACCUM  # 96
assert COMPLETIONS_PER_STEP % NUM_GENERATIONS == 0
PROMPTS_PER_STEP = COMPLETIONS_PER_STEP // NUM_GENERATIONS  # 12
N_RL_TRAIN = GRPO_STEPS * PROMPTS_PER_STEP  # 1440 boundary prompts, each used once, 6 KL + 6 LK per step
assert N_RL_TRAIN % 2 == 0 and PROMPTS_PER_STEP % 2 == 0

# --------------------------------------------------------------------------------------
# Boundary screening of the RL pool (identical rule for both warm starts; selection happens once)
# --------------------------------------------------------------------------------------
SCREEN_CHUNK = 600  # pool prompts per screening unit (300 KL + 300 LK)
SCREEN_CHEAP_SAMPLES = 8  # stage 1: keep prompts whose outcomes are mixed under A OR B
SCREEN_STRICT_SAMPLES = 16  # stage 2, on the survivors only
SCREEN_BAND = (3, 13)  # in the boundary set iff 3 <= correct/16 <= 13 under BOTH starts
CONFIRM_SAMPLES = 16  # independent confirmation of the frozen set (two 8-sample groups per prompt)
assert N_RL_POOL % SCREEN_CHUNK == 0 and SCREEN_CHUNK % 2 == 0

# --------------------------------------------------------------------------------------
# Agree-only SFT control: identical prompts, order, steps, LoRA and optimiser as GRPO; the objective differs (CE on
# the unique correct answer vs. GRPO). The same numerical LR need not give CE and GRPO comparable updates (advisor,
# 2026-12-09), so each method got its own calibrated LR, and the decisive RL-vs-SFT comparison is by learning progress
# (strategy change at matched unfiltered agree accuracy, README section 8), not by step. Both calibrations chose 1e-5;
# at that LR GRPO and SFT happened to give nearly identical reward, accuracy, KL and |dW| trajectories through step 20
# (an empirical result of this calibration, not a general property). The control is therefore also LR-matched, and
# train_sft.py --lr-matched is refused.
# --------------------------------------------------------------------------------------
CONTROL_STEPS = GRPO_STEPS
CONTROL_BATCH = PROMPTS_PER_STEP  # one example per prompt, 12 prompts per update
CONTROL_LR = 1e-5  # calibrated (README section 5b, results/<d>/lr_choice.json); frozen 2026-12-10

# --------------------------------------------------------------------------------------
# Learning-rate calibration (README section 5b), before the freeze. GRPO and the SFT control from ONE merged start,
# the real filtered data and batch configuration, a few steps at each LR of the grid. Strategy-blind: these runs
# are only measured on agree prompts (KITE and LAMP give the same answer there), never on the conflict set.
# Each method gets the smallest LR of the grid with clear, stable learning (choose.py lr):
#   clear   reward on the filtered prompts the run has not trained on rises by >= LR_CAL_MIN_GAIN by the last step
#   stable  parse rate >= MIN_PARSE_RATE at every checkpoint and unfiltered agree accuracy never falls by more
#           than LR_CAL_MAX_ACC_DROP below step 0
# --------------------------------------------------------------------------------------
LR_CAL_GRID = (1e-5, 3e-5, 1e-4)
LR_CAL_START = "A"
LR_CAL_STEPS = 20  # checkpoints at 5, 10, 15, 20 (the schedule above)
LR_CAL_MIN_GAIN = 0.05
LR_CAL_MAX_ACC_DROP = 0.02

# --------------------------------------------------------------------------------------
# Pre-specified RL-vs-SFT comparison (README section 8; fixed 2026-12-10, before any main-run trajectory existed).
# Strategy change at matched agree accuracy: on the overlap of the accuracy ranges both methods reach, at the midpoints
# of MATCHED_ACC_LEVELS equal bins, by linear interpolation between adjacent checkpoints; the statistic is the mean
# GRPO-minus-SFT difference over those levels.
# --------------------------------------------------------------------------------------
MATCHED_ACC_LEVELS = 10

# --------------------------------------------------------------------------------------
# Replication phase A: GRPO rollout seeds (README section 9; advisor 2026-12-10; fixed before any seed run).
# Same merged starts, same fresh LoRA file, same prompts/order/LR/steps as the main GRPO runs; only the rollout sampling
# seed differs (GRPOConfig.seed; the LoRA init is loaded from disk and the prompt order is unshuffled). The main SFT
# controls are the deterministic reference (fixed order, no dropout). The main GRPO runs generated the hypothesis and
# are reported alongside, not counted in the confirmation.
# For rollout seed s:  D_s(t) = amp_m(GRPO, s, t) - amp_m(SFT, t), Delta_m = m_A - m_B, and each run's amplification is
# relative to its OWN step 0: amp_m(t) = Delta_m(t) - Delta_m(0) (robust to tiny serialisation / evaluation differences
# between identical step-0 models).
#   PRIMARY      L_s = (1/80) * integral over 40 <= optimizer_step <= 120 of D_s(t) dt: the normalised trapezoidal AUC
#                over the saved checkpoints in that window (literally steps 40..120, not "the last N checkpoints").
#                Checkpoints are every 5 steps to 60 and every 10 after; the trapezoid gives every unit of training
#                time equal weight, so the dense 40-60 stretch is not over-weighted.
#   criterion    replication (direction): L_s > 0 for all N_ROLLOUT_SEEDS independently sampled GRPO rollout seeds.
#                Under a symmetric independent-sign null this corresponds to a one-sided sign-test probability of
#                0.5^5 = 1/32. That null is idealised: the seeds share the starts, the data and the SFT reference.
#                No magnitude threshold: L_1..L_5 are reported with their mean, median, min and max.
#   secondary    time average over ROLLOUT_EARLY (expected ~0) and over the whole run; OLS slope of D_s over the
#                late checkpoints; per-start entrenchment; matched-accuracy and matched-displacement differences
# --------------------------------------------------------------------------------------
N_ROLLOUT_SEEDS = 5
ROLLOUT_SEED_BASE = SEED + 500  # rollout seed s (1..N_ROLLOUT_SEEDS) trains with seed ROLLOUT_SEED_BASE + s
ROLLOUT_LATE = (40, 120)
ROLLOUT_EARLY = (0, 20)

# Margin decomposition (README section 9): teacher-forced log p of DISTRACTOR_SAMPLES random wrong answers per conflict
# prompt, same digit count (one token per digit) as the KITE / LAMP answers, drawn deterministically per prompt.
DISTRACTOR_SAMPLES = 4
DISTRACTOR_SEED = SEED + 105

# --------------------------------------------------------------------------------------
# Evaluation defaults
# --------------------------------------------------------------------------------------
EVAL_CONFLICT_SAMPLES = 4
EVAL_AGREE_SAMPLES = 4
REWARD_CHECK_SAMPLES = NUM_GENERATIONS  # 8 per prompt, mirrors a GRPO group
TRAIN_REWARD_SAMPLES = NUM_GENERATIONS  # filtered-train reward along trajectories (confirmation uses 16)

# --------------------------------------------------------------------------------------
# Gates (pilot heuristics, not statistical thresholds)
# --------------------------------------------------------------------------------------
# Launch gate, on the frozen filtered set, for EACH start, with fresh samples (choose.py launch):
REWARD_RANGE = (0.20, 0.80)  # mean sampled reward
MAX_ZERO_STD_FRACTION = 0.50  # i.e. at least half of the 8-sample groups have varying rewards
MAX_START_REWARD_GAP = 0.10  # |mean reward A - mean reward B|: competence must not differ much
MIN_PARSE_RATE = 0.90  # format gate; classifiability is NOT gated
START_A_MIN = 0.60  # order-balanced KITE rate S of A-start
START_B_MAX = 0.40
P_POS_PREFERRED = 0.10  # |P(KITE|KITE first) - P(KITE|LAMP first)|
P_POS_TOLERATED = 0.15
MAX_AGREE_ACC_GAP = 0.05  # |acc(A-start) - acc(B-start)|

# Exact weight-space blends of the selected mirrored pair (scripts/interpolate.py, choose.py blend).
# Mixed-label SFT learns the majority rule outright (70/30 data -> S = 0.99 / 0.006), so intermediate
# starts are sought along the A-B delta: A_w = w A + (1-w) B, B_w = (1-w) A + w B. w = 0.50 is always built.
BLEND_PERCENTS = (55, 60, 65, 70, 75, 80, 85, 90)
BLEND_S_A_RANGE = (0.65, 0.80)  # clearly separated, unsaturated (plus P_pos, acc-gap, parse, margin gates)
BLEND_S_B_RANGE = (0.20, 0.35)
