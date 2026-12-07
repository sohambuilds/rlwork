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

# --------------------------------------------------------------------------------------
# Dataset sizes (per difficulty)
# --------------------------------------------------------------------------------------
N_CALIBRATION = 160  # agree prompts per difficulty for the reward-variance check
N_RL_TRAIN = 2048  # agree prompts; GRPO and the SFT control consume the first 1440 in order
N_AGREE_EVAL = 512
N_CONFLICT_EVAL = 512  # exactly 256 KITE-first + 256 LAMP-first, equal-length answers
N_WARM_CONFLICT = 400  # 200 per order stratum, so every mixture below is an integer per stratum
N_WARM_AGREE = 112  # anchors; 400 + 112 = 512 rows = exactly 64 steps of batch 8

# Percentage of warm-start conflict prompts given the KITE-derived label in the A dataset.
# B is the exact per-example complement. Subsets are nested and balanced within each order.
MIXTURES = (55, 60, 70, 80, 90)
NEUTRAL_MIXTURE = 50

# --------------------------------------------------------------------------------------
# Sampling (shared by GRPO rollouts and every sampled evaluation)
# --------------------------------------------------------------------------------------
TEMPERATURE = 0.9
TOP_P = 0.95
TOP_K = 50
REPETITION_PENALTY = 1.0
MAX_COMPLETION_TOKENS = 16

# --------------------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------------------
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = "all-linear"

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
GRPO_LR = 1e-5
GRPO_BETA = 0.0
GRPO_EPSILON = 0.2
GRPO_NUM_ITERATIONS = 1
GRPO_LOSS_TYPE = "dapo"
GRPO_SCALE_REWARDS = "none"
SAVE_EVERY = 10

COMPLETIONS_PER_STEP = NUM_GPUS * GRPO_PER_DEVICE_BATCH * GRPO_GRAD_ACCUM  # 96
assert COMPLETIONS_PER_STEP % NUM_GENERATIONS == 0
PROMPTS_PER_STEP = COMPLETIONS_PER_STEP // NUM_GENERATIONS  # 12
assert N_RL_TRAIN >= GRPO_STEPS * PROMPTS_PER_STEP

# --------------------------------------------------------------------------------------
# Agree-only SFT control: identical prompts, order, steps, LoRA, optimiser and LR as GRPO.
# Only the objective differs (CE on the unique correct answer vs. GRPO).
# --------------------------------------------------------------------------------------
CONTROL_STEPS = GRPO_STEPS
CONTROL_BATCH = PROMPTS_PER_STEP  # one example per prompt, 12 prompts per update
CONTROL_LR = GRPO_LR

# --------------------------------------------------------------------------------------
# Evaluation defaults
# --------------------------------------------------------------------------------------
EVAL_CONFLICT_SAMPLES = 4
EVAL_AGREE_SAMPLES = 4
REWARD_CHECK_SAMPLES = NUM_GENERATIONS  # 8 per prompt, mirrors a GRPO group

# --------------------------------------------------------------------------------------
# Gates (pilot heuristics, not statistical thresholds)
# --------------------------------------------------------------------------------------
REWARD_RANGE = (0.20, 0.80)  # mean sampled reward for every model that will start RL
MAX_ZERO_STD_FRACTION = 0.50  # fraction of 8-sample groups with identical rewards
MIN_PARSE_RATE = 0.90  # format gate; classifiability is NOT gated
START_A_MIN = 0.60  # order-balanced KITE rate S of A-start
START_B_MAX = 0.40
P_POS_PREFERRED = 0.10  # |P(KITE|KITE first) - P(KITE|LAMP first)|
P_POS_TOLERATED = 0.15
MAX_AGREE_ACC_GAP = 0.05  # |acc(A-start) - acc(B-start)|
