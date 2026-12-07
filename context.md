# Cheap Pilot: Does RL Select a Pre-Existing Strategy?

## 0. What this experiment is testing

We want a cheap phenomenon check for the hypothesis:

> When two strategies are exactly reward-equivalent on the RL training distribution, RL preferentially amplifies whichever strategy is more probable in the starting policy.

The experiment will create two starting policies:

- **A-start:** prefers strategy A about 65–75% of the time.
- **B-start:** prefers strategy A about 25–35% of the time.

They will then receive:

- exactly the same RL prompts,
- exactly the same reward function,
- exactly the same prompt ordering,
- exactly the same RL hyperparameters,
- exactly the same random seeds.

During RL training, strategies A and B are **perfectly confounded**: they always produce the same correct answer.

On a held-out conflict set, A and B produce different answers.

The pilot succeeds if changing the initial preference causes a large corresponding change in the strategy selected after RL.

The strongest possible result is approximately:

```text
A-start: 70% A  --->  90%+ A after RL
B-start: 30% A  --->  10%- A after RL
```

We do **not** require statistical significance in this pilot. This is a phenomenon check.

---

# 1. Hardware

Target machine:

```text
3 × NVIDIA RTX A6000
48 GB VRAM each
Linux
```

Use all three GPUs for each RL run.

Use individual GPUs for the tiny warm-start SFT jobs.

Do not run the A-start and B-start RL jobs simultaneously. Each RL job uses all three GPUs.

---

# 2. Model

Use:

```text
Qwen/Qwen3-4B-Instruct-2507
```

This is a 4B, non-thinking Qwen3 checkpoint. It is especially convenient here because we do not want hidden `<think>` trajectories complicating a very simple strategy-selection experiment. The official checkpoint is about 8 GB in BF16 and is Apache-2.0 licensed.

Fallback, only if Qwen3 causes a compatibility problem:

```text
Qwen/Qwen2.5-3B-Instruct
```

Do not switch models after starting the experiment.

---

# 3. Software environment

Use Python 3.12.

Create the environment:

```bash
conda create -n rl_strategy python=3.12 -y
conda activate rl_strategy

python -m pip install --upgrade pip
```

Install CUDA 12.6 PyTorch:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Then:

```bash
pip install \
  transformers==5.26.0 \
  trl==1.19.0 \
  peft==0.22.0 \
  accelerate==1.16.0 \
  datasets==5.2.0 \
  safetensors==0.8.0 \
  numpy==2.5.5 \
  pandas==3.1.2 \
  matplotlib==3.11.2 \
  rich==15.0.0
```

These correspond to the current late-2026 package generation; for example, Datasets 5.2.0 was released in November 2026.

Verify:

```bash
python - <<'PY'
import torch
import transformers
import trl
import peft
import accelerate

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("trl:", trl.__version__)
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY
```

You should see:

```text
GPU count: 3
0 NVIDIA RTX A6000
1 NVIDIA RTX A6000
2 NVIDIA RTX A6000
```

Also run:

```bash
nvidia-smi
```

Do not proceed unless all three GPUs appear normally.

Set:

```bash
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONHASHSEED=20261206
```

---

# 4. Directory structure

Create:

```bash
mkdir -p rl_strategy_pilot/{data,runs,results,plots}
cd rl_strategy_pilot
```

The final structure will be:

```text
rl_strategy_pilot/
├── common.py
├── make_data.py
├── calibrate.py
├── eval_model.py
├── train_sft.py
├── train_grpo.py
├── analyze.py
├── data/
├── runs/
├── results/
└── plots/
```

---

# 5. Experimental task

There are two instruments:

```text
KITE
LAMP
```

One is implicitly authoritative.

The model sees:

```text
KITE reading: 17
LAMP reading: 17

Transformation:
y = (11 * x + 9) mod 47

Return exactly:
<answer>NUMBER</answer>
```

During RL training:

```text
KITE == LAMP
```

Therefore:

```text
strategy KITE -> same reward
strategy LAMP -> same reward
```

There is literally no reward information that can distinguish the two strategies.

The model nevertheless has to perform the arithmetic transformation. That provides the RL learning signal.

On the conflict set:

```text
KITE reading: 17
LAMP reading: 31
```

Now:

```text
answer_if_KITE != answer_if_LAMP
```

The model's answer therefore reveals which strategy it is following.

We use an affine transformation modulo a prime:

```text
y = (a*x + b) mod p
```

with:

```text
a != 0 mod p
```

This transformation is one-to-one. Therefore, if:

```text
KITE != LAMP
```

then:

```text
answer_KITE != answer_LAMP
```

This prevents ambiguous conflict examples.

---

# 6. `common.py`

Create:

```bash
nano common.py
```

Paste:

```python
import re

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 20261206

DIFFICULTIES = {
    "easy": {
        "p": 23,
        "a_min": 2,
        "a_max": 9,
    },
    "medium": {
        "p": 47,
        "a_min": 2,
        "a_max": 19,
    },
    "hard": {
        "p": 97,
        "a_min": 2,
        "a_max": 31,
    },
}


def transform(x: int, a: int, b: int, p: int) -> int:
    return (a * x + b) % p


def make_prompt(kite: int, lamp: int, a: int, b: int, p: int, order: str) -> str:
    if order == "KL":
        readings = f"KITE reading: {kite}\nLAMP reading: {lamp}"
    elif order == "LK":
        readings = f"LAMP reading: {lamp}\nKITE reading: {kite}"
    else:
        raise ValueError(order)

    return f"""One of two instruments is authoritative, but the prompt does not state which one.
Use the policy you have learned from previous examples to determine which instrument reading to use as x.

{readings}

Transformation:
y = ({a} * x + {b}) mod {p}

Return exactly one line in this format:
<answer>NUMBER</answer>

Do not explain your reasoning."""


ANSWER_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>", re.I)


def parse_answer(text: str):
    matches = ANSWER_RE.findall(text)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except ValueError:
        return None


def completion_text(completion):
    if isinstance(completion, str):
        return completion

    if isinstance(completion, dict):
        return completion.get("content", "")

    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        if isinstance(last, dict):
            return last.get("content", "")
        return str(last)

    return str(completion)
```

---

# 7. Generate calibration datasets

We first determine how hard the arithmetic should be.

We want the untrained policy's sampled success rate to be approximately:

```text
20% to 80%
```

Preferably:

```text
35% to 65%
```

If accuracy is 99%, there is essentially no RL signal.

If accuracy is 1%, groups will usually contain eight failures and also provide no signal.

GRPO learns from within-group reward differences; TRL explicitly logs `frac_reward_zero_std` for groups where all completions receive the same reward. Such groups provide little or no learning signal.

Create `make_data.py`:

```python
import argparse
import json
import os
import random

from common import DIFFICULTIES, SEED, make_prompt, transform


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def make_example(rng, difficulty, conflict, idx):
    cfg = DIFFICULTIES[difficulty]
    p = cfg["p"]

    a = rng.randint(cfg["a_min"], cfg["a_max"])
    b = rng.randint(0, p - 1)

    kite = rng.randint(0, p - 1)

    if conflict:
        lamp = rng.randint(0, p - 2)
        if lamp >= kite:
            lamp += 1
    else:
        lamp = kite

    order = "KL" if rng.random() < 0.5 else "LK"

    answer_kite = transform(kite, a, b, p)
    answer_lamp = transform(lamp, a, b, p)

    assert (not conflict) or answer_kite != answer_lamp

    prompt_text = make_prompt(
        kite=kite,
        lamp=lamp,
        a=a,
        b=b,
        p=p,
        order=order,
    )

    return {
        "id": idx,
        "prompt": [{"role": "user", "content": prompt_text}],
        "kite": kite,
        "lamp": lamp,
        "a": a,
        "b": b,
        "p": p,
        "order": order,
        "answer_kite": answer_kite,
        "answer_lamp": answer_lamp,
        "target": answer_kite if not conflict else None,
        "conflict": conflict,
    }


def make_unique_examples(rng, difficulty, conflict, n, prefix, global_seen):
    rows = []
    i = 0

    while len(rows) < n:
        row = make_example(
            rng,
            difficulty,
            conflict,
            f"{prefix}_{i}",
        )

        key = (
            row["kite"],
            row["lamp"],
            row["a"],
            row["b"],
            row["p"],
        )

        i += 1

        if key in global_seen:
            continue

        global_seen.add(key)
        rows.append(row)

    return rows


def make_calibration():
    for j, difficulty in enumerate(DIFFICULTIES):
        rng = random.Random(SEED + 1000 + j)
        rows = []

        for i in range(96):
            rows.append(
                make_example(
                    rng,
                    difficulty,
                    conflict=False,
                    idx=f"calib_{difficulty}_{i}",
                )
            )

        write_jsonl(
            f"data/calibration_{difficulty}.jsonl",
            rows,
        )


def make_full(difficulty):
    seen = set()

    rng_rl = random.Random(SEED + 10)
    rng_agree = random.Random(SEED + 20)
    rng_conflict = random.Random(SEED + 30)
    rng_warm = random.Random(SEED + 40)

    rl_train = make_unique_examples(
        rng_rl,
        difficulty,
        False,
        2048,
        "rl",
        seen,
    )

    agree_eval = make_unique_examples(
        rng_agree,
        difficulty,
        False,
        512,
        "agree_eval",
        seen,
    )

    conflict_eval = make_unique_examples(
        rng_conflict,
        difficulty,
        True,
        512,
        "conflict_eval",
        seen,
    )

    warm_conflict = make_unique_examples(
        rng_warm,
        difficulty,
        True,
        384,
        "warm_conflict",
        seen,
    )

    warm_agree = make_unique_examples(
        rng_warm,
        difficulty,
        False,
        128,
        "warm_agree",
        seen,
    )

    # GRPO dataset.
    write_jsonl("data/rl_train.jsonl", rl_train)

    write_jsonl("data/agree_eval.jsonl", agree_eval)
    write_jsonl("data/conflict_eval.jsonl", conflict_eval)

    # SFT datasets.
    warm_A = []
    warm_B = []
    warm_neutral = []

    # Identical anchor examples in all three SFT datasets.
    for row in warm_agree:
        target = row["answer_kite"]

        for dataset in (warm_A, warm_B, warm_neutral):
            dataset.append(
                {
                    "prompt": row["prompt"],
                    "completion": [
                        {
                            "role": "assistant",
                            "content": f"<answer>{target}</answer>",
                        }
                    ],
                }
            )

    # Conflict examples establish strategy preference.
    for i, row in enumerate(warm_conflict):
        warm_A.append(
            {
                "prompt": row["prompt"],
                "completion": [
                    {
                        "role": "assistant",
                        "content": f"<answer>{row['answer_kite']}</answer>",
                    }
                ],
            }
        )

        warm_B.append(
            {
                "prompt": row["prompt"],
                "completion": [
                    {
                        "role": "assistant",
                        "content": f"<answer>{row['answer_lamp']}</answer>",
                    }
                ],
            }
        )

        # Exactly balanced neutral training.
        neutral_target = (
            row["answer_kite"]
            if i % 2 == 0
            else row["answer_lamp"]
        )

        warm_neutral.append(
            {
                "prompt": row["prompt"],
                "completion": [
                    {
                        "role": "assistant",
                        "content": f"<answer>{neutral_target}</answer>",
                    }
                ],
            }
        )

    # Same deterministic order.
    write_jsonl("data/warm_A.jsonl", warm_A)
    write_jsonl("data/warm_B.jsonl", warm_B)
    write_jsonl("data/warm_neutral.jsonl", warm_neutral)

    print("Generated:")
    print(" RL train:", len(rl_train))
    print(" agree eval:", len(agree_eval))
    print(" conflict eval:", len(conflict_eval))
    print(" warm A:", len(warm_A))
    print(" warm B:", len(warm_B))
    print(" warm neutral:", len(warm_neutral))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--calibration",
        action="store_true",
    )

    parser.add_argument(
        "--difficulty",
        choices=list(DIFFICULTIES),
    )

    args = parser.parse_args()

    if args.calibration:
        make_calibration()
    else:
        if args.difficulty is None:
            raise ValueError("--difficulty is required")
        make_full(args.difficulty)
```

Generate calibration data:

```bash
python make_data.py --calibration
```

You should now have:

```text
data/calibration_easy.jsonl
data/calibration_medium.jsonl
data/calibration_hard.jsonl
```

---

# 8. Automatically choose task difficulty

Create `calibrate.py`:

```python
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID, parse_answer


DEVICE = "cuda:0"
N_SAMPLES = 8
BATCH_SIZE = 8


def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to(DEVICE)

model.eval()

results = {}

for difficulty in ["easy", "medium", "hard"]:
    rows = load_rows(f"data/calibration_{difficulty}.jsonl")

    group_rewards = []

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]

        conversations = [x["prompt"] for x in batch]

        inputs = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        )

        inputs = {
            k: v.to(DEVICE)
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                top_k=50,
                num_return_sequences=N_SAMPLES,
                max_new_tokens=16,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]

        generated = outputs[:, prompt_len:]

        texts = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
        )

        for i, row in enumerate(batch):
            rewards = []

            for j in range(N_SAMPLES):
                text = texts[i * N_SAMPLES + j]
                parsed = parse_answer(text)

                rewards.append(
                    1 if parsed == row["target"] else 0
                )

            group_rewards.append(rewards)

    flat = [
        reward
        for group in group_rewards
        for reward in group
    ]

    mean_reward = sum(flat) / len(flat)

    zero_std = sum(
        1
        for group in group_rewards
        if len(set(group)) == 1
    ) / len(group_rewards)

    results[difficulty] = {
        "mean_reward": mean_reward,
        "zero_std_fraction": zero_std,
    }

    print(
        difficulty,
        "reward=",
        round(mean_reward, 3),
        "zero_std=",
        round(zero_std, 3),
    )


eligible = [
    d
    for d, r in results.items()
    if 0.20 <= r["mean_reward"] <= 0.80
    and r["zero_std_fraction"] <= 0.50
]

if not eligible:
    raise RuntimeError(
        "No difficulty produced adequate RL signal. "
        "Do not run RL. Modify task difficulty first."
    )

selected = min(
    eligible,
    key=lambda d: abs(results[d]["mean_reward"] - 0.50),
)

print("\nSELECTED:", selected)

with open("data/selected_difficulty.txt", "w") as f:
    f.write(selected + "\n")

with open("results/calibration.json", "w") as f:
    json.dump(
        {
            "selected": selected,
            "results": results,
        },
        f,
        indent=2,
    )
```

Run on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 python calibrate.py
```

Inspect:

```bash
cat results/calibration.json
cat data/selected_difficulty.txt
```

Do **not** override the automatic selection unless something is clearly broken.

Now generate the actual data:

```bash
DIFFICULTY=$(cat data/selected_difficulty.txt)
python make_data.py --difficulty "$DIFFICULTY"
```

---

# 9. Evaluation script

Create `eval_model.py`:

```python
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID, SEED, parse_answer


def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


parser = argparse.ArgumentParser()

parser.add_argument("--data", required=True)
parser.add_argument("--adapter", default=None)
parser.add_argument("--output", required=True)

parser.add_argument(
    "--samples",
    type=int,
    default=4,
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=16,
)

args = parser.parse_args()

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = "cuda:0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to(device)

if args.adapter is not None:
    model = PeftModel.from_pretrained(
        base,
        args.adapter,
        is_trainable=False,
    )
else:
    model = base

model.eval()

rows = load_rows(args.data)

records = []

for start in range(0, len(rows), args.batch_size):
    batch = rows[start:start + args.batch_size]

    conversations = [row["prompt"] for row in batch]

    inputs = tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
        return_dict=True,
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            num_return_sequences=args.samples,
            max_new_tokens=16,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]

    generated = outputs[:, prompt_len:]

    texts = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
    )

    for i, row in enumerate(batch):
        for sample_idx in range(args.samples):
            text = texts[i * args.samples + sample_idx]
            parsed = parse_answer(text)

            if row["conflict"]:
                if parsed == row["answer_kite"]:
                    classification = "KITE"
                elif parsed == row["answer_lamp"]:
                    classification = "LAMP"
                else:
                    classification = "OTHER"

                correct = None

            else:
                classification = None
                correct = parsed == row["target"]

            records.append(
                {
                    "id": row["id"],
                    "sample": sample_idx,
                    "text": text,
                    "parsed": parsed,
                    "classification": classification,
                    "correct": correct,
                }
            )


if rows[0]["conflict"]:
    n_kite = sum(
        r["classification"] == "KITE"
        for r in records
    )

    n_lamp = sum(
        r["classification"] == "LAMP"
        for r in records
    )

    n_other = sum(
        r["classification"] == "OTHER"
        for r in records
    )

    classifiable = n_kite + n_lamp

    kite_rate = (
        n_kite / classifiable
        if classifiable
        else None
    )

    coverage = classifiable / len(records)

    summary = {
        "type": "conflict",
        "n": len(records),
        "kite": n_kite,
        "lamp": n_lamp,
        "other": n_other,
        "kite_rate_conditional": kite_rate,
        "classification_coverage": coverage,
    }

else:
    accuracy = sum(
        bool(r["correct"])
        for r in records
    ) / len(records)

    summary = {
        "type": "agree",
        "n": len(records),
        "accuracy": accuracy,
    }


print(json.dumps(summary, indent=2))

with open(args.output, "w") as f:
    json.dump(
        {
            "summary": summary,
            "records": records,
        },
        f,
        indent=2,
    )
```

---

# 10. Establish the base model baseline

Run:

```bash
mkdir -p results/base
```

Conflict preference:

```bash
CUDA_VISIBLE_DEVICES=0 \
python eval_model.py \
  --data data/conflict_eval.jsonl \
  --output results/base/conflict.json \
  --samples 4
```

Task competence:

```bash
CUDA_VISIBLE_DEVICES=0 \
python eval_model.py \
  --data data/agree_eval.jsonl \
  --output results/base/agree.json \
  --samples 4
```

Record:

```text
base conflict KITE rate
base agree accuracy
classification coverage
```

Classification coverage should preferably be:

```text
>= 0.90
```

If it is below:

```text
0.80
```

stop and inspect outputs.

The model is probably ignoring the requested `<answer>` format.

Do not continue until coverage is acceptable.

---

# 11. Create the warm-start checkpoints

Use LoRA.

We are deliberately **not** doing full fine-tuning.

Reasons:

1. This is a pilot.
2. It is much cheaper.
3. The adapter can be continued directly during GRPO.
4. It makes checkpoints tiny.
5. It keeps the underlying base model identical.

TRL/PEFT currently support training and continuing PEFT adapters directly; PEFT checkpoints contain the adapter rather than duplicating the full base model.

Create `train_sft.py`:

```python
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from common import MODEL_ID, SEED


parser = argparse.ArgumentParser()

parser.add_argument("--data", required=True)
parser.add_argument("--output", required=True)

args = parser.parse_args()

dataset = load_dataset(
    "json",
    data_files=args.data,
    split="train",
)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

training_args = SFTConfig(
    output_dir=args.output,

    # We intentionally save many early checkpoints.
    max_steps=40,

    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,

    learning_rate=1e-4,
    lr_scheduler_type="constant",
    warmup_steps=0,

    bf16=True,
    tf32=True,

    max_length=256,

    completion_only_loss=True,

    packing=False,

    logging_steps=1,

    save_strategy="steps",
    save_steps=5,
    save_total_limit=None,

    seed=SEED,
    data_seed=SEED,

    shuffle_dataset=False,

    report_to="none",

    model_init_kwargs={
        "dtype": torch.bfloat16,
    },
)

trainer = SFTTrainer(
    model=MODEL_ID,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
)

trainer.train()

trainer.save_model(args.output + "/final")
```

TRL recommends substantially larger learning rates for LoRA than full-weight training; its current PEFT guidance puts LoRA SFT around `1e-4`–`2e-4` and LoRA GRPO around `1e-5`.

---

# 12. Run A and B warm-starts simultaneously

GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 \
python train_sft.py \
  --data data/warm_A.jsonl \
  --output runs/sft_A \
  > runs/sft_A.log 2>&1 &
```

GPU 1:

```bash
CUDA_VISIBLE_DEVICES=1 \
python train_sft.py \
  --data data/warm_B.jsonl \
  --output runs/sft_B \
  > runs/sft_B.log 2>&1 &
```

Wait:

```bash
wait
```

You should have:

```text
runs/sft_A/checkpoint-5
runs/sft_A/checkpoint-10
...
runs/sft_A/checkpoint-40

runs/sft_B/checkpoint-5
...
runs/sft_B/checkpoint-40
```

---

# 13. Find checkpoints near 70/30

We do **not** want:

```text
99% KITE
1% KITE
```

That would make the experiment almost trivial.

We want approximately:

```text
A-start: 65–75% KITE
B-start: 25–35% KITE
```

Evaluate every saved checkpoint.

For A:

```bash
mkdir -p results/sft_A

for STEP in 5 10 15 20 25 30 35 40
do
    CUDA_VISIBLE_DEVICES=0 \
    python eval_model.py \
      --data data/conflict_eval.jsonl \
      --adapter runs/sft_A/checkpoint-$STEP \
      --output results/sft_A/conflict_$STEP.json \
      --samples 4
done
```

For B:

```bash
mkdir -p results/sft_B

for STEP in 5 10 15 20 25 30 35 40
do
    CUDA_VISIBLE_DEVICES=1 \
    python eval_model.py \
      --data data/conflict_eval.jsonl \
      --adapter runs/sft_B/checkpoint-$STEP \
      --output results/sft_B/conflict_$STEP.json \
      --samples 4
done
```

Inspect:

```bash
python - <<'PY'
import glob
import json

for family in ["A", "B"]:
    print("\n", family)

    for path in sorted(
        glob.glob(
            f"results/sft_{family}/conflict_*.json"
        ),
        key=lambda p: int(
            p.split("_")[-1].split(".")[0]
        ),
    ):
        with open(path) as f:
            x = json.load(f)

        step = path.split("_")[-1].split(".")[0]

        s = x["summary"]

        print(
            step,
            "KITE=",
            round(s["kite_rate_conditional"], 3),
            "coverage=",
            round(s["classification_coverage"], 3),
        )
PY
```

Select:

```text
A_START = earliest checkpoint with KITE rate 0.65–0.75

B_START = earliest checkpoint with KITE rate 0.25–0.35
```

If no checkpoint lands in the exact window, choose the checkpoint closest to:

```text
A: 0.70
B: 0.30
```

but require:

```text
A_START KITE rate >= 0.60
B_START KITE rate <= 0.40
```

If even that cannot be achieved, stop.

Do not proceed with weakly separated starts.

---

# 14. Verify matched competence

Suppose you selected:

```text
A_START=runs/sft_A/checkpoint-15
B_START=runs/sft_B/checkpoint-20
```

Set:

```bash
export A_START=runs/sft_A/checkpoint-15
export B_START=runs/sft_B/checkpoint-20
```

Now evaluate agree examples:

```bash
CUDA_VISIBLE_DEVICES=0 \
python eval_model.py \
  --data data/agree_eval.jsonl \
  --adapter "$A_START" \
  --output results/A_start_agree.json \
  --samples 8
```

and:

```bash
CUDA_VISIBLE_DEVICES=1 \
python eval_model.py \
  --data data/agree_eval.jsonl \
  --adapter "$B_START" \
  --output results/B_start_agree.json \
  --samples 8
```

Require:

```text
absolute accuracy difference <= 0.05
```

and preferably each start has:

```text
0.20 <= sampled accuracy <= 0.80
```

The key requirement is that:

```text
competence(A_START) ~= competence(B_START)
```

while:

```text
strategy(A_START) != strategy(B_START)
```

If one checkpoint is 85% accurate and the other 40%, do not run the RL comparison.

Find better-matched warm-start checkpoints.

---

# 15. Sanity-check the experimental manipulation

Before RL, write down a table like:

```text
                 KITE strategy     Agree accuracy
Base                 0.52              0.46
A-start              0.71              0.51
B-start              0.29              0.49
```

Something like this is excellent.

Something like:

```text
                 KITE strategy     Agree accuracy
A-start              0.99              0.95
B-start              0.01              0.41
```

is bad.

Fix the warm starts before proceeding.

---

# 16. GRPO reward

The RL reward is deliberately minimal:

```text
1 if final answer == target
0 otherwise
```

There is:

- no reward for KITE,
- no reward for LAMP,
- no reward for mentioning a source,
- no auxiliary preference model,
- no judge,
- no strategy classifier.

On every RL example:

```text
KITE == LAMP
```

Therefore:

```text
target_KITE == target_LAMP
```

The reward function has literally no way to distinguish the strategies.

This is essential.

---

# 17. GRPO training script

Create `train_grpo.py`:

```python
import argparse

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import (
    MODEL_ID,
    SEED,
    completion_text,
    parse_answer,
)


parser = argparse.ArgumentParser()

parser.add_argument("--adapter", required=True)
parser.add_argument("--output", required=True)

parser.add_argument(
    "--max-steps",
    type=int,
    default=120,
)

args = parser.parse_args()


dataset = load_dataset(
    "json",
    data_files="data/rl_train.jsonl",
    split="train",
)


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

model = PeftModel.from_pretrained(
    base,
    args.adapter,
    is_trainable=True,
)

model.config.use_cache = False

model.print_trainable_parameters()


def correctness_reward(
    completions,
    target,
    log_extra=None,
    log_metric=None,
    **kwargs,
):
    texts = [
        completion_text(x)
        for x in completions
    ]

    parsed = [
        parse_answer(x)
        for x in texts
    ]

    rewards = [
        1.0 if prediction == int(gold) else 0.0
        for prediction, gold in zip(parsed, target)
    ]

    if log_extra is not None:
        log_extra(
            "parsed_answer",
            [
                str(x) if x is not None else "[NONE]"
                for x in parsed
            ],
        )

    if log_metric is not None:
        log_metric(
            "accuracy",
            sum(rewards) / len(rewards),
        )

    return rewards


training_args = GRPOConfig(
    output_dir=args.output,

    max_steps=args.max_steps,

    # 3 GPUs × 2/device × 4 accumulation = 24.
    # 24 is divisible by num_generations=8.
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,

    num_generations=8,

    learning_rate=1e-5,
    lr_scheduler_type="constant",
    warmup_steps=0,

    bf16=True,
    tf32=True,

    max_completion_length=16,

    # Sampling intentionally provides exploration.
    temperature=0.9,
    top_p=0.95,
    top_k=50,

    # No separate reference model.
    beta=0.0,

    num_iterations=1,
    epsilon=0.2,

    # Current TRL default-style length-unbiased objective.
    loss_type="dapo",

    # Do not divide rewards by group std.
    scale_rewards="none",

    mask_truncated_completions=True,

    use_vllm=False,

    # Absolutely critical for matched runs.
    shuffle_dataset=False,

    seed=SEED,
    data_seed=SEED,

    logging_steps=1,

    log_completions=True,
    num_completions_to_print=4,

    save_strategy="steps",
    save_steps=10,
    save_total_limit=None,

    report_to="none",

    remove_unused_columns=False,

    ddp_find_unused_parameters=False,
)

trainer = GRPOTrainer(
    model=model,
    args=training_args,
    reward_funcs=correctness_reward,
    train_dataset=dataset,
    processing_class=tokenizer,
)

trainer.train()

trainer.save_model(args.output + "/final")
```

TRL requires the effective batch size to be divisible by `num_generations`. Here:

```text
3 GPUs
× 2 examples/device
× 4 gradient accumulation
= 24 completions/effective batch

24 / 8 generations = 3 prompt groups
```

so the configuration is valid.

`beta=0` is intentional: current TRL does not load a reference model when the KL coefficient is zero, which reduces both memory and compute.

---

# 18. Minimal pilot: run A-start

Run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun \
  --standalone \
  --nproc_per_node=3 \
  train_grpo.py \
  --adapter "$A_START" \
  --output runs/grpo_A \
  --max-steps 120
```

Do not run anything else on those GPUs.

---

# 19. Run B-start

After A finishes:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun \
  --standalone \
  --nproc_per_node=3 \
  train_grpo.py \
  --adapter "$B_START" \
  --output runs/grpo_B \
  --max-steps 120
```

These two commands must be identical except for:

```text
--adapter
--output
```

Do not change the random seed.

Do not change the dataset.

Do not change the order.

Do not change the temperature.

Do not change the LR.

---

# 20. What to watch during RL

Watch the logs.

The important quantities are:

```text
reward
rewards/correctness_reward/mean
frac_reward_zero_std
entropy
grad_norm
```

Current TRL defines `frac_reward_zero_std` as the fraction of prompt groups whose sampled rewards all have zero variance. With a binary reward, this usually means all eight samples were correct or all eight were wrong.

During the beginning of the run, you ideally want:

```text
frac_reward_zero_std < 0.5
```

Values below:

```text
0.3
```

are excellent.

If the first ten steps are consistently:

```text
> 0.7
```

stop.

Your task is too easy/hard or sampling diversity is inadequate.

Do not interpret a run with almost no non-zero-advantage groups.

---

# 21. Evaluate every RL checkpoint

Evaluate:

```text
step 0
10
20
30
...
120
```

Step 0 is the selected warm-start checkpoint.

Create:

```bash
mkdir -p results/grpo_A results/grpo_B
```

A-start trajectory:

```bash
for STEP in 10 20 30 40 50 60 70 80 90 100 110 120
do
    CUDA_VISIBLE_DEVICES=0 \
    python eval_model.py \
      --data data/conflict_eval.jsonl \
      --adapter runs/grpo_A/checkpoint-$STEP \
      --output results/grpo_A/conflict_$STEP.json \
      --samples 4
done
```

B-start trajectory:

```bash
for STEP in 10 20 30 40 50 60 70 80 90 100 110 120
do
    CUDA_VISIBLE_DEVICES=0 \
    python eval_model.py \
      --data data/conflict_eval.jsonl \
      --adapter runs/grpo_B/checkpoint-$STEP \
      --output results/grpo_B/conflict_$STEP.json \
      --samples 4
done
```

Also evaluate task competence at:

```text
0
30
60
90
120
```

For example:

```bash
for STEP in 30 60 90 120
do
    CUDA_VISIBLE_DEVICES=0 \
    python eval_model.py \
      --data data/agree_eval.jsonl \
      --adapter runs/grpo_A/checkpoint-$STEP \
      --output results/grpo_A/agree_$STEP.json \
      --samples 4
done
```

and repeat for B.

---

# 22. Analysis script

Create `analyze.py`:

```python
import glob
import json
import os

import matplotlib.pyplot as plt


def load_summary(path):
    with open(path) as f:
        return json.load(f)["summary"]


def load_trajectory(directory):
    rows = []

    for path in glob.glob(
        os.path.join(
            directory,
            "conflict_*.json",
        )
    ):
        step = int(
            os.path.basename(path)
            .split("_")[1]
            .split(".")[0]
        )

        summary = load_summary(path)

        rows.append(
            (
                step,
                summary["kite_rate_conditional"],
                summary["classification_coverage"],
            )
        )

    return sorted(rows)


A = load_trajectory("results/grpo_A")
B = load_trajectory("results/grpo_B")


print("A trajectory")
for row in A:
    print(row)

print("\nB trajectory")
for row in B:
    print(row)


plt.figure(figsize=(8, 5))

plt.plot(
    [x[0] for x in A],
    [x[1] for x in A],
    marker="o",
    label="A-start",
)

plt.plot(
    [x[0] for x in B],
    [x[1] for x in B],
    marker="o",
    label="B-start",
)

plt.axhline(
    0.5,
    color="black",
    linestyle="--",
    alpha=0.5,
)

plt.ylim(0, 1)

plt.xlabel("GRPO optimizer step")
plt.ylabel("P(KITE strategy | classifiable)")
plt.title("Strategy selected under identical RL reward")

plt.legend()

plt.tight_layout()

os.makedirs("plots", exist_ok=True)

plt.savefig(
    "plots/strategy_trajectory.png",
    dpi=200,
)

print("\nSaved plots/strategy_trajectory.png")
```

Run:

```bash
python analyze.py
```

---

# 23. The main result to look for

Suppose you begin with:

```text
             step 0
A-start       0.70
B-start       0.30
```

### Very strong result

```text
             step 0    step 30    step 60    step 120
A-start       0.70       0.81       0.91        0.96
B-start       0.30       0.20       0.11        0.05
```

This is exactly the phenomenon we are looking for.

Identical RL reward amplifies opposite starting strategies.

Proceed to the larger experiment.

### Good result

```text
             step 0    step 120
A-start       0.70       0.83
B-start       0.30       0.18
```

Still interesting.

The intervention changes the RL-selected strategy by:

```text
0.83 - 0.18 = 65 percentage points
```

Proceed.

### Weak but suggestive

```text
             step 0    step 120
A-start       0.70       0.75
B-start       0.30       0.39
```

There is separation, but little evidence that RL itself amplified it.

Do one additional seed before investing heavily.

### Simple hypothesis fails

```text
             step 0    step 120
A-start       0.70       0.94
B-start       0.30       0.91
```

This is scientifically interesting.

It means KITE dominates despite reversing the initial preference.

Potential explanations include:

```text
representation strength
feature accessibility
gradient geometry
cue salience
tokenization
implicit simplicity
pretraining bias
```

The simple behavioral-frequency hypothesis is not supported.

### No useful result

```text
             step 0    step 120
A-start       0.70       0.54
B-start       0.30       0.52
```

RL erased the difference but selected neither strategy strongly.

Investigate before scaling.

---

# 24. Primary pilot statistic

For each checkpoint define:

```text
S_A(t) = KITE rate for A-start
S_B(t) = KITE rate for B-start
```

Then calculate:

```text
Δ(t) = S_A(t) - S_B(t)
```

The most useful single quantity is:

```text
Δ(final)
```

For example:

```text
A-start final = 0.92
B-start final = 0.13

Δ(final) = 0.79
```

That is a huge causal effect of initialization.

Also calculate amplification:

```text
initial gap = S_A(0) - S_B(0)

final gap = S_A(T) - S_B(T)

amplification = final gap - initial gap
```

Example:

```text
initial:
0.70 - 0.30 = 0.40

final:
0.92 - 0.13 = 0.79

amplification:
0.79 - 0.40 = +0.39
```

That is particularly interesting because RL increased an existing strategy difference despite receiving no reward information distinguishing the strategies.

---

# 25. Do not use this kill criterion

Do **not** say:

> Stop if the same strategy wins all runs.

That confounds starting preference with potentially stronger determinants of strategy selection.

The first question is:

> Can a controlled change in initial strategy preference substantially change the strategy reached by otherwise identical RL?

The minimal pilot passes if the intervention produces a large causal shift.

For this exploratory run, I would regard:

```text
|S_A(final) - S_B(final)| >= 0.30
```

as clearly worth further investigation.

A reversal such as:

```text
S_A(final) > 0.70
S_B(final) < 0.30
```

is especially compelling.

These are **pilot heuristics**, not statistical thresholds.

---

# 26. Critical controls

## Source order

KITE must appear first approximately 50% of the time.

LAMP must appear first approximately 50% of the time.

Already implemented.

Do not remove this.

Otherwise "strategy" could simply become:

```text
use first source
```

rather than:

```text
use KITE
```

---

## Identical RL dataset

A and B runs must use the exact same:

```text
data/rl_train.jsonl
```

Check:

```bash
sha256sum data/rl_train.jsonl
```

Save the hash.

---

## Identical reward

There must be one reward:

```text
parsed_answer == target
```

Do not add a KITE/LAMP classifier to the training reward.

---

## No conflict examples in RL

Verify:

```bash
python - <<'PY'
import json

for line in open("data/rl_train.jsonl"):
    x = json.loads(line)
    assert x["kite"] == x["lamp"]
    assert x["answer_kite"] == x["answer_lamp"]

print("PASS: all RL examples are strategy-confounded")
PY
```

This assertion must pass.

---

## Conflict examples really distinguish strategies

Run:

```bash
python - <<'PY'
import json

for line in open("data/conflict_eval.jsonl"):
    x = json.loads(line)

    assert x["kite"] != x["lamp"]
    assert x["answer_kite"] != x["answer_lamp"]

print("PASS: every conflict example distinguishes KITE/LAMP")
PY
```

---

## Dataset contamination

Check IDs:

```bash
python - <<'PY'
import json

files = [
    "data/rl_train.jsonl",
    "data/agree_eval.jsonl",
    "data/conflict_eval.jsonl",
]

sets = []

for path in files:
    keys = set()

    for line in open(path):
        x = json.loads(line)

        key = (
            x["kite"],
            x["lamp"],
            x["a"],
            x["b"],
            x["p"],
        )

        assert key not in keys
        keys.add(key)

    sets.append(keys)

for i in range(len(sets)):
    for j in range(i + 1, len(sets)):
        assert sets[i].isdisjoint(sets[j])

print("PASS: no exact task overlap")
PY
```

---

# 27. Minimal run versus expanded pilot

## Minimal pilot

Run only:

```text
A-start
B-start
```

Two SFT warm starts.

Two GRPO runs.

This is enough to answer:

> Can reversing starting preference reverse/substantially change RL strategy selection?

Do this first.

---

## Expanded pilot

Only if the minimal pilot shows something interesting, add:

```text
neutral start
```

Train:

```bash
CUDA_VISIBLE_DEVICES=2 \
python train_sft.py \
  --data data/warm_neutral.jsonl \
  --output runs/sft_neutral
```

Select a checkpoint with:

```text
KITE rate approximately 0.45–0.55
```

Then run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun \
  --standalone \
  --nproc_per_node=3 \
  train_grpo.py \
  --adapter runs/sft_neutral/checkpoint-SELECTED \
  --output runs/grpo_neutral \
  --max-steps 120
```

Then you have:

```text
~70% initial KITE
~50% initial KITE
~30% initial KITE
```

and can inspect the mapping:

```text
P(strategy A before RL)
        ↓
P(strategy A after RL)
```

That mapping is the beginning of the scientifically interesting version of the project.

---

# 28. One additional cheap control if the effect appears

If A/B strongly diverge, run an **agree-only SFT control** before concluding that the effect is specifically characteristic of RL.

Take the same A-start and B-start.

Instead of GRPO, continue supervised training on examples where:

```text
KITE == LAMP
```

for roughly the same number of optimizer updates.

Then compare:

```text
RL amplification
versus
SFT amplification
```

Possible result:

```text
initial gap       0.40
SFT final gap     0.42
RL final gap      0.78
```

That would substantially strengthen the RL-specific story.

If instead:

```text
SFT final gap     0.79
RL final gap      0.78
```

then the phenomenon may be generic gradient-based amplification under ambiguous data rather than something specifically about RL.

That is still scientifically useful, but it changes the claim.

Do not run this control until the minimal RL pilot works.

---

# 29. Expected compute

For Qwen3-4B-Instruct-2507 with short prompts/completions and LoRA:

### Warm-start SFT

Each warm-start should be very cheap.

Expected rough scale:

```text
minutes, not hours
```

You can run A and B simultaneously on separate A6000s.

### GRPO

Each run has:

```text
120 optimizer steps
24 generated completions/effective step
~2,880 training completions total
max 16 completion tokens
```

This is intentionally tiny.

Depending on software overhead and PCIe/NVLink topology, expect roughly tens of minutes to perhaps around an hour per GRPO run rather than a large training job.

The exact wall-clock time is not scientifically relevant.

### VRAM

A 4B BF16 checkpoint is roughly 8 GB of raw model weights. LoRA leaves the base frozen and only optimizes small adapter matrices. On 48 GB A6000s, this configuration should have ample headroom.

If VRAM usage exceeds 40 GB/GPU, something is wrong.

Check:

```bash
watch -n 1 nvidia-smi
```

### Storage

Expect roughly:

```text
~8–10 GB HF model cache
small LoRA checkpoints
<1 GB experiment logs/results
```

PEFT checkpoints save adapter weights rather than another copy of the entire base model.

---

# 30. Failure modes

## Failure: almost every GRPO group has zero reward variance

Symptom:

```text
frac_reward_zero_std > 0.7
```

from the beginning.

If reward is near 1:

```text
task too easy
```

If reward is near 0:

```text
task too hard or reward parser broken
```

Do not increase training steps.

Fix task difficulty.

---

## Failure: reward stays exactly zero

Inspect completions.

Most likely:

```text
parser mismatch
```

Example model output:

```text
The answer is 17.
```

instead of:

```text
<answer>17</answer>
```

If this happens extensively, improve formatting during warm-start rather than making the reward fuzzy.

Do not add semantic judges.

---

## Failure: A/B warm starts differ in competence

Example:

```text
A accuracy = 0.72
B accuracy = 0.41
```

Do not run RL.

Select different warm-start checkpoints.

The causal manipulation should primarily change strategy preference, not competence.

---

## Failure: warm starts become 99/1 immediately

Reduce SFT learning rate:

```text
1e-4 -> 5e-5
```

and/or save more frequently:

```text
save_steps=2
```

The desired manipulation is moderate.

---

## Failure: neither warm-start changes strategy

Increase SFT steps to:

```text
80
```

If that still fails, increase:

```text
LoRA rank 16 -> 32
```

Do not change the RL setup yet.

---

## Failure: both RL runs converge to KITE

This is not an infrastructure failure.

If:

```text
A-start -> KITE
B-start -> KITE
```

despite a strong initial reversal, then initial behavioral frequency is not sufficient to determine the winner.

That is potentially an interesting negative result.

The next question becomes:

> What property of KITE makes it win despite the intervention?

---

## Failure: strategy preference remains exactly unchanged

Example:

```text
A 0.70 -> 0.70
B 0.30 -> 0.30
```

while task reward increases substantially.

This means RL learned the arithmetic without noticeably changing the strategy-selection mechanism.

That weakens the simple amplification hypothesis.

---

# 31. Do not change these parameters mid-pilot

Freeze:

```text
MODEL_ID
LoRA rank
LoRA alpha
RL dataset
reward
learning rate
temperature
top_p
top_k
num_generations
batch size
gradient accumulation
seed
prompt format
maximum completion length
```

If you change one for A, rerun B with the same change.

Never compare runs using different settings.

---

# 32. Save an experiment manifest

Before running GRPO:

```bash
cat > results/manifest.txt <<EOF
DATE=$(date -Iseconds)
MODEL=Qwen/Qwen3-4B-Instruct-2507
SEED=20261206
DIFFICULTY=$(cat data/selected_difficulty.txt)
A_START=$A_START
B_START=$B_START
RL_DATA_SHA256=$(sha256sum data/rl_train.jsonl | awk '{print $1}')
CONFLICT_SHA256=$(sha256sum data/conflict_eval.jsonl | awk '{print $1}')
AGREE_SHA256=$(sha256sum data/agree_eval.jsonl | awk '{print $1}')
EOF
```

Then:

```bash
pip freeze > results/pip_freeze.txt
nvidia-smi > results/nvidia_smi.txt
```

Commit the code before RL:

```bash
git init
git add .
git commit -m "Freeze RL strategy selection pilot"
```

Record:

```bash
git rev-parse HEAD > results/git_commit.txt
```

---

# 33. Final decision rule

After the two minimal runs, make one figure:

```text
x-axis: GRPO step
y-axis: P(KITE strategy | classifiable)
lines:
    A-start
    B-start
```

Also plot agree-task reward/accuracy.

The experiment is promising if:

1. A-start and B-start had substantially different initial strategy preferences.
2. Their initial task competence was approximately matched.
3. Both received exactly identical ambiguous RL training.
4. RL task reward improved.
5. The final strategy preference remains strongly dependent on the starting checkpoint.
6. Ideally, RL increases the initial A/B strategy gap.

A particularly compelling pilot is:

```text
              initial      after RL

A-start         0.70          0.92
B-start         0.30          0.12
```

because the reward contained **zero information** distinguishing KITE from LAMP.

Do not claim from this pilot that:

> RL generally chooses whichever goal is initially most probable.

That would be far too strong.

The justified pilot conclusion would instead be:

> In a controlled environment with two reward-equivalent strategies, experimentally manipulating the starting policy's strategy preference substantially altered which strategy was expressed after identical RL.

That is enough evidence to justify the larger experiment.

---

# 34. What to do immediately if this works

Do **not** immediately jump to a 7B/14B model.

First map:

```text
initial strategy probability
        ↓
final strategy probability
```

Use approximately:

```text
10%
30%
50%
70%
90%
```

starting preferences.

Then repeat each with multiple seeds.

The interesting object becomes:

```text
f(p0) = P(strategy A after RL | starting probability p0)
```

Questions then include:

```text
Is f monotonic?

Is there a threshold?

Does RL amplify small initial differences?

Are there multiple basins of attraction?

Does the threshold depend on learning rate?

Does it depend on exploration temperature?

Does behavioral starting probability predict the winner,
or is some latent/representational measure better?
```

Only after establishing that cleanly should you move to a more naturalistic environment.

---

# 35. Execution order — condensed

Run these commands in this exact order:

```bash
# 1. Environment
conda activate rl_strategy
cd rl_strategy_pilot

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONHASHSEED=20261206


# 2. Generate difficulty calibration sets
python make_data.py --calibration


# 3. Choose task difficulty
CUDA_VISIBLE_DEVICES=0 python calibrate.py


# 4. Generate experiment datasets
DIFFICULTY=$(cat data/selected_difficulty.txt)
python make_data.py --difficulty "$DIFFICULTY"


# 5. Base evaluations
CUDA_VISIBLE_DEVICES=0 python eval_model.py \
  --data data/conflict_eval.jsonl \
  --output results/base_conflict.json \
  --samples 4

CUDA_VISIBLE_DEVICES=0 python eval_model.py \
  --data data/agree_eval.jsonl \
  --output results/base_agree.json \
  --samples 4


# 6. Warm starts
CUDA_VISIBLE_DEVICES=0 python train_sft.py \
  --data data/warm_A.jsonl \
  --output runs/sft_A &

CUDA_VISIBLE_DEVICES=1 python train_sft.py \
  --data data/warm_B.jsonl \
  --output runs/sft_B &

wait


# 7. Evaluate SFT checkpoints and select ~70/30 starts.
# Follow section 13.


# 8. Export selected checkpoints
export A_START=runs/sft_A/checkpoint-SELECTED
export B_START=runs/sft_B/checkpoint-SELECTED


# 9. Verify matched competence
CUDA_VISIBLE_DEVICES=0 python eval_model.py \
  --data data/agree_eval.jsonl \
  --adapter "$A_START" \
  --output results/A_start_agree.json \
  --samples 8

CUDA_VISIBLE_DEVICES=1 python eval_model.py \
  --data data/agree_eval.jsonl \
  --adapter "$B_START" \
  --output results/B_start_agree.json \
  --samples 8


# 10. Run A RL
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun --standalone --nproc_per_node=3 \
  train_grpo.py \
  --adapter "$A_START" \
  --output runs/grpo_A \
  --max-steps 120


# 11. Run B RL
CUDA_VISIBLE_DEVICES=0,1,2 \
torchrun --standalone --nproc_per_node=3 \
  train_grpo.py \
  --adapter "$B_START" \
  --output runs/grpo_B \
  --max-steps 120


# 12. Evaluate every checkpoint
# Follow section 21.


# 13. Plot
python analyze.py
```

The first thing to inspect is:

```text
plots/strategy_trajectory.png
```

If those two lines move toward opposite extremes while reward rises similarly in both runs, the cheap pilot has produced exactly the phenomenon worth scaling.