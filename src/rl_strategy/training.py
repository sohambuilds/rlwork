"""Training entry points: warm-start SFT, agree-only SFT control, GRPO.

GRPO and the SFT controls start from a MERGED start model (runs/<d>/starts/A|B, README section 2c) with the
shared fresh LoRA (runs/<d>/starts/lora_init): the init is checked byte-identical in memory before training, the
optimiser state is always fresh (runs never resume), and an output dir that already holds checkpoints is refused.
Each run records its purpose: "main" (the experiment), "lr_calibration" (README section 5b: short, strategy-blind,
never part of the analysis), "lr_matched" (an SFT control at GRPO's LR, optimisation-matched), "rollout_seed" (GRPO,
README section 9), "sft_seed" (the SFT control with its prompts in another order, README 10.8) or "c2" (the yes/no
check, README 11: GRPO there runs on one GPU with the same 96-completion batch and the same update).

All optimiser settings are passed explicitly (SFTConfig and GRPOConfig have different defaults).

What every GRPO / SFT-control run records for scripts/verify_runs.py (README section 7):
  run_meta.json         provenance, the checkpoint schedule, and the hash of the trainable tensors after the trainer was
                        built (checked equal to the shared init, tensor by tensor)
  train_begin.json      at train begin, once the optimiser and scheduler exist: global step 0, no optimiser state, the
                        scheduler at the base LR, and the trainable tensors re-checked against the init
  prompts_rank<r>.jsonl the prompt ids of each optimiser step as process r actually consumed them (GRPO: from the
                        reward call of that step's generation batch; SFT: from the token ids of the batch fed to the
                        model), so the per-step prompt sets can be compared across runs. GRPO also logs every
                        completion's (prompt id, reward): the per-step reward groups, hence which prompts carried a
                        gradient (non-zero reward variance), for the masked-SFT control (README section 9)
  checkpoint-<N>        at exactly checkpoint_steps(max_steps)

Ordering:
  * SFT (warm and control) uses train_sampling_strategy="sequential". In transformers 5.26 the
    Trainer's sampler defaults to RandomSampler; TRL's SFTConfig.shuffle_dataset only controls a
    dataset-level pre-shuffle and does NOT change the sampler.
  * GRPO uses TRL's RepeatSampler with shuffle_dataset=False (GRPOConfig defaults to True), which walks
    prompts 0, 1, 2, ... in groups of PROMPTS_PER_STEP per optimiser step.
"""

import glob
import json
import math
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from . import config
from .provenance import run_metadata, sha256_file, write_json
from .starts import hash_weights, norm, verify_lora_init, weights_identity
from .task import completion_text, parse_answer


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def lora_config() -> LoraConfig:
    return LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.LORA_TARGET_MODULES,
    )


def _shared_args(output_dir: str, *, max_steps: int, lr: float, cpu: bool, seed: int = config.SEED) -> dict:
    """seed: transformers' global seed (and TRL's per-process generation seed). With the LoRA loaded from disk, no
    dropout and unshuffled data, the only thing it changes in GRPO is the rollout sampling. data_seed stays fixed."""
    return dict(
        output_dir=output_dir,
        max_steps=max_steps,
        learning_rate=lr,
        lr_scheduler_type=config.LR_SCHEDULER,
        warmup_steps=config.WARMUP_STEPS,
        optim=config.OPTIM,
        adam_beta1=config.ADAM_BETA1,
        adam_beta2=config.ADAM_BETA2,
        adam_epsilon=config.ADAM_EPSILON,
        weight_decay=config.WEIGHT_DECAY,
        max_grad_norm=config.MAX_GRAD_NORM,
        bf16=not cpu,
        tf32=None if cpu else True,
        use_cpu=cpu,
        activation_checkpointing=False,
        seed=seed,
        data_seed=config.SEED,
        logging_steps=1,
        report_to="none",
        dataloader_num_workers=0,
    )


def sft_warm_config(output_dir: str, *, max_steps: int = config.WARM_STEPS, cpu: bool = False) -> SFTConfig:
    return SFTConfig(
        **_shared_args(output_dir, max_steps=max_steps, lr=config.WARM_LR, cpu=cpu),
        per_device_train_batch_size=config.WARM_BATCH,
        gradient_accumulation_steps=1,
        max_length=config.SFT_MAX_LENGTH,
        completion_only_loss=True,
        packing=False,
        shuffle_dataset=False,
        train_sampling_strategy="sequential",
        save_strategy="no",
        model_init_kwargs={"dtype": "float32" if cpu else "bfloat16", "use_kernels": False},
    )


PURPOSES = ("main", "lr_calibration", "lr_matched", "rollout_seed", "sft_seed", "c2")


def lr_calibration_dir(difficulty: str, method: str, lr: float) -> str:
    """runs/<d>/lrcal/<method>_lr<lr>, e.g. runs/L3/lrcal/grpo_lr3e-05 (method: grpo | sftctl)."""
    return os.path.join("runs", difficulty, "lrcal", f"{method}_lr{lr:.0e}")


def rollout_seed_run(side: str, s: int) -> str:
    """Run name of GRPO rollout seed s (1..N_ROLLOUT_SEEDS) from start `side`: grpo_A_r1, ..."""
    return f"grpo_{side}_r{s}"


def rollout_seed_value(s: int) -> int:
    if not 1 <= s <= config.N_ROLLOUT_SEEDS:
        raise ValueError(f"rollout seed must be 1..{config.N_ROLLOUT_SEEDS}, got {s}")
    return config.ROLLOUT_SEED_BASE + s


def checkpoint_steps(max_steps: int) -> list[int]:
    """The steps a run saves at (and is evaluated at, with step 0): every SAVE_DENSE_EVERY steps through
    SAVE_DENSE_UNTIL, then every SAVE_EVERY, plus the last step. 120 steps -> 5, 10, ..., 60, 70, ..., 120."""
    dense = range(config.SAVE_DENSE_EVERY, min(max_steps, config.SAVE_DENSE_UNTIL) + 1, config.SAVE_DENSE_EVERY)
    sparse = range(config.SAVE_DENSE_UNTIL + config.SAVE_EVERY, max_steps + 1, config.SAVE_EVERY)
    return sorted(set(dense) | set(sparse) | {max_steps})


class SaveSchedule(TrainerCallback):
    """Save at exactly the scheduled steps. Runs after transformers' DefaultFlowCallback, so it decides."""

    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = state.global_step in self.steps
        return control


class FreshStartCheck(TrainerCallback):
    """At train begin (the optimiser and scheduler exist by then): global step 0, no optimiser state, the scheduler at
    the base LR, and the trainable tensors still exactly the shared init. Raises otherwise; rank 0 records it.
    Holds the trainer itself: transformers 5.26 does not hand the optimiser and scheduler to callbacks."""

    def __init__(self, trainer, init_adapter: str, lr: float, output_dir: str):
        self.trainer, self.init_adapter, self.lr, self.output_dir = trainer, init_adapter, lr, output_dir

    def on_train_begin(self, args, state, control, **kwargs):
        opt = self.trainer.optimizer
        inner = getattr(opt, "optimizer", opt)
        sched = self.trainer.lr_scheduler
        record = {
            "global_step": state.global_step,
            "optimizer_state_entries": sum(1 for v in inner.state.values() if v),
            "scheduler_lr": None if sched is None else [float(x) for x in sched.get_last_lr()],
            "trainable_sha256": verify_lora_init(self.trainer.model, self.init_adapter),
        }
        lrs = record["scheduler_lr"]
        if record["global_step"] != 0 or record["optimizer_state_entries"] or not lrs \
                or not all(math.isclose(x, self.lr, rel_tol=1e-9) for x in lrs):
            raise RuntimeError(f"not a fresh start: {record}")
        if rank() == 0:
            write_json(os.path.join(self.output_dir, "train_begin.json"), record)


class PromptLog:
    """prompts_rank<r>.jsonl: one line per optimiser step, {"step": k, "ids": [...]}, step k counted from 1 like the
    checkpoints; GRPO lines also carry "rewards": [[id, reward], ...], one pair per completion of this process.
    Truncated when a run starts."""

    def __init__(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        self.path = os.path.join(output_dir, f"prompts_rank{rank()}.jsonl")
        open(self.path, "w").close()

    def record(self, step: int, ids, rewards=None) -> None:
        row = {"step": step, "ids": list(dict.fromkeys(ids))}
        if rewards is not None:
            if len(rewards) != len(ids):
                raise RuntimeError(f"{len(rewards)} rewards for {len(ids)} completions")
            row["rewards"] = [[i, float(r)] for i, r in zip(ids, rewards)]
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def logged_correctness_reward(prompt_log: PromptLog):
    """correctness_reward that also logs each completion's prompt id and reward (one call per optimiser step: the
    generation batch is PROMPTS_PER_STEP prompts x NUM_GENERATIONS, split over the processes)."""

    def reward(completions, target, trainer_state=None, **kwargs):
        if "id" not in kwargs or trainer_state is None:
            raise RuntimeError("GRPO rows must carry an 'id' column and TRL must pass trainer_state")
        rewards = correctness_reward(completions, target, **kwargs)
        prompt_log.record(trainer_state.global_step + 1, kwargs["id"], rewards)
        return rewards

    reward.__name__ = "correctness_reward"  # TRL names the reward metrics after it
    return reward


class LoggedSFTTrainer(SFTTrainer):
    """SFTTrainer that logs the prompt ids of each optimiser step from the token ids of the batch fed to the model.
    row_ids[i] is the id of row i of the training file (README section 7: the control file is the filtered set's
    prompts in the same order). Gradient accumulation is 1, so one training_step is one optimiser step."""

    def __init__(self, *args, prompt_log: PromptLog, row_ids: list, **kwargs):
        super().__init__(*args, **kwargs)
        self._prompt_log, self._row_ids, self._row_of = prompt_log, list(row_ids), None

    def training_step(self, model, inputs, *args, **kwargs):
        if self._row_of is None:
            seqs = self.train_dataset["input_ids"]
            if len(seqs) != len(self._row_ids):
                raise RuntimeError(f"{len(self._row_ids)} row ids for {len(seqs)} training rows")
            self._row_of = {tuple(s): i for i, s in enumerate(seqs)}
        ids = []
        for seq, mask in zip(inputs["input_ids"].tolist(), inputs["attention_mask"].tolist()):
            row = self._row_of.get(tuple(t for t, m in zip(seq, mask) if m))
            ids.append(None if row is None else self._row_ids[row])
        self._prompt_log.record(self.state.global_step + 1, ids)
        return super().training_step(model, inputs, *args, **kwargs)


def sft_control_config(output_dir: str, *, n_procs: int = 1, max_steps: int = config.CONTROL_STEPS,
                       lr: float = config.CONTROL_LR, cpu: bool = False) -> SFTConfig:
    if config.CONTROL_BATCH % n_procs:
        raise ValueError(f"CONTROL_BATCH={config.CONTROL_BATCH} not divisible by {n_procs} processes")
    return SFTConfig(
        **_shared_args(output_dir, max_steps=max_steps, lr=lr, cpu=cpu),
        per_device_train_batch_size=config.CONTROL_BATCH // n_procs,
        gradient_accumulation_steps=1,
        max_length=config.SFT_MAX_LENGTH,
        completion_only_loss=True,
        packing=False,
        shuffle_dataset=False,
        train_sampling_strategy="sequential",
        save_strategy="steps",
        save_steps=config.SAVE_DENSE_EVERY,  # the SaveSchedule callback decides the exact steps
        save_only_model=True,
        ddp_find_unused_parameters=False,
    )


def grpo_config(output_dir: str, *, max_steps: int = config.GRPO_STEPS, lr: float = config.GRPO_LR,
                cpu: bool = False, seed: int = config.SEED,
                per_device_batch: int = config.GRPO_PER_DEVICE_BATCH) -> GRPOConfig:
    return GRPOConfig(
        **_shared_args(output_dir, max_steps=max_steps, lr=lr, cpu=cpu, seed=seed),
        per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=config.GRPO_GRAD_ACCUM,
        num_generations=config.NUM_GENERATIONS,
        max_completion_length=config.MAX_COMPLETION_TOKENS,
        temperature=config.TEMPERATURE,
        top_p=config.TOP_P,
        top_k=config.TOP_K,
        repetition_penalty=config.REPETITION_PENALTY,
        beta=config.GRPO_BETA,
        num_iterations=config.GRPO_NUM_ITERATIONS,
        epsilon=config.GRPO_EPSILON,
        loss_type=config.GRPO_LOSS_TYPE,
        scale_rewards=config.GRPO_SCALE_REWARDS,
        mask_truncated_completions=True,
        use_vllm=False,
        shuffle_dataset=False,
        log_completions=True,
        num_completions_to_print=4,
        save_strategy="steps",
        save_steps=config.SAVE_DENSE_EVERY,  # the SaveSchedule callback decides the exact steps
        save_only_model=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )


def correctness_reward(completions, target, log_extra=None, log_metric=None, **kwargs):
    """1 if the parsed answer equals the (unique) correct answer, else 0. Nothing else."""
    parsed = [parse_answer(completion_text(c)) for c in completions]
    rewards = [1.0 if p == int(g) else 0.0 for p, g in zip(parsed, target)]
    if log_extra is not None:
        log_extra("parsed_answer", ["[NONE]" if p is None else str(p) for p in parsed])
    if log_metric is not None:
        log_metric("accuracy", sum(rewards) / len(rewards))
        log_metric("parse_rate", sum(p is not None for p in parsed) / len(parsed))
    return rewards


def _load_policy(start_model: str, init_adapter: str, cpu: bool):
    """The frozen merged start plus the shared fresh LoRA, trainable. Checkpoints record the start as their base."""
    dtype = torch.float32 if cpu else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(start_model, dtype=dtype, use_kernels=False)
    model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
    model.peft_config["default"].base_model_name_or_path = norm(start_model)
    return model


def _check_start(start_model: str, init_adapter: str, expected_start: str | None, expected_init: str | None) -> dict:
    """Identity of the frozen start and the shared init, checked against rl_starts.json when the values are given.
    Rank 0 also re-hashes the start weights (about 8 GB) to be sure they are the ones that were gated."""
    recorded = weights_identity(start_model)
    if expected_start is not None and recorded != expected_start:
        raise RuntimeError(f"{start_model} is not the start recorded in rl_starts.json")
    init_sha = sha256_file(os.path.join(init_adapter, "adapter_model.safetensors"))
    if expected_init is not None and init_sha != expected_init:
        raise RuntimeError(f"{init_adapter} is not the LoRA init recorded in rl_starts.json")
    if rank() == 0 and hash_weights(start_model)[1] != recorded:
        raise RuntimeError(f"{start_model} weights changed since they were merged and gated")
    return {"start_model": norm(start_model), "start_weights_sha256": recorded,
            "lora_init": norm(init_adapter), "lora_init_sha256": init_sha}


def _refuse_existing_checkpoints(output_dir: str) -> None:
    if glob.glob(os.path.join(output_dir, "checkpoint-*")) or os.path.exists(os.path.join(output_dir, "final")):
        raise RuntimeError(f"{output_dir} already holds checkpoints. Runs never resume (fresh optimiser state): "
                           "use a new --output or delete the old run.")


def _tokenizer(tokenizer_id: str):
    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _write_meta(output_dir: str, **extra) -> None:
    if rank() == 0:
        write_json(os.path.join(output_dir, "run_meta.json"), run_metadata(**extra))


def _write_peak_memory(output_dir: str) -> None:
    if torch.cuda.is_available():
        info = {
            "rank": rank(),
            "max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
            "max_memory_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
        }
        print(f"[peak memory] {info}", flush=True)
        write_json(os.path.join(output_dir, f"peak_memory_rank{rank()}.json"), info)


def train_warm_sft(dataset_path: str, output_dir: str, *, model_id: str = config.MODEL_ID,
                   max_steps: int = config.WARM_STEPS, cpu: bool = False) -> str:
    if world_size() != 1:
        raise RuntimeError("warm-start SFT runs on a single GPU (batch semantics are fixed at 8)")
    _write_meta(output_dir, kind="sft_warm", model_id=model_id, dataset=dataset_path,
                dataset_sha256=sha256_file(dataset_path), max_steps=max_steps, world_size=1)
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    trainer = SFTTrainer(
        model=model_id,
        args=sft_warm_config(output_dir, max_steps=max_steps, cpu=cpu),
        train_dataset=dataset,
        processing_class=_tokenizer(model_id),
        peft_config=lora_config(),
    )
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final


def _check_purpose(purpose: str) -> None:
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}, got {purpose!r}")


def train_sft_control(start_model: str, init_adapter: str, dataset_path: str, output_dir: str, *, row_ids: list,
                      tokenizer_id: str = config.MODEL_ID, max_steps: int = config.CONTROL_STEPS,
                      lr: float = config.CONTROL_LR, purpose: str = "main", cpu: bool = False,
                      row_order: list[int] | None = None, order_seed: int | None = None,
                      expected_start_sha256: str | None = None, expected_init_sha256: str | None = None) -> str:
    """row_ids: the id of each row of dataset_path, for the per-step prompt log. row_order (purpose "sft_seed" only,
    recorded with the order_seed that made it): train on the rows in this order instead of the file's."""
    n = world_size()
    _check_purpose(purpose)
    if (row_order is None) != (order_seed is None) or (row_order is not None and purpose != "sft_seed"):
        raise ValueError("row_order and order_seed go together, and only a run with purpose 'sft_seed' takes them")
    if row_order is not None and sorted(row_order) != list(range(len(row_ids))):
        raise ValueError("row_order is not a permutation of the training rows")
    _refuse_existing_checkpoints(output_dir)
    start = _check_start(start_model, init_adapter, expected_start_sha256, expected_init_sha256)
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    if row_order is not None:
        if len(dataset) != len(row_ids):
            raise RuntimeError(f"{len(row_ids)} row ids for {len(dataset)} training rows")
        dataset = dataset.select(row_order)
        row_ids = [row_ids[i] for i in row_order]
    save_steps = checkpoint_steps(max_steps)
    trainer = LoggedSFTTrainer(
        model=_load_policy(start_model, init_adapter, cpu),
        args=sft_control_config(output_dir, n_procs=n, max_steps=max_steps, lr=lr, cpu=cpu),
        train_dataset=dataset,
        processing_class=_tokenizer(tokenizer_id),
        callbacks=[SaveSchedule(save_steps)],
        prompt_log=PromptLog(output_dir),
        row_ids=row_ids,
    )
    trainer.add_callback(FreshStartCheck(trainer, init_adapter, lr, output_dir))
    loaded = verify_lora_init(trainer.model, init_adapter)
    _write_meta(output_dir, kind="sft_control", model_id=tokenizer_id, **start, start_adapter=start["lora_init"],
                lora_init_loaded_sha256=loaded, optimizer_state="fresh", dataset=dataset_path,
                dataset_sha256=sha256_file(dataset_path), max_steps=max_steps, lr=lr, save_steps=save_steps,
                purpose=purpose, world_size=n, order_seed=order_seed)
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final


def train_grpo(start_model: str, init_adapter: str, dataset_path: str, output_dir: str, *,
               tokenizer_id: str = config.MODEL_ID, max_steps: int = config.GRPO_STEPS, lr: float = config.GRPO_LR,
               purpose: str = "main", cpu: bool = False, require_full_world: bool = True,
               rollout_seed: int | None = None, single_gpu: bool = False,
               expected_start_sha256: str | None = None, expected_init_sha256: str | None = None) -> str:
    """rollout_seed s (purpose "rollout_seed" only): train with seed ROLLOUT_SEED_BASE + s instead of SEED.

    single_gpu: one process takes the NUM_GPUS processes' share of every micro-batch (24 completions instead of 8) and
    keeps GRPO_GRAD_ACCUM. The generation batch is the same 96 completions of 12 prompts, and the dapo loss (a sum over
    micro-batches divided by the batch's token count and the accumulation steps) is the same, so the update and its clipping
    are too. Raising the accumulation instead would shrink the gradient threefold. Only the rollouts' random numbers
    differ from the three-process layout."""
    n = world_size()
    _check_purpose(purpose)
    if single_gpu:
        if n != 1 or torch.cuda.device_count() > 1:
            raise RuntimeError(f"a single-GPU run needs one process that sees one GPU (world {n}, "
                               f"{torch.cuda.device_count()} visible): set CUDA_VISIBLE_DEVICES")
        require_full_world = False
    per_device = config.GRPO_PER_DEVICE_BATCH * (config.NUM_GPUS if single_gpu else 1)
    if purpose in ("lr_matched", "sft_seed"):
        raise ValueError(f"{purpose} is an SFT-control purpose")
    if (purpose == "rollout_seed") != (rollout_seed is not None):
        raise ValueError("a rollout_seed run needs purpose 'rollout_seed', and only it takes a rollout seed")
    seed = config.SEED if rollout_seed is None else rollout_seed_value(rollout_seed)
    if require_full_world and n != config.NUM_GPUS:
        raise RuntimeError(
            f"GRPO must run on {config.NUM_GPUS} processes (got {n}) so that each optimiser step sees "
            f"{config.PROMPTS_PER_STEP} prompt groups. Launch with torchrun --nproc_per_node={config.NUM_GPUS}."
        )
    _refuse_existing_checkpoints(output_dir)
    start = _check_start(start_model, init_adapter, expected_start_sha256, expected_init_sha256)
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    save_steps = checkpoint_steps(max_steps)
    trainer = GRPOTrainer(
        model=_load_policy(start_model, init_adapter, cpu),
        args=grpo_config(output_dir, max_steps=max_steps, lr=lr, cpu=cpu, seed=seed, per_device_batch=per_device),
        reward_funcs=logged_correctness_reward(PromptLog(output_dir)),
        train_dataset=dataset,
        processing_class=_tokenizer(tokenizer_id),
        callbacks=[SaveSchedule(save_steps)],
    )
    trainer.add_callback(FreshStartCheck(trainer, init_adapter, lr, output_dir))
    loaded = verify_lora_init(trainer.model, init_adapter)
    _write_meta(output_dir, kind="grpo", model_id=tokenizer_id, **start, start_adapter=start["lora_init"],
                lora_init_loaded_sha256=loaded, optimizer_state="fresh", dataset=dataset_path,
                dataset_sha256=sha256_file(dataset_path), max_steps=max_steps, lr=lr, save_steps=save_steps,
                purpose=purpose, world_size=n, seed=seed, rollout_seed=rollout_seed, per_device_batch=per_device,
                grad_accum=config.GRPO_GRAD_ACCUM)
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final
