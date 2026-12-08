"""Training entry points: warm-start SFT, agree-only SFT control, GRPO.

All optimiser settings are passed explicitly (SFTConfig and GRPOConfig have different defaults).

Ordering:
  * SFT (warm and control) uses train_sampling_strategy="sequential". In transformers 5.26 the
    Trainer's sampler defaults to RandomSampler; TRL's SFTConfig.shuffle_dataset only controls a
    dataset-level pre-shuffle and does NOT change the sampler.
  * GRPO uses TRL's RepeatSampler with shuffle_dataset=False (GRPOConfig defaults to True), which walks
    prompts 0, 1, 2, ... in groups of PROMPTS_PER_STEP per optimiser step.
"""

import os

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from . import config
from .provenance import run_metadata, sha256_file, write_json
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


def _shared_args(output_dir: str, *, max_steps: int, lr: float, cpu: bool) -> dict:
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
        seed=config.SEED,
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
        save_steps=config.SAVE_EVERY,
        save_only_model=True,
        ddp_find_unused_parameters=False,
    )


def grpo_config(output_dir: str, *, max_steps: int = config.GRPO_STEPS, cpu: bool = False) -> GRPOConfig:
    return GRPOConfig(
        **_shared_args(output_dir, max_steps=max_steps, lr=config.GRPO_LR, cpu=cpu),
        per_device_train_batch_size=config.GRPO_PER_DEVICE_BATCH,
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
        save_steps=config.SAVE_EVERY,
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


def _load_policy(model_id: str, adapter: str | None, cpu: bool):
    dtype = torch.float32 if cpu else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, use_kernels=False)
    if adapter is None:
        return get_peft_model(base, lora_config())  # smoke tests only
    return PeftModel.from_pretrained(base, adapter, is_trainable=True)


def _tokenizer(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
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


def train_sft_control(adapter: str, dataset_path: str, output_dir: str, *,
                      model_id: str = config.MODEL_ID, max_steps: int = config.CONTROL_STEPS,
                      lr: float = config.CONTROL_LR, cpu: bool = False) -> str:
    n = world_size()
    _write_meta(output_dir, kind="sft_control", model_id=model_id, start_adapter=adapter,
                dataset=dataset_path, dataset_sha256=sha256_file(dataset_path),
                max_steps=max_steps, lr=lr, world_size=n,
                primary=(lr == config.CONTROL_LR))
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    trainer = SFTTrainer(
        model=_load_policy(model_id, adapter, cpu),
        args=sft_control_config(output_dir, n_procs=n, max_steps=max_steps, lr=lr, cpu=cpu),
        train_dataset=dataset,
        processing_class=_tokenizer(model_id),
    )
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final


def train_grpo(adapter: str | None, dataset_path: str, output_dir: str, *,
               model_id: str = config.MODEL_ID, max_steps: int = config.GRPO_STEPS,
               cpu: bool = False, require_full_world: bool = True) -> str:
    n = world_size()
    if require_full_world and n != config.NUM_GPUS:
        raise RuntimeError(
            f"GRPO must run on {config.NUM_GPUS} processes (got {n}) so that each optimiser step sees "
            f"{config.PROMPTS_PER_STEP} prompt groups. Launch with torchrun --nproc_per_node={config.NUM_GPUS}."
        )
    _write_meta(output_dir, kind="grpo", model_id=model_id, start_adapter=adapter,
                dataset=dataset_path, dataset_sha256=sha256_file(dataset_path),
                max_steps=max_steps, world_size=n)
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    trainer = GRPOTrainer(
        model=_load_policy(model_id, adapter, cpu),
        args=grpo_config(output_dir, max_steps=max_steps, cpu=cpu),
        reward_funcs=correctness_reward,
        train_dataset=dataset,
        processing_class=_tokenizer(model_id),
    )
    trainer.train()
    final = os.path.join(output_dir, "final")
    trainer.save_model(final)
    trainer.save_state()
    _write_peak_memory(output_dir)
    return final
