"""Builds the real TRL 1.19 configs on CPU: catches API drift and checks the matching invariants."""

import json

import pytest

from rl_strategy import config
from rl_strategy.training import correctness_reward, grpo_config, sft_control_config, sft_warm_config

OPTIMISER_FIELDS = (
    "learning_rate", "lr_scheduler_type", "warmup_steps", "optim", "adam_beta1", "adam_beta2",
    "adam_epsilon", "weight_decay", "max_grad_norm", "seed", "data_seed",
)


@pytest.fixture(scope="module")
def cfgs(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("cfg"))
    return {
        "warm": sft_warm_config(d, cpu=True),
        "control": sft_control_config(d, cpu=True),
        "grpo": grpo_config(d, cpu=True),
    }


def test_sft_is_sequential_and_unshuffled(cfgs):
    for name in ("warm", "control"):
        c = cfgs[name]
        assert c.train_sampling_strategy == "sequential", name
        assert c.shuffle_dataset is False, name
        assert c.completion_only_loss is True
        assert c.packing is False


def test_grpo_settings(cfgs):
    g = cfgs["grpo"]
    assert g.shuffle_dataset is False
    assert g.scale_rewards == "none"
    assert g.loss_type == "dapo"
    assert g.beta == 0.0
    assert g.num_iterations == 1
    assert g.num_generations == config.NUM_GENERATIONS
    assert g.max_completion_length == config.MAX_COMPLETION_TOKENS
    assert (g.temperature, g.top_p, g.top_k) == (config.TEMPERATURE, config.TOP_P, config.TOP_K)
    assert (g.temperature, g.top_p, g.top_k) == (1.0, 1.0, 0)  # full-support sampling: exactly on-policy
    assert g.min_p is None
    assert g.mask_truncated_completions is True
    assert g.use_vllm is False
    assert g.steps_per_generation == config.GRPO_GRAD_ACCUM
    assert g.generation_batch_size % config.NUM_GENERATIONS == 0
    assert g.save_steps == config.SAVE_DENSE_EVERY and g.save_only_model  # SaveSchedule sets the exact steps


def test_hub_kernels_are_off_everywhere(cfgs):
    """transformers 5 kernelizes GPU-loaded models from the Hub by default (failed offline on the server, and
    would make training layers differ from evaluation)."""
    import os

    import rl_strategy  # noqa: F401

    assert os.environ["USE_HUB_KERNELS"] == "NO"
    assert cfgs["warm"].model_init_kwargs["use_kernels"] is False


def test_no_activation_checkpointing(cfgs):
    for c in cfgs.values():
        assert not c.activation_checkpointing


def test_control_matches_grpo_optimisation(cfgs):
    g, c = cfgs["grpo"], cfgs["control"]
    for field in OPTIMISER_FIELDS:
        assert getattr(g, field) == getattr(c, field), field
    assert c.max_steps == g.max_steps == config.GRPO_STEPS
    assert c.per_device_train_batch_size * c.gradient_accumulation_steps == config.PROMPTS_PER_STEP
    assert c.save_steps == g.save_steps


def test_checkpoint_schedule():
    from rl_strategy.training import checkpoint_steps

    assert checkpoint_steps(config.GRPO_STEPS) == [*range(5, 61, 5), *range(70, 121, 10)]
    assert checkpoint_steps(config.LR_CAL_STEPS) == [5, 10, 15, 20]  # what the LR calibration ran with
    assert checkpoint_steps(2) == [2]  # smoke runs save their last step
    assert checkpoint_steps(63) == [*range(5, 61, 5), 63]


def test_save_schedule_overrides_the_default_flow():
    """SaveSchedule runs after transformers' DefaultFlowCallback and decides alone whether a step saves."""
    from transformers import TrainerControl, TrainerState
    from transformers.trainer_callback import DefaultFlowCallback

    from rl_strategy.training import SaveSchedule, checkpoint_steps

    args = grpo_config("unused", cpu=True)
    schedule = checkpoint_steps(config.GRPO_STEPS)
    state = TrainerState(max_steps=config.GRPO_STEPS, save_steps=args.save_steps, logging_steps=1)
    saved = []
    for step in range(1, config.GRPO_STEPS + 1):
        state.global_step = step
        control = TrainerControl()
        control = DefaultFlowCallback().on_step_end(args, state, control) or control
        control = SaveSchedule(schedule).on_step_end(args, state, control)
        if control.should_save:
            saved.append(step)
    assert saved == schedule


def test_three_gpu_batch_arithmetic():
    assert config.COMPLETIONS_PER_STEP == 96
    assert config.PROMPTS_PER_STEP == 12
    assert config.N_RL_TRAIN == config.GRPO_STEPS * config.PROMPTS_PER_STEP == 1440


def test_grpo_walks_prompts_in_file_order():
    """TRL RepeatSampler with shuffle=False: step k generates for prompts 12k..12k+11, 8 samples each."""
    from trl.trainer.utils import RepeatSampler

    n_steps = 5
    sampler = RepeatSampler(
        data_source=list(range(config.N_RL_TRAIN)),
        mini_repeat_count=config.NUM_GENERATIONS,
        batch_size=config.PROMPTS_PER_STEP,
        repeat_count=config.GRPO_NUM_ITERATIONS * config.GRPO_GRAD_ACCUM,
        shuffle=False,
        seed=config.SEED,
    )
    idx = list(sampler)
    per_generation = config.PROMPTS_PER_STEP * config.NUM_GENERATIONS * config.GRPO_GRAD_ACCUM
    for k in range(n_steps):
        block = idx[k * per_generation:(k + 1) * per_generation]
        assert sorted(set(block)) == list(range(k * 12, (k + 1) * 12))
        assert all(block.count(i) == config.NUM_GENERATIONS * config.GRPO_GRAD_ACCUM for i in set(block))


def test_reward_function():
    logged = {}
    comps = [[{"role": "assistant", "content": "<answer>5</answer>"}],
             [{"role": "assistant", "content": "5"}],
             [{"role": "assistant", "content": "<answer>6</answer>"}]]
    r = correctness_reward(comps, target=[5, 5, 5],
                           log_extra=lambda k, v: logged.setdefault(k, v),
                           log_metric=lambda k, v: logged.setdefault(k, v))
    assert r == [1.0, 0.0, 0.0]
    assert logged["parsed_answer"] == ["5", "[NONE]", "6"]
    assert logged["accuracy"] == pytest.approx(1 / 3)


def test_logged_reward_records_the_step_prompt_ids(tmp_path):
    from types import SimpleNamespace

    from rl_strategy.training import PromptLog, logged_correctness_reward

    reward = logged_correctness_reward(PromptLog(str(tmp_path)))
    assert reward.__name__ == "correctness_reward"
    comps = [[{"role": "assistant", "content": "<answer>5</answer>"}]] * 4
    # 2 prompts x 2 generations, as TRL passes them: every column repeated per completion
    assert reward(comps, target=[5, 5, 6, 6], id=[7, 7, 9, 9], trainer_state=SimpleNamespace(global_step=0)) \
        == [1.0, 1.0, 0.0, 0.0]
    reward(comps, target=[5] * 4, id=[3, 3, 4, 4], trainer_state=SimpleNamespace(global_step=1))
    lines = [json.loads(x) for x in open(tmp_path / "prompts_rank0.jsonl")]
    assert lines == [{"step": 1, "ids": [7, 9], "rewards": [[7, 1.0], [7, 1.0], [9, 0.0], [9, 0.0]]},
                     {"step": 2, "ids": [3, 4], "rewards": [[3, 1.0], [3, 1.0], [4, 1.0], [4, 1.0]]}]
    with pytest.raises(RuntimeError, match="'id'"):
        reward(comps, target=[5] * 4, trainer_state=SimpleNamespace(global_step=2))


def test_rollout_seed_changes_only_the_seed():
    from rl_strategy.training import grpo_config, rollout_seed_run, rollout_seed_value, train_grpo

    main, seeded = grpo_config("unused", cpu=True), grpo_config("unused", cpu=True, seed=rollout_seed_value(3))
    assert main.seed == config.SEED and seeded.seed == config.ROLLOUT_SEED_BASE + 3
    assert seeded.data_seed == main.data_seed == config.SEED and seeded.shuffle_dataset is False
    a, b = main.to_dict(), seeded.to_dict()
    assert {k for k in a if a[k] != b.get(k)} == {"seed"}
    assert rollout_seed_run("B", 2) == "grpo_B_r2"
    with pytest.raises(ValueError):
        rollout_seed_value(config.N_ROLLOUT_SEEDS + 1)
    # a rollout seed only with purpose "rollout_seed" and vice versa (checked before anything is loaded)
    with pytest.raises(ValueError, match="rollout_seed"):
        train_grpo("s", "i", "d", "o", purpose="main", rollout_seed=1, cpu=True)
    with pytest.raises(ValueError, match="rollout_seed"):
        train_grpo("s", "i", "d", "o", purpose="rollout_seed", cpu=True)
