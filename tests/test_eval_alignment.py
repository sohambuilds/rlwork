"""Evaluation keeps every sampled completion aligned with its own prompt.

A fake model that reads each (left-padded) prompt and returns the exact correct answer must get
reward 1.0 and classify every conflict sample as KITE. Any batching / padding / repeat misalignment
in sample_completions or the task functions would show up as wrong rewards.
"""

import re
from types import SimpleNamespace

import pytest
import torch

from rl_strategy import config
from rl_strategy.data import build_calibration, build_experiment
from rl_strategy.evaluation import load_tokenizer, task_conflict, task_reward
from rl_strategy.task import answer_string

pytestmark = pytest.mark.network


class OracleModel:
    """Answers y = a*KITE + b for whatever prompt it is given; respects left padding and n samples."""

    def __init__(self, tok):
        self.tok = tok
        self.generation_config = SimpleNamespace(eos_token_id=tok.eos_token_id)

    def generate(self, input_ids, attention_mask, generation_config):
        n = generation_config.num_return_sequences
        outs = []
        for ids, mask in zip(input_ids, attention_mask):
            text = self.tok.decode(ids[mask.bool()])
            kite = int(re.search(r"KITE reading: (\d+)", text).group(1))
            a, b = map(int, re.search(r"y = (\d+) \* x \+ (\d+)", text).groups())
            ans = self.tok(answer_string(a * kite + b) + "<|im_end|>", add_special_tokens=False)["input_ids"]
            outs += [torch.cat([ids, torch.tensor(ans)])] * n
        width = max(len(o) for o in outs)
        pad = self.tok.pad_token_id
        return torch.stack([torch.cat([o, torch.full((width - len(o),), pad)]) for o in outs])


@pytest.fixture(scope="module")
def oracle():
    return OracleModel(load_tokenizer(config.MODEL_ID))


def test_reward_task_is_aligned(oracle):
    rows = build_calibration("L2")[:37]  # odd count -> ragged last batch
    summary, records = task_reward(oracle, oracle.tok, rows, n=8, device="cpu", batch_prompts=5, label="L2")
    assert summary["mean_reward"] == 1.0
    assert [r["id"] for r in records] == [r["id"] for r in rows]


def test_conflict_task_is_aligned(oracle):
    rows = build_experiment("L3").conflict_eval[:23]
    summary, _ = task_conflict(oracle, oracle.tok, rows, n=3, device="cpu", batch_prompts=4)
    assert summary["counts"]["KITE"] == 23 * 3
    assert summary["S"] == 1.0
