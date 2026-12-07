"""Checks against the REAL Qwen3-4B-Instruct-2507 tokenizer (downloads ~10 MB of tokenizer files)."""

import pytest

from rl_strategy import config
from rl_strategy.data import build_experiment
from rl_strategy.evaluation import completion_token_ids, load_tokenizer, prompt_token_ids
from rl_strategy.task import answer_string

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer(config.MODEL_ID)


@pytest.mark.parametrize("difficulty", list(config.DIFFICULTIES))
def test_conflict_targets_have_equal_token_counts(tok, difficulty):
    """Authoritative check behind the digit-count filter: KITE/LAMP target completions tokenise to equal length."""
    rows = build_experiment(difficulty).conflict_eval
    bad = [
        r["id"] for r in rows
        if len(completion_token_ids(tok, answer_string(r["answer_kite"])))
        != len(completion_token_ids(tok, answer_string(r["answer_lamp"])))
    ]
    assert not bad, bad[:10]


def test_digits_are_single_tokens(tok):
    ids = completion_token_ids(tok, answer_string(96))
    pieces = [tok.decode([i]) for i in ids]
    assert "9" in pieces and "6" in pieces, pieces


def test_teacher_forced_tokens_match_sft_and_generation_tokens(tok):
    """prompt_ids + completion_ids must be a prefix of the chat-templated prompt+assistant turn, i.e. the exact
    tokens SFT trains on and that generation emits before <|im_end|>."""
    rows = build_experiment("medium").conflict_eval[:20]
    for r in rows:
        p = prompt_token_ids(tok, [r["prompt"]])[0]
        for value in (r["answer_kite"], r["answer_lamp"]):
            c = completion_token_ids(tok, answer_string(value))
            full = tok.apply_chat_template(
                r["prompt"] + [{"role": "assistant", "content": answer_string(value)}],
                tokenize=True, return_dict=True,
            )["input_ids"]
            assert list(full[: len(p) + len(c)]) == p + c
            assert tok.decode(full[len(p) + len(c)]).startswith("<|im_end|>")


def test_generation_prompt_has_no_thinking_block(tok):
    r = build_experiment("easy").rl_train[0]
    text = tok.decode(prompt_token_ids(tok, [r["prompt"]])[0])
    assert "<think>" not in text
    assert text.endswith("<|im_start|>assistant\n")
