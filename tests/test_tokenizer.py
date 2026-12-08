"""Checks against the REAL Qwen3-4B-Instruct-2507 tokenizer (downloads ~10 MB of tokenizer files)."""

import pytest

from rl_strategy import config
from rl_strategy.data import build_experiment, token_length_mismatches, verify_tokenization, write_experiment
from rl_strategy.evaluation import completion_token_ids, load_tokenizer, prompt_token_ids
from rl_strategy.task import answer_string

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer(config.MODEL_ID)


@pytest.mark.parametrize("difficulty", list(config.DIFFICULTIES))
def test_make_data_tokenizer_verification_passes(tok, difficulty, tmp_path):
    """The authoritative check make_data.py runs on the server: equal KITE/LAMP token counts on conflict_eval,
    and every target completion (+ end-of-turn) within MAX_COMPLETION_TOKENS."""
    n_pool = config.N_RL_POOL if difficulty == config.DIFFICULTY else 1200  # the real pool only at the pilot level
    write_experiment(build_experiment(difficulty, n_pool=n_pool), str(tmp_path))
    assert len(verify_tokenization(difficulty, tok, str(tmp_path))) == 2


def test_tokenizer_check_catches_unequal_lengths(tok):
    rows = [{"id": "x", "answer_kite": 7, "answer_lamp": 70}]
    assert token_length_mismatches(rows, tok) == ["x"]


def test_largest_possible_answer_fits_the_completion_budget(tok):
    for cfg in config.DIFFICULTIES.values():
        y_max = cfg["a"][1] * cfg["x"][1] + cfg["b"][1]
        assert len(completion_token_ids(tok, answer_string(y_max))) + 1 <= config.MAX_COMPLETION_TOKENS


def test_digits_are_single_tokens(tok):
    ids = completion_token_ids(tok, answer_string(96))
    pieces = [tok.decode([i]) for i in ids]
    assert "9" in pieces and "6" in pieces, pieces


def test_teacher_forced_tokens_match_sft_and_generation_tokens(tok):
    """prompt_ids + completion_ids must be a prefix of the chat-templated prompt+assistant turn, i.e. the exact
    tokens SFT trains on and that generation emits before <|im_end|>."""
    rows = build_experiment("L3").conflict_eval[:20]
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
    r = build_experiment("L3", n_pool=10).rl_pool[0]
    text = tok.decode(prompt_token_ids(tok, [r["prompt"]])[0])
    assert "<think>" not in text
    assert text.endswith("<|im_start|>assistant\n")
