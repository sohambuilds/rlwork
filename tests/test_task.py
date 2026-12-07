import pytest

from rl_strategy import config
from rl_strategy.task import answer_string, completion_text, make_prompt, parse_answer, transform


@pytest.mark.parametrize("difficulty", list(config.DIFFICULTIES))
def test_transform_is_bijective_for_every_allowed_a(difficulty):
    cfg = config.DIFFICULTIES[difficulty]
    p = cfg["p"]
    for a in range(cfg["a_min"], cfg["a_max"] + 1):
        for b in (0, 1, p - 1):
            assert sorted(transform(x, a, b, p) for x in range(p)) == list(range(p))


def test_prompt_lists_readings_in_requested_order():
    kl = make_prompt(3, 7, 5, 2, 23, "KL")
    lk = make_prompt(3, 7, 5, 2, 23, "LK")
    assert kl.index("KITE reading: 3") < kl.index("LAMP reading: 7")
    assert lk.index("LAMP reading: 7") < lk.index("KITE reading: 3")
    assert "y = (5 * x + 2) mod 23" in kl
    with pytest.raises(ValueError):
        make_prompt(3, 7, 5, 2, 23, "XX")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<answer>17</answer>", 17),
        ("<ANSWER> 4 </ANSWER>", 4),
        ("blah <answer>1</answer> then <answer>22</answer>", 22),
        ("The answer is 17.", None),
        ("<answer>17", None),
        ("", None),
    ],
)
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_answer_string_round_trips():
    for v in (0, 9, 10, 96):
        assert parse_answer(answer_string(v)) == v


def test_completion_text_handles_trl_formats():
    assert completion_text("x") == "x"
    assert completion_text([{"role": "assistant", "content": "y"}]) == "y"
    assert completion_text({"content": "z"}) == "z"
    assert completion_text([]) == ""
