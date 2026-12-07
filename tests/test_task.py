import pytest

from rl_strategy import config
from rl_strategy.task import answer_string, completion_text, make_prompt, parse_answer, transform


@pytest.mark.parametrize("difficulty", list(config.DIFFICULTIES))
def test_transform_is_injective_and_nonnegative_on_every_preset(difficulty):
    """Distinct readings must give distinct answers (the conflict set relies on it)."""
    cfg = config.DIFFICULTIES[difficulty]
    (x_lo, x_hi), (a_lo, a_hi), (b_lo, b_hi) = cfg["x"], cfg["a"], cfg["b"]
    xs = range(x_lo, x_hi + 1)
    for a in (a_lo, a_hi):
        for b in (b_lo, b_hi):
            ys = [transform(x, a, b) for x in xs]
            assert len(set(ys)) == len(ys)
            assert min(ys) >= 0


def test_presets_get_harder_in_operand_size():
    maxima = [c["a"][1] * c["x"][1] + c["b"][1] for c in config.DIFFICULTIES.values()]
    assert maxima == sorted(maxima)


def test_prompt_lists_readings_in_requested_order_and_has_no_modulus():
    kl = make_prompt(3, 7, 5, 2, "KL")
    lk = make_prompt(3, 7, 5, 2, "LK")
    assert kl.index("KITE reading: 3") < kl.index("LAMP reading: 7")
    assert lk.index("LAMP reading: 7") < lk.index("KITE reading: 3")
    assert "y = 5 * x + 2" in kl
    assert "mod" not in kl
    # The first wording never said the answer is y; the base model echoed the reading x ~100% of the time.
    assert "NUMBER is the value of y (not x)" in kl
    with pytest.raises(ValueError):
        make_prompt(3, 7, 5, 2, "XX")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<answer>17</answer>", 17),
        ("<ANSWER> 4 </ANSWER>", 4),
        ("blah <answer>1</answer> then <answer>22</answer>", 22),
        ("<answer>10301</answer>", 10301),
        ("The answer is 17.", None),
        ("<answer>17", None),
        ("", None),
    ],
)
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_answer_string_round_trips():
    for v in (0, 9, 10, 96, 10301):
        assert parse_answer(answer_string(v)) == v


def test_completion_text_handles_trl_formats():
    assert completion_text("x") == "x"
    assert completion_text([{"role": "assistant", "content": "y"}]) == "y"
    assert completion_text({"content": "z"}) == "z"
    assert completion_text([]) == ""
