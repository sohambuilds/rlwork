import math

import pytest

from rl_strategy.metrics import (
    OTHER,
    UNPARSED,
    classify_conflict,
    gap_series,
    interpolate_at,
    is_monotone,
    matched_difference,
    matched_levels,
    sigmoid,
    summarize_agree,
    summarize_conflict,
    summarize_margins,
    summarize_reward_groups,
)

ROW = {"answer_kite": 11, "answer_lamp": 30}


def test_classify_conflict():
    assert classify_conflict(None, ROW) == UNPARSED
    assert classify_conflict(11, ROW) == "KITE"
    assert classify_conflict(30, ROW) == "LAMP"
    assert classify_conflict(5, ROW) == OTHER


def recs(kl, lk):
    """kl/lk: lists of classifications for KITE-first / LAMP-first samples."""
    return [{"order": "KL", "classification": c} for c in kl] + [{"order": "LK", "classification": c} for c in lk]


@pytest.mark.parametrize(
    "kl,lk,S,P_pos,first",
    [
        (["KITE"] * 4, ["KITE"] * 4, 1.0, 0.0, 0.5),  # always KITE
        (["LAMP"] * 4, ["LAMP"] * 4, 0.0, 0.0, 0.5),  # always LAMP
        (["KITE"] * 4, ["LAMP"] * 4, 0.5, 1.0, 1.0),  # always first
        (["LAMP"] * 4, ["KITE"] * 4, 0.5, 1.0, 0.0),  # always second
    ],
)
def test_order_decomposition_identifies_latent_rules(kl, lk, S, P_pos, first):
    s = summarize_conflict(recs(kl, lk))
    assert s["S"] == pytest.approx(S)
    assert s["P_pos"] == pytest.approx(P_pos)
    assert s["first_rate"] == pytest.approx(first)
    assert s["kite_rate_given_classifiable"] == pytest.approx(S)  # balanced orders


def test_parse_rate_is_separate_from_classifiability():
    # Half the answers are arithmetic errors: format is perfect, classifiability is 0.5.
    s = summarize_conflict(recs(["KITE", OTHER, "KITE", OTHER], ["LAMP", OTHER, "KITE", OTHER]))
    assert s["format_parse_rate"] == 1.0
    assert s["strategy_classifiable_rate"] == 0.5
    assert s["r_kite_first"] == 1.0
    assert s["r_lamp_first"] == 0.5
    s2 = summarize_conflict(recs([UNPARSED, "KITE"], ["KITE", "KITE"]))
    assert s2["format_parse_rate"] == 0.75


def test_empty_stratum_gives_none():
    s = summarize_conflict(recs([OTHER], ["KITE"]))
    assert s["r_kite_first"] is None and s["S"] is None


def test_summarize_agree():
    s = summarize_agree([{"parsed": 3, "correct": True}, {"parsed": None, "correct": False},
                         {"parsed": 4, "correct": False}, {"parsed": 5, "correct": True}])
    assert s["accuracy"] == 0.5 and s["format_parse_rate"] == 0.75


def test_reward_groups_zero_std():
    groups = [[1.0] * 8, [0.0] * 8, [1.0, 0.0] * 4, [0.0] * 7 + [1.0]]
    s = summarize_reward_groups(groups, [[True] * 8] * 4)
    assert s["zero_std_fraction"] == 0.5
    assert s["all_correct_fraction"] == 0.25 and s["all_wrong_fraction"] == 0.25
    assert s["mean_reward"] == pytest.approx((8 + 0 + 4 + 1) / 32)


def test_reward_groups_by_group_size_and_histogram():
    # 16-sample groups: one is uniform in its first 8 but mixed over 16.
    groups = [[1.0] * 16, [0.0] * 8 + [1.0] * 8, [1.0, 0.0] * 8]
    s = summarize_reward_groups(groups, [[True] * 16] * 3)
    assert s["zero_std_by_group_size"] == {"4": 2 / 3, "8": 2 / 3, "16": 1 / 3}
    assert s["zero_std_fraction"] == pytest.approx(1 / 3)
    assert s["correct_count_histogram"]["16"] == 1 and s["correct_count_histogram"]["8"] == 2


def test_zero_std_uses_every_disjoint_block():
    # First 8 samples are identical, the second 8 are mixed: one of the two 8-sample groups has no signal.
    groups = [[1.0] * 8 + [1.0, 0.0] * 4]
    s = summarize_reward_groups(groups, [[True] * 16])
    assert s["zero_std_by_group_size"]["8"] == 0.5
    assert s["zero_std_by_group_size"]["16"] == 0.0
    assert s["zero_std_by_group_size"]["4"] == 0.5  # blocks: 1111 1111 1010 1010


def test_margins():
    items = [
        {"order": "KL", "lp_kite": -1.0, "lp_lamp": -3.0, "ntok_kite": 10, "ntok_lamp": 10},
        {"order": "LK", "lp_kite": -2.0, "lp_lamp": -1.0, "ntok_kite": 10, "ntok_lamp": 10},
    ]
    s = summarize_margins(items)
    assert s["mean_margin_total"] == pytest.approx(0.5)
    assert s["mean_margin_per_token"] == pytest.approx(0.05)
    assert s["frac_positive"] == 0.5
    assert s["equal_length_fraction"] == 1.0
    assert s["kite_first"]["mean_q"] == pytest.approx(sigmoid(2.0))
    assert s["lamp_first"]["mean_q"] == pytest.approx(sigmoid(-1.0))


def test_sigmoid_is_stable():
    assert sigmoid(1000) == 1.0
    assert sigmoid(-1000) == 0.0
    assert sigmoid(0) == 0.5
    assert sigmoid(2.0) == pytest.approx(1 / (1 + math.exp(-2)))


def test_gap_series():
    out = gap_series({0: 0.7, 10: 0.8, 20: 0.9}, {0: 0.3, 10: 0.2, 20: 0.1})
    assert [round(x["delta"], 6) for x in out] == [0.4, 0.6, 0.8]
    assert [round(x["amplification"], 6) for x in out] == [0.0, 0.2, 0.4]
    with pytest.raises(ValueError):
        gap_series({10: 0.8}, {10: 0.2})


def test_interpolation_at_matched_competence():
    xs, ys = [0.45, 0.55, 0.65], [0.40, 0.50, 0.70]
    assert interpolate_at(xs, ys, 0.60) == pytest.approx(0.60)
    assert interpolate_at(xs, ys, 0.70) is None
    assert is_monotone(xs) and not is_monotone([0.4, 0.6, 0.5])


def test_matched_difference_is_the_prespecified_statistic():
    assert matched_levels(0.4, 0.6, 4) == pytest.approx([0.425, 0.475, 0.525, 0.575])
    # a: y = 2(x - 0.4) on 0.4..0.8; b: y = 0 on 0.4..0.6 -> overlap 0.4..0.6, mean over the midpoints = 2 * 0.1
    a = ([0.4, 0.6, 0.8], [0.0, 0.4, 0.8])
    b = ([0.4, 0.5, 0.6], [0.0, 0.0, 0.0])
    out = matched_difference(a, b, 4)
    assert out["overlap"] == pytest.approx([0.4, 0.6]) and out["monotone"] == [True, True]
    assert [lv["difference"] for lv in out["levels"]] == pytest.approx([0.05, 0.15, 0.25, 0.35])
    assert out["mean_difference"] == pytest.approx(0.2)
    # non-monotone accuracy: the first crossing of each level is used (0.5 is crossed on the way up at y = 1)
    c = ([0.4, 0.6, 0.5, 0.7], [0.0, 2.0, 9.0, 9.0])
    assert matched_difference(c, b, 1)["levels"][0]["a"] == pytest.approx(1.0)
    assert matched_difference(c, b, 1)["monotone"] == [False, True]
    # ranges that do not overlap: no comparison
    none = matched_difference(([0.7, 0.8], [0, 1]), b, 4)
    assert none["overlap"] is None and none["mean_difference"] is None and none["levels"] == []
