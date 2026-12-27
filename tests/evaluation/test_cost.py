"""The cost of a decision, the cheapest cut and the expected-cost rule."""

import numpy as np
import pytest

from fraudnet.evaluation import Costs, cheapest_cut, cost_of, expected_cost_rule


def random_case(seed=0, rows=300, decimals=None):
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=rows) < 0.15).astype(np.float64)
    scores = rng.normal(size=rows) + 1.2 * labels
    if decimals is not None:
        scores = np.round(scores, decimals)
    amounts = np.round(rng.gamma(shape=1.0, scale=60.0, size=rows), 2)
    return labels, scores, amounts


def every_cut(labels, scores, amounts, costs):
    """Every cut there is, with its cost, computed the slow and obvious way."""
    cuts = [np.nextafter(scores.max(), np.inf), *np.unique(scores)[::-1]]
    return [(float(cut), cost_of(labels, amounts, scores >= cut, costs)) for cut in cuts]


# ---------------------------------------------------------------------- Costs


def test_the_default_costs_are_the_ones_the_decision_record_names():
    assert Costs() == Costs(false_alarm=10.0, missed_fraud_fee=20.0)


@pytest.mark.parametrize("kwargs", [{"false_alarm": -1}, {"missed_fraud_fee": -0.01}])
def test_costs_cannot_be_negative(kwargs):
    with pytest.raises(ValueError, match="cannot be negative"):
        Costs(**kwargs)


# -------------------------------------------------------------------- cost_of


def test_a_hand_worked_cost():
    labels = [1, 1, 0, 0]
    amounts = [100.0, 5.0, 50.0, 20.0]
    flagged = [True, False, True, False]

    # One fraud missed: 5 + 20. One genuine row flagged: 10.
    assert cost_of(labels, amounts, flagged, Costs(10.0, 20.0)) == 35.0


def test_flagging_nothing_costs_every_fraud_and_its_fee():
    labels, _, amounts = random_case()
    nothing = np.zeros(len(labels), dtype=bool)

    cost = cost_of(labels, amounts, nothing, Costs(10.0, 20.0))

    assert cost == pytest.approx(amounts[labels == 1].sum() + 20.0 * labels.sum())


def test_flagging_everything_costs_one_false_alarm_per_genuine_row():
    labels, _, amounts = random_case()
    everything = np.ones(len(labels), dtype=bool)

    assert cost_of(labels, amounts, everything, Costs(7.0, 20.0)) == 7.0 * (1 - labels).sum()


def test_each_price_is_charged_for_its_own_kind_of_mistake():
    labels = [1, 1, 0, 0, 0]
    amounts = [3.0, 4.0, 5.0, 6.0, 7.0]
    flagged = [False, True, True, True, False]  # one fraud missed, two false alarms

    assert cost_of(labels, amounts, flagged, Costs(false_alarm=1.0, missed_fraud_fee=0.0)) == 5.0
    assert (
        cost_of(labels, amounts, flagged, Costs(false_alarm=0.0, missed_fraud_fee=100.0)) == 103.0
    )


def test_only_the_amounts_of_missed_frauds_count():
    labels, scores, amounts = random_case()
    flagged = scores >= 0.5
    costs = Costs()
    missed = (labels == 1) & ~flagged

    others_changed = np.where(missed, amounts, amounts * 3 + 1)
    missed_changed = np.where(missed, amounts + 1, amounts)

    assert cost_of(labels, others_changed, flagged, costs) == cost_of(
        labels, amounts, flagged, costs
    )
    assert cost_of(labels, missed_changed, flagged, costs) == pytest.approx(
        cost_of(labels, amounts, flagged, costs) + missed.sum()
    )


@pytest.mark.parametrize(
    "labels, amounts, flagged, message",
    [
        ([1, 0], [1.0], [True, False], "2 labels but 1 amounts"),
        ([1, 0], [1.0, 2.0], [True], "2 labels but 1 decisions"),
        ([1, 2], [1.0, 2.0], [True, False], "labels must be 0 or 1"),
        ([1, 0], [1.0, -2.0], [True, False], "not negative"),
        ([1, 0], [1.0, float("nan")], [True, False], "not negative"),
    ],
)
def test_cost_of_refuses_columns_that_do_not_fit(labels, amounts, flagged, message):
    with pytest.raises(ValueError, match=message):
        cost_of(labels, amounts, flagged, Costs())


# --------------------------------------------------------------- cheapest_cut


def test_a_hand_worked_cheapest_cut():
    labels = [1, 0, 0, 1]
    scores = [0.9, 0.8, 0.7, 0.6]
    amounts = [100.0, 55.0, 55.0, 1.0]

    # Fee 20: flag nothing 141; cut 0.9: 21; cut 0.8: 31; cut 0.7: 41; cut 0.6: 20.
    assert cheapest_cut(labels, scores, amounts, Costs(10.0, 20.0)) == (0.6, 20.0)
    # Fee 5: flag nothing 111; cut 0.9: 6; cut 0.8: 16; cut 0.7: 26; cut 0.6: 20.
    assert cheapest_cut(labels, scores, amounts, Costs(10.0, 5.0)) == (0.9, 6.0)


@pytest.mark.parametrize("decimals", [None, 1, 0])
@pytest.mark.parametrize("costs", [Costs(), Costs(1.0, 0.0), Costs(200.0, 20.0), Costs(0.5, 50.0)])
def test_no_cut_is_cheaper_than_the_one_returned(decimals, costs):
    labels, scores, amounts = random_case(seed=1, decimals=decimals)

    cut, cost = cheapest_cut(labels, scores, amounts, costs)

    tried = every_cut(labels, scores, amounts, costs)
    assert cost == pytest.approx(min(c for _, c in tried))
    assert cost == pytest.approx(cost_of(labels, amounts, scores >= cut, costs))
    # Of the cuts that cost the same, the highest is returned.
    assert cut == max(c for c, value in tried if value == pytest.approx(cost))


def test_when_no_alarm_pays_for_itself_nothing_is_flagged():
    labels, scores, amounts = random_case(seed=2)
    # A genuine row on top: any cut that catches a fraud now raises a false alarm too.
    labels, scores, amounts = (
        np.r_[0.0, labels],
        np.r_[scores.max() + 1, scores],
        np.r_[5.0, amounts],
    )

    cut, cost = cheapest_cut(labels, scores, amounts, Costs(false_alarm=1e9, missed_fraud_fee=0.0))

    assert np.isfinite(cut) and cut > scores.max()
    assert not (scores >= cut).any()
    assert cost == pytest.approx(amounts[labels == 1].sum())


def test_a_fraud_on_top_is_worth_flagging_even_when_a_false_alarm_is_ruinous():
    labels = [1, 0, 1]
    scores = [0.9, 0.5, 0.1]

    cut, cost = cheapest_cut(labels, scores, [7.0, 1.0, 3.0], Costs(false_alarm=1e9))

    assert (cut, cost) == (0.9, 23.0)  # the second fraud is missed: 3 + 20


def test_when_there_is_no_fraud_nothing_is_flagged():
    cut, cost = cheapest_cut([0, 0, 0], [0.3, 0.9, 0.1], [5.0, 5.0, 5.0], Costs())

    assert cut > 0.9 and cost == 0.0


def test_of_cuts_that_cost_the_same_the_highest_is_returned():
    """With false alarms free, every cut below the last fraud costs nothing."""
    labels = [1, 0, 1, 0, 0]
    scores = [5.0, 4.0, 3.0, 2.0, 1.0]

    cut, cost = cheapest_cut(labels, scores, [9.0] * 5, Costs(false_alarm=0.0))

    assert (cut, cost) == (3.0, 0.0)


def test_costs_that_tie_only_up_to_rounding_still_give_the_highest_cut():
    """Cutting at 0.516 and at -0.35 both cost 10. Subtracting running sums gives one of them
    as 10.000000000000002, and a plain comparison would then prefer the lower cut."""
    labels = [0, 1, 1]
    scores = [0.199, -0.35, 0.516]
    amounts = [20.0, 10.0, 9.99]
    costs = Costs(false_alarm=10.0, missed_fraud_fee=0.0)

    cut, cost = cheapest_cut(labels, scores, amounts, costs)

    assert cut == 0.516
    assert cost == pytest.approx(10.0, abs=1e-9)
    assert cost_of(labels, amounts, np.array(scores) >= cut, costs) == pytest.approx(10.0)


def test_the_cut_that_flags_nothing_is_the_smallest_number_above_the_highest_score():
    """It is applied to other rows later, where a higher score may turn up and should be flagged."""
    cut, _ = cheapest_cut([0, 0, 0], [0.3, 0.9, 0.1], [5.0, 5.0, 5.0], Costs())

    assert cut == np.nextafter(0.9, np.inf)


def test_rows_with_the_same_score_are_flagged_together():
    labels = [1, 0, 0, 0]
    scores = [1.0, 1.0, 1.0, 0.0]
    amounts = [5.0, 1.0, 1.0, 1.0]

    # Catching the fraud saves 25 and brings two false alarms with it: 20.
    assert cheapest_cut(labels, scores, amounts, Costs(10.0, 20.0)) == (1.0, 20.0)
    # At 13 each the two false alarms cost more than the fraud, so nothing is flagged.
    cut, cost = cheapest_cut(labels, scores, amounts, Costs(13.0, 20.0))
    assert cut > 1.0 and cost == 25.0


def test_the_cheapest_cut_does_not_depend_on_the_order_of_the_rows():
    labels, scores, amounts = random_case(seed=3, decimals=1)
    shuffle = np.random.default_rng(0).permutation(len(labels))

    ordered = cheapest_cut(labels, scores, amounts, Costs())
    shuffled = cheapest_cut(labels[shuffle], scores[shuffle], amounts[shuffle], Costs())

    assert shuffled == pytest.approx(ordered)


def test_a_dearer_false_alarm_never_lowers_the_cut():
    labels, scores, amounts = random_case(seed=4)

    cuts = [
        cheapest_cut(labels, scores, amounts, Costs(false_alarm=price))[0]
        for price in (0.5, 2.0, 10.0, 50.0, 500.0)
    ]

    assert cuts == sorted(cuts)
    assert cuts[0] < cuts[-1]


@pytest.mark.parametrize(
    "labels, scores, amounts, message",
    [
        ([1, 0], [0.5], [1.0, 1.0], "2 labels but 1 scores"),
        ([1, 0], [0.5, float("nan")], [1.0, 1.0], "scores must be numbers"),
        ([], [], [], "at least one"),
    ],
)
def test_cheapest_cut_refuses_columns_that_do_not_fit(labels, scores, amounts, message):
    with pytest.raises(ValueError, match=message):
        cheapest_cut(labels, scores, amounts, Costs())


# --------------------------------------------------------- expected_cost_rule


def test_the_rule_flags_from_the_probability_the_docstring_works_out():
    costs = Costs(false_alarm=10.0, missed_fraud_fee=20.0)

    # Amount 10: p * 30 > (1 - p) * 10 from p = 0.25.
    np.testing.assert_array_equal(
        expected_cost_rule([0.24, 0.25, 0.26], [10.0, 10.0, 10.0], costs), [False, False, True]
    )
    # Amount 1,000: p * 1020 > (1 - p) * 10 from p = 10 / 1030 = 0.0097.
    np.testing.assert_array_equal(
        expected_cost_rule([0.0096, 0.0098], [1000.0, 1000.0], costs), [False, True]
    )


def test_the_rule_picks_the_cheaper_side_for_every_row():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=2000)
    amounts = rng.gamma(1.0, 80.0, size=2000)
    costs = Costs(false_alarm=7.0, missed_fraud_fee=3.0)

    flagged = expected_cost_rule(p, amounts, costs)

    let_through = p * (amounts + 3.0)
    stop = (1 - p) * 7.0
    np.testing.assert_array_equal(flagged, let_through > stop)
    assert 0.2 < flagged.mean() < 0.99  # both sides occur


def test_a_larger_amount_is_stopped_on_thinner_evidence():
    amounts = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
    p = np.linspace(0, 1, 2001)

    first_flagged = [
        p[expected_cost_rule(p, np.full_like(p, amount), Costs())].min() for amount in amounts
    ]

    assert first_flagged == sorted(first_flagged, reverse=True)
    assert first_flagged[0] > 0.3 and first_flagged[-1] < 0.002


def test_a_fraud_that_would_cost_nothing_is_never_stopped():
    costs = Costs(false_alarm=10.0, missed_fraud_fee=0.0)

    assert not expected_cost_rule([1.0], [0.0], costs).any()
    assert expected_cost_rule([1.0], [0.01], costs).all()


def test_with_honest_probabilities_the_rule_beats_the_best_single_cut():
    """The rule uses the amount and a single cut cannot, so it should cost less.

    The probabilities here are exactly right for the labels, which is the
    condition the rule depends on.
    """
    rng = np.random.default_rng(1)
    rows = 100_000
    p = rng.beta(0.2, 6.0, size=rows)
    labels = (rng.uniform(size=rows) < p).astype(float)
    amounts = np.round(rng.gamma(shape=0.5, scale=200.0, size=rows), 2)
    costs = Costs()

    rule = cost_of(labels, amounts, expected_cost_rule(p, amounts, costs), costs)
    _, single_cut = cheapest_cut(labels, p, amounts, costs)
    nothing = cost_of(labels, amounts, np.zeros(rows, dtype=bool), costs)

    assert rule < 0.97 * single_cut < 0.97 * nothing


@pytest.mark.parametrize(
    "p, amounts, message",
    [
        ([0.5], [1.0, 2.0], "1 probabilities but 2 amounts"),
        ([1.5], [1.0], "between 0 and 1"),
        ([-0.1], [1.0], "between 0 and 1"),
        ([float("nan")], [1.0], "between 0 and 1"),
    ],
)
def test_the_rule_takes_probabilities(p, amounts, message):
    with pytest.raises(ValueError, match=message):
        expected_cost_rule(p, amounts, Costs())
