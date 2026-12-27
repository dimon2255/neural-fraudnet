"""The choices made on validation, and the measurements."""

import json

import numpy as np
import pytest

from fraudnet.evaluation import (
    Choices,
    Costs,
    PlattScaling,
    Scores,
    cheapest_cut,
    choose,
    cost_of,
    expected_cost_rule,
    log_loss,
    measure,
    probability,
)
from fraudnet.evaluation import report as report_module
from fraudnet.metrics import average_precision, count_outcomes


def scored(part="validation", seed=0, rows=600, shift=0.0, sha="a" * 64):
    """Scores of a model that sees fraud too readily: its logits sit about 2 too high."""
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=rows) < 0.08).astype(np.float64)
    logits = rng.normal(size=rows) * 1.5 + 3.0 * labels - 1.0 + shift
    amounts = np.round(rng.gamma(shape=0.6, scale=150.0, size=rows), 2)
    return Scores(part, logits, labels, amounts, sha)


# --------------------------------------------------------------------- choose


def test_choices_are_the_calibration_and_the_cheapest_cut_of_the_validation_part():
    validation = scored()
    costs = Costs(false_alarm=4.0, missed_fraud_fee=9.0)

    choices = choose(validation, costs)

    assert choices.costs == costs
    assert choices.calibration == PlattScaling.fit(validation.labels, validation.logits)
    assert (
        choices.cut
        == cheapest_cut(validation.labels, validation.logits, validation.amounts, costs)[0]
    )


def test_nothing_may_be_chosen_on_the_test_part():
    with pytest.raises(ValueError, match="made on the validation part, not on 'test'"):
        choose(scored(part="test"), Costs())


def test_choices_come_back_from_json_exactly():
    choices = choose(scored(), Costs(false_alarm=3.5, missed_fraud_fee=0.25))

    restored = Choices.from_json(json.loads(json.dumps(choices.to_json())))

    assert restored == choices
    assert choices.to_json()["cut"]["probability"] == pytest.approx(probability(choices.cut))


# -------------------------------------------------------------------- measure


def test_the_basic_figures():
    scores = scored()
    result = measure(scores, choose(scores, Costs()))

    assert result["rows"] == 600
    assert result["frauds"] == int(scores.labels.sum())
    assert result["fraud_rate"] == scores.labels.sum() / 600
    assert result["fraud_amount"] == pytest.approx(scores.amounts[scores.labels == 1].sum())
    assert result["average_precision"] == average_precision(scores.labels, scores.logits)


def test_the_result_is_plain_json_without_nan():
    scores = scored()
    result = measure(scores, choose(scores, Costs()))

    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_the_curve_has_one_point_for_each_fraud_and_each_is_what_its_cut_gives():
    scores = scored()
    curve = measure(scores, choose(scores, Costs()))["precision_recall"]

    assert len(curve["logit"]) == scores.frauds  # no two frauds tie in this case
    assert curve["frauds_caught"] == list(range(1, scores.frauds + 1))
    assert curve["recall"][-1] == 1.0
    for i, cut in enumerate(curve["logit"]):
        counts = count_outcomes(scores.labels, scores.logits >= cut)
        assert curve["flagged"][i] == counts.true_positives + counts.false_positives
        assert curve["frauds_caught"][i] == counts.true_positives
        assert curve["precision"][i] == pytest.approx(counts.precision)
        assert curve["recall"][i] == pytest.approx(counts.recall)


def test_calibration_is_reported_as_scored_and_as_corrected():
    scores = scored()
    choices = choose(scores, Costs())
    calibration = measure(scores, choices)["calibration"]

    raw, corrected = calibration["as_scored"], calibration["corrected"]
    assert raw["expected_frauds"] == pytest.approx(probability(scores.logits).sum())
    assert raw["log_loss"] == log_loss(scores.labels, scores.logits)
    assert corrected["log_loss"] == log_loss(scores.labels, choices.calibration(scores.logits))
    # This model sees fraud too readily. On the rows the correction was fitted
    # on, the corrected probabilities add up to the frauds there were.
    assert raw["expected_frauds"] > 2 * scores.frauds
    assert corrected["expected_frauds"] == pytest.approx(scores.frauds, rel=1e-6)
    assert corrected["log_loss"] < raw["log_loss"]


def test_the_bands_of_the_table_account_for_every_row():
    scores = scored()
    bands = measure(scores, choose(scores, Costs()))["calibration"]["corrected"]["bands"]

    assert [band["low"] for band in bands] == [0.0, 0.001, 0.01, 0.1, 0.5, 0.9]
    assert sum(band["rows"] for band in bands) == scores.rows
    assert sum(band["frauds"] for band in bands) == scores.frauds
    for band in bands:
        if band["rows"]:
            assert band["fraud_rate"] == band["frauds"] / band["rows"]
            assert band["low"] <= band["mean_probability"] <= band["high"]


def test_an_empty_band_is_written_as_null():
    scores = Scores("validation", [9.0, -9.0, 8.0, -8.0], [1, 0, 1, 0], [1.0] * 4, "a" * 64)
    choices = Choices(PlattScaling(1.0, 0.0), cut=0.0, costs=Costs())

    bands = measure(scores, choices)["calibration"]["as_scored"]["bands"]

    middle = bands[3]  # probabilities from 0.1 to 0.5: none here
    assert (middle["rows"], middle["frauds"]) == (0, 0)
    assert middle["mean_probability"] is None and middle["fraud_rate"] is None


def recount(scores, flagged, costs):
    counts = count_outcomes(scores.labels, flagged)
    return {
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "true_negatives": counts.true_negatives,
        "precision": None if np.isnan(counts.precision) else counts.precision,
        "recall": counts.recall,
        "cost": cost_of(scores.labels, scores.amounts, flagged, costs),
    }


def test_each_decision_is_counted_and_priced():
    scores = scored()
    costs = Costs(false_alarm=6.0, missed_fraud_fee=11.0)
    choices = choose(scores, costs)

    decisions = measure(scores, choices)["decisions"]

    corrected = probability(choices.calibration(scores.logits))
    expected = {
        "flag_nothing": np.zeros(scores.rows, dtype=bool),
        "probability_0.5": scores.logits >= 0.0,
        "cheapest_cut": scores.logits >= choices.cut,
        "expected_cost_rule": expected_cost_rule(corrected, scores.amounts, costs),
    }
    assert decisions.keys() == expected.keys()
    for name, flagged in expected.items():
        assert decisions[name] == recount(scores, flagged, costs), name
    assert decisions["flag_nothing"]["cost"] == pytest.approx(
        measure(scores, choices)["fraud_amount"] + 11.0 * scores.frauds
    )
    assert decisions["flag_nothing"]["precision"] is None


def test_the_four_decisions_differ_in_this_case():
    """Otherwise the test above could not tell them apart."""
    scores = scored()
    decisions = measure(scores, choose(scores, Costs()))["decisions"]

    flagged = [d["true_positives"] + d["false_positives"] for d in decisions.values()]
    assert len(set(flagged)) == 4


def test_flagging_at_one_half_uses_the_probability_as_the_model_gave_it():
    """The uncorrected one: that is the cut the training scripts report."""
    scores = scored()
    choices = Choices(PlattScaling(slope=1.0, intercept=-5.0), cut=0.0, costs=Costs())

    at_half = measure(scores, choices)["decisions"]["probability_0.5"]

    flagged = at_half["true_positives"] + at_half["false_positives"]
    assert flagged == int((scores.logits >= 0.0).sum())
    assert flagged != int((choices.calibration(scores.logits) >= 0.0).sum())


def test_a_probability_of_exactly_one_half_is_flagged():
    scores = Scores("validation", [0.0, 2.0, -2.0, -3.0], [1, 1, 0, 0], [5.0] * 4, "a" * 64)
    choices = Choices(PlattScaling(1.0, 0.0), cut=1.0, costs=Costs())

    at_half = measure(scores, choices)["decisions"]["probability_0.5"]

    assert at_half["true_positives"] == 2  # the row with a logit of 0 is one of them
    assert at_half["false_negatives"] == 0


def test_the_expected_cost_rule_uses_the_corrected_probability():
    scores = scored()
    choices = Choices(PlattScaling(slope=1.0, intercept=-5.0), cut=0.0, costs=Costs())

    rule = measure(scores, choices)["decisions"]["expected_cost_rule"]

    corrected = expected_cost_rule(probability(scores.logits - 5.0), scores.amounts, Costs())
    uncorrected = expected_cost_rule(probability(scores.logits), scores.amounts, Costs())
    assert rule["true_positives"] + rule["false_positives"] == corrected.sum()
    assert corrected.sum() != uncorrected.sum()


def test_measuring_the_test_part_chooses_nothing_there():
    """The cut and the calibration come from validation, even where the test part would differ."""
    validation = scored(seed=0)
    test = scored(part="test", seed=1, shift=2.5)  # the model's scores have drifted upwards
    costs = Costs()
    choices = choose(validation, costs)

    result = measure(test, choices)

    best_on_test, lowest_cost = cheapest_cut(test.labels, test.logits, test.amounts, costs)
    at_frozen_cut = result["decisions"]["cheapest_cut"]
    assert best_on_test != choices.cut
    assert at_frozen_cut["cost"] == cost_of(
        test.labels, test.amounts, test.logits >= choices.cut, costs
    )
    assert at_frozen_cut["cost"] > lowest_cost

    corrected = result["calibration"]["corrected"]
    assert corrected["expected_frauds"] == pytest.approx(
        probability(choices.calibration(test.logits)).sum()
    )
    # A calibration fitted on the test part would make these two equal.
    assert corrected["expected_frauds"] > 1.5 * test.frauds


def test_measuring_does_not_change_the_scores_it_is_given():
    scores = scored()
    before = [scores.logits.copy(), scores.labels.copy(), scores.amounts.copy()]

    measure(scores, choose(scores, Costs()))

    for was, now in zip(before, (scores.logits, scores.labels, scores.amounts), strict=True):
        np.testing.assert_array_equal(now, was)


# ------------------------------------------------ the exercises, switched off


def test_the_report_needs_neither_exercise():
    """With both switches off, nothing from the two exercises is called or reported."""
    scores = scored()

    result = measure(scores, choose(scores, Costs()), baseline=scored(seed=0, sha="b" * 64))

    assert "roc_auc" not in result
    assert "average_precision_interval" not in result
    assert "difference_interval" not in result["against_baseline"]


# ------------------------------- the exercises, switched on, with a stand-in


def test_the_area_under_the_roc_curve_is_reported_when_asked_for(monkeypatch):
    scores = scored()
    seen = {}

    def stand_in(labels, logits):
        seen["labels"], seen["logits"] = labels, logits
        return np.float64(0.875)

    monkeypatch.setattr(report_module, "roc_auc", stand_in)

    result = measure(scores, choose(scores, Costs()), with_roc_auc=True)

    assert result["roc_auc"] == 0.875 and type(result["roc_auc"]) is float
    np.testing.assert_array_equal(seen["labels"], scores.labels)
    np.testing.assert_array_equal(seen["logits"], scores.logits)


class RecordingBootstrap:
    """Stands in for `bootstrap_interval`: records how it was called and draws once."""

    def __init__(self):
        self.calls = []

    def __call__(self, statistic, rows, *, rounds, rng, level=0.95):
        draw = int(rng.integers(0, 1_000_000))
        self.calls.append({"statistic": statistic, "rows": rows, "rounds": rounds, "draw": draw})
        whole = statistic(np.arange(rows))
        return whole - 0.25, whole + 0.5


def test_average_precision_gets_an_interval_when_resamples_are_asked_for(monkeypatch):
    scores = scored()
    stand_in = RecordingBootstrap()
    monkeypatch.setattr(report_module, "bootstrap_interval", stand_in)

    result = measure(scores, choose(scores, Costs()), bootstrap=250, seed=7)

    ap = average_precision(scores.labels, scores.logits)
    assert result["average_precision_interval"] == [ap - 0.25, ap + 0.5]
    (call,) = stand_in.calls
    assert (call["rows"], call["rounds"]) == (600, 250)
    assert call["draw"] == int(np.random.default_rng(7).integers(0, 1_000_000))
    # The statistic measures the rows it is handed, labels and scores together.
    chosen = np.random.default_rng(0).integers(0, 600, size=600)
    assert call["statistic"](chosen) == average_precision(
        scores.labels[chosen], scores.logits[chosen]
    )


def test_another_seed_gives_other_resamples(monkeypatch):
    scores = scored()
    choices = choose(scores, Costs())
    draws = []
    for seed in (0, 1):
        stand_in = RecordingBootstrap()
        monkeypatch.setattr(report_module, "bootstrap_interval", stand_in)
        measure(scores, choices, bootstrap=10, seed=seed)
        draws.append(stand_in.calls[0]["draw"])

    assert draws[0] != draws[1]


# ------------------------------------------------------------- the baseline


def test_the_difference_from_a_baseline_is_reported():
    ours = scored(seed=0)
    rng = np.random.default_rng(5)
    theirs = Scores(
        ours.part, ours.logits + rng.normal(size=600) * 2, ours.labels, ours.amounts, "b" * 64
    )

    comparison = measure(ours, choose(ours, Costs()), baseline=theirs)["against_baseline"]

    ap, baseline_ap = (average_precision(ours.labels, s.logits) for s in (ours, theirs))
    assert comparison == {
        "model_sha256": "b" * 64,
        "average_precision": baseline_ap,
        "difference": ap - baseline_ap,
    }
    assert comparison["difference"] > 0.05  # the noisier scores do rank worse


def test_the_difference_gets_an_interval_from_the_same_resamples(monkeypatch):
    ours = scored(seed=0)
    rng = np.random.default_rng(5)
    theirs = Scores(
        ours.part, ours.logits + rng.normal(size=600) * 2, ours.labels, ours.amounts, "b" * 64
    )
    stand_in = RecordingBootstrap()
    monkeypatch.setattr(report_module, "bootstrap_interval", stand_in)

    result = measure(ours, choose(ours, Costs()), bootstrap=40, seed=3, baseline=theirs)

    comparison = result["against_baseline"]
    assert comparison["difference_interval"] == [
        comparison["difference"] - 0.25,
        comparison["difference"] + 0.5,
    ]
    own, difference = stand_in.calls
    assert (difference["rows"], difference["rounds"]) == (600, 40)
    # One generator for the report, continued and not started again.
    expected = np.random.default_rng(3)
    assert [own["draw"], difference["draw"]] == [
        int(expected.integers(0, 1_000_000)),
        int(expected.integers(0, 1_000_000)),
    ]
    # Both models are measured on the same sample of rows.
    chosen = np.random.default_rng(0).integers(0, 600, size=600)
    assert difference["statistic"](chosen) == average_precision(
        ours.labels[chosen], ours.logits[chosen]
    ) - average_precision(ours.labels[chosen], theirs.logits[chosen])


@pytest.mark.parametrize("other", ["labels", "amounts", "part", "rows"])
def test_a_baseline_scored_on_other_rows_is_refused(other):
    ours = scored(seed=0)
    labels, amounts, part, logits = ours.labels.copy(), ours.amounts.copy(), ours.part, ours.logits
    if other == "labels":
        labels[0] = 1 - labels[0]
    elif other == "amounts":
        amounts[0] += 1.0
    elif other == "part":
        part = "test"
    else:
        labels, amounts, logits = labels[:-1], amounts[:-1], logits[:-1]

    with pytest.raises(ValueError, match="not scored on the same rows"):
        measure(
            ours, choose(ours, Costs()), baseline=Scores(part, logits, labels, amounts, "b" * 64)
        )
