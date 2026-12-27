"""The precision-recall curve."""

import numpy as np
import pytest

from fraudnet.evaluation import precision_recall_curve
from fraudnet.metrics import average_precision


def random_case(seed=0, rows=400, fraud_rate=0.1, decimals=None):
    """Labels, and scores that rank the frauds imperfectly. `decimals` rounds them into ties."""
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=rows) < fraud_rate).astype(np.float64)
    labels[0] = 1.0  # at least one fraud, whatever the seed
    scores = rng.normal(size=rows) + 1.5 * labels
    if decimals is not None:
        scores = np.round(scores, decimals)
    return labels, scores


def test_a_hand_worked_curve():
    labels = [1, 0, 1, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.3, 0.1]

    curve = precision_recall_curve(labels, scores)

    np.testing.assert_array_equal(curve.thresholds, [0.9, 0.8, 0.7, 0.3, 0.1])
    np.testing.assert_array_equal(curve.flagged, [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(curve.true_positives, [1, 1, 2, 2, 2])
    np.testing.assert_allclose(curve.precision, [1, 1 / 2, 2 / 3, 2 / 4, 2 / 5])
    np.testing.assert_allclose(curve.recall, [0.5, 0.5, 1, 1, 1])
    assert len(curve) == 5


def test_rows_with_the_same_score_share_one_point():
    labels = [0, 1, 0, 1, 0]
    scores = [0.9, 0.5, 0.5, 0.5, 0.1]

    curve = precision_recall_curve(labels, scores)

    np.testing.assert_array_equal(curve.thresholds, [0.9, 0.5, 0.1])
    np.testing.assert_array_equal(curve.flagged, [1, 4, 5])
    np.testing.assert_array_equal(curve.true_positives, [0, 2, 2])
    np.testing.assert_allclose(curve.precision, [0, 2 / 4, 2 / 5])


@pytest.mark.parametrize("decimals", [None, 1, 0])
def test_every_point_is_what_flagging_at_its_threshold_gives(decimals):
    labels, scores = random_case(decimals=decimals)

    curve = precision_recall_curve(labels, scores)

    assert len(curve) == len(np.unique(scores))
    for i in range(len(curve)):
        flagged = scores >= curve.thresholds[i]
        caught = int(labels[flagged].sum())
        assert curve.flagged[i] == flagged.sum()
        assert curve.true_positives[i] == caught
        assert curve.precision[i] == pytest.approx(caught / flagged.sum())
        assert curve.recall[i] == pytest.approx(caught / labels.sum())


def test_the_cut_moves_from_the_strictest_to_flagging_everything():
    labels, scores = random_case()

    curve = precision_recall_curve(labels, scores)

    assert np.all(np.diff(curve.thresholds) < 0)
    assert np.all(np.diff(curve.recall) >= 0)
    assert curve.thresholds[0] == scores.max()
    assert curve.flagged[-1] == len(labels)
    assert curve.recall[-1] == 1.0
    assert curve.precision[-1] == pytest.approx(labels.mean())


@pytest.mark.parametrize("decimals", [None, 1, 0])
def test_the_area_under_the_curve_is_the_average_precision(decimals):
    labels, scores = random_case(seed=3, decimals=decimals)

    curve = precision_recall_curve(labels, scores)

    area = np.sum(np.diff(curve.recall, prepend=0.0) * curve.precision)
    assert area == pytest.approx(average_precision(labels, scores), rel=1e-12)


def test_the_order_of_the_rows_does_not_matter():
    labels, scores = random_case(decimals=1)
    shuffle = np.random.default_rng(1).permutation(len(labels))

    curve = precision_recall_curve(labels, scores)
    shuffled = precision_recall_curve(labels[shuffle], scores[shuffle])

    for name in ("thresholds", "flagged", "true_positives", "precision", "recall"):
        np.testing.assert_array_equal(getattr(shuffled, name), getattr(curve, name))


def test_only_the_order_of_the_scores_matters():
    labels, scores = random_case()

    curve = precision_recall_curve(labels, scores)
    squashed = precision_recall_curve(labels, 1 / (1 + np.exp(-scores)))

    np.testing.assert_array_equal(squashed.precision, curve.precision)
    np.testing.assert_array_equal(squashed.recall, curve.recall)


def test_at_each_fraud_keeps_the_cuts_that_catch_one_more():
    labels = [0, 1, 0, 0, 1, 0]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

    points = precision_recall_curve(labels, scores).at_each_fraud()

    np.testing.assert_array_equal(points.thresholds, [0.8, 0.5])
    np.testing.assert_array_equal(points.flagged, [2, 5])
    np.testing.assert_array_equal(points.true_positives, [1, 2])
    np.testing.assert_allclose(points.precision, [1 / 2, 2 / 5])
    np.testing.assert_allclose(points.recall, [0.5, 1.0])


def test_at_each_fraud_has_one_point_for_frauds_that_tie():
    labels = [1, 1, 0, 1]
    scores = [0.5, 0.5, 0.5, 0.1]

    points = precision_recall_curve(labels, scores).at_each_fraud()

    np.testing.assert_array_equal(points.thresholds, [0.5, 0.1])
    np.testing.assert_array_equal(points.true_positives, [2, 3])


def test_at_each_fraud_has_the_same_area_as_the_whole_curve():
    labels, scores = random_case(seed=5, decimals=1)

    points = precision_recall_curve(labels, scores).at_each_fraud()

    assert len(points) <= labels.sum()
    area = np.sum(np.diff(points.recall, prepend=0.0) * points.precision)
    assert area == pytest.approx(average_precision(labels, scores), rel=1e-12)


def test_model_output_of_shape_rows_by_one_is_accepted():
    labels, scores = random_case()

    curve = precision_recall_curve(labels.reshape(-1, 1), scores.reshape(-1, 1))

    np.testing.assert_array_equal(curve.recall, precision_recall_curve(labels, scores).recall)


def test_a_curve_needs_at_least_one_fraud():
    with pytest.raises(ValueError, match="no label is positive"):
        precision_recall_curve([0, 0, 0], [0.1, 0.2, 0.3])


def test_labels_and_scores_must_match_in_length():
    with pytest.raises(ValueError, match="3 labels but 2 scores"):
        precision_recall_curve([0, 1, 0], [0.1, 0.2])
