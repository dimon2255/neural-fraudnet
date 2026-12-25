"""The ranking measures, checked against hand-worked cases and a brute-force reference."""

import numpy as np
import pytest

from fraudnet.metrics import average_precision, confusion_counts


def brute_force_average_precision(labels, scores):
    """The definition, written the slow way: one pass over the data per threshold."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    positives = labels.sum()
    total, previous_recall = 0.0, 0.0
    for threshold in sorted(set(scores.tolist()), reverse=True):
        flagged = scores >= threshold
        caught = labels[flagged].sum()
        precision, recall = caught / flagged.sum(), caught / positives
        total += (recall - previous_recall) * precision
        previous_recall = recall
    return total


def test_a_perfect_ranking_scores_one():
    assert average_precision([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_a_hand_worked_ranking():
    # Sorted by score: 1, 0, 1, 0. Recall rises at rank 1 (precision 1/1) and
    # at rank 3 (precision 2/3), by one half each time.
    labels, scores = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]

    assert average_precision(labels, scores) == pytest.approx(0.5 * 1.0 + 0.5 * (2 / 3))


def test_the_worst_ranking_of_one_positive():
    # The only fraud has the lowest score of four rows: precision is 1/4 when it is caught.
    assert average_precision([0, 0, 0, 1], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.25)


def test_tied_scores_are_one_threshold():
    # All four rows share a score, so the only cut flags everything: precision 2/4.
    assert average_precision([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_the_order_of_the_rows_does_not_matter():
    rng = np.random.default_rng(3)
    labels = (rng.uniform(size=200) < 0.1).astype(float)
    scores = np.round(rng.normal(size=200), 1)  # rounding creates ties
    shuffle = rng.permutation(200)

    assert average_precision(labels[shuffle], scores[shuffle]) == pytest.approx(
        average_precision(labels, scores), rel=1e-12
    )


@pytest.mark.parametrize("seed", range(5))
def test_matches_the_brute_force_definition_with_ties(seed):
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=300) < 0.05).astype(float)
    labels[0] = 1.0  # at least one positive
    scores = np.round(rng.normal(size=300) + 2.0 * labels, 1)

    assert average_precision(labels, scores) == pytest.approx(
        brute_force_average_precision(labels, scores), rel=1e-12
    )


def test_logits_and_probabilities_give_the_same_value():
    rng = np.random.default_rng(4)
    labels = (rng.uniform(size=500) < 0.05).astype(float)
    logits = rng.normal(size=500) + labels
    probabilities = 1.0 / (1.0 + np.exp(-logits))

    assert average_precision(labels, logits) == pytest.approx(
        average_precision(labels, probabilities), rel=1e-12
    )


def test_a_random_ranking_scores_about_the_positive_rate():
    rng = np.random.default_rng(5)
    labels = (rng.uniform(size=200_000) < 0.01).astype(float)
    scores = rng.uniform(size=200_000)

    assert average_precision(labels, scores) == pytest.approx(labels.mean(), rel=0.15)


def test_column_shaped_model_output_is_accepted():
    labels = np.array([[1.0], [0.0], [1.0], [0.0]])
    scores = np.array([[0.9], [0.8], [0.7], [0.6]])

    assert average_precision(labels, scores) == pytest.approx(0.5 + 1 / 3)


def test_average_precision_rejects_input_it_cannot_score():
    with pytest.raises(ValueError, match="no label is positive"):
        average_precision([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError, match="labels but"):
        average_precision([0, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="0 or 1"):
        average_precision([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match="NaN"):
        average_precision([0, 1], [0.1, float("nan")])


def test_confusion_counts_at_a_threshold():
    labels = [1, 1, 1, 0, 0, 0, 0]
    scores = [0.9, 0.6, 0.2, 0.7, 0.4, 0.3, 0.1]

    counts = confusion_counts(labels, scores, threshold=0.5)

    assert (counts.true_positives, counts.false_positives) == (2, 1)
    assert (counts.false_negatives, counts.true_negatives) == (1, 3)
    assert counts.precision == pytest.approx(2 / 3)
    assert counts.recall == pytest.approx(2 / 3)


def test_a_score_equal_to_the_threshold_is_flagged():
    counts = confusion_counts([1, 0], [0.5, 0.5], threshold=0.5)

    assert (counts.true_positives, counts.false_positives) == (1, 1)


def test_precision_is_undefined_when_nothing_is_flagged():
    counts = confusion_counts([1, 0], [0.1, 0.2], threshold=0.5)

    assert np.isnan(counts.precision)
    assert counts.recall == 0.0
