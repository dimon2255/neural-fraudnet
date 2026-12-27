"""The evaluation code against scikit-learn, where scikit-learn has the same measure.

The evaluation code is written from scratch, like the engine, and like the
engine it is held against an independent implementation: PyTorch there,
scikit-learn here. Skipped when scikit-learn is not installed.
"""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn import metrics as reference
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from fraudnet.evaluation import (
    PlattScaling,
    log_loss,
    precision_recall_curve,
    probability,
    reliability_table,
)
from fraudnet.metrics import average_precision


def unpenalised_logistic_regression():
    """scikit-learn 1.10 renamed the way to switch the penalty off."""
    try:
        return LogisticRegression(alpha=0.0, tol=1e-12, max_iter=10_000)
    except TypeError:
        return LogisticRegression(penalty=None, tol=1e-12, max_iter=10_000)


def rare_fraud_case(seed, rows=3000, fraud_rate=0.03, decimals=None):
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=rows) < fraud_rate).astype(np.float64)
    logits = rng.normal(size=rows) * 1.5 + 3.0 * labels - 4.0
    if decimals is not None:
        logits = np.round(logits, decimals)
    return labels, logits


@pytest.mark.parametrize("decimals", [None, 1, 0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_curve_matches_scikit_learn(seed, decimals):
    labels, logits = rare_fraud_case(seed, decimals=decimals)

    ours = precision_recall_curve(labels, logits)
    precision, recall, thresholds = reference.precision_recall_curve(labels, logits)

    # scikit-learn lists the cuts from the loosest to the strictest, and adds
    # a last point without a threshold: precision 1 at recall 0.
    np.testing.assert_array_equal(ours.thresholds, thresholds[::-1])
    np.testing.assert_allclose(ours.precision, precision[:-1][::-1], rtol=1e-12)
    np.testing.assert_allclose(ours.recall, recall[:-1][::-1], rtol=1e-12)


@pytest.mark.parametrize("decimals", [None, 1, 0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_average_precision_matches_scikit_learn(seed, decimals):
    labels, logits = rare_fraud_case(seed, decimals=decimals)

    expected = reference.average_precision_score(labels, logits)

    assert average_precision(labels, logits) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_loss_matches_scikit_learn(seed):
    labels, logits = rare_fraud_case(seed)

    expected = reference.log_loss(labels, probability(logits))

    assert log_loss(labels, logits) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_reliability_table_matches_scikit_learn(seed):
    labels, logits = rare_fraud_case(seed, fraud_rate=0.2)
    probabilities = probability(logits * 0.7 + 2.5)  # spread over the whole range
    edges = np.linspace(0.0, 1.0, 11)

    table = [band for band in reliability_table(labels, probabilities, edges=edges) if band.rows]
    fraud_rate, mean_probability = calibration_curve(
        labels, probabilities, n_bins=10, strategy="uniform"
    )

    assert len(table) >= 8  # most bands hold rows, so the comparison means something
    np.testing.assert_allclose([band.fraud_rate for band in table], fraud_rate, rtol=1e-12)
    np.testing.assert_allclose(
        [band.mean_probability for band in table], mean_probability, rtol=1e-12
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("distortion", [(1.0, 0.0), (2.0, 3.0), (0.4, -1.0), (25.0, 60.0)])
def test_platt_scaling_matches_an_unpenalised_logistic_regression(seed, distortion):
    labels, logits = rare_fraud_case(seed)
    scale, shift = distortion
    reported = scale * logits + shift

    ours = PlattScaling.fit(labels, reported)
    theirs = unpenalised_logistic_regression().fit(reported.reshape(-1, 1), labels)

    assert ours.slope == pytest.approx(theirs.coef_[0, 0], rel=1e-4)
    assert ours.intercept == pytest.approx(theirs.intercept_[0], rel=1e-4)
    # Ours is at least as close to the bottom of the loss as theirs.
    assert (
        log_loss(labels, ours(reported))
        <= reference.log_loss(labels, theirs.predict_proba(reported.reshape(-1, 1))[:, 1]) + 1e-12
    )
