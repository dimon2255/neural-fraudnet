"""Mini-batch training: it learns rare positives, repeats from a seed, and measures honestly."""

import numpy as np
import pytest

from fraudnet.engine import MLP, Adam, Tensor, bce_with_logits
from fraudnet.metrics import average_precision
from fraudnet.training import evaluate, fit, predict_logits, train_one_epoch


def rare_positive_problem(rng, rows=6000, positive_rate=0.03):
    """Positives are the rare rows far from the centre, in every direction.

    They surround the genuine rows, so no straight line separates the classes.
    Two of the four features carry the signal and two are noise.
    """
    x = rng.normal(size=(rows, 4))
    squared_radius = (x[:, :2] ** 2).sum(axis=1)
    # For two standard normal features, P(squared radius > c) = exp(-c / 2).
    y = (squared_radius > -2.0 * np.log(positive_rate)).astype(np.float64).reshape(-1, 1)
    return x, y


def run(seed, epochs=30, pos_weight=1.0, hidden_sizes=(16, 16)):
    rng = np.random.default_rng(seed)
    x, y = rare_positive_problem(rng)
    x_train, y_train, x_val, y_val = x[:4000], y[:4000], x[4000:], y[4000:]
    model = MLP(in_features=4, hidden_sizes=hidden_sizes, rng=rng)
    history = fit(
        model,
        Adam(model.parameters(), lr=0.01),
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=epochs,
        batch_size=256,
        rng=rng,
        pos_weight=pos_weight,
    )
    return model, history, (x_val, y_val)


def test_fit_learns_to_rank_rare_positives_on_held_out_rows():
    _, history, (_, y_val) = run(seed=0)

    assert y_val.mean() < 0.05  # a random ranking would score about this
    assert history[-1].validation_average_precision > 0.8
    assert history[-1].validation_loss < 0.5 * history[0].validation_loss
    assert history[-1].train_loss < 0.5 * history[0].train_loss


def test_without_a_hidden_layer_the_same_training_cannot_rank_them():
    """The control: the result above comes from the hidden layers, not from the loop.

    A straight line still beats chance here, because the rows furthest along
    any one direction are far from the centre and so are positives. It ranks
    those few correctly and misses the rest.
    """
    _, history, _ = run(seed=0, hidden_sizes=())

    assert history[-1].validation_average_precision < 0.4


def test_the_same_seed_reproduces_the_run_exactly():
    def measures(history):
        return [(r.train_loss, r.validation_loss, r.validation_average_precision) for r in history]

    assert measures(run(seed=1, epochs=3)[1]) == measures(run(seed=1, epochs=3)[1])
    assert measures(run(seed=1, epochs=3)[1]) != measures(run(seed=2, epochs=3)[1])


def test_history_has_one_numbered_entry_per_epoch_and_report_sees_each():
    rng = np.random.default_rng(3)
    x, y = rare_positive_problem(rng, rows=600, positive_rate=0.05)
    model = MLP(in_features=4, hidden_sizes=[4], rng=rng)
    reported = []

    history = fit(
        model,
        Adam(model.parameters(), lr=0.01),
        x[:400],
        y[:400],
        x[400:],
        y[400:],
        epochs=4,
        batch_size=64,
        rng=rng,
        report=reported.append,
    )

    assert [r.epoch for r in history] == [1, 2, 3, 4]
    assert reported == history


def fit_small(monkeypatch, stop_rule, patience, epochs=6, seed=9, scripted_scores=None):
    """A short run with `should_stop` replaced, recording the weights after every epoch.

    `should_stop` is exercise 4. Replacing it here checks the part of `fit`
    that acts on its answer, whether or not the exercise has been written.
    `scripted_scores` replaces the measured validation scores, so a test can
    decide which epoch is the best one.
    """
    monkeypatch.setattr("fraudnet.training.should_stop", stop_rule)
    if scripted_scores is not None:
        scores = iter(scripted_scores)
        monkeypatch.setattr("fraudnet.training.evaluate", lambda model, x, y: (0.0, next(scores)))
    rng = np.random.default_rng(seed)
    x, y = rare_positive_problem(rng, rows=900, positive_rate=0.08)
    model = MLP(in_features=4, hidden_sizes=[8], rng=rng)
    weights_after_epoch = []

    history = fit(
        model,
        Adam(model.parameters(), lr=0.02),
        x[:600],
        y[:600],
        x[600:],
        y[600:],
        epochs=epochs,
        batch_size=64,
        rng=rng,
        patience=patience,
        report=lambda _: weights_after_epoch.append([p.data.copy() for p in model.parameters()]),
    )
    return model, history, weights_after_epoch


def test_with_patience_fit_stops_when_the_rule_says_so(monkeypatch):
    seen = []

    def stop_after_three(scores, patience):
        seen.append((list(scores), patience))
        return len(scores) == 3

    _, history, _ = fit_small(monkeypatch, stop_after_three, patience=2)

    assert [r.epoch for r in history] == [1, 2, 3]
    # The rule is asked after every epoch, with all validation scores so far.
    assert [len(scores) for scores, _ in seen] == [1, 2, 3]
    assert seen[-1][0] == [r.validation_average_precision for r in history]
    assert all(patience == 2 for _, patience in seen)


@pytest.mark.parametrize(
    ("scores", "best_epoch"),
    [
        ([0.2, 0.6, 0.4, 0.3, 0.5, 0.1], 2),  # the best epoch is in the middle
        ([0.2, 0.6, 0.6, 0.3, 0.6, 0.1], 2),  # of several equal best epochs, the first
        ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 6),  # the last epoch is the best
    ],
)
def test_with_patience_the_model_ends_with_the_weights_of_its_best_epoch(
    monkeypatch, scores, best_epoch
):
    model, history, weights_after_epoch = fit_small(
        monkeypatch, lambda scores, patience: False, patience=2, scripted_scores=scores
    )

    assert [r.validation_average_precision for r in history] == scores
    kept, last = weights_after_epoch[best_epoch - 1], weights_after_epoch[-1]
    for parameter, saved in zip(model.parameters(), kept, strict=True):
        np.testing.assert_array_equal(parameter.data, saved)
    if best_epoch != len(scores):  # and those really are different weights from the last epoch's
        assert any(not np.array_equal(k, w) for k, w in zip(kept, last, strict=True))


def test_stopping_early_still_restores_the_best_epoch(monkeypatch):
    model, history, weights_after_epoch = fit_small(
        monkeypatch,
        lambda scores, patience: len(scores) == 4,
        patience=2,
        scripted_scores=[0.2, 0.6, 0.4, 0.3, 0.9, 0.9],
    )

    assert [r.epoch for r in history] == [1, 2, 3, 4]  # the 0.9 epochs never ran
    for parameter, saved in zip(model.parameters(), weights_after_epoch[1], strict=True):
        np.testing.assert_array_equal(parameter.data, saved)


def test_without_patience_every_epoch_runs_and_the_last_weights_are_kept(monkeypatch):
    def never_called(scores, patience):
        raise AssertionError("should_stop must not be consulted without patience")

    model, history, weights_after_epoch = fit_small(monkeypatch, never_called, patience=None)

    assert [r.epoch for r in history] == [1, 2, 3, 4, 5, 6]
    for parameter, saved in zip(model.parameters(), weights_after_epoch[-1], strict=True):
        np.testing.assert_array_equal(parameter.data, saved)


def test_train_one_epoch_returns_the_row_weighted_mean_of_the_batch_losses():
    # With a learning rate of zero the weights never move, so the mean over
    # batches of unequal size (64, 64, 22) must equal the loss on all rows at once.
    rng = np.random.default_rng(4)
    x, y = rare_positive_problem(rng, rows=150, positive_rate=0.1)
    model = MLP(in_features=4, hidden_sizes=[8], rng=rng)

    epoch_loss = train_one_epoch(
        model, Adam(model.parameters(), lr=0.0), x, y, batch_size=64, rng=rng, pos_weight=3.0
    )

    full_batch_loss = bce_with_logits(model(Tensor(x)), y, pos_weight=3.0).item()
    assert epoch_loss == pytest.approx(full_batch_loss, rel=1e-12)


def test_train_one_epoch_changes_the_weights():
    rng = np.random.default_rng(5)
    x, y = rare_positive_problem(rng, rows=300, positive_rate=0.1)
    model = MLP(in_features=4, hidden_sizes=[8], rng=rng)
    before = [p.data.copy() for p in model.parameters()]

    train_one_epoch(model, Adam(model.parameters(), lr=0.01), x, y, batch_size=64, rng=rng)

    after = [p.data for p in model.parameters()]
    assert all(not np.array_equal(b, a) for b, a in zip(before, after, strict=True))


def test_predict_logits_in_chunks_equals_one_forward_pass(monkeypatch):
    rng = np.random.default_rng(6)
    x = rng.normal(size=(1000, 4))
    model = MLP(in_features=4, hidden_sizes=[8], rng=rng)
    monkeypatch.setattr("fraudnet.training._SCORING_BATCH", 300)  # 300, 300, 300, 100

    logits = predict_logits(model, x)

    assert logits.shape == (1000, 1)
    np.testing.assert_allclose(logits, model(Tensor(x)).data, rtol=1e-12)


def test_evaluate_reports_the_unweighted_loss_and_average_precision():
    rng = np.random.default_rng(7)
    x, y = rare_positive_problem(rng, rows=500, positive_rate=0.1)
    model = MLP(in_features=4, hidden_sizes=[8], rng=rng)

    loss, ap = evaluate(model, x, y)

    logits = model(Tensor(x)).data
    assert loss == pytest.approx(bce_with_logits(Tensor(logits), y).item(), rel=1e-12)
    assert ap == pytest.approx(average_precision(y, logits), rel=1e-12)


def test_evaluate_does_not_change_the_model_or_leave_gradients():
    rng = np.random.default_rng(8)
    x, y = rare_positive_problem(rng, rows=300, positive_rate=0.1)
    model = MLP(in_features=4, hidden_sizes=[8], rng=rng)
    before = [p.data.copy() for p in model.parameters()]

    evaluate(model, x, y)

    after = [p.data for p in model.parameters()]
    assert all(np.array_equal(b, a) for b, a in zip(before, after, strict=True))
    assert all(p.grad is None for p in model.parameters())
