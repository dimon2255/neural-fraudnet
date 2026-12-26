"""The PyTorch training loop: it learns, repeats from a seed, and measures honestly.

These mirror tests/test_fit.py, which checks the engine's loop, and add what
only the PyTorch loop has: training and evaluation modes, schedules, and
continuing from where a run stopped.

Skipped when PyTorch is not installed.
"""

import numpy as np
import pytest

from fraudnet.metrics import average_precision
from fraudnet.training import EpochResult

torch = pytest.importorskip("torch")

from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from fraudnet.pytorch.model import TorchMLP
from fraudnet.pytorch.schedule import make_schedule
from fraudnet.pytorch.training import _SCORING_BATCH as SCORING_BATCH
from fraudnet.pytorch.training import (
    Progress,
    ShuffledBatches,
    evaluate,
    fit,
    predict_logits,
    train_one_epoch,
)


def rare_positive_problem(seed, rows=6000, positive_rate=0.03, dtype=None):
    """The problem of tests/test_fit.py, as tensors.

    Positives are the rare rows far from the centre, so no straight line
    separates the classes. Two of the four features carry the signal.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 4))
    squared_radius = (x[:, :2] ** 2).sum(axis=1)
    y = (squared_radius > -2.0 * np.log(positive_rate)).astype(np.float64).reshape(-1, 1)
    dtype = torch.float32 if dtype is None else dtype
    return torch.from_numpy(x).to(dtype), torch.from_numpy(y).to(dtype)


def weights_of(model):
    return {name: weights.detach().clone() for name, weights in model.state_dict().items()}


def same_weights(first, second):
    return all(torch.equal(first[name], second[name]) for name in first)


def run(seed, epochs=30, hidden_sizes=(16, 16)):
    x, y = rare_positive_problem(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TorchMLP(in_features=4, hidden_sizes=hidden_sizes, generator=generator)
    history = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=0.01),
        ShuffledBatches(x[:4000], y[:4000], 256, generator),
        x[4000:],
        y[4000:],
        epochs=epochs,
    )
    return model, history, y[4000:]


def measures(history):
    return [(r.train_loss, r.validation_loss, r.validation_average_precision) for r in history]


# -------------------------------------------------------------------- it learns


def test_fit_learns_to_rank_rare_positives_on_held_out_rows():
    _, history, y_validation = run(seed=0)

    assert y_validation.mean() < 0.05  # a random ranking would score about this
    assert history[-1].validation_average_precision > 0.8
    assert history[-1].validation_loss < 0.5 * history[0].validation_loss
    assert history[-1].train_loss < 0.5 * history[0].train_loss


def test_without_a_hidden_layer_the_same_training_cannot_rank_them():
    """The control: the result above comes from the hidden layers, not from the loop."""
    _, history, _ = run(seed=0, hidden_sizes=())

    assert history[-1].validation_average_precision < 0.4


def test_the_same_seed_reproduces_the_run_exactly():
    assert measures(run(seed=1, epochs=3)[1]) == measures(run(seed=1, epochs=3)[1])
    assert measures(run(seed=1, epochs=3)[1]) != measures(run(seed=2, epochs=3)[1])


# ----------------------------------------------------------------------- batches


def numbered_rows(rows=10):
    """Rows that can be recognised: row i holds the value i, and its label is 10 * i."""
    x = torch.arange(rows, dtype=torch.float32).reshape(-1, 1)
    return x, 10 * x


def test_shuffled_batches_cover_every_row_once_and_keep_rows_with_their_labels():
    x, y = numbered_rows(10)
    batches = list(ShuffledBatches(x, y, batch_size=4, generator=torch.Generator().manual_seed(0)))

    assert [len(x_batch) for x_batch, _ in batches] == [4, 4, 2]  # the last batch is smaller
    seen = torch.cat([x_batch for x_batch, _ in batches]).reshape(-1)
    assert sorted(seen.tolist()) == list(range(10))
    assert seen.tolist() != list(range(10))  # and the order was shuffled
    for x_batch, y_batch in batches:
        assert torch.equal(y_batch, 10 * x_batch)


def test_shuffled_batches_change_order_on_every_pass_and_repeat_from_a_seed():
    def passes(seed):
        x, y = numbered_rows(50)
        batches = ShuffledBatches(
            x, y, batch_size=50, generator=torch.Generator().manual_seed(seed)
        )
        return [next(iter(batches))[0].reshape(-1).tolist() for _ in range(2)]

    first_pass, second_pass = passes(seed=5)
    assert first_pass != second_pass
    assert passes(seed=5) == [first_pass, second_pass]
    assert passes(seed=6)[0] != first_pass


def test_shuffled_batches_report_the_number_of_updates_in_an_epoch():
    x, y = numbered_rows(10)
    generator = torch.Generator().manual_seed(0)

    assert len(ShuffledBatches(x, y, batch_size=4, generator=generator)) == 3
    assert len(ShuffledBatches(x, y, batch_size=5, generator=generator)) == 2
    assert len(ShuffledBatches(x, y, batch_size=64, generator=generator)) == 1


def test_shuffled_batches_refuse_mismatched_rows_and_an_empty_batch_size():
    x, y = numbered_rows(10)
    generator = torch.Generator().manual_seed(0)

    with pytest.raises(ValueError, match="10 rows of features but 9 rows of labels"):
        ShuffledBatches(x, y[:9], batch_size=4, generator=generator)
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        ShuffledBatches(x, y, batch_size=0, generator=generator)


# --------------------------------------------------------------------- one epoch


def small_problem(seed, rows=150, dtype=None):
    x, y = rare_positive_problem(seed, rows=rows, positive_rate=0.1, dtype=dtype)
    generator = torch.Generator().manual_seed(seed)
    model = TorchMLP(in_features=4, hidden_sizes=[8], generator=generator)
    if dtype is not None:
        model = model.to(dtype)
    return model, x, y, generator


def test_train_one_epoch_returns_the_row_weighted_mean_of_the_batch_losses():
    # With a learning rate of zero the weights never move, so the mean over
    # batches of unequal size (64, 64, 22) must equal the loss on all rows at once.
    model, x, y, generator = small_problem(seed=4, dtype=torch.float64)
    batches = ShuffledBatches(x, y, 64, generator)

    epoch_loss = train_one_epoch(
        model, torch.optim.Adam(model.parameters(), lr=0.0), batches, pos_weight=3.0
    )

    weighted = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=torch.tensor(3.0))
    assert epoch_loss == pytest.approx(weighted.item(), rel=1e-12)
    # The class weight did reach the loss: without it the loss is smaller.
    assert epoch_loss > 1.05 * F.binary_cross_entropy_with_logits(model(x), y).item()


def test_train_one_epoch_changes_the_weights():
    model, x, y, generator = small_problem(seed=5, rows=300)
    before = weights_of(model)

    train_one_epoch(
        model, torch.optim.Adam(model.parameters(), lr=0.01), ShuffledBatches(x, y, 64, generator)
    )

    assert all(
        not torch.equal(before[name], weights) for name, weights in weights_of(model).items()
    )


def test_labels_of_the_wrong_shape_are_refused():
    # (N,) against (N, 1) would broadcast to (N, N) and train on nonsense.
    model, x, y, _ = small_problem(seed=5)

    with pytest.raises(ValueError, match="must be the same as input size"):
        train_one_epoch(model, torch.optim.Adam(model.parameters(), lr=0.01), [(x, y.reshape(-1))])


def test_a_schedule_moves_one_step_after_every_update():
    model, x, y, generator = small_problem(seed=5, rows=300)  # 300 rows in batches of 64: 5 updates
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1 + step))
    used = []
    # PyTorch calls this just before every update: note the rate that update will use.
    optimizer.register_step_pre_hook(
        lambda optimizer, args, kwargs: used.append(optimizer.param_groups[0]["lr"])
    )

    train_one_epoch(model, optimizer, ShuffledBatches(x, y, 64, generator), scheduler=scheduler)

    # Update number n is made with the rate for n updates so far: the schedule
    # moves after the update, not before it. Moving first would skip the first rate.
    assert used == pytest.approx([0.1 / 1, 0.1 / 2, 0.1 / 3, 0.1 / 4, 0.1 / 5])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 / 6)  # ready for the next update


def an_optimizer():
    model, _, _, _ = small_problem(seed=5)
    return torch.optim.Adam(model.parameters(), lr=0.1)


def test_a_constant_learning_rate_needs_no_schedule():
    assert make_schedule(an_optimizer(), "constant", steps_per_epoch=5, epochs=2) is None


def test_an_unknown_schedule_is_refused():
    with pytest.raises(ValueError, match="unknown schedule 'linear'"):
        make_schedule(an_optimizer(), "linear", steps_per_epoch=5, epochs=2)


def test_a_schedule_needs_a_run_of_at_least_two_updates(monkeypatch):
    # The schedule's formula is exercise 6; a stand-in lets this check run without it.
    monkeypatch.setattr("fraudnet.pytorch.schedule.warmup_cosine", lambda step, warmup, total: 1.0)

    # A warm-up followed by a decay needs two updates: one update leaves the decay no length.
    with pytest.raises(ValueError, match="at least two updates"):
        make_schedule(an_optimizer(), "warmup-cosine", steps_per_epoch=1, epochs=1)
    assert make_schedule(an_optimizer(), "warmup-cosine", steps_per_epoch=1, epochs=2) is not None


def test_fit_accepts_a_pytorch_dataloader_as_its_batches():
    model, x, y, generator = small_problem(seed=6, rows=600)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True, generator=generator)

    history = fit(model, torch.optim.Adam(model.parameters(), lr=0.02), loader, x, y, epochs=3)

    assert [result.epoch for result in history] == [1, 2, 3]
    assert history[-1].train_loss < history[0].train_loss


# -------------------------------------------------------------------- evaluation


class ModeRecorder(torch.nn.Module):
    """A one-layer model that notes, on every call, which mode it was called in."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 1)
        self.calls = []

    def forward(self, x):
        self.calls.append((self.training, torch.is_grad_enabled()))
        return self.linear(x)


def test_batches_run_in_training_mode_and_scoring_runs_in_evaluation_mode_without_gradients():
    x, y = rare_positive_problem(seed=3, rows=300, positive_rate=0.1)
    model = ModeRecorder()
    batches = ShuffledBatches(x, y, 64, torch.Generator().manual_seed(0))  # 5 batches

    fit(model, torch.optim.Adam(model.parameters(), lr=0.01), batches, x, y, epochs=2)

    training, scoring = (True, True), (False, False)
    # The second epoch matters: the model must be switched back after the first evaluation.
    assert model.calls == [training] * 5 + [scoring] + [training] * 5 + [scoring]


def test_predict_logits_in_chunks_equals_one_forward_pass(monkeypatch):
    model, _, _, _ = small_problem(seed=6)
    x = torch.from_numpy(np.random.default_rng(6).normal(size=(1000, 4))).float()
    monkeypatch.setattr("fraudnet.pytorch.training._SCORING_BATCH", 300)  # 300, 300, 300, 100

    logits = predict_logits(model, x)

    assert logits.shape == (1000, 1)
    assert not logits.requires_grad
    torch.testing.assert_close(logits, model(x), rtol=1e-6, atol=1e-7)


def test_evaluate_reports_the_unweighted_loss_and_average_precision():
    model, x, y, _ = small_problem(seed=7, rows=500, dtype=torch.float64)

    loss, ap = evaluate(model, x, y)

    logits = model(x).detach()
    assert loss == pytest.approx(F.binary_cross_entropy_with_logits(logits, y).item(), rel=1e-12)
    assert ap == pytest.approx(average_precision(y.numpy(), logits.numpy()), rel=1e-12)


def test_evaluate_measures_every_row_when_scoring_takes_more_than_one_chunk():
    rows = 10_000
    assert rows > SCORING_BATCH  # otherwise this test checks nothing the one above does not
    model, x, y, _ = small_problem(seed=7, rows=rows, dtype=torch.float64)

    loss, ap = evaluate(model, x, y)

    logits = model(x).detach()
    assert loss == pytest.approx(F.binary_cross_entropy_with_logits(logits, y).item(), rel=1e-12)
    assert ap == pytest.approx(average_precision(y.numpy(), logits.numpy()), rel=1e-12)


def test_evaluate_does_not_change_the_model_or_leave_gradients():
    model, x, y, _ = small_problem(seed=8, rows=300)
    before = weights_of(model)

    evaluate(model, x, y)

    assert same_weights(before, weights_of(model))
    assert all(parameter.grad is None for parameter in model.parameters())


# ---------------------------------------------------------------- early stopping


def fit_small(monkeypatch, patience, stop_rule=None, scripted_scores=None, epochs=6, seed=9):
    """A short run that records the weights after every epoch.

    `stop_rule` replaces `should_stop`, to check the part of `fit` that acts
    on its answer. `scripted_scores` replaces the measured validation scores,
    so that a test can decide which epoch is the best one.
    """
    if stop_rule is not None:
        monkeypatch.setattr("fraudnet.pytorch.training.should_stop", stop_rule)
    if scripted_scores is not None:
        scores = iter(scripted_scores)
        monkeypatch.setattr(
            "fraudnet.pytorch.training.evaluate", lambda model, x, y: (0.0, next(scores))
        )
    model, x, y, generator = small_problem(seed, rows=900)
    weights_after_epoch = []

    history = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=0.02),
        ShuffledBatches(x[:600], y[:600], 64, generator),
        x[600:],
        y[600:],
        epochs=epochs,
        patience=patience,
        report=lambda _: weights_after_epoch.append(weights_of(model)),
    )
    return model, history, weights_after_epoch


def test_with_patience_fit_stops_when_the_rule_says_so(monkeypatch):
    seen = []

    def stop_after_three(scores, patience):
        seen.append((list(scores), patience))
        return len(scores) == 3

    _, history, _ = fit_small(monkeypatch, patience=2, stop_rule=stop_after_three)

    assert [result.epoch for result in history] == [1, 2, 3]
    # The rule is asked after every epoch, with all validation scores so far.
    assert [len(scores) for scores, _ in seen] == [1, 2, 3]
    assert seen[-1][0] == [result.validation_average_precision for result in history]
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
        monkeypatch, patience=2, stop_rule=lambda scores, patience: False, scripted_scores=scores
    )

    assert [result.validation_average_precision for result in history] == scores
    kept, last = weights_after_epoch[best_epoch - 1], weights_after_epoch[-1]
    assert same_weights(kept, weights_of(model))
    if best_epoch != len(scores):  # and those really are other weights than the last epoch's
        assert not same_weights(kept, last)


def test_the_real_stopping_rule_ends_the_run_and_the_best_epoch_is_restored(monkeypatch):
    # Patience 2: after 0.6, two epochs fail to beat it, so epoch 4 is the last.
    model, history, weights_after_epoch = fit_small(
        monkeypatch, patience=2, scripted_scores=[0.2, 0.6, 0.4, 0.3, 0.9, 0.9]
    )

    assert [result.epoch for result in history] == [1, 2, 3, 4]  # the 0.9 epochs never ran
    assert same_weights(weights_after_epoch[1], weights_of(model))


def test_without_patience_every_epoch_runs_and_the_last_weights_are_kept(monkeypatch):
    def never_called(scores, patience):
        raise AssertionError("should_stop must not be consulted without patience")

    model, history, weights_after_epoch = fit_small(
        monkeypatch, patience=None, stop_rule=never_called
    )

    assert [result.epoch for result in history] == [1, 2, 3, 4, 5, 6]
    assert same_weights(weights_after_epoch[-1], weights_of(model))


# ------------------------------------------------------- continuing from progress


def test_history_has_one_numbered_entry_per_epoch_and_both_callbacks_see_each():
    model, x, y, generator = small_problem(seed=3, rows=600)
    reported, lengths_at_checkpoint = [], []

    history = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=0.01),
        ShuffledBatches(x[:400], y[:400], 64, generator),
        x[400:],
        y[400:],
        epochs=4,
        report=reported.append,
        after_epoch=lambda progress: lengths_at_checkpoint.append(len(progress.history)),
    )

    assert [result.epoch for result in history] == [1, 2, 3, 4]
    assert reported == history
    assert lengths_at_checkpoint == [1, 2, 3, 4]


def earlier(scores):
    return [
        EpochResult(
            epoch=number,
            train_loss=0.5,
            validation_loss=0.5,
            validation_average_precision=score,
            seconds=0.0,
        )
        for number, score in enumerate(scores, start=1)
    ]


def continue_from(progress, epochs, patience=None):
    model, x, y, generator = small_problem(seed=3, rows=600)
    before = weights_of(model)
    history = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=0.01),
        ShuffledBatches(x[:400], y[:400], 64, generator),
        x[400:],
        y[400:],
        epochs=epochs,
        patience=patience,
        progress=progress,
    )
    return history, same_weights(before, weights_of(model))


def test_fit_continues_after_the_last_epoch_of_the_progress_it_is_given():
    history, unchanged = continue_from(Progress(history=earlier([0.1, 0.2])), epochs=5)

    assert [result.epoch for result in history] == [1, 2, 3, 4, 5]
    assert [result.validation_average_precision for result in history[:2]] == [0.1, 0.2]
    assert not unchanged


def test_a_run_that_has_finished_all_its_epochs_trains_no_further():
    history, unchanged = continue_from(Progress(history=earlier([0.1, 0.2, 0.3])), epochs=3)

    assert [result.epoch for result in history] == [1, 2, 3]
    assert unchanged


def test_a_run_that_had_already_stopped_early_trains_no_further():
    # With patience 2 these scores had already ended the run: 0.4 and 0.3 do not beat 0.6.
    stopped = Progress(history=earlier([0.6, 0.4, 0.3]))

    history, unchanged = continue_from(stopped, epochs=10, patience=2)

    assert [result.epoch for result in history] == [1, 2, 3]
    assert unchanged
