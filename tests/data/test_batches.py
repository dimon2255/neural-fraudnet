"""Mini-batches cover every row exactly once and keep features and labels together."""

import numpy as np
import pytest

from fraudnet.data.batches import iterate_minibatches


def make_rows(count):
    """Features whose first column is the row number, with the same number as the label."""
    x = np.column_stack([np.arange(count, dtype=float), np.zeros(count)])
    y = np.arange(count, dtype=float).reshape(-1, 1)
    return x, y


def test_without_rng_the_rows_keep_their_order():
    x, y = make_rows(10)

    batches = list(iterate_minibatches(x, y, batch_size=4))

    assert [len(xb) for xb, _ in batches] == [4, 4, 2]
    np.testing.assert_array_equal(np.concatenate([xb for xb, _ in batches]), x)
    np.testing.assert_array_equal(np.concatenate([yb for _, yb in batches]), y)


def test_shuffled_batches_cover_every_row_exactly_once():
    x, y = make_rows(103)

    batches = list(iterate_minibatches(x, y, batch_size=16, rng=np.random.default_rng(0)))

    seen = np.concatenate([xb[:, 0] for xb, _ in batches])
    assert sorted(seen.tolist()) == list(range(103))
    assert seen.tolist() != list(range(103))  # and the order did change


def test_features_and_labels_stay_paired_after_shuffling():
    x, y = make_rows(50)

    for xb, yb in iterate_minibatches(x, y, batch_size=8, rng=np.random.default_rng(1)):
        np.testing.assert_array_equal(xb[:, 0], yb[:, 0])


def test_each_call_draws_a_new_order_and_a_seed_reproduces_it():
    x, y = make_rows(40)

    def first_batch(rng):
        return next(iterate_minibatches(x, y, batch_size=40, rng=rng))[0][:, 0].tolist()

    rng = np.random.default_rng(7)
    first_epoch, second_epoch = first_batch(rng), first_batch(rng)

    assert first_epoch != second_epoch
    assert first_batch(np.random.default_rng(7)) == first_epoch


def test_batch_shapes_suit_the_engine():
    x, y = make_rows(10)

    xb, yb = next(iterate_minibatches(x, y, batch_size=4, rng=np.random.default_rng(2)))

    assert xb.shape == (4, 2)
    assert yb.shape == (4, 1)


def test_rejects_mismatched_rows_and_an_empty_batch_size():
    x, y = make_rows(10)

    with pytest.raises(ValueError, match="rows of labels"):
        list(iterate_minibatches(x, y[:9], batch_size=4))
    with pytest.raises(ValueError, match="at least 1"):
        list(iterate_minibatches(x, y, batch_size=0))
