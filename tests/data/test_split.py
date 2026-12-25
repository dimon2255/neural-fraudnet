"""The split by time: the past trains, the future measures, and nothing is on both sides."""

import numpy as np
import pytest

from fraudnet.data.split import split_by_time


def test_rows_are_assigned_by_their_time():
    seconds = np.array([0, 5, 9, 10, 15, 19, 20, 30])

    split = split_by_time(seconds, validation_from=10, test_from=20)

    assert split.train.tolist() == [0, 1, 2]
    assert split.validation.tolist() == [3, 4, 5]  # a row exactly at the cut starts the next part
    assert split.test.tolist() == [6, 7]


def test_every_part_lies_strictly_before_the_next():
    rng = np.random.default_rng(0)
    seconds = rng.integers(0, 1000, size=5000)

    split = split_by_time(seconds, validation_from=500, test_from=750)

    assert seconds[split.train].max() < seconds[split.validation].min()
    assert seconds[split.validation].max() < seconds[split.test].min()


def test_the_parts_cover_every_row_exactly_once():
    rng = np.random.default_rng(1)
    seconds = rng.integers(0, 1000, size=5000)

    split = split_by_time(seconds, validation_from=500, test_from=750)

    together = np.concatenate([split.train, split.validation, split.test])
    assert sorted(together.tolist()) == list(range(5000))


def test_rows_in_the_same_second_stay_in_the_same_part():
    # Many rows per second, as in the real file. A cut by row position would
    # separate some of them; a cut by time cannot.
    seconds = np.repeat(np.arange(100), 7)

    split = split_by_time(seconds, validation_from=50, test_from=75)

    parts = [set(seconds[rows].tolist()) for rows in (split.train, split.validation, split.test)]
    assert not (parts[0] & parts[1]) and not (parts[1] & parts[2]) and not (parts[0] & parts[2])


def test_the_result_does_not_depend_on_row_order():
    rng = np.random.default_rng(2)
    seconds = rng.integers(0, 1000, size=2000)
    shuffle = rng.permutation(2000)

    ordered = split_by_time(seconds, validation_from=500, test_from=750)
    shuffled = split_by_time(seconds[shuffle], validation_from=500, test_from=750)

    # shuffle[i] is the original row now at position i.
    assert sorted(shuffle[shuffled.train].tolist()) == ordered.train.tolist()
    assert sorted(shuffle[shuffled.validation].tolist()) == ordered.validation.tolist()
    assert sorted(shuffle[shuffled.test].tolist()) == ordered.test.tolist()


def test_row_numbers_come_back_in_their_original_order():
    seconds = np.array([30, 0, 20, 10, 5, 15])

    split = split_by_time(seconds, validation_from=10, test_from=20)

    assert split.train.tolist() == [1, 4]
    assert split.validation.tolist() == [3, 5]
    assert split.test.tolist() == [0, 2]


@pytest.mark.parametrize(("validation_from", "test_from"), [(20, 10), (10, 10)])
def test_rejects_cuts_that_are_not_in_order(validation_from, test_from):
    with pytest.raises(ValueError, match="validation must start before test"):
        split_by_time(np.arange(30), validation_from=validation_from, test_from=test_from)


@pytest.mark.parametrize(
    ("validation_from", "test_from", "part"),
    [(0, 20, "train"), (10, 11, "validation"), (10, 100, "test")],
)
def test_rejects_cuts_that_leave_a_part_empty(validation_from, test_from, part):
    seconds = np.array([0, 5, 20, 25])

    with pytest.raises(ValueError, match=f"the {part} part is empty"):
        split_by_time(seconds, validation_from=validation_from, test_from=test_from)
