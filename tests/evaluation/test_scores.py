"""The scores file."""

import numpy as np
import pytest

from fraudnet.evaluation import Scores, load_scores, save_scores


def some_scores(part="validation", sha="a" * 64, seed=0, rows=50):
    rng = np.random.default_rng(seed)
    return Scores(
        part=part,
        logits=rng.normal(size=rows) * 5,
        labels=(rng.uniform(size=rows) < 0.2).astype(np.float64),
        amounts=np.round(rng.gamma(1.0, 80.0, size=rows), 2),
        model_sha256=sha,
    )


def test_scores_come_back_from_a_file_exactly_as_they_went_in(tmp_path):
    scores = some_scores()

    save_scores(tmp_path / "scores-validation.npz", scores)
    loaded = load_scores(tmp_path / "scores-validation.npz")

    assert loaded.part == "validation" and isinstance(loaded.part, str)
    assert loaded.model_sha256 == "a" * 64 and isinstance(loaded.model_sha256, str)
    for name in ("logits", "labels", "amounts"):
        assert getattr(loaded, name).dtype == np.float64
        np.testing.assert_array_equal(getattr(loaded, name), getattr(scores, name))


def test_saving_creates_the_folder_and_leaves_no_half_written_file(tmp_path):
    path = tmp_path / "run" / "scores-test.npz"

    save_scores(path, some_scores(part="test"))

    assert [file.name for file in path.parent.iterdir()] == ["scores-test.npz"]


def test_saving_again_replaces_the_file(tmp_path):
    path = tmp_path / "scores-validation.npz"

    save_scores(path, some_scores(seed=0, sha="a" * 64))
    save_scores(path, some_scores(seed=1, sha="b" * 64))

    loaded = load_scores(path)
    assert loaded.model_sha256 == "b" * 64
    np.testing.assert_array_equal(loaded.logits, some_scores(seed=1).logits)


def test_a_file_that_holds_python_objects_is_refused(tmp_path):
    """Such a file can run code when it is opened. The scores file never needs one."""
    path = tmp_path / "scores-validation.npz"
    scores = some_scores()
    np.savez(
        path,
        part=np.array("validation"),
        logits=np.array([{"not": "a number"}] * scores.rows, dtype=object),
        labels=scores.labels,
        amounts=scores.amounts,
        model_sha256=np.array("a" * 64),
    )

    with pytest.raises(ValueError, match="allow_pickle"):
        load_scores(path)


def test_rows_and_frauds_are_counted():
    scores = Scores("test", [0.1, -2.0, 3.0], [1, 0, 1], [5.0, 6.0, 7.0], "f" * 64)

    assert (scores.rows, scores.frauds) == (3, 2)


def test_32_bit_scores_are_widened_without_changing_them():
    logits = np.array([0.1, -2.7, 3.3], dtype=np.float32)

    scores = Scores("validation", logits, [1, 0, 1], [5.0, 6.0, 7.0], "f" * 64)

    assert scores.logits.dtype == np.float64
    np.testing.assert_array_equal(scores.logits.astype(np.float32), logits)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"part": "train"}, "part must be one of"),
        ({"logits": [0.1, 0.2]}, "same number of rows"),
        ({"amounts": [1.0, 2.0]}, "same number of rows"),
        ({"logits": [[0.1], [0.2], [0.3]]}, "one value per row"),
        ({"labels": [[1], [0], [1]]}, "one value per row"),
        ({"labels": [1, 0, 2]}, "labels must be 0 or 1"),
        ({"logits": [0.1, float("nan"), 0.3]}, "logits contains values that are not finite"),
        ({"logits": [0.1, float("inf"), 0.3]}, "logits contains values that are not finite"),
        ({"amounts": [1.0, float("nan"), 3.0]}, "amounts contains values that are not finite"),
        ({"amounts": [1.0, -0.01, 3.0]}, "amounts cannot be negative"),
    ],
)
def test_scores_that_do_not_fit_together_are_refused(change, message):
    fields = {
        "part": "validation",
        "logits": [0.1, 0.2, 0.3],
        "labels": [1, 0, 1],
        "amounts": [1.0, 2.0, 3.0],
        "model_sha256": "f" * 64,
    }

    with pytest.raises(ValueError, match=message):
        Scores(**{**fields, **change})


def test_two_models_scored_on_the_same_rows_are_recognised():
    ours = some_scores(seed=0)
    theirs = Scores(ours.part, ours.logits[::-1], ours.labels, ours.amounts, "b" * 64)

    assert ours.same_rows_as(theirs)


def test_other_labels_other_amounts_or_another_part_are_other_rows():
    ours = some_scores(seed=0)
    flipped = ours.labels.copy()
    flipped[3] = 1 - flipped[3]
    repriced = ours.amounts.copy()
    repriced[3] += 0.01

    assert not ours.same_rows_as(Scores(ours.part, ours.logits, flipped, ours.amounts, "b" * 64))
    assert not ours.same_rows_as(Scores(ours.part, ours.logits, ours.labels, repriced, "b" * 64))
    assert not ours.same_rows_as(Scores("test", ours.logits, ours.labels, ours.amounts, "b" * 64))
    assert not ours.same_rows_as(
        Scores(ours.part, ours.logits[:-1], ours.labels[:-1], ours.amounts[:-1], "b" * 64)
    )
