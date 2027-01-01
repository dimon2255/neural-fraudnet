"""The example that trains one epoch at a time and asks the API after each.

`examples/watch_it_learn.py` is not part of the package, so it is loaded from
its file. What has to hold for it to be worth showing:

- its loop trains the network `train_engine` trains, epoch for epoch, and
  every epoch's folder is the run `train_engine --epochs N` would have written,
- the answers in its table are the answers of that epoch's run, served,
- the three transactions it watches are validation rows picked by amount,
  each sent to the web layer in a request of its own,
- the table it prints is the table of those answers,
- the project's refusals stop it, and it saves a run in the project's order,
- the test part is never read.

Skipped when FastAPI is not installed: `pip install -e ".[api]"`.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fraudnet import train_engine
from fraudnet.data.creditcard import load_transactions, sha256_of
from fraudnet.data.pipeline import TEST_FROM, VALIDATION_FROM
from fraudnet.evaluation import load_scores
from fraudnet.scoring import openings_log
from fraudnet.serving import Scorer
from fraudnet.training import EpochResult

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "watch_it_learn.py"

# Settings under which the small file of the tests is learnt in a few epochs. None of
# them is a default, so a loop that dropped one would train another network than
# `train_engine` does with the same flags.
SETTINGS = ["--lr", "0.01", "--seed", "3", "--pos-weight", "3", "--batch-size", "64"]
SETTINGS += ["--weight-decay", "0.01", "--hidden", "12", "6"]


@pytest.fixture(scope="module")
def example():
    """The example, imported from its file."""
    spec = importlib.util.spec_from_file_location("watch_it_learn", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up by name while they are being built.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def watch(example, csv_path, run_dir, epochs=3):
    return example.main(
        ["--data", str(csv_path), "--run-dir", str(run_dir), "--epochs", str(epochs), *SETTINGS]
    )


def validation_rows(transactions):
    """The row numbers of the validation part, found without the project's own split."""
    return [
        row
        for row, seconds in enumerate(transactions.seconds)
        if VALIDATION_FROM <= seconds < TEST_FROM
    ]


def rows_by_hand(transactions):
    """The three rows the example should watch, found without NumPy's argmin and argmax."""
    validation = validation_rows(transactions)
    frauds = [i for i in validation if transactions.is_fraud[i] == 1]
    genuine = [i for i in validation if transactions.is_fraud[i] == 0]

    def amount(i):
        return transactions.amount[i]

    # `min` and `max` keep the first of several equal values.
    return [min(frauds, key=amount), max(frauds, key=amount), max(genuine, key=amount)]


def saved_arrays(path):
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


# ------------------------------------------------------------------ the loop


def test_each_epoch_leaves_the_run_that_train_engine_would_have_written(
    example, csv_file, tmp_path
):
    path, _ = csv_file

    epochs = watch(example, path, tmp_path / "watch", epochs=3)

    assert [epoch.result.epoch for epoch in epochs] == [1, 2, 3]
    for number, epoch in enumerate(epochs, start=1):
        assert epoch.run_dir == tmp_path / "watch" / f"epoch-{number:02d}"
        # Trained again by the project's own script, for as many epochs as the loop had run.
        again = tmp_path / f"again-{number}"
        train_engine.main(
            ["--data", str(path), "--run-dir", str(again), "--epochs", str(number), *SETTINGS]
        )

        ours, theirs = saved_arrays(epoch.run_dir / "model.npz"), saved_arrays(again / "model.npz")
        assert ours.keys() == theirs.keys() and len(ours) == 8  # three layers and the scaler
        for name in ours:
            assert np.array_equal(ours[name], theirs[name]), name

        summary = json.loads((epoch.run_dir / "metrics.json").read_text(encoding="utf-8"))
        expected = json.loads((again / "metrics.json").read_text(encoding="utf-8"))
        # Two things may differ: where the run was written, and how long an epoch took.
        assert summary["settings"].pop("run_dir") == str(epoch.run_dir)
        assert expected["settings"].pop("run_dir") == str(again)
        for entry in (*summary["history"], *expected["history"]):
            assert entry.pop("seconds") >= 0
        assert summary == expected
        assert summary["kept_epoch"] == number and len(summary["history"]) == number


def test_the_measurements_of_an_epoch_are_those_of_its_saved_model(example, csv_file, tmp_path):
    path, _ = csv_file

    epochs = watch(example, path, tmp_path / "watch", epochs=2)

    for epoch in epochs:
        scores = load_scores(epoch.run_dir / "scores-validation.npz")
        evaluation = json.loads((epoch.run_dir / "evaluation.json").read_text(encoding="utf-8"))
        assert scores.model_sha256 == sha256_of(epoch.run_dir / "model.npz")
        assert evaluation["model"]["sha256"] == scores.model_sha256
        # The average precision the loop reported is the one the evaluation found in the file.
        assert evaluation["validation"]["average_precision"] == pytest.approx(
            epoch.result.validation_average_precision, rel=1e-9
        )


# ------------------------------------------------------------ the answers


def test_the_answers_are_those_of_each_epochs_own_run(example, csv_file, tmp_path):
    path, _ = csv_file
    transactions = load_transactions(path)
    rows = rows_by_hand(transactions)
    validation = validation_rows(transactions)

    epochs = watch(example, path, tmp_path / "watch", epochs=3)

    models = set()
    for epoch in epochs:
        scorer = Scorer.from_run(epoch.run_dir)
        in_the_file = load_scores(epoch.run_dir / "scores-validation.npz").logits
        assert len(epoch.answers) == 3
        for row, answer in zip(rows, epoch.answers, strict=True):
            assert answer["model_sha256"] == sha256_of(epoch.run_dir / "model.npz")
            (result,) = answer["results"]
            scored = scorer.score([transactions.components[row]], [transactions.amount[row]])
            assert result["logit"] == pytest.approx(scored.logits[0], rel=1e-9)
            assert result["probability"] == pytest.approx(scored.probabilities[0], rel=1e-9)
            assert result["flagged"] == {
                "cheapest_cut": bool(scored.flagged_by_cut[0]),
                "expected_cost_rule": bool(scored.flagged_by_expected_cost[0]),
            }
            # And it is the score the evaluation read for that row.
            assert result["logit"] == pytest.approx(in_the_file[validation.index(row)], rel=1e-9)
        models.add(epoch.answers[0]["model_sha256"])
    # Each epoch was answered by its own model, not by one of them three times.
    assert len(models) == 3


def test_the_answers_change_as_the_network_learns(example, csv_file, tmp_path):
    path, _ = csv_file

    epochs = watch(example, path, tmp_path / "watch", epochs=3)

    first, last = epochs[0].answers, epochs[-1].answers
    assert [a["results"][0]["logit"] for a in first] != [a["results"][0]["logit"] for a in last]
    assert epochs[0].result.train_loss > epochs[-1].result.train_loss


# ------------------------------------------------------- the watched rows


def test_the_watched_rows_are_validation_rows_picked_by_amount(example, csv_file):
    path, _ = csv_file
    transactions = load_transactions(path)

    watched = example.choose_watched(transactions)

    assert [w.name for w in watched] == ["smallest fraud", "largest fraud", "largest genuine"]
    assert [w.is_fraud for w in watched] == [True, True, False]
    for row, picked in zip(rows_by_hand(transactions), watched, strict=True):
        assert VALIDATION_FROM <= transactions.seconds[row] < TEST_FROM
        # Raw values, as the file gives them: nothing scaled, nothing left out.
        assert picked.sent == {
            "components": transactions.components[row].tolist(),
            "amount": float(transactions.amount[row]),
        }
        assert picked.amount == transactions.amount[row]
    assert watched[0].amount <= watched[1].amount


def test_among_equal_amounts_the_first_row_is_watched(example, make_transactions):
    transactions = make_transactions()
    validation = np.flatnonzero(
        (transactions.seconds >= VALIDATION_FROM) & (transactions.seconds < TEST_FROM)
    )
    frauds = validation[transactions.is_fraud[validation] == 1]
    assert len(frauds) >= 4
    genuine = validation[transactions.is_fraud[validation] == 0]
    # Two frauds share the smallest amount and two others the largest, and two
    # genuine payments share the largest of theirs.
    transactions.amount[frauds[[1, 3]]] = 0.0
    transactions.amount[frauds[[0, 2]]] = 99_999.0
    transactions.amount[genuine[[5, 9]]] = 88_888.0

    watched = example.choose_watched(transactions)

    assert watched[0].sent["components"] == transactions.components[frauds[1]].tolist()
    assert watched[1].sent["components"] == transactions.components[frauds[0]].tolist()
    assert watched[2].sent["components"] == transactions.components[genuine[5]].tolist()


def test_a_model_trained_with_the_time_of_day_is_sent_the_time(example, csv_file, tmp_path):
    path, _ = csv_file
    transactions = load_transactions(path)

    watched = example.choose_watched(transactions, time_of_day=True)
    epochs = example.main(
        ["--data", str(path), "--run-dir", str(tmp_path / "watch"), "--epochs", "1"]
        + ["--time-of-day", *SETTINGS]
    )

    for row, picked in zip(rows_by_hand(transactions), watched, strict=True):
        assert picked.sent["seconds"] == transactions.seconds[row]
    assert Scorer.from_run(epochs[0].run_dir).time_of_day is True
    assert len(epochs[0].answers) == 3


# ---------------------------------------------------------- the web layer


def test_each_transaction_is_sent_to_the_web_layer_in_a_request_of_its_own(
    example, csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    transactions = load_transactions(path)
    posts = []

    class Recording(example.TestClient):
        def post(self, url, **kwargs):
            response = super().post(url, **kwargs)
            posts.append((url, kwargs.get("json"), response.json()))
            return response

    monkeypatch.setattr(example, "TestClient", Recording)

    epochs = watch(example, path, tmp_path / "watch", epochs=2)

    rows = rows_by_hand(transactions)
    assert len(posts) == 2 * 3
    for number, (url, body, answer) in enumerate(posts):
        row = rows[number % 3]
        assert url == "/score"
        assert body == {
            "transactions": [
                {
                    "components": transactions.components[row].tolist(),
                    "amount": float(transactions.amount[row]),
                }
            ]
        }
        # What the example keeps, and prints, is what the web layer answered.
        assert epochs[number // 3].answers[number % 3] == answer


# ------------------------------------------------ what the example must not do


def test_the_projects_refusal_for_a_frozen_model_stops_the_example(
    example, csv_file, tmp_path, monkeypatch
):
    """Once a model's test part has been scored, its choices are not made again: not here either.

    No test row is scored for this. The log entry that says so is written by
    hand, for the second epoch's model, just before that epoch is evaluated.
    """
    path, _ = csv_file
    evaluate_validation = example.evaluate_validation
    evaluated = []

    def scored_meanwhile(run_dir, costs):
        evaluated.append(run_dir)
        if len(evaluated) == 2:
            entry = {
                "time": "2027-01-01T00:00:00+00:00",
                "run_dir": "another folder",
                "implementation": "engine",
                "model_sha256": sha256_of(run_dir / "model.npz"),
                "data_sha256": sha256_of(path),
            }
            with openings_log(path).open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")
        return evaluate_validation(run_dir, costs)

    monkeypatch.setattr(example, "evaluate_validation", scored_meanwhile)

    with pytest.raises(SystemExit, match="frozen"):
        watch(example, path, tmp_path / "watch", epochs=3)

    assert (tmp_path / "watch" / "epoch-01" / "evaluation.json").exists()
    assert (tmp_path / "watch" / "epoch-02" / "model.npz").exists()
    assert not (tmp_path / "watch" / "epoch-02" / "evaluation.json").exists()
    assert not (tmp_path / "watch" / "epoch-03").exists()  # it did not go on past the refusal


def disk_full(*args, **kwargs):
    raise OSError("disk full")


def test_the_summary_is_written_only_after_the_model(example, csv_file, tmp_path, monkeypatch):
    path, _ = csv_file

    monkeypatch.setattr(example, "write_summary", disk_full)
    with pytest.raises(OSError, match="disk full"):
        watch(example, path, tmp_path / "watch", epochs=1)

    assert (tmp_path / "watch" / "epoch-01" / "model.npz").exists()
    assert not (tmp_path / "watch" / "epoch-01" / "metrics.json").exists()


def test_an_earlier_summary_goes_before_the_model_is_replaced(
    example, csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    watch(example, path, tmp_path / "watch", epochs=1)
    earlier = (tmp_path / "watch" / "epoch-01" / "model.npz").read_bytes()
    assert (tmp_path / "watch" / "epoch-01" / "metrics.json").exists()

    monkeypatch.setattr(example, "save_model", disk_full)
    with pytest.raises(OSError, match="disk full"):
        watch(example, path, tmp_path / "watch", epochs=1)

    # The earlier model is still there, and no summary claims to describe another.
    assert (tmp_path / "watch" / "epoch-01" / "model.npz").read_bytes() == earlier
    assert not (tmp_path / "watch" / "epoch-01" / "metrics.json").exists()


# ------------------------------------------------------------ the test part


def test_the_test_part_is_never_read(example, csv_file, tmp_path, seal, monkeypatch):
    path, _ = csv_file
    prepare = example.prepare
    monkeypatch.setattr(example, "prepare", lambda *a, **k: seal(prepare(*a, **k), "test"))

    epochs = watch(example, path, tmp_path / "watch", epochs=2)

    assert len(epochs) == 2
    assert not openings_log(path).exists()
    assert list((tmp_path / "watch").rglob("scores-test.npz")) == []
    assert list((tmp_path / "watch").rglob("evaluation-test.json")) == []


# ------------------------------------------------------------- the printing


def test_a_line_of_the_table_gives_the_cut_before_the_rule(example, capsys):
    def answer(probability, cut, rule):
        flagged = {"cheapest_cut": cut, "expected_cost_rule": rule}
        return {"results": [{"logit": 0.0, "probability": probability, "flagged": flagged}]}

    epoch = example.Epoch(
        result=EpochResult(
            epoch=7,
            train_loss=0.25,
            validation_loss=0.5,
            validation_average_precision=0.75,
            seconds=0.0,
        ),
        run_dir=Path("unused"),
        answers=[answer(0.125, True, False), answer(0.5, False, True)],
    )

    example.print_epoch(epoch)

    assert capsys.readouterr().out.split() == [
        *["7", "0.25000", "0.7500"],
        *["|", "0.12500", "flag", "pass"],
        *["|", "0.50000", "pass", "flag"],
    ]


def test_the_table_printed_is_the_table_of_the_epochs(example, csv_file, tmp_path, capsys):
    path, _ = csv_file
    transactions = load_transactions(path)
    rows = rows_by_hand(transactions)

    epochs = watch(example, path, tmp_path / "watch", epochs=3)

    lines = capsys.readouterr().out.splitlines()
    # What is watched: each row's name, its amount, and what it is.
    start = lines.index("watching three validation transactions, each sent to the API alone:")
    names = ["smallest fraud", "largest fraud", "largest genuine"]
    kinds = ["(a fraud)", "(a fraud)", "(genuine)"]
    for line, name, kind, row in zip(lines[start + 1 : start + 4], names, kinds, rows, strict=True):
        assert line.split("amount") == [
            f"  {name:<16} ",
            f" {transactions.amount[row]:>10,.2f}  {kind}",
        ]
    # The heading names the three in the order their answers are printed.
    heading = [cell.strip() for cell in lines[start + 4].split("|")]
    assert heading == ["", *names]
    assert lines[start + 5].split("|")[0].split() == ["epoch", "train", "loss", "val", "AP"]

    # One line for each epoch, in order, with that epoch's measurements and answers.
    table = lines[start + 6 : start + 6 + len(epochs)]
    assert lines[start + 6 + len(epochs)].startswith("3 epochs in ")  # and no line more
    for line, epoch in zip(table, epochs, strict=True):
        first, *cells = (cell.split() for cell in line.split("|"))
        assert first == [
            str(epoch.result.epoch),
            f"{epoch.result.train_loss:.5f}",
            f"{epoch.result.validation_average_precision:.4f}",
        ]
        assert len(cells) == 3
        for cell, answer in zip(cells, epoch.answers, strict=True):
            (result,) = answer["results"]
            assert cell == [
                f"{result['probability']:.5f}",
                "flag" if result["flagged"]["cheapest_cut"] else "pass",
                "flag" if result["flagged"]["expected_cost_rule"] else "pass",
            ]
    assert [line.split()[0] for line in table] == ["1", "2", "3"]

    # The prices named under the table are the ones every epoch was evaluated with.
    for epoch in epochs:
        evaluation = json.loads((epoch.run_dir / "evaluation.json").read_text(encoding="utf-8"))
        costs = evaluation["choices"]["costs"]
        assert (
            f"({costs['false_alarm']:g} for a false alarm, the amount plus "
            f"{costs['missed_fraud_fee']:g} for a missed fraud)"
        ) in "\n".join(lines)


def test_the_first_and_the_last_answer_are_printed_whole(example, csv_file, tmp_path, capsys):
    path, _ = csv_file

    epochs = watch(example, path, tmp_path / "watch", epochs=3)

    printed = capsys.readouterr().out
    for epoch in (epochs[0], epochs[-1]):
        heading = f"the API's answer about the smallest fraud after epoch {epoch.result.epoch}:\n"
        after = printed.split(heading)[1]
        whole, _ = json.JSONDecoder().raw_decode(after)
        assert whole == epoch.answers[0]
    assert "after epoch 2:" not in printed


def test_patience_is_refused(example, csv_file, tmp_path):
    path, _ = csv_file

    with pytest.raises(SystemExit):
        example.main(["--data", str(path), "--run-dir", str(tmp_path), "--patience", "2"])

    assert list(tmp_path.iterdir()) == [path]  # nothing was trained or written
