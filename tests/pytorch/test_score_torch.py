"""Scoring a PyTorch run, and taking it through the evaluation.

The guard on the test part and the evaluation script are tested in full with
the engine's network, in tests/test_scoring.py and tests/test_evaluate.py.
Here the same path is walked once with a PyTorch model.

Skipped when PyTorch is not installed.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fraudnet import evaluate, score_engine, score_torch, train_engine, train_torch
from fraudnet.data.creditcard import load_transactions, sha256_of
from fraudnet.data.pipeline import prepare
from fraudnet.evaluation import load_scores
from fraudnet.metrics import average_precision
from fraudnet.pytorch.saving import load_model
from fraudnet.pytorch.training import predict_logits
from fraudnet.scoring import read_openings


def train(csv_path, run_dir, *extra):
    train_torch.main(["--data", str(csv_path), "--run-dir", str(run_dir), "--epochs", "3", *extra])
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def score(run_dir, *extra, data=None):
    return load_scores(score_torch.main(["--run-dir", str(run_dir), *extra], data=data))


@pytest.fixture
def run(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    summary = train(path, run_dir)
    return run_dir, path, prepare(load_transactions(path)), summary


@pytest.mark.parametrize("flags, dtype", [([], torch.float32), (["--float64"], torch.float64)])
def test_scoring_writes_the_saved_models_scores_of_the_validation_rows(
    csv_file, tmp_path, flags, dtype
):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train(path, run_dir, *flags)
    data = prepare(load_transactions(path))

    scores = score(run_dir)

    model, _ = load_model(run_dir / "model.pt")
    assert next(model.parameters()).dtype == dtype
    expected = predict_logits(model, torch.from_numpy(data.validation.x).to(dtype))
    # Scored in the model's own precision, then stored in 64-bit without a change.
    np.testing.assert_array_equal(scores.logits, expected.numpy()[:, 0].astype(np.float64))
    np.testing.assert_array_equal(scores.labels, data.validation.y[:, 0])
    np.testing.assert_array_equal(scores.amounts, data.validation.amount)
    assert scores.model_sha256 == sha256_of(run_dir / "model.pt")


def test_the_scores_give_back_the_average_precision_the_training_run_reported(run):
    run_dir, _, _, summary = run

    scores = score(run_dir)

    assert (
        average_precision(scores.labels, scores.logits)
        == (summary["validation"]["average_precision"])
    )


def test_a_model_trained_with_dropout_is_scored_without_it(csv_file, tmp_path, monkeypatch):
    """Scoring is evaluation: nothing is dropped, so scoring twice gives the same scores."""
    import fraudnet.pytorch.model as model_module

    monkeypatch.setattr(model_module, "Dropout", torch.nn.Dropout)  # a stand-in for exercise 5
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train(path, run_dir, "--dropout", "0.5")

    first = score(run_dir)
    second = score(run_dir)

    np.testing.assert_array_equal(first.logits, second.logits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics processor")
def test_a_model_trained_on_the_graphics_processor_is_scored_on_the_processor(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    summary = train(path, run_dir, "--device", "cuda")

    scores = score(run_dir)

    assert average_precision(scores.labels, scores.logits) == pytest.approx(
        summary["validation"]["average_precision"], abs=1e-6
    )


def test_scoring_the_validation_part_never_reads_the_test_part(run, seal):
    run_dir, _, data, _ = run

    plain = score(run_dir, data=data)
    sealed = score(run_dir, data=seal(data, "test"))

    np.testing.assert_array_equal(sealed.logits, plain.logits)


def test_each_scoring_script_refuses_a_run_of_the_other_kind(run, csv_file, tmp_path):
    run_dir, path, *_ = run
    engine_run = tmp_path / "engine"
    train_engine.main(["--data", str(path), "--run-dir", str(engine_run), "--epochs", "2"])

    with pytest.raises(SystemExit, match="kind 'engine'.*fraudnet.score_engine"):
        score_torch.main(["--run-dir", str(engine_run)])
    with pytest.raises(SystemExit, match="kind 'pytorch'.*fraudnet.score_torch"):
        score_engine.main(["--run-dir", str(run_dir)])


def test_a_pytorch_run_goes_through_the_whole_evaluation(run, seal):
    run_dir, path, data, _ = run

    with pytest.raises(SystemExit, match="only after the validation part has been evaluated"):
        score(run_dir, "--part", "test", data=seal(data, "test"))

    validation = score(run_dir)
    (evaluation,) = evaluate.main([str(run_dir)])
    test = score(run_dir, "--part", "test")
    (final,) = evaluate.main([str(run_dir), "--test"])

    assert evaluation["model"]["file"] == "model.pt"
    assert evaluation["model"]["implementation"]["name"] == "pytorch"
    assert evaluation["validation"]["average_precision"] == average_precision(
        validation.labels, validation.logits
    )
    assert final["test"]["average_precision"] == average_precision(test.labels, test.logits)
    assert final["choices"] == evaluation["choices"]
    assert [entry["implementation"] for entry in read_openings(path)] == ["pytorch"]
