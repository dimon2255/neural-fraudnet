"""What the scoring scripts have in common, and the guard on the test part.

A scoring script turns a trained model and one part of the data into a file
of scores, which `fraudnet.evaluate` then measures. There is one script per
kind of model, because each kind is loaded and run in its own way:

    python -m fraudnet.score_engine      # the from-scratch network
    python -m fraudnet.score_torch       # the PyTorch network
    python -m fraudnet.score_trees       # the tree baseline

Everything that does not depend on the kind of model is written once, here.
That includes the one place in the project where the rows of the test part
are read: `score`, when it is asked for `--part test`. It refuses unless the
choices for the model were made on the validation part first, and it records
every time it goes ahead. See docs/adr/005.

Nothing here imports PyTorch or scikit-learn.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data.creditcard import load_transactions, sha256_of
from .data.pipeline import PreparedData, prepare
from .data.preprocess import Standardizer
from .evaluation.scores import PARTS, Scores, save_scores

__all__ = [
    "EVALUATION_FILE",
    "MODEL_FILES",
    "SCORES_FILES",
    "SCORING_SCRIPTS",
    "TEST_EVALUATION_FILE",
    "model_file",
    "openings_log",
    "parse_args",
    "read_openings",
    "read_summary",
    "require_frozen_choices",
    "score",
    "scoring_of_test_part",
]

# The model file each kind of run writes.
MODEL_FILES = {"engine": "model.npz", "pytorch": "model.pt", "trees": "model.pkl"}
# The script that scores each kind.
SCORING_SCRIPTS = {"engine": "score_engine", "pytorch": "score_torch", "trees": "score_trees"}

SCORES_FILES = {"validation": "scores-validation.npz", "test": "scores-test.npz"}
EVALUATION_FILE = "evaluation.json"
TEST_EVALUATION_FILE = "evaluation-test.json"

# Scores the rows it is given: features in, one logit per row out.
Predict = Callable[[np.ndarray], np.ndarray]
# Opens a model file. Given the file and the run's summary, returns the
# function that scores rows and the scaler that was saved with the model.
Loader = Callable[[Path, dict], tuple[Predict, Standardizer]]


def parse_args(argv: Sequence[str] | None, description: str, run_dir: Path) -> argparse.Namespace:
    """The flags every scoring script takes. `run_dir` is the default run folder."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--run-dir", type=Path, default=run_dir, help="the folder of a finished run"
    )
    parser.add_argument(
        "--part",
        choices=PARTS,
        default="validation",
        help="which rows to score; 'test' only works once the validation part is evaluated",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="the dataset CSV; by default the file the run was trained on",
    )
    return parser.parse_args(argv)


def read_summary(run_dir: Path) -> dict:
    """The `metrics.json` of a finished run."""
    path = run_dir / "metrics.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: there is no finished run in this folder.")
    return json.loads(path.read_text(encoding="utf-8"))


def model_file(run_dir: Path, summary: dict) -> Path:
    """Where the run's model is. Which file that is depends on the kind of run."""
    path = run_dir / MODEL_FILES[summary["implementation"]["name"]]
    if not path.exists():
        raise SystemExit(f"{path} not found: the run's summary is there but its model is not.")
    return path


def openings_log(data_path: Path) -> Path:
    """The file that records every scoring of the test part of one dataset file.

    It is kept beside the dataset file and not in a run folder: the question
    it answers is how often the test rows of that file have been used, by any
    run. One entry per model means the measurement was made once.

    The log is found by the path of the dataset file, and a run records that
    path when it is trained. There has to be one log per run, so the test part
    is scored only through the recorded path (`score` refuses any other), and
    the evaluation script refuses a run whose dataset file is no longer at it.

    What remains: a model trained on a copy of the file under another name
    has the copy's log, and the two logs are not added up. Each entry
    therefore records the SHA-256 of the dataset file, so that entries for
    the same data can be recognised wherever they were written. And a
    relative path, which is the default, means the file it leads to from the
    folder a command is run in: run the commands from the folder the run was
    trained from.
    """
    return data_path.with_name(data_path.name + ".test-openings.jsonl")


def read_openings(data_path: Path) -> list[dict]:
    """Every recorded scoring of the test part of this dataset file, oldest first."""
    log = openings_log(data_path)
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]


def scoring_of_test_part(data_path: Path, model_sha256: str) -> dict | None:
    """The first recorded scoring of the test part with this model, or None.

    A model is named by the SHA-256 of its file, not by the folder it is in.
    Training repeats exactly from a seed, so the same model can sit in two
    folders; once its test part is scored from one of them, its choices are
    frozen in both.
    """
    for entry in read_openings(data_path):
        if entry["model_sha256"] == model_sha256:
            return entry
    return None


def require_frozen_choices(run_dir: Path, model_sha256: str) -> None:
    """Refuse to go on unless the choices for exactly this model are already made.

    The calibration and the cut are chosen on the validation part and written
    to `evaluation.json`. The test part may be scored only after that, so
    that nothing about the model can still be chosen once its test scores
    are known.
    """
    path = run_dir / EVALUATION_FILE
    if not path.exists():
        raise SystemExit(
            f"{path} not found. The test part is scored only after the validation part has "
            "been evaluated: score the validation part, then run `python -m fraudnet.evaluate "
            f"{run_dir}`."
        )
    evaluated = json.loads(path.read_text(encoding="utf-8"))["model"]["sha256"]
    if evaluated != model_sha256:
        raise SystemExit(
            f"{path} was written for another model than the one in the folder now: the model "
            "has been trained again since. Score and evaluate the validation part again first."
        )


def _record_opening(data_path: Path, run_dir: Path, summary: dict, model_sha256: str) -> int:
    """Add a line to the log of test-part scorings and return how many it now holds."""
    log = openings_log(data_path)
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "implementation": summary["implementation"]["name"],
        "model_sha256": model_sha256,
        # Says which data the entry is about, whatever the file is called.
        "data_sha256": sha256_of(data_path) if data_path.exists() else None,
    }
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")
    return len(read_openings(data_path))


def score(
    args: argparse.Namespace,
    implementation: str,
    load: Loader,
    data: PreparedData | None = None,
) -> Path:
    """Score one part of the data with a run's model, and write the scores file.

    `implementation` is the kind of run this script scores, and `load` opens
    a model of that kind. `data` is the prepared dataset; it is read from the
    file when not given.

    Only the part asked for is read. Scoring the validation part leaves the
    test rows untouched, and the other way round.
    """
    summary = read_summary(args.run_dir)
    found = summary["implementation"]["name"]
    if found != implementation:
        raise SystemExit(
            f"{args.run_dir} holds a run of kind {found!r}. "
            f"Score it with `python -m fraudnet.{SCORING_SCRIPTS[found]}`."
        )
    model_path = model_file(args.run_dir, summary)
    # The hash is taken before the file is opened, and it names the model in
    # every file written from here on.
    model_sha256 = sha256_of(model_path)

    recorded_path = Path(summary["settings"]["data"])
    data_path = args.data if args.data is not None else recorded_path
    if args.part == "test" and data_path.resolve() != recorded_path.resolve():
        # The evaluation script looks for the log beside the recorded path. A
        # scoring logged beside any other file would be one it never sees.
        raise SystemExit(
            f"The test part is scored only through the dataset file the run was trained on, "
            f"{recorded_path}: the log of its scorings is kept beside that file, and a run "
            f"has one log. {data_path} is another path."
        )
    if data is None:
        if not data_path.exists():
            raise SystemExit(
                f"{data_path} not found. Run `python -m fraudnet.data.creditcard` to download it."
            )
        # The features are rebuilt the way the run built them.
        data = prepare(load_transactions(data_path), time_of_day=summary["settings"]["time_of_day"])

    predict, standardizer = load(model_path, summary)
    # A model is saved with the scaler of its training rows. If the data file
    # gives another scaler, these are not the rows the model was trained on,
    # and its scores on them would mean nothing.
    if not (
        np.array_equal(standardizer.mean, data.standardizer.mean)
        and np.array_equal(standardizer.scale, data.standardizer.scale)
    ):
        raise SystemExit(
            f"The model in {args.run_dir} was not trained on the training rows of {data_path}: "
            "the scaler saved with it is a different one."
        )

    if args.part == "test":
        require_frozen_choices(args.run_dir, model_sha256)
        # Recorded before the rows are read, so that a scoring that fails
        # half-way is still on record. The entry goes beside the recorded
        # path, whatever spelling of it was given (a link, a short name):
        # that is where the evaluation script looks.
        count = _record_opening(recorded_path, args.run_dir, summary, model_sha256)
        print(
            f"scoring the test part: entry {count} in {openings_log(recorded_path)}, "
            "which lists every scoring of it"
        )

    part = getattr(data, args.part)
    scores = Scores(
        part=args.part,
        logits=np.asarray(predict(part.x), dtype=np.float64).reshape(-1),
        labels=np.asarray(part.y, dtype=np.float64).reshape(-1),
        amounts=part.amount,
        model_sha256=model_sha256,
    )
    path = args.run_dir / SCORES_FILES[args.part]
    save_scores(path, scores)
    print(f"wrote {path}: {scores.rows:,} {args.part} rows, {scores.frauds} frauds")
    return path
