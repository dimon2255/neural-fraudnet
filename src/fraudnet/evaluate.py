"""Measure runs that have been scored: ranking, calibration and the cost of decisions.

    python -m fraudnet.evaluate runs/engine runs/torch runs/trees
    python -m fraudnet.evaluate runs/torch --baseline runs/trees
    python -m fraudnet.evaluate runs/engine runs/torch runs/trees --test

Each run folder must hold a scores file, written by the scoring script for
its kind of model. For each run this prints a report and writes
`evaluation.json`: the measurements on the validation part, and the choices
made there (the calibration and the cheapest cut).

`--test` measures the test part instead and writes `evaluation-test.json`.
It takes no other flag. Every setting, and every choice, is read from the
run's `evaluation.json`, so the test part cannot shape any of them.

This script needs only NumPy, whatever kind of model produced the scores.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .data.creditcard import sha256_of
from .evaluation.cost import Costs
from .evaluation.report import Choices, choose, measure
from .evaluation.scores import Scores, load_scores
from .scoring import (
    EVALUATION_FILE,
    SCORES_FILES,
    SCORING_SCRIPTS,
    TEST_EVALUATION_FILE,
    model_file,
    read_summary,
    scoring_of_test_part,
)

__all__ = ["evaluate_test", "evaluate_validation", "main", "parse_args"]

_ONLY_FOR_VALIDATION = ("false_alarm_cost", "missed_fraud_fee", "roc_auc", "bootstrap", "seed")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+", help="run folders that have been scored")
    parser.add_argument(
        "--false-alarm-cost",
        type=float,
        default=None,
        help=f"assumed cost of flagging a genuine transaction (default {Costs().false_alarm:g})",
    )
    parser.add_argument(
        "--missed-fraud-fee",
        type=float,
        default=None,
        help=(
            "assumed cost of a missed fraud on top of its amount "
            f"(default {Costs().missed_fraud_fee:g})"
        ),
    )
    parser.add_argument(
        "--roc-auc",
        action="store_true",
        default=None,
        help="also report the area under the ROC curve (exercise 7)",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help="resamples for a 95%% interval around average precision (exercise 8); 0 for none",
    )
    parser.add_argument("--seed", type=int, default=None, help="seed of the resampling (default 0)")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="a scored run to compare every other run with, on the same rows",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="measure the test part, with the settings and choices of each run's evaluation.json",
    )
    args = parser.parse_args(argv)

    given = [
        name for name in (*_ONLY_FOR_VALIDATION, "baseline") if getattr(args, name) is not None
    ]
    if args.test and given:
        flags = ", ".join("--" + name.replace("_", "-") for name in given)
        parser.error(
            f"--test takes no other flag, but got {flags}. The test part is measured with "
            "the settings each run's evaluation.json was written with."
        )
    if args.bootstrap is not None and args.bootstrap < 0:
        parser.error("--bootstrap cannot be negative")
    return args


def _current_scores(run_dir: Path, part: str) -> tuple[dict, str, Scores]:
    """The run's summary, the SHA-256 of its model, and its scores on `part`.

    Refuses scores that belong to another model than the one in the folder:
    the run has been trained again since it was scored.
    """
    summary = read_summary(run_dir)
    model_sha256 = sha256_of(model_file(run_dir, summary))
    script = SCORING_SCRIPTS[summary["implementation"]["name"]]
    command = f"python -m fraudnet.{script} --run-dir {run_dir}" + (
        " --part test" if part == "test" else ""
    )

    path = run_dir / SCORES_FILES[part]
    if not path.exists():
        raise SystemExit(f"{path} not found. Score the {part} part first: `{command}`.")
    scores = load_scores(path)
    if scores.part != part:
        raise SystemExit(f"{path} holds scores of the {scores.part} part, not of the {part} part.")
    if scores.model_sha256 != model_sha256:
        raise SystemExit(
            f"{path} holds the scores of another model than the one in the folder now: "
            f"the model has been trained again since. Score it again: `{command}`."
        )
    return summary, model_sha256, scores


def _write_json(path: Path, content: dict) -> None:
    """Write under a second name and rename, so a crash never leaves half a file at `path`."""
    partial = path.with_name(path.name + ".partial")
    # allow_nan=False: a NaN here would be a bug, and it is not valid JSON.
    partial.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def evaluate_validation(
    run_dir: Path,
    costs: Costs,
    *,
    with_roc_auc: bool = False,
    bootstrap: int = 0,
    seed: int = 0,
    baseline_dir: Path | None = None,
) -> dict:
    """Make the choices for one run on its validation scores, measure, and write evaluation.json."""
    summary, model_sha256, scores = _current_scores(run_dir, "validation")

    # Two signs that this model's test part has been scored: test scores of it
    # in this folder, or an entry for it in the log beside the dataset. The
    # log matters because training repeats exactly from a seed: the same model
    # can be in another folder, or come back to this one after being replaced.
    test_scores = run_dir / SCORES_FILES["test"]
    scored_here = test_scores.exists() and load_scores(test_scores).model_sha256 == model_sha256
    data_path = Path(summary["settings"]["data"])
    if not scored_here and not data_path.exists():
        # A log that cannot be found must not read as "never scored". The path
        # is the one given when the run was trained, and a relative one only
        # leads to the file from the folder the training was started in.
        raise SystemExit(
            f"{run_dir}: the dataset file this run was trained on, {data_path}, is not found "
            "from here, so the log of test-part scorings kept beside it cannot be checked and "
            f"{EVALUATION_FILE} is not written. Run this from the folder the run was trained "
            "from, with the dataset file where it was."
        )
    logged = scoring_of_test_part(data_path, model_sha256)
    if scored_here or logged is not None:
        where = f" (from {logged['run_dir']}, on {logged['time']})" if logged else ""
        raise SystemExit(
            f"{run_dir}: the test part has been scored with this model{where}, so the choices "
            f"made for it on the validation part are frozen and {EVALUATION_FILE} is not "
            "written. Choosing again now would be choosing with the test part in view."
        )

    baseline = None
    if baseline_dir is not None:
        _, baseline_sha256, baseline_scores = _current_scores(baseline_dir, "validation")
        if baseline_sha256 != model_sha256:  # a run is not compared with itself
            baseline = baseline_scores

    choices = choose(scores, costs)
    evaluation = {
        "model": {
            "file": model_file(run_dir, summary).name,
            "sha256": model_sha256,
            "implementation": summary["implementation"],
        },
        "settings": {
            "roc_auc": with_roc_auc,
            "bootstrap": bootstrap,
            "seed": seed,
            "baseline": None if baseline is None else str(baseline_dir),
        },
        "choices": choices.to_json(),
        "validation": measure(
            scores,
            choices,
            with_roc_auc=with_roc_auc,
            bootstrap=bootstrap,
            seed=seed,
            baseline=baseline,
        ),
    }
    _write_json(run_dir / EVALUATION_FILE, evaluation)
    return evaluation


def evaluate_test(run_dir: Path) -> dict:
    """Measure one run on its test scores with its frozen choices, and write evaluation-test.json.

    Nothing is chosen here. The calibration, the cut, the costs and the
    switches all come from the run's `evaluation.json`.
    """
    summary, model_sha256, scores = _current_scores(run_dir, "test")
    path = run_dir / EVALUATION_FILE
    if not path.exists():
        raise SystemExit(f"{path} not found: there are no frozen choices to measure with.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["model"]["sha256"] != model_sha256:
        raise SystemExit(
            f"{path} was written for another model than the one in the folder now. "
            "Its choices do not belong to the model that was scored."
        )
    settings = frozen["settings"]

    baseline = None
    if settings["baseline"] is not None:
        baseline_dir = Path(settings["baseline"])
        _, baseline_sha256, baseline = _current_scores(baseline_dir, "test")
        if baseline_sha256 != frozen["validation"]["against_baseline"]["model_sha256"]:
            raise SystemExit(
                f"The baseline in {baseline_dir} is no longer the model this run was compared "
                "with on the validation part."
            )

    evaluation = {
        "model": frozen["model"],
        "settings": settings,
        "choices": frozen["choices"],
        "test": measure(
            scores,
            Choices.from_json(frozen["choices"]),
            with_roc_auc=settings["roc_auc"],
            bootstrap=settings["bootstrap"],
            seed=settings["seed"],
            baseline=baseline,
        ),
    }
    _write_json(run_dir / TEST_EVALUATION_FILE, evaluation)
    return evaluation


# ------------------------------------------------------------------- printing


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _print_calibration(name: str, calibration: dict) -> None:
    print(f"    {name}")
    print("      probability         rows  frauds  mean probability  fraud rate")
    for band in calibration["bands"]:
        mean = "-" if band["mean_probability"] is None else f"{band['mean_probability']:.5f}"
        rate = "-" if band["fraud_rate"] is None else f"{band['fraud_rate']:.5f}"
        print(
            f"      {band['low']:<5g} to {band['high']:<5g}  {band['rows']:>7,}  "
            f"{band['frauds']:>6}  {mean:>16}  {rate:>10}"
        )


def print_report(run_dir: Path, part: str, evaluation: dict) -> None:
    """Print one run's measurements on one part, for a person to read."""
    result, choices = evaluation[part], evaluation["choices"]
    name = evaluation["model"]["implementation"]["name"]
    print(
        f"\n{run_dir}: {name}, {part} part, {result['rows']:,} rows, "
        f"{result['frauds']} frauds ({100 * result['fraud_rate']:.3f}%)"
    )

    print("  Ranking")
    print(
        f"    average precision  {result['average_precision']:.4f}   "
        f"(a random ranking scores about {result['fraud_rate']:.4f})"
    )
    if "average_precision_interval" in result:
        low, high = result["average_precision_interval"]
        resamples = evaluation["settings"]["bootstrap"]
        print(f"    95% interval       {low:.4f} to {high:.4f}   from {resamples:,} resamples")
    if "roc_auc" in result:
        print(f"    area under ROC     {result['roc_auc']:.4f}")
    if "against_baseline" in result:
        comparison = result["against_baseline"]
        line = (
            f"    against baseline   {comparison['difference']:+.4f}   "
            f"(the baseline scores {comparison['average_precision']:.4f})"
        )
        if "difference_interval" in comparison:
            low, high = comparison["difference_interval"]
            line += f"   95% interval {low:+.4f} to {high:+.4f}"
        print(line)

    raw, corrected = result["calibration"]["as_scored"], result["calibration"]["corrected"]
    calibration = choices["calibration"]
    print(f"  Calibration          frauds expected        loss   (there were {result['frauds']})")
    print(f"    as scored          {raw['expected_frauds']:>15.1f}  {raw['log_loss']:>10.5f}")
    print(
        f"    corrected          {corrected['expected_frauds']:>15.1f}  "
        f"{corrected['log_loss']:>10.5f}   slope {calibration['slope']:.3f}, "
        f"intercept {calibration['intercept']:+.3f}, fitted on the validation part"
    )
    _print_calibration("as scored", raw)
    _print_calibration("corrected", corrected)

    cut = choices["cut"]["probability"]
    print(
        "  Decisions                        caught  false alarms  precision  recall          cost"
    )
    labels = {
        "flag_nothing": "flag nothing",
        "probability_0.5": "probability 0.5 or more",
        "cheapest_cut": f"cheapest cut ({cut:.4f} or more)",
        "expected_cost_rule": "expected-cost rule",
    }
    for key, label in labels.items():
        decision = result["decisions"][key]
        precision = "-" if decision["precision"] is None else f"{decision['precision']:.3f}"
        print(
            f"    {label:<30} {decision['true_positives']:>6}  {decision['false_positives']:>12,}  "
            f"{precision:>9}  {decision['recall']:>6.3f}  {_money(decision['cost']):>12}"
        )
    costs = choices["costs"]
    print(
        f"    Costs are assumptions: {costs['false_alarm']:g} for a false alarm, and the amount "
        f"plus {costs['missed_fraud_fee']:g} for a missed fraud."
    )


def _print_summary(part: str, evaluations: list[tuple[Path, dict]]) -> None:
    width = max(len(str(run_dir)) for run_dir, _ in evaluations)
    print(f"\nSummary, {part} part. Costs under the stated assumptions.")
    print(f"  {'run':<{width}}  average precision  cost at 0.5  cheapest cut  expected-cost rule")
    for run_dir, evaluation in evaluations:
        result = evaluation[part]
        decisions = result["decisions"]
        print(
            f"  {run_dir!s:<{width}}  {result['average_precision']:>17.4f}  "
            f"{_money(decisions['probability_0.5']['cost']):>11}  "
            f"{_money(decisions['cheapest_cut']['cost']):>12}  "
            f"{_money(decisions['expected_cost_rule']['cost']):>18}"
        )


def main(argv: Sequence[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    part = "test" if args.test else "validation"
    # A cost of 0 is a setting like any other, so "not given" is tested for by name.
    costs = Costs(
        **{
            name: value
            for name, value in (
                ("false_alarm", args.false_alarm_cost),
                ("missed_fraud_fee", args.missed_fraud_fee),
            )
            if value is not None
        }
    )

    evaluations = []
    for run_dir in args.runs:
        if args.test:
            evaluation = evaluate_test(run_dir)
        else:
            evaluation = evaluate_validation(
                run_dir,
                costs,
                with_roc_auc=bool(args.roc_auc),
                bootstrap=args.bootstrap or 0,
                seed=args.seed or 0,
                baseline_dir=args.baseline,
            )
        print_report(run_dir, part, evaluation)
        evaluations.append((run_dir, evaluation))

    if len(evaluations) > 1:
        _print_summary(part, evaluations)
    written = TEST_EVALUATION_FILE if args.test else EVALUATION_FILE
    print(f"\nwrote {written} to each of {len(evaluations)} run folder(s)")
    return [evaluation for _, evaluation in evaluations]


if __name__ == "__main__":
    main()
