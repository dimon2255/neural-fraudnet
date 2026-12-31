"""The web layer: what a request must look like, and what comes back.

The scoring itself is tested in tests/test_serving.py. Here the question is
whether the same answers survive the trip through HTTP and JSON, and whether
everything the model was never meant to see is turned away at the door.

The two features behind an exercise switch (`--explain`, `--drift`) are
tested with stand-ins that only show what they were called with, so these
tests hold the code around each exercise whether or not it is written.

Skipped when FastAPI is not installed: `pip install -e ".[api]"`.
"""

import copy
import dataclasses
import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient

from fraudnet import evaluate, monitoring, score_engine, serve, serving, train_engine
from fraudnet.data.pipeline import TEST_FROM, VALIDATION_FROM
from fraudnet.data.split import split_by_time
from fraudnet.evaluation import load_scores
from fraudnet.monitoring import ScoreMonitor
from fraudnet.serve import MAX_TRANSACTIONS, create_app
from fraudnet.serving import Scorer


def make_servable(csv_path, run_dir, *extra):
    """Train, score the validation part and evaluate it: everything a run needs to be served."""
    train_engine.main(
        [
            "--data",
            str(csv_path),
            "--run-dir",
            str(run_dir),
            "--epochs",
            "30",
            "--lr",
            "0.01",
            *extra,
        ]
    )
    score_engine.main(["--run-dir", str(run_dir)])
    evaluate.main([str(run_dir)])
    return run_dir


def as_sent(transactions, with_seconds=False):
    """The raw validation transactions as the JSON a caller would send, one entry each."""
    rows = split_by_time(transactions.seconds, VALIDATION_FROM, TEST_FROM).validation
    sent = []
    for i in rows:
        entry = {
            "components": transactions.components[i].tolist(),
            "amount": float(transactions.amount[i]),
        }
        if with_seconds:
            entry["seconds"] = float(transactions.seconds[i])
        sent.append(entry)
    return sent


def arrays(sent):
    return [entry["components"] for entry in sent], [entry["amount"] for entry in sent]


def read(run_dir, name="evaluation.json"):
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def post(client, body):
    """Send a body exactly as written, so that NaN and Infinity reach the service as such."""
    return client.post(
        "/score", content=json.dumps(body), headers={"content-type": "application/json"}
    )


@pytest.fixture
def served_run(csv_file, tmp_path):
    """A run that can be served: its folder, and its validation transactions as JSON."""
    path, transactions = csv_file
    return make_servable(path, tmp_path / "run"), as_sent(transactions)


@pytest.fixture
def client(served_run):
    run_dir, _ = served_run
    return TestClient(create_app(Scorer.from_run(run_dir)))


# ------------------------------------------------------------ the two readings


def test_health_says_which_model_is_held(served_run, client):
    run_dir, _ = served_run

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_sha256": serving.sha256_of(run_dir / "model.npz"),
    }


def test_the_model_is_described_with_its_choices_and_its_validation_figures(served_run, client):
    run_dir, _ = served_run
    evaluation, summary = read(run_dir), read(run_dir, "metrics.json")

    described = client.get("/model").json()

    assert described["model"] == evaluation["model"]
    assert described["features"] == summary["features"] and len(described["features"]) == 29
    assert described["needs_seconds"] is False
    assert described["choices"] == evaluation["choices"]
    # Any figure that rests on the two assumed prices says so.
    assert "assumptions, not measurements" in described["costs_note"]
    measured = evaluation["validation"]
    assert described["validation"] == {
        "rows": measured["rows"],
        "frauds": measured["frauds"],
        "average_precision": measured["average_precision"],
        "decisions": {
            name: measured["decisions"][name]
            for name in ("flag_nothing", "cheapest_cut", "expected_cost_rule")
        },
    }
    assert described["switches"] == {"explain": False, "drift": False}
    # Nothing measured on the test part is given out here.
    assert "test" not in described


# --------------------------------------------------------------------- scoring


def test_the_scores_survive_the_trip_through_http(served_run, client):
    """The whole path: JSON, the checks, the arrays, the network, and back as JSON."""
    run_dir, sent = served_run
    saved = load_scores(run_dir / "scores-validation.npz")

    response = post(client, {"transactions": sent})

    assert response.status_code == 200
    answer = response.json()
    assert answer["model_sha256"] == saved.model_sha256
    assert len(answer["results"]) == saved.rows > 100
    logits = [result["logit"] for result in answer["results"]]
    np.testing.assert_allclose(logits, saved.logits, rtol=1e-9, atol=1e-12)


def test_an_answer_is_what_the_scoring_core_gives(served_run, client):
    run_dir, sent = served_run
    scored = Scorer.from_run(run_dir).score(*arrays(sent))

    results = post(client, {"transactions": sent}).json()["results"]

    # JSON carries a float exactly, so these are equal to the last digit.
    assert [result["logit"] for result in results] == scored.logits.tolist()
    assert [result["probability"] for result in results] == scored.probabilities.tolist()
    by_cut = [result["flagged"]["cheapest_cut"] for result in results]
    by_rule = [result["flagged"]["expected_cost_rule"] for result in results]
    assert by_cut == scored.flagged_by_cut.tolist()
    assert by_rule == scored.flagged_by_expected_cost.tolist()
    # Both rules flag some rows and not all, and they are not the same list.
    assert 0 < sum(by_cut) < len(sent) and 0 < sum(by_rule) < len(sent)
    assert by_cut != by_rule
    assert set(results[0]) == {"logit", "probability", "flagged"}
    assert set(results[0]["flagged"]) == {"cheapest_cut", "expected_cost_rule"}


def test_one_transaction_is_answered_as_it_is_among_others(served_run, client):
    _, sent = served_run
    together = post(client, {"transactions": sent[:20]}).json()["results"]

    alone = [post(client, {"transactions": [one]}).json()["results"][0] for one in sent[:20]]

    np.testing.assert_allclose(
        [result["logit"] for result in alone],
        [result["logit"] for result in together],
        rtol=1e-9,
        atol=1e-12,
    )
    assert [result["flagged"] for result in alone] == [result["flagged"] for result in together]


def test_whole_numbers_are_accepted_where_a_number_is_asked_for(client):
    response = post(client, {"transactions": [{"components": [0] * 28, "amount": 10}]})

    assert response.status_code == 200


def test_the_largest_request_allowed_is_answered(served_run, client):
    _, sent = served_run
    many = (sent * (MAX_TRANSACTIONS // len(sent) + 1))[:MAX_TRANSACTIONS]

    response = post(client, {"transactions": many})

    assert MAX_TRANSACTIONS == 1000
    assert response.status_code == 200 and len(response.json()["results"]) == MAX_TRANSACTIONS


# ------------------------------------------------------ turned away at the door


def changed(sent, **fields):
    """The first transaction with some of its fields replaced, as a one-transaction request."""
    return {"transactions": [{**sent[0], **fields}]}


def without(sent, field):
    entry = dict(sent[0])
    del entry[field]
    return {"transactions": [entry]}


REFUSED = {
    "27 components": lambda sent: changed(sent, components=sent[0]["components"][:27]),
    "29 components": lambda sent: changed(sent, components=[*sent[0]["components"], 0.0]),
    "a component that is not a number": lambda sent: changed(
        sent, components=[float("nan"), *sent[0]["components"][1:]]
    ),
    "a component that is infinite": lambda sent: changed(
        sent, components=[*sent[0]["components"][:27], float("inf")]
    ),
    "a component given as text": lambda sent: changed(
        sent, components=["0.5", *sent[0]["components"][1:]]
    ),
    "components that are not a list": lambda sent: changed(sent, components=1.5),
    "no components": lambda sent: without(sent, "components"),
    "a negative amount": lambda sent: changed(sent, amount=-0.01),
    "an amount that is not a number": lambda sent: changed(sent, amount=float("nan")),
    "an infinite amount": lambda sent: changed(sent, amount=float("inf")),
    "an amount given as text": lambda sent: changed(sent, amount="12.50"),
    "an amount given as true": lambda sent: changed(sent, amount=True),
    "an amount too large to be a float": lambda sent: changed(sent, amount=10**400),
    "no amount": lambda sent: without(sent, "amount"),
    "a misspelt field": lambda sent: {
        "transactions": [{"components": sent[0]["components"], "amont": 12.5, "amount": 1.0}]
    },
    "a negative time": lambda sent: changed(sent, seconds=-1.0),
    "a time that is not a number": lambda sent: changed(sent, seconds=float("nan")),
    "no transactions": lambda sent: {"transactions": []},
    "one transaction too many": lambda sent: {"transactions": [sent[0]] * (MAX_TRANSACTIONS + 1)},
    "a transaction that is not an object": lambda sent: {"transactions": [sent[0]["components"]]},
    "transactions missing": lambda sent: {},
    "an unknown field beside the transactions": lambda sent: {
        "transactions": [sent[0]],
        "threshold": 0.5,
    },
    "explain given as text": lambda sent: {"transactions": [sent[0]], "explain": "yes"},
    "a list where an object belongs": lambda sent: [sent[0]],
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_request_the_model_was_never_meant_to_see_is_refused(served_run, client, name):
    _, sent = served_run
    assert post(client, {"transactions": [sent[0]]}).status_code == 200  # unchanged, it is fine

    response = post(client, REFUSED[name](sent))

    assert response.status_code == 422, name
    # The refusal says where the fault is, and gives no score.
    assert response.json()["detail"][0]["loc"][0] == "body"
    assert "results" not in response.json()


def test_a_refusal_names_the_field_at_fault(served_run, client):
    _, sent = served_run
    body = {"transactions": [sent[0], changed(sent, amount=-5.0)["transactions"][0]]}

    detail = post(client, body).json()["detail"]

    assert [error["loc"] for error in detail] == [["body", "transactions", 1, "amount"]]


def test_a_refusal_does_not_repeat_what_was_sent(served_run, client):
    """It says what kind of fault, where, and in words. The value itself stays out."""
    _, sent = served_run

    response = post(client, changed(sent, amount=-12345.678))

    assert response.status_code == 422
    assert "12345.678" not in response.text
    assert [set(fault) for fault in response.json()["detail"]] == [{"type", "loc", "msg"}]


def test_a_body_that_is_not_json_is_refused(client):
    response = client.post(
        "/score", content="components=1,2,3", headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        b'{"transactions": [{"components": [\xff], "amount": 1}]}',  # not UTF-8
        b'{"transactions": [{"components": [], "amount": ' + b"9" * 5000 + b"}]}",
        b"[" * 100_000,  # nested far too deep
    ],
    ids=["bytes that are not text", "a number of 5,000 digits", "a hundred thousand brackets"],
)
def test_a_body_that_cannot_be_read_at_all_is_the_callers_fault_and_not_a_crash(client, body):
    """FastAPI answers 400 here, before the project's own checks are reached."""
    response = client.post("/score", content=body, headers={"content-type": "application/json"})

    assert response.status_code in (400, 422)
    assert "results" not in response.json()
    assert b"9" * 50 not in response.content


def test_values_too_large_for_the_arithmetic_are_refused_and_not_answered(served_run):
    """Every value passes the checks at the door, and the score still is not a number."""
    run_dir, sent = served_run
    scorer = dataclasses.replace(
        Scorer.from_run(run_dir), predict=lambda x: np.full((len(x), 1), np.inf)
    )

    response = post(TestClient(create_app(scorer)), {"transactions": sent[:2]})

    assert response.status_code == 422
    assert "too large for the model to score" in response.json()["detail"]


# ------------------------------------------------------ the time-of-day model


@pytest.fixture
def timed_run(csv_file, tmp_path):
    path, transactions = csv_file
    run_dir = make_servable(path, tmp_path / "timed", "--time-of-day")
    return run_dir, as_sent(transactions, with_seconds=True)


def test_a_model_trained_with_the_time_of_day_is_served_with_it(timed_run):
    run_dir, sent = timed_run
    saved = load_scores(run_dir / "scores-validation.npz")
    client = TestClient(create_app(Scorer.from_run(run_dir)))

    described = client.get("/model").json()
    results = post(client, {"transactions": sent}).json()["results"]

    assert described["needs_seconds"] is True and len(described["features"]) == 31
    np.testing.assert_allclose(
        [result["logit"] for result in results], saved.logits, rtol=1e-9, atol=1e-12
    )


def test_a_model_trained_with_the_time_of_day_refuses_a_transaction_without_it(timed_run):
    run_dir, sent = timed_run
    client = TestClient(create_app(Scorer.from_run(run_dir)))
    one_without = [sent[0], {key: sent[1][key] for key in ("components", "amount")}]

    response = post(client, {"transactions": one_without})

    assert response.status_code == 422
    assert "every transaction needs `seconds`" in response.json()["detail"]


def test_a_model_trained_without_the_time_answers_the_same_with_or_without_it(served_run, client):
    _, sent = served_run
    with_time = [{**entry, "seconds": 3600.0 * i} for i, entry in enumerate(sent[:5])]

    plain = post(client, {"transactions": sent[:5]}).json()
    timed = post(client, {"transactions": with_time}).json()

    assert timed == plain


# -------------------------------------- contributions (around exercise 9)


@pytest.fixture
def contributions_stand_in(monkeypatch):
    """Not a solution: feature j of every row 'contributes' a number chosen to test the sorting."""

    def recorded(predict, x):
        values = np.zeros(len(x))
        values[[3, 7, 11]] = [0.5, 2.0, -1.5]
        return values

    monkeypatch.setattr(serving, "occlusion_contributions", recorded)


def test_contributions_are_refused_unless_the_service_was_started_for_them(served_run, client):
    _, sent = served_run

    response = post(client, {"transactions": sent[:1], "explain": True})

    assert response.status_code == 400
    assert "started without --explain" in response.json()["detail"]


def test_contributions_list_every_feature_with_the_strongest_push_towards_fraud_first(
    served_run, contributions_stand_in
):
    run_dir, sent = served_run
    scorer = Scorer.from_run(run_dir)
    client = TestClient(create_app(scorer, explain=True))

    results = post(client, {"transactions": sent[:2], "explain": True}).json()["results"]

    for result in results:
        listed = result["contributions"]
        assert len(listed) == 29
        assert {entry["feature"] for entry in listed} == set(scorer.features)
        assert [(entry["feature"], entry["contribution"]) for entry in listed[:2]] == [
            ("V8", 2.0),
            ("V4", 0.5),
        ]
        assert (listed[-1]["feature"], listed[-1]["contribution"]) == ("V12", -1.5)
        values = [entry["contribution"] for entry in listed]
        assert values == sorted(values, reverse=True)


def test_contributions_are_left_out_of_an_answer_that_did_not_ask_for_them(
    served_run, contributions_stand_in
):
    run_dir, sent = served_run
    client = TestClient(create_app(Scorer.from_run(run_dir), explain=True))

    results = post(client, {"transactions": sent[:2]}).json()["results"]

    assert all("contributions" not in result for result in results)


def test_with_the_switch_on_and_the_exercise_unwritten_only_that_feature_is_missing(
    served_run, monkeypatch
):
    run_dir, sent = served_run

    def unwritten(predict, x):
        raise NotImplementedError("Exercise 9: occlusion_contributions is not written yet")

    monkeypatch.setattr(serving, "occlusion_contributions", unwritten)
    client = TestClient(create_app(Scorer.from_run(run_dir), explain=True))

    asked = post(client, {"transactions": sent[:1], "explain": True})
    plain = post(client, {"transactions": sent[:1]})

    assert asked.status_code == 501
    assert "Exercise 9" in asked.json()["detail"]
    assert plain.status_code == 200


# ----------------------------------------------- drift (around exercise 10)


@pytest.fixture
def index_stand_in(monkeypatch):
    """Not a solution: it records the counts it was given and returns a fixed number."""
    calls = []

    def recorded(reference, observed, floor=1e-4):
        calls.append((np.array(reference), np.array(observed)))
        return 0.375

    monkeypatch.setattr(monitoring, "population_stability_index", recorded)
    return calls


def monitored(run_dir):
    scorer = Scorer.from_run(run_dir)
    return TestClient(create_app(scorer, monitor=ScoreMonitor.from_validation(scorer.validation)))


def test_drift_is_not_there_unless_the_service_was_started_for_it(client):
    response = client.get("/drift")

    assert response.status_code == 404
    assert "started without --drift" in response.json()["detail"]


def test_drift_compares_what_was_given_out_with_the_validation_part(served_run, index_stand_in):
    run_dir, sent = served_run
    client = monitored(run_dir)
    reference = [
        band["rows"] for band in read(run_dir)["validation"]["calibration"]["corrected"]["bands"]
    ]

    before = client.get("/drift").json()
    post(client, {"transactions": sent[:30]})
    post(client, {"transactions": sent[30:]})
    after = client.get("/drift").json()

    assert before["served_rows"] == 0 and before["population_stability_index"] is None
    assert after["served_rows"] == len(sent) == after["reference_rows"]
    assert after["population_stability_index"] == 0.375
    # Every validation row was sent, so the counts served are the reference counts.
    given, served = index_stand_in[-1]
    assert given.tolist() == reference
    assert served.tolist() == reference
    assert [band["served_share"] for band in after["bands"]] == [
        band["reference_share"] for band in after["bands"]
    ]


def test_a_request_that_is_refused_is_not_counted(served_run, index_stand_in):
    run_dir, sent = served_run
    client = monitored(run_dir)

    post(client, {"transactions": sent[:3]})
    refused = post(client, changed(sent, amount=-1.0))

    assert refused.status_code == 422
    assert client.get("/drift").json()["served_rows"] == 3


def test_with_the_switch_on_and_the_exercise_unwritten_scoring_goes_on(served_run, monkeypatch):
    run_dir, sent = served_run

    def unwritten(reference, observed, floor=1e-4):
        raise NotImplementedError("Exercise 10: population_stability_index is not written yet")

    monkeypatch.setattr(monitoring, "population_stability_index", unwritten)
    client = monitored(run_dir)

    scored = post(client, {"transactions": sent[:3]})
    drift = client.get("/drift")

    assert scored.status_code == 200
    assert drift.status_code == 501 and "Exercise 10" in drift.json()["detail"]


# ------------------------------------------------------------------ the script


def test_the_defaults_of_the_script():
    args = serve.parse_args([])

    assert str(args.run_dir.as_posix()) == "runs/engine"
    # Reachable from this machine only, unless asked otherwise.
    assert (args.host, args.port) == ("127.0.0.1", 8000)
    assert (args.explain, args.drift) == (False, False)


def test_the_script_serves_the_run_it_is_given(served_run, monkeypatch, capsys):
    run_dir, sent = served_run
    started = {}
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **where: started.update(app=app, **where))

    serve.main(["--run-dir", str(run_dir), "--port", "8123"])

    assert (started["host"], started["port"]) == ("127.0.0.1", 8123)
    client = TestClient(started["app"])
    assert client.get("/health").json()["model_sha256"] == serving.sha256_of(run_dir / "model.npz")
    assert client.get("/model").json()["switches"] == {"explain": False, "drift": False}
    assert post(client, {"transactions": sent[:1]}).status_code == 200
    printed = capsys.readouterr().out
    assert "http://127.0.0.1:8123" in printed and "No login is asked for" not in printed


def test_the_two_switches_reach_the_service(served_run, monkeypatch, index_stand_in):
    run_dir, _ = served_run
    started = {}
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **where: started.update(app=app))

    serve.main(["--run-dir", str(run_dir), "--explain", "--drift"])

    client = TestClient(started["app"])
    assert client.get("/model").json()["switches"] == {"explain": True, "drift": True}
    assert client.get("/drift").status_code == 200


def test_listening_beyond_this_machine_is_said_out_loud(served_run, monkeypatch, capsys):
    run_dir, _ = served_run
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **where: None)

    serve.main(["--run-dir", str(run_dir), "--host", "0.0.0.0"])

    assert "No login is asked for" in capsys.readouterr().out


def test_a_run_that_cannot_be_served_stops_the_script_before_it_listens(
    csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train_engine.main(["--data", str(path), "--run-dir", str(run_dir), "--epochs", "2"])
    listening = []
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, **where: listening.append(app))

    with pytest.raises(SystemExit, match="evaluation.json not found"):
        serve.main(["--run-dir", str(run_dir)])

    assert listening == []


def test_drift_is_refused_for_an_evaluation_that_used_other_bands(served_run, monkeypatch):
    run_dir, _ = served_run
    scorer = Scorer.from_run(run_dir)
    validation = copy.deepcopy(scorer.validation)
    validation["calibration"]["corrected"]["bands"][0]["high"] = 0.002
    validation["calibration"]["corrected"]["bands"][1]["low"] = 0.002
    monkeypatch.setattr(
        serve.Scorer,
        "from_run",
        classmethod(lambda cls, run_dir: dataclasses.replace(scorer, validation=validation)),
    )

    with pytest.raises(SystemExit, match="--drift cannot be used with this run"):
        serve.main(["--run-dir", str(run_dir), "--drift"])


def test_the_service_documents_itself(client):
    """The description of the API that /docs shows is built from the declared shapes."""
    document = client.get("/openapi.json").json()

    assert set(document["paths"]) == {"/health", "/model", "/score", "/drift"}
    transaction = document["components"]["schemas"]["TransactionIn"]
    assert transaction["properties"]["components"]["minItems"] == 28
    assert transaction["properties"]["components"]["maxItems"] == 28
    assert transaction["additionalProperties"] is False
    assert set(transaction["required"]) == {"components", "amount"}
