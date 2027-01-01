"""Reading the dataset file, and accepting a download only when its checksum matches."""

import hashlib
import http.client

import numpy as np
import pytest

from fraudnet.data import creditcard
from fraudnet.data.creditcard import COLUMNS, download, load_transactions, sha256_of

# ------------------------------------------------------------------- loading


def test_load_returns_the_columns_that_were_written(csv_file):
    path, written = csv_file

    loaded = load_transactions(path)

    assert len(loaded) == len(written) == 1200
    assert loaded.components.shape == (1200, 28)
    np.testing.assert_array_equal(loaded.seconds, written.seconds)
    np.testing.assert_array_equal(loaded.components, written.components)
    np.testing.assert_array_equal(loaded.amount, written.amount)
    np.testing.assert_array_equal(loaded.is_fraud, written.is_fraud)  # quoted in the file


def test_load_reads_a_file_with_a_single_row(tmp_path, make_transactions, write_csv):
    path = tmp_path / "one.csv"
    write_csv(path, make_transactions(rows=1, fraud_rate=1.0))

    loaded = load_transactions(path)

    assert len(loaded) == 1
    assert loaded.components.shape == (1, 28)


def rewrite(path, change):
    """Apply `change` to the file's lines and write them back."""
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(change(lines)) + "\n", encoding="utf-8")


def with_cell(row, column, text):
    def change(lines):
        cells = lines[row].split(",")
        cells[column] = text
        lines[row] = ",".join(cells)
        return lines

    return change


def test_load_rejects_a_file_with_other_columns(csv_file):
    path, _ = csv_file
    rewrite(path, lambda lines: [lines[0].replace('"Amount"', '"Total"'), *lines[1:]])

    with pytest.raises(ValueError, match="has columns"):
        load_transactions(path)


def test_load_rejects_columns_in_another_order(csv_file):
    path, _ = csv_file
    swapped = ",".join(f'"{name}"' for name in (COLUMNS[1], COLUMNS[0], *COLUMNS[2:]))
    rewrite(path, lambda lines: [swapped, *lines[1:]])

    with pytest.raises(ValueError, match="has columns"):
        load_transactions(path)


@pytest.mark.parametrize(
    ("column", "text", "message"),
    [
        (5, "nan", "missing or infinite"),
        (5, "inf", "missing or infinite"),
        (30, '"2"', "labels other than 0 and 1"),
        (29, "-1.0", "negative amount or time"),
        (0, "-5", "negative amount or time"),
    ],
)
def test_load_rejects_values_the_pipeline_cannot_use(csv_file, column, text, message):
    path, _ = csv_file
    rewrite(path, with_cell(row=3, column=column, text=text))

    with pytest.raises(ValueError, match=message):
        load_transactions(path)


# ------------------------------------------------------------------ checksum


def test_sha256_of_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    content = bytes(range(256)) * 5000  # larger than one read block
    path.write_bytes(content)

    assert sha256_of(path) == hashlib.sha256(content).hexdigest()


# ------------------------------------------------------------------ download


@pytest.fixture
def source(tmp_path):
    """A file standing in for the remote copy, its file:// URL and its checksum."""
    path = tmp_path / "remote" / "creditcard.csv"
    path.parent.mkdir()
    path.write_bytes(b"the dataset, as served by the host\n" * 100)
    return path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest(), path.read_bytes()


def test_download_fetches_a_missing_file_and_creates_its_folder(tmp_path, source):
    url, checksum, content = source
    target = tmp_path / "data" / "creditcard.csv"

    assert download(target, urls=[url], sha256=checksum) == target

    assert target.read_bytes() == content
    assert not target.with_name("creditcard.csv.part").exists()


def test_download_keeps_a_verified_file_without_fetching(tmp_path, source):
    _, checksum, content = source
    target = tmp_path / "creditcard.csv"
    target.write_bytes(content)

    # No URL is given, so any attempt to fetch would fail.
    assert download(target, urls=[], sha256=checksum) == target


def test_download_refuses_an_existing_file_with_the_wrong_checksum(tmp_path, source):
    url, checksum, _ = source
    target = tmp_path / "creditcard.csv"
    target.write_bytes(b"something else")

    with pytest.raises(ValueError, match="not the expected file"):
        download(target, urls=[url], sha256=checksum)

    assert target.read_bytes() == b"something else"  # left for the person to inspect


def test_download_rejects_a_fetched_file_with_the_wrong_checksum(tmp_path, source):
    url, _, _ = source
    target = tmp_path / "creditcard.csv"

    with pytest.raises(RuntimeError, match="does not match"):
        download(target, urls=[url], sha256="0" * 64)

    assert not target.exists()
    assert not target.with_name("creditcard.csv.part").exists()


def test_download_falls_back_to_the_next_url(tmp_path, source):
    url, checksum, content = source
    target = tmp_path / "creditcard.csv"
    unreachable = (tmp_path / "no-such-folder" / "creditcard.csv").as_uri()

    download(target, urls=[unreachable, url], sha256=checksum)

    assert target.read_bytes() == content


def test_download_falls_back_when_the_first_host_serves_other_bytes(tmp_path, source):
    url, checksum, content = source
    target = tmp_path / "creditcard.csv"
    altered = tmp_path / "altered.csv"
    altered.write_bytes(b"not the dataset")

    download(target, urls=[altered.as_uri(), url], sha256=checksum)

    assert target.read_bytes() == content


def test_download_reports_every_failure_when_no_url_works(tmp_path):
    target = tmp_path / "creditcard.csv"
    first = (tmp_path / "missing-one.csv").as_uri()
    second = (tmp_path / "missing-two.csv").as_uri()

    with pytest.raises(RuntimeError) as error:
        download(target, urls=[first, second], sha256="0" * 64)

    assert "missing-one.csv" in str(error.value)
    assert "missing-two.csv" in str(error.value)
    assert not target.exists()


def fetch_script(monkeypatch, *steps):
    """Replace the network fetch with one scripted step per URL tried.

    A step is the bytes a host serves, or a `(bytes, exception)` pair for a
    transfer that writes those bytes and then fails.
    """
    remaining = list(steps)

    def fake_fetch(url, destination):
        step = remaining.pop(0)
        content, failure = step if isinstance(step, tuple) else (step, None)
        destination.write_bytes(content)
        if failure is not None:
            raise failure

    monkeypatch.setattr("fraudnet.data.creditcard._fetch", fake_fetch)


@pytest.mark.parametrize(
    "failure",
    [
        http.client.IncompleteRead(b"half"),  # a chunked response cut short
        http.client.BadStatusLine("garbage"),  # a host that does not speak HTTP properly
        TimeoutError("timed out"),
    ],
)
def test_download_falls_back_when_a_transfer_breaks_part_way(tmp_path, monkeypatch, failure):
    content = b"the whole dataset\n" * 50
    fetch_script(monkeypatch, (content[:100], failure), content)
    target = tmp_path / "creditcard.csv"

    download(target, urls=["first", "second"], sha256=hashlib.sha256(content).hexdigest())

    assert target.read_bytes() == content
    assert not target.with_name("creditcard.csv.part").exists()


def test_an_interrupted_download_leaves_nothing_where_the_dataset_is_expected(
    tmp_path, monkeypatch
):
    content = b"the whole dataset\n" * 50
    fetch_script(monkeypatch, (content[:100], KeyboardInterrupt()))
    target = tmp_path / "creditcard.csv"

    with pytest.raises(KeyboardInterrupt):
        download(target, urls=["first"], sha256=hashlib.sha256(content).hexdigest())

    assert not target.exists()
    assert not target.with_name("creditcard.csv.part").exists()


# ------------------------------------------------------------------ the command


@pytest.mark.parametrize(("flags", "code"), [(["--help"], 0), (["--hlep"], 2), (["now"], 2)])
def test_a_flag_gets_an_answer_and_starts_no_download(monkeypatch, capsys, flags, code):
    def refuse(*args, **kwargs):
        raise AssertionError("a download was started")

    monkeypatch.setattr(creditcard, "download", refuse)

    with pytest.raises(SystemExit) as stopped:
        creditcard.main(flags)

    assert stopped.value.code == code
    printed = capsys.readouterr()
    assert "151 MB" in printed.out if code == 0 else "usage" in printed.err


def test_the_command_downloads_verifies_and_summarises(monkeypatch, capsys, csv_file):
    path, transactions = csv_file
    monkeypatch.setattr(creditcard, "download", lambda: path)

    creditcard.main([])

    printed = capsys.readouterr().out
    assert f"{path}: checksum verified" in printed
    assert f"{len(transactions):,} transactions" in printed
    assert f"{int(transactions.is_fraud.sum())} frauds" in printed
