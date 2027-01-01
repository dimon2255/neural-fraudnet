"""The ULB credit card fraud dataset: where it comes from and how it is read.

284,807 card transactions made by European cardholders over two days in
September 2013, of which 492 are fraud. See docs/adr/003 for why this dataset
was chosen, its licence and its limits.

The file is not kept in the repository. `download()` fetches it and accepts it
only if its SHA-256 matches the one recorded here, so every run of the project
reads exactly the same bytes.

    python -m fraudnet.data.creditcard        # download, verify and summarise
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import shutil
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "COLUMNS",
    "DEFAULT_PATH",
    "SHA256",
    "URLS",
    "Transactions",
    "download",
    "load_transactions",
    "sha256_of",
]

DEFAULT_PATH = Path("data") / "creditcard.csv"

# Two hosts that serve the file without a login. The checksum, not the host,
# is what makes a download trustworthy.
URLS = (
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
    "https://zenodo.org/api/records/7395559/files/creditcard.csv/content",
)
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

COLUMNS = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class")

_USER_AGENT = "fraudnet-dataset-fetch/1.0"


@dataclass(frozen=True)
class Transactions:
    """The file's columns, one array per kind. Row i of each array is transaction i."""

    seconds: np.ndarray  # (rows,) seconds since the first transaction in the file
    components: np.ndarray  # (rows, 28) V1 to V28: the publishers' anonymised features
    amount: np.ndarray  # (rows,) transaction amount
    is_fraud: np.ndarray  # (rows,) 1.0 for fraud, 0.0 for genuine

    def __len__(self) -> int:
        return len(self.seconds)


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in blocks so a large file never sits in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as file:
        shutil.copyfileobj(response, file)


def download(
    path: Path = DEFAULT_PATH,
    urls: Sequence[str] = URLS,
    sha256: str = SHA256,
) -> Path:
    """Make sure the dataset is at `path` and is the expected file.

    A file already there is checked and kept. Otherwise each URL is tried in
    turn; a download is written to a temporary name and only moved into place
    once its checksum matches, so an interrupted or altered download can never
    be mistaken for the dataset.
    """
    path = Path(path)
    if path.exists():
        actual = sha256_of(path)
        if actual != sha256:
            raise ValueError(
                f"{path} is not the expected file: its SHA-256 is {actual}. "
                "Delete it and run the download again."
            )
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    failures = []
    for url in urls:
        try:
            _fetch(url, partial)
            actual = sha256_of(partial)
            if actual == sha256:
                partial.replace(path)
                return path
            failures.append(f"{url}: SHA-256 {actual} does not match")
        except (OSError, http.client.HTTPException) as error:
            # No network, host down, disk full, or a response that broke off part way.
            failures.append(f"{url}: {error!r}")
        finally:
            # Also runs when the download is interrupted, so a partial file never stays.
            partial.unlink(missing_ok=True)
    raise RuntimeError("could not download the dataset:\n  " + "\n  ".join(failures))


def load_transactions(path: Path = DEFAULT_PATH) -> Transactions:
    """Read the CSV into arrays, refusing a file that is not shaped as expected.

    The checks are the assumptions the rest of the pipeline relies on: the
    column order, numbers everywhere, labels that are 0 or 1, and amounts and
    times that are not negative.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        header = tuple(name.strip().strip('"') for name in file.readline().split(","))
    if header != COLUMNS:
        raise ValueError(f"{path} has columns {header}, expected {COLUMNS}")

    # The label column is quoted in the file ("0" and "1"), hence quotechar.
    table = np.loadtxt(path, delimiter=",", skiprows=1, quotechar='"', ndmin=2)
    if table.shape[1] != len(COLUMNS):
        raise ValueError(f"{path} has {table.shape[1]} columns of data, expected {len(COLUMNS)}")
    if not np.isfinite(table).all():
        raise ValueError(f"{path} contains missing or infinite values")

    seconds, amount, is_fraud = table[:, 0], table[:, 29], table[:, 30]
    if not np.isin(is_fraud, (0.0, 1.0)).all():
        raise ValueError(f"{path} has labels other than 0 and 1")
    if (amount < 0).any() or (seconds < 0).any():
        raise ValueError(f"{path} has a negative amount or time")

    return Transactions(
        seconds=seconds, components=table[:, 1:29], amount=amount, is_fraud=is_fraud
    )


def main(argv: Sequence[str] | None = None) -> None:
    # The command takes no flag. The parser is here so that `--help`, or a flag
    # typed by mistake, gets an answer in words and not a download of 151 MB.
    description = "Download the ULB credit card fraud dataset (151 MB) and verify its SHA-256."
    argparse.ArgumentParser(description=description).parse_args(argv)
    path = download()
    transactions = load_transactions(path)
    frauds = int(transactions.is_fraud.sum())
    hours = transactions.seconds.max() / 3600
    print(f"{path}: checksum verified")
    print(f"{len(transactions):,} transactions over {hours:.1f} hours")
    print(f"{frauds} frauds ({100 * frauds / len(transactions):.3f}%)")


if __name__ == "__main__":
    main()
