"""Download and convert public review corpora into the trainer CSV format."""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
)
UCI_SOURCE_FILES = {
    "amazon": "amazon_cells_labelled.txt",
    "imdb": "imdb_labelled.txt",
    "yelp": "yelp_labelled.txt",
}
IMDB_DATASET_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def parse_uci_labelled_file(path: Path) -> list[tuple[str, int]]:
    """Parse a UCI labelled-sentences file, joining rows split across lines."""
    rows: list[tuple[str, int]] = []
    pending = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        candidate = f"{pending}\n{line}" if pending else line
        if "\t" not in candidate:
            pending = candidate
            continue
        text, label = candidate.rsplit("\t", 1)
        text = text.strip()
        if text:
            rows.append((text, int(label)))
        pending = ""
    if pending.strip():
        raise ValueError(f"Unparsed trailing text in {path}: {pending!r}")
    return rows


def convert_uci_directory(source_dir: Path, output_csv: Path) -> pd.DataFrame:
    records: list[dict[str, str | int]] = []
    for source, filename in UCI_SOURCE_FILES.items():
        matches = list(source_dir.rglob(filename))
        if not matches:
            raise FileNotFoundError(f"Could not find {filename} under {source_dir}")
        for text, label in parse_uci_labelled_file(matches[0]):
            records.append({"text": text, "label": label, "source": source})
    frame = pd.DataFrame.from_records(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_csv, index=False)
    return frame


def download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, destination)
    return destination


def prepare_uci_dataset(output_csv: Path, cache_dir: Path) -> pd.DataFrame:
    archive = cache_dir / "sentiment_labelled_sentences.zip"
    extract_dir = cache_dir / "uci_sentiment_labelled_sentences"
    if not archive.is_file():
        download_file(UCI_DATASET_URL, archive)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(extract_dir)
    frame = convert_uci_directory(extract_dir, output_csv)
    if len(frame) != 3000:
        raise ValueError(f"Expected 3000 UCI rows, found {len(frame)}")
    return frame


def _imdb_split_rows(split_dir: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        for path in sorted((split_dir / label_name).glob("*.txt")):
            text = path.read_text(encoding="utf-8", errors="replace")
            text = (
                text.replace("<br />", " ")
                .replace("<br/>", " ")
                .replace("<br>", " ")
                .strip()
            )
            if text:
                rows.append({"text": text, "label": label})
    return rows


def convert_imdb_directory(
    acl_imdb_dir: Path, train_csv: Path, test_csv: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame.from_records(_imdb_split_rows(acl_imdb_dir / "train"))
    test = pd.DataFrame.from_records(_imdb_split_rows(acl_imdb_dir / "test"))
    train_csv.parent.mkdir(parents=True, exist_ok=True)
    test_csv.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_csv, index=False)
    test.to_csv(test_csv, index=False)
    return train, test


def prepare_imdb_dataset(
    train_csv: Path, test_csv: Path, cache_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = cache_dir / "aclImdb_v1.tar.gz"
    extract_dir = cache_dir / "aclImdb_extracted"
    if not archive.is_file():
        download_file(IMDB_DATASET_URL, archive)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(extract_dir, filter="data")
        except TypeError:
            tar.extractall(extract_dir)
    acl_imdb = extract_dir / "aclImdb"
    if not acl_imdb.is_dir():
        matches = list(extract_dir.rglob("aclImdb"))
        if not matches:
            raise FileNotFoundError("aclImdb directory not found after extraction")
        acl_imdb = matches[0]
    train, test = convert_imdb_directory(acl_imdb, train_csv, test_csv)
    if len(train) != 25000 or len(test) != 25000:
        raise ValueError(
            f"Expected 25000 IMDB train and test rows, found {len(train)} and {len(test)}"
        )
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    uci = subparsers.add_parser(
        "prepare-uci", help="Download and convert the UCI corpus"
    )
    uci.add_argument(
        "--output",
        type=Path,
        default=Path("data/uci_sentiment_labelled_sentences.csv"),
    )
    uci.add_argument("--cache-dir", type=Path, default=Path("data/raw"))

    imdb = subparsers.add_parser(
        "prepare-imdb", help="Download and convert the Maas IMDB corpus"
    )
    imdb.add_argument("--train-output", type=Path, default=Path("data/imdb_train.csv"))
    imdb.add_argument("--test-output", type=Path, default=Path("data/imdb_test.csv"))
    imdb.add_argument("--cache-dir", type=Path, default=Path("data/raw"))

    args = parser.parse_args()
    if args.command == "prepare-uci":
        frame = prepare_uci_dataset(args.output, args.cache_dir)
        print(f"Wrote {len(frame)} rows to {args.output}")
        return
    train, test = prepare_imdb_dataset(
        args.train_output, args.test_output, args.cache_dir
    )
    print(f"Wrote {len(train)} train rows to {args.train_output}")
    print(f"Wrote {len(test)} test rows to {args.test_output}")


if __name__ == "__main__":
    main()
