import pandas as pd

from review_sentiment.datasets import convert_imdb_directory, parse_uci_labelled_file


def test_parse_uci_labelled_file_joins_split_rows(tmp_path):
    path = tmp_path / "imdb_labelled.txt"
    path.write_text(
        "Great film.\t1\nThe script is\nwas there a script?\t0\n",
        encoding="utf-8",
    )
    assert parse_uci_labelled_file(path) == [
        ("Great film.", 1),
        ("The script is\nwas there a script?", 0),
    ]


def test_convert_imdb_directory_replaces_line_breaks(tmp_path):
    root = tmp_path / "aclImdb"
    for split, label, name, text in (
        ("train", "pos", "1_8.txt", "Loved it.<br />Great cast."),
        ("train", "neg", "2_1.txt", "Awful movie."),
        ("test", "pos", "3_9.txt", "Wonderful."),
        ("test", "neg", "4_2.txt", "Boring."),
    ):
        directory = root / split / label
        directory.mkdir(parents=True)
        (directory / name).write_text(text, encoding="utf-8")

    convert_imdb_directory(root, tmp_path / "train.csv", tmp_path / "test.csv")
    train = pd.read_csv(tmp_path / "train.csv")
    test = pd.read_csv(tmp_path / "test.csv")
    assert list(train["label"]) == [0, 1]
    assert "Loved it. Great cast." in set(train["text"])
    assert set(test["label"]) == {0, 1}
