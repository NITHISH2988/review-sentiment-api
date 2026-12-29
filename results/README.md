# Measured evaluation results

These files contain scores produced by `python -m review_sentiment.train` on public review corpora. They are measurements from the runs described below.

## Setup

- Date: 2026-12-29
- Hardware: Linux x86_64 CPU, no GPU used
- Python 3.12.3
- scikit-learn 1.10.0
- pandas 3.1.2
- PyTorch 2.16.0+cu132, CPU inference
- Transformers 5.27.1
- Transformer model: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
- Transformer settings from this repo: truncation, `max_length=512`, batch size 16, inference only

## Files

- `uci_sentiment_labelled_sentences.json`: TF-IDF and DistilBERT scores on the bundled UCI corpus, stratified 80/20 split, seed 42.
- `uci_sentiment_labelled_sentences_by_source.json`: the same UCI test rows scored separately for Amazon, IMDb, and Yelp.
- `imdb_maas_2011.json`: TF-IDF and DistilBERT scores on the official Maas IMDB train/test split.

The UCI CSV is in `data/`. The IMDB CSVs are generated locally with `python -m review_sentiment.datasets prepare-imdb` and are not committed.
