# Review Sentiment API

Compare a TF-IDF sentiment baseline with optional pretrained transformer inference, then serve predictions through FastAPI.

## Problem

The project trains a binary review-sentiment classifier, measures it on public review corpora, and serves predictions through a small API.

## Measured results

These numbers were measured with this repository's trainer. They are held-out scores for the setups below. They are not estimates.

Evaluation environment: Linux CPU, Python 3.12.3, scikit-learn 1.10.0, pandas 3.1.2, PyTorch 2.16.0, Transformers 5.27.1. The transformer ran on CPU.

### UCI Sentiment Labelled Sentences

Bundled corpus: 3,000 review sentences from Amazon, IMDb, and Yelp. Stratified 80/20 split, seed 42: 2,400 train rows and 600 test rows. Full metrics: [`results/uci_sentiment_labelled_sentences.json`](results/uci_sentiment_labelled_sentences.json). Per-source scores: [`results/uci_sentiment_labelled_sentences_by_source.json`](results/uci_sentiment_labelled_sentences_by_source.json).

| Model | Accuracy | Negative F1 | Positive F1 | Correct / test rows |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.825 | 0.8193 | 0.8304 | 495 / 600 |
| DistilBERT SST-2, inference only | 0.9483 | 0.9489 | 0.9477 | 569 / 600 |

Confusion matrices on the 600-row test split, labels ordered negative then positive:

- TF-IDF: `[[238, 62], [43, 257]]`
- DistilBERT: `[[288, 12], [19, 281]]`

Per-source TF-IDF accuracy on that same test split: Amazon 0.8587 (184 rows), IMDb 0.78125 (192 rows), Yelp 0.8348 (224 rows). DistilBERT accuracy on those rows: Amazon 0.9457, IMDb 0.9479, Yelp 0.9509.

The committed artifact [`models/uci_tfidf.joblib`](models/uci_tfidf.joblib) is the TF-IDF pipeline fit on the 2,400 training rows from this split.

### Maas et al. IMDB Large Movie Review Dataset

Official split: 25,000 train reviews and 25,000 test reviews. The corpus is downloaded, not bundled. Full metrics: [`results/imdb_maas_2011.json`](results/imdb_maas_2011.json).

| Model | Accuracy | Negative F1 | Positive F1 | Correct / test rows |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.88672 | 0.8857 | 0.8877 | 22,168 / 25,000 |
| DistilBERT SST-2, inference only | 0.89224 | 0.8951 | 0.8892 | 22,306 / 25,000 |

Confusion matrices on the 25,000-row official test split, labels ordered negative then positive:

- TF-IDF: `[[10975, 1525], [1307, 11193]]`
- DistilBERT: `[[11496, 1004], [1690, 10810]]`

Reproduce:

```bash
python -m review_sentiment.train --data data/uci_sentiment_labelled_sentences.csv --seed 42 --transformer-model distilbert/distilbert-base-uncased-finetuned-sst-2-english
python -m review_sentiment.datasets prepare-imdb
python -m review_sentiment.train --data data/imdb_train.csv --test-data data/imdb_test.csv --seed 42 --transformer-model distilbert/distilbert-base-uncased-finetuned-sst-2-english
```

Dataset licenses, citations, and conversion notes are in [`data/README.md`](data/README.md).

## Features

- TF-IDF unigrams/bigrams and balanced logistic-regression baseline.
- Stratified held-out evaluation, optional official test CSV, and saved metrics/artifact.
- Optional pretrained transformer inference comparison on the same test examples (no fine-tuning).
- Validated FastAPI endpoint with lazy model loading, explicit backend selection and error responses.
- Docker image definition for serving a previously trained baseline artifact.

## Architecture

```mermaid
flowchart LR
  A[Labeled review CSV] --> B[Clean rows and validate binary labels]
  B --> C[Stratified split or provided test CSV]
  C --> D[TF-IDF + logistic regression fit]
  C --> E[Optional pretrained transformer inference]
  D --> F[Metrics + joblib pipeline]
  E --> G[Comparable held-out metrics]
  F --> H[FastAPI cached TF-IDF model]
  I[Transformer configuration] --> J[FastAPI cached transformer]
  H --> K[/predict]
  J --> K
```

**Stack:** Python, pandas, scikit-learn, Hugging Face Transformers/PyTorch optional extra, FastAPI/Pydantic, joblib, Docker, pytest and Ruff.

## Models and data

For module-by-module walkthroughs, reproduction steps, and interview concepts, see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).

The baseline is a scikit-learn pipeline: whitespace/case normalization, TF-IDF word unigrams and bigrams, then balanced logistic regression.

CSV columns:

```csv
text,label
"The product arrived quickly and works well",1
"The item broke immediately",0
```

Labels are numeric `0` (negative) and `1` (positive). Extra columns such as `source` are ignored. Tests use small synthetic fixtures and do not claim quality on actual reviews.

## Train/evaluate the baseline

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m review_sentiment.train --data data/uci_sentiment_labelled_sentences.csv --seed 42
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

To compare with a pretrained transformer on the **same held-out split**, install the optional extra and pass a model ID:

```bash
python -m pip install -e ".[dev,transformer]"
python -m review_sentiment.train --data data/uci_sentiment_labelled_sentences.csv --seed 42 --transformer-model distilbert/distilbert-base-uncased-finetuned-sst-2-english
```

To evaluate on a fixed test file, pass `--test-data`. In that mode `--data` is used only for training.

The transformer comparison is inference-only; it is not fine-tuned on the CSV. The configured model downloads to the Hugging Face cache and runs locally after download. Its model card identifies it as an English SST-2 fine-tune under Apache-2.0 and documents known bias/limitations. [Model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)

## Serve predictions

Train a model first, or point the API at the committed UCI artifact:

```bash
SENTIMENT_MODEL_PATH=models/uci_tfidf.joblib uvicorn review_sentiment.api:app --reload
```

Open `http://127.0.0.1:8000/docs`. `GET /health` checks process health. `POST /predict` accepts `{"text":"..."}` and returns `label` plus the winning class score. That score is not calibrated. Blank and overlong inputs are rejected. The baseline artifact defaults to `artifacts/model.joblib`; set `SENTIMENT_MODEL_PATH` to change it.

The optional transformer backend is selected with `SENTIMENT_BACKEND=transformer` and `SENTIMENT_TRANSFORMER_MODEL`; otherwise the API uses the TF-IDF artifact. Model initialization is lazy and cached. Missing or invalid model state returns HTTP 503.

## Docker

Build after training the baseline model, then mount its artifact directory read-only:

```bash
docker build -t review-sentiment-api .
docker run --rm -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts:ro" review-sentiment-api
```

The image was built from this Dockerfile, started with the trained UCI TF-IDF artifact mounted at `/app/artifacts`, and served `/health` plus `/predict` successfully.

## Tests and CI

```bash
python -m pytest -q
```

Tests cover preprocessing, both class labels, prediction confidence, joblib artifact loading, missing/corrupt models, request validation, held-out training output, provided test CSVs, dataset conversion, optional transformer adapter behavior using a fake pipeline, and API response handling. CI on Python 3.11 runs Ruff lint and formatting checks, this suite without downloading transformer weights, and a pip-audit scan of runtime dependencies.

## Trade-offs and limitations

TF-IDF with logistic regression is compact, fast, and comparatively interpretable, but relies on sparse n-gram overlap and has limited contextual understanding. A transformer can model richer context but uses more memory, takes longer to load, and inherits its training data's domain and bias limits. The UCI corpus is sentence-level and small. The IMDB evaluation uses full movie reviews and the official split, including 123 exact texts that appear in both the converted train and test files. Duplicate UCI sentences were kept. Sentiment is subjective and the endpoint is not suitable for consequential decisions.

## Roadmap

- Add duplicate/group-aware evaluation when the dataset has product or reviewer IDs.
- Measure probability calibration and startup latency before proposing serving optimizations.

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for source walkthroughs and the baseline/transformer distinctions.

## License

MIT for this code. The bundled UCI Sentiment Labelled Sentences corpus is CC BY 4.0 and is not relicensed under MIT. Other training datasets and pretrained models have separate terms.
