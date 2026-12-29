# Datasets

This directory holds the review corpora used for the published measurements.

## Bundled: UCI Sentiment Labelled Sentences

- File: `uci_sentiment_labelled_sentences.csv`
- Rows: 3,000 human-labelled review sentences
- Sources: 1,000 Amazon product-review sentences, 1,000 IMDb movie-review sentences, 1,000 Yelp restaurant-review sentences
- Labels: `0` negative, `1` positive; 500 of each class per source
- Columns: `text`, `label`, `source`
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Source: [UCI Machine Learning Repository, dataset 331](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- Direct download used by the prepare script: `https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip`

Citation:

```
Kotzias, D. (2015). Sentiment Labelled Sentences [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C57604.

Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015).
From Group to Individual Labels using Deep Features.
KDD 2015. https://doi.org/10.1145/2783258.2783380
```

Conversion notes:

- The original files are tab-separated `sentence`, `score` with no header.
- Two IMDb rows contain embedded newlines. The prepare script joins those continuation lines so the corpus stays at 1,000 IMDb sentences.
- The CSV keeps the original sentence text, including the two reconstructed multiline sentences.
- After conversion there are 2,982 unique sentence strings. Duplicate sentences were kept.

Rebuild the CSV from the publisher archive:

```bash
python -m review_sentiment.datasets prepare-uci
```

## Not bundled: Maas et al. Large Movie Review Dataset (IMDB)

The 50,000-review IMDB benchmark is used for a second measured evaluation, but it is not stored in this repository. The original Stanford release does not publish a redistribution license on the dataset homepage. Download it from the authors and convert it locally.

- Homepage: https://ai.stanford.edu/~amaas/data/sentiment/
- Archive: `https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz`
- Official split: 25,000 train reviews and 25,000 test reviews, balanced positive/negative
- Labels: negative if the original score is `<= 4`, positive if `>= 7`

Citation:

```
Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
Learning Word Vectors for Sentiment Analysis.
ACL-HLT 2011. https://aclanthology.org/P11-1015/
```

Conversion notes:

- `<br />`, `<br/>`, and `<br>` tags are replaced with spaces.
- The official train and test directories are written to `data/imdb_train.csv` and `data/imdb_test.csv`. Those generated files are gitignored.
- On the converted files used for the published run, the train split had 24,903 unique texts, the test split had 24,801 unique texts, and 123 exact texts appeared in both splits. Evaluation used the official split as released.

```bash
python -m review_sentiment.datasets prepare-imdb
```
