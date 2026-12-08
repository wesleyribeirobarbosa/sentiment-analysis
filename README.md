<img src=".github/banner.svg" width="100%" alt="sentiment-analysis: do sentiment features help tell fake news from real news? VADER sentiment, source reputation and an RBF-kernel SVM.">

<p>
  <a href="https://github.com/wesleyribeirobarbosa/sentiment-analysis/actions/workflows/ci.yml"><img src="https://github.com/wesleyribeirobarbosa/sentiment-analysis/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/scikit--learn-SVM%20RBF-f7931e?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/license-MIT-9a98a8" alt="MIT license">
</p>

# Sentiment features in fake news detection

My undergraduate thesis in Computer Engineering asked one question: **does the emotional tone of a news article help a classifier tell fake news from real news?** Fake stories are often written to provoke: outrage, fear, exclamation marks, words in capitals. If that shows in the text, sentiment should add something on top of the words themselves.

This repository is that experiment made **reproducible**: one command, fixed seeds, every number below regenerated from the data in this repository.

```bash
pip install -e .
python -m fakenews.experiment
```

## The short answer

- **Sentiment carries signal on its own.** With only 11 sentiment features, the classifier separates fake from real well above chance (ROC AUC 0.69).
- **On top of the words, it helps a little at catching fake articles**: +2.1 points of balanced accuracy and +4.0 points of F1 on the fake class (p ≈ 0.04), with no gain in ranking quality (ROC AUC).
- **Once the reputation of the source is known, sentiment adds nothing.** Words + source is the best model, and adding sentiment does not improve it.

In this dataset, the tone of an article is mostly a proxy for where it was published: sensational sites write sensationally. Knowing the site already says most of what the tone would.

## Results

1,916 articles (491 fake, 1,425 real), stratified 5-fold cross-validation repeated 3 times, the same 15 splits for every feature set. Mean ± standard deviation over the folds.

| Features | Accuracy | Balanced accuracy | F1 (fake) | ROC AUC |
| --- | --- | --- | --- | --- |
| words | 0.830 ± 0.016 | 0.686 ± 0.029 | 0.538 ± 0.058 | 0.907 ± 0.020 |
| words + source | **0.866** ± 0.017 | **0.788** ± 0.029 | **0.706** ± 0.043 | **0.919** ± 0.015 |
| words + sentiment | 0.835 ± 0.016 | 0.707 ± 0.030 | 0.578 ± 0.057 | 0.895 ± 0.017 |
| words + source + sentiment | 0.856 ± 0.012 | 0.775 ± 0.022 | 0.683 ± 0.032 | 0.911 ± 0.014 |
| sentiment only | 0.687 ± 0.021 | 0.637 ± 0.026 | 0.466 ± 0.034 | 0.688 ± 0.035 |
| source only | 0.791 ± 0.010 | 0.712 ± 0.019 | 0.574 ± 0.027 | 0.708 ± 0.018 |

**Does adding sentiment help?** Differences paired on the same folds, tested with the corrected resampled t-test of Nadeau and Bengio (a plain paired t-test is overconfident with overlapping folds).

| Comparison | Balanced accuracy | F1 (fake) | ROC AUC |
| --- | --- | --- | --- |
| words + sentiment vs words | +0.021 (p = 0.040) | +0.040 (p = 0.046) | −0.012 (p = 0.067) |
| words + source + sentiment vs words + source | −0.014 (p = 0.078) | −0.023 (p = 0.078) | −0.007 (p = 0.072) |

The p-values near 0.04 come from eight comparisons in total, so read the first row as a modest, likely effect rather than a firm one. Full tables: [`results/results.md`](results/results.md), raw numbers: [`results/results.json`](results/results.json).

## Method

```mermaid
flowchart LR
    data[("1,916 articles<br/>real / fake")] --> words["Words<br/>TF-IDF, 1-2 grams"]
    data --> source["Source<br/>domain reputation"]
    data --> sentiment["Sentiment<br/>11 VADER-based features"]
    words & source & sentiment --> blocks["Balanced feature blocks"]
    blocks --> svm["SVM, RBF kernel<br/>class-balanced"]
    svm --> cv["5-fold CV x 3 repeats<br/>same splits for every set"]
```

**Data.** News about the 2016 US presidential election: 1,475 real and 510 fake articles from mainstream, left and right-leaning sites. Exact duplicates are removed (they would leak between training and test folds), contradictory duplicates dropped, and texts under 20 words left out, which leaves 1,916.

**Features.**

| Block | What it measures |
| --- | --- |
| Words | TF-IDF of words and word pairs (title counted twice), English stop words removed, fitted inside each training fold |
| Source | Whether the publishing domain was rated trustworthy by Web of Trust (collected for the thesis), with a separate flag for unknown domains |
| Sentiment | VADER compound, positive and negative scores of the title and of the body; share of strongly negative and strongly positive sentences; spread of sentence sentiment; exclamation marks per 100 words; share of words in capitals |

**Model.** A support vector machine with an RBF kernel, class-balanced because fake articles are a quarter of the data. The kernel measures distance between articles, so each block is scaled to weigh about the same in that distance: TF-IDF rows have unit length and a standardised block of *k* columns is scaled by 1/√*k*. Without this, eleven sentiment columns would drown thirty thousand word columns. The weighting follows from the geometry and was fixed before looking at the results.

**Evaluation.** Accuracy alone is misleading with 74% real articles (always answering "real" scores 0.74), so the tables also report balanced accuracy, F1 on the fake class and ROC AUC.

## Project layout

```text
fakenews/
├── data.py          loading, label cleanup, deduplication, source reputation table
├── features.py      sentiment and source features, the feature table
├── models.py        feature sets and the SVM pipeline
└── experiment.py    cross-validation, statistics, reports (python -m fakenews.experiment)
data/                Real.json, False.json, source-trust.json
results/             the latest results.md and results.json
tests/               data integrity, feature behaviour, an end-to-end run on a sample
thesis/              the original 2018 code and references, kept for history
```

## Running

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m fakenews.experiment            # full run, about 5 minutes, rewrites results/
python -m fakenews.experiment --quick    # 3 folds, 1 repeat, about 1 minute
pytest                                   # tests
```

Options: `--folds`, `--repeats`, `--seed`, `--out DIR`, `--no-save`.

## From the thesis to this version

The original 2018 code is in [`thesis/`](thesis/). It counted the most frequent stemmed words, added VADER sentiment and the Web of Trust score, and trained a one-class SVM with an RBF kernel. It depended on file dialogs, local Java tools on fixed Windows paths and the Web of Trust API, which no longer exists. This version keeps the question and the ingredients (VADER, source reputation, an RBF SVM) and changes the method to a supervised, cross-validated comparison with a significance test, so the answer can be checked by anyone.

## Data and license

The articles were collected for the thesis from public fake news datasets of the 2016 election, including [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet); they remain under the terms of their sources and are here for research. The code is under the [MIT](LICENSE) license.
