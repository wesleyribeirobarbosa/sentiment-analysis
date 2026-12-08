# sentiment-analysis

Undergraduate thesis project (Computer Engineering): **does adding sentiment features help identify fake news?**

The pipeline takes news articles from the [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) dataset (BuzzFeed and PolitiFact, real and fake), extracts sentiment features from the text and trains an **SVM with an RBF kernel** to classify them.

## Structure

| Folder | What it does |
| --- | --- |
| `Normalizer/` | Cleans and unifies the raw FakeNewsNet JSON into normalized documents |
| `Sentiment_Analysis/` | Sentiment scores per paragraph with NLTK **VADER**, plus optional **SentiStrength** and **Stanford CoreNLP** via subprocess |
| `Source_Analyze/` | Features from the news source |
| `Ranking/` | Builds the feature vectors, trains and evaluates the SVM (scikit-learn), with statistics from SciPy |
| `database/` | Prepared true and fake sets |
| `TCC_Fake_News_Bibliografia/` | Papers used as references |

## Requirements

Python 3 with `nltk` (and the `vader_lexicon` data), `scikit-learn`, `numpy` and `scipy`. SentiStrength and Stanford CoreNLP are Java tools; their paths are set in `Sentiment_Analysis/SentimentAnalysis.py`.

The dataset files in `Normalizer/FakeNewsNet-master` come from the FakeNewsNet project and keep its license.
