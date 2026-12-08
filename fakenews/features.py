"""Feature extraction. Everything that does not learn from the training fold is computed once, up front."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .data import Article

SENTENCE = re.compile(r"(?<=[.!?])\s+")

SENTIMENT_COLUMNS = [
    "title_compound",
    "title_pos",
    "title_neg",
    "text_compound",
    "text_pos",
    "text_neg",
    "sentences_strong_negative",
    "sentences_strong_positive",
    "sentences_compound_std",
    "exclamations_per_100_words",
    "uppercase_word_share",
]
SOURCE_COLUMNS = ["source_trusted", "source_unknown"]

_analyzer: SentimentIntensityAnalyzer | None = None


def _vader() -> SentimentIntensityAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def sentiment_features(article: Article, max_sentences: int = 60) -> list[float]:
    """VADER polarity of the title and the body, how emotional the sentences are, and shouting."""
    vader = _vader()
    title = vader.polarity_scores(article.title)
    text = vader.polarity_scores(article.text[:20_000])
    sentences = [s for s in SENTENCE.split(article.text) if len(s.split()) >= 3][:max_sentences]
    compounds = np.array([vader.polarity_scores(s)["compound"] for s in sentences]) if sentences else np.zeros(1)
    words = article.text.split()
    return [
        title["compound"],
        title["pos"],
        title["neg"],
        text["compound"],
        text["pos"],
        text["neg"],
        float(np.mean(compounds <= -0.5)),
        float(np.mean(compounds >= 0.5)),
        float(np.std(compounds)),
        100 * article.text.count("!") / max(1, len(words)),
        float(np.mean([w.isupper() and len(w) > 2 for w in words])) if words else 0.0,
    ]


def source_features(article: Article, trust: dict[str, int]) -> list[float]:
    """Reputation of the publishing domain. Unknown domains get their own flag instead of a guess."""
    if article.domain in trust:
        return [float(trust[article.domain]), 0.0]
    return [0.0, 1.0]


def build_table(articles: Sequence[Article], trust: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """One row per article: column 0 is the text for TF-IDF, then source and sentiment features.

    Returns (X, y) with y = 1 for fake.
    """
    rows = []
    for a in articles:
        rows.append([f"{a.title}. {a.title}. {a.text}", *source_features(a, trust), *sentiment_features(a)])
    X = np.array(rows, dtype=object)
    y = np.array([int(a.fake) for a in articles])
    return X, y


TEXT = 0
SOURCE = list(range(1, 1 + len(SOURCE_COLUMNS)))
SENTIMENT = list(range(1 + len(SOURCE_COLUMNS), 1 + len(SOURCE_COLUMNS) + len(SENTIMENT_COLUMNS)))
