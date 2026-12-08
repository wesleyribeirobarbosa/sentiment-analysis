"""The classifiers compared in the experiment: one RBF-kernel SVM, different feature sets."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import SENTIMENT, SOURCE, TEXT

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "words": ("words",),
    "words + source": ("words", "source"),
    "words + sentiment": ("words", "sentiment"),
    "words + source + sentiment": ("words", "source", "sentiment"),
    "sentiment only": ("sentiment",),
    "source only": ("source",),
}


def make_model(blocks: tuple[str, ...], C: float = 10.0) -> Pipeline:
    """TF-IDF for the words, standardised numbers for source and sentiment, all into an RBF SVM.

    Each block is weighted so it contributes about the same to the distance between two articles:
    TF-IDF rows have unit length, and a standardised block of k columns is scaled by 1/sqrt(k).
    Without this, eleven sentiment columns would swamp thirty thousand word columns in the RBF kernel.
    gamma = 1 / number of blocks keeps the kernel width the same whatever the mix.

    The vectorizer and the scalers are fitted inside each training fold, never on test data.
    """
    parts, weights = [], {}
    if "words" in blocks:
        parts.append(
            (
                "words",
                TfidfVectorizer(
                    stop_words="english",
                    sublinear_tf=True,
                    min_df=2,
                    max_df=0.9,
                    ngram_range=(1, 2),
                    max_features=30_000,
                ),
                TEXT,
            )
        )
        weights["words"] = 1.0
    for name, columns in (("source", SOURCE), ("sentiment", SENTIMENT)):
        if name in blocks:
            parts.append((name, StandardScaler(), columns))
            weights[name] = 1 / np.sqrt(len(columns))
    return Pipeline(
        [
            ("features", ColumnTransformer(parts, transformer_weights=weights)),
            ("svm", SVC(kernel="rbf", C=C, gamma=1 / len(parts), class_weight="balanced")),
        ]
    )
