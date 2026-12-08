import numpy as np

from fakenews.data import Article
from fakenews.features import SENTIMENT, SENTIMENT_COLUMNS, SOURCE, build_table, sentiment_features, source_features

calm = Article(
    "City council approves budget", "The council approved the budget on Tuesday. " * 10, "https://a.com/1", "", False
)
angry = Article(
    "SHOCKING: they LIED to you!",
    "This is a disgusting, horrible betrayal! Total DISASTER! They are evil liars and criminals! " * 5,
    "https://b.com/1",
    "",
    True,
)


def test_sentiment_features_separate_calm_from_angry_writing():
    c, a = sentiment_features(calm), sentiment_features(angry)
    assert len(c) == len(SENTIMENT_COLUMNS)
    named = dict(zip(SENTIMENT_COLUMNS, zip(c, a, strict=True), strict=True))
    assert named["text_compound"][1] < named["text_compound"][0]
    assert named["text_neg"][1] > named["text_neg"][0]
    assert named["exclamations_per_100_words"][1] > 0 == named["exclamations_per_100_words"][0]
    assert named["uppercase_word_share"][1] > named["uppercase_word_share"][0]


def test_source_features_flag_unknown_domains():
    trust = {"a.com": 1, "b.com": 0}
    assert source_features(calm, trust) == [1.0, 0.0]
    assert source_features(angry, trust) == [0.0, 0.0]
    assert source_features(calm, {}) == [0.0, 1.0]


def test_build_table_layout():
    X, y = build_table([calm, angry], {"a.com": 1})
    assert X.shape == (2, 1 + len(SOURCE) + len(SENTIMENT))
    assert isinstance(X[0, 0], str) and calm.title in X[0, 0]
    assert y.tolist() == [0, 1]
    assert np.isfinite(X[:, 1:].astype(float)).all()
