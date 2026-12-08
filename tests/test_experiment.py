import json

import numpy as np

from fakenews.data import load_articles, load_source_trust
from fakenews.experiment import corrected_ttest, evaluate, main, summarise
from fakenews.features import build_table
from fakenews.models import FEATURE_SETS


def test_corrected_ttest_is_more_cautious_than_a_plain_paired_test():
    from scipy import stats

    rng = np.random.default_rng(0)
    a = rng.normal(0.80, 0.01, 15)
    b = a + rng.normal(0.004, 0.005, 15)
    difference, p = corrected_ttest(list(a), list(b), test_share=0.2)
    assert difference > 0
    assert p > stats.ttest_rel(b, a).pvalue
    assert corrected_ttest([0.5, 0.5], [0.5, 0.5], 0.2) == (0.0, 1.0)


def test_evaluate_on_a_sample_learns_something():
    articles = load_articles()
    rng = np.random.default_rng(1)
    sample = [articles[i] for i in rng.choice(len(articles), 300, replace=False)]
    X, y = build_table(sample, load_source_trust())
    sets = {k: FEATURE_SETS[k] for k in ("words", "words + source + sentiment")}
    scores, splits = evaluate(X, y, folds=3, repeats=1, seed=0, feature_sets=sets)
    assert len(splits) == 3
    for per_metric in scores.values():
        assert np.mean(per_metric["roc_auc"]) > 0.6  # better than chance
    summary = summarise(scores, folds=3)
    assert set(summary["scores"]) == set(sets)


def test_cli_writes_reports(tmp_path, monkeypatch):
    import fakenews.experiment as experiment

    small = {k: FEATURE_SETS[k] for k in ("source only",)}
    monkeypatch.setattr(experiment, "FEATURE_SETS", small)
    monkeypatch.setattr(experiment, "load_articles", lambda: load_articles()[::8])
    main(["--quick", "--out", str(tmp_path)])
    report = (tmp_path / "results.md").read_text()
    assert "| source only |" in report
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["meta"]["folds"] == 3
