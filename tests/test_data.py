from fakenews.data import Article, domain_of, load_articles, load_source_trust


def test_loads_both_classes_without_duplicates_or_empty_texts():
    articles = load_articles()
    fake = sum(a.fake for a in articles)
    assert 1800 < len(articles) < 2000
    assert 400 < fake < 600
    assert len({(a.title.lower(), a.text.lower()) for a in articles}) == len(articles)
    assert all(len(a.text.split()) >= 20 for a in articles)


def test_source_table_covers_most_articles():
    trust = load_source_trust()
    articles = load_articles()
    assert set(trust.values()) <= {0, 1}
    covered = sum(a.domain in trust for a in articles)
    assert covered / len(articles) > 0.95


def test_domain_of():
    assert domain_of("http://www.Politico.com/story/1") == "www.politico.com"
    assert domain_of("") == ""
    assert domain_of(None) == ""
    assert Article("t", "x", "https://cnn.com/a", "mainstream", False).domain == "cnn.com"
