"""Loads the labelled articles and the source reputation table."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIN_WORDS = 20


@dataclass(frozen=True)
class Article:
    title: str
    text: str
    url: str
    orientation: str
    fake: bool

    @property
    def domain(self) -> str:
        return domain_of(self.url)


def domain_of(url: str | None) -> str:
    return urlparse(url).netloc.lower() if url else ""


def _as_bool(value: object) -> bool:
    """The source files mix JSON booleans and the strings "true"/"false"."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"unexpected label {value!r}")


def load_articles(data_dir: Path = DATA_DIR) -> list[Article]:
    """Real and fake articles, deduplicated, without near-empty texts.

    Duplicates would leak between training and test folds, so an article that appears
    twice is kept once, and one that appears with both labels is dropped.
    """
    raw = []
    for name, expected in (("Real.json", True), ("False.json", False)):
        for row in json.loads((data_dir / name).read_text(encoding="utf-8")):
            if _as_bool(row["label"]) != expected:
                raise ValueError(f"{name}: article with label {row['label']!r}")
            raw.append(
                Article(
                    title=(row.get("title") or "").strip(),
                    text=(row.get("text") or "").strip(),
                    url=row.get("url") or "",
                    orientation=row.get("orientation") or "unknown",
                    fake=not expected,
                )
            )

    by_content: dict[tuple[str, str], list[Article]] = {}
    for article in raw:
        by_content.setdefault((article.title.lower(), article.text.lower()), []).append(article)

    articles = []
    for copies in by_content.values():
        if len({a.fake for a in copies}) > 1:
            continue  # same content, contradictory labels
        if len(copies[0].text.split()) < MIN_WORDS:
            continue
        articles.append(copies[0])
    return articles


def load_source_trust(data_dir: Path = DATA_DIR) -> dict[str, int]:
    """Domain -> 1 trusted / 0 not trusted, from the WOT reputation scores collected for the thesis."""
    return json.loads((data_dir / "source-trust.json").read_text(encoding="utf-8"))
