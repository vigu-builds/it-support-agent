"""Knowledge-base search over local Markdown articles using BM25 (lexical retrieval).

BM25 was chosen over embeddings because the KB is small, keyword-heavy
("VPN", "Outlook", "MFA") and it runs fully offline with no model download.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from .data_store import DataSourceError
from .models import KnowledgeHit

logger = logging.getLogger("it_support_agent.knowledge_base")

_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an the and or of to in on for with is are be my i me how do does can what why when it this that "
    "your you not from at by as if please help need".split()
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN.findall(text.lower()) if tok not in _STOPWORDS]


def _parse_article(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    match = _FRONT_MATTER.match(raw)
    body = raw
    if match:
        for line in match.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        body = raw[match.end():]
    return {
        "article_id": meta.get("id", path.stem),
        "title": meta.get("title", path.stem),
        "category": meta.get("category", "General"),
        "content": body.strip(),
    }


class KnowledgeBase:
    """Loads all ``*.md`` articles from a folder and ranks them with BM25."""

    def __init__(self, folder: Path, min_score: float = 2.0):
        files = sorted(folder.glob("*.md"))
        if not files:
            raise DataSourceError(f"No knowledge-base articles found in {folder}")
        self._articles = [_parse_article(f) for f in files]
        # Title and category are repeated so they weigh more than body text.
        corpus = [
            tokenize(f"{a['title']} {a['title']} {a['category']} {a['category']} {a['content']}")
            for a in self._articles
        ]
        self._bm25 = BM25Okapi(corpus)
        self._min_score = min_score
        logger.info("Indexed %d knowledge-base articles", len(self._articles))

    def search(self, query: str, top_k: int = 2) -> list[KnowledgeHit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self._articles, scores), key=lambda pair: pair[1], reverse=True)
        best = float(ranked[0][1])
        # Keep hits above the absolute floor AND within 40% of the best hit, to drop weak matches.
        hits = [
            KnowledgeHit(score=round(float(score), 3), **article)
            for article, score in ranked[:top_k]
            if score >= self._min_score and score >= 0.4 * best
        ]
        logger.info("KB search %r -> %s", query, [(h.article_id, h.score) for h in hits])
        return hits
