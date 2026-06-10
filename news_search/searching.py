"""Search a local Whoosh index of music news articles."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from whoosh import index, scoring
from whoosh.qparser import MultifieldParser

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "whoosh_index"

try:
    import spacy

    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None


def _open_index():
    if not INDEX_DIR.exists():
        return None
    try:
        return index.open_dir(str(INDEX_DIR))
    except Exception:
        return None


def search_news_bm25f(query_str: str) -> list[dict]:
    ix = _open_index()
    if ix is None or not query_str:
        return []

    weighting = scoring.BM25F(
        K1=1.5,
        B=0.75,
        field_B={"title": 0.4, "body": 0.75},
        field_W={"title": 1.0, "body": 1.0},
    )

    with ix.searcher(weighting=weighting) as searcher:
        parser = MultifieldParser(["title^5", "body"], schema=ix.schema)
        query = parser.parse(query_str)
        results = searcher.search(query, limit=None)
        now = datetime.now()
        reranked = []

        for result in results:
            if main_entity_is_artist(result, query_str):
                recency_days = (now - result["date"]).days if result.get("date") else 999
                recency_bonus = max(0, 1 - recency_days / 10)
                reranked.append((result.score + 3 * recency_bonus, result))

        reranked.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "id": result["id"],
                "title": result["title"],
                "date": result["date"].strftime("%Y-%m-%d") if result.get("date") else "",
                "body_snippet": result["body"][:200],
            }
            for _, result in reranked
        ]


def main_entity_is_artist(news_item, artist_name: str) -> bool:
    title = news_item.get("title", "")
    name_lower = artist_name.lower()
    if nlp is not None:
        doc = nlp(title)
        entities = [ent.text.lower() for ent in doc.ents if ent.label_ == "PERSON"]
        if name_lower in entities:
            return True
    return name_lower in title.lower()
