"""Build a Whoosh index from news documents stored in MongoDB."""

from __future__ import annotations

import os
from pathlib import Path

from dateutil import parser
from pymongo import MongoClient
from whoosh.fields import DATETIME, ID, TEXT, Schema
from whoosh.index import create_in

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")
INDEX_DIR = Path(__file__).resolve().parent / "whoosh_index"


def fetch_news() -> list[dict]:
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    return list(db["news"].find({}))


def build_index() -> None:
    INDEX_DIR.mkdir(exist_ok=True)
    schema = Schema(
        id=ID(stored=True, unique=True),
        title=TEXT(stored=True),
        body=TEXT(stored=True),
        date=DATETIME(stored=True),
        url=ID(stored=True),
    )
    ix = create_in(str(INDEX_DIR), schema)
    writer = ix.writer()

    for item in fetch_news():
        raw_date = item.get("date_parsed") or item.get("date_iso") or item.get("date")
        try:
            date_value = parser.parse(raw_date) if raw_date else None
        except Exception:
            date_value = None
        writer.update_document(
            id=str(item.get("_id") or item.get("url")),
            title=item.get("title", ""),
            body=item.get("body", ""),
            date=date_value,
            url=item.get("url", ""),
        )
    writer.commit()


if __name__ == "__main__":
    build_index()
