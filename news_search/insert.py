"""Insert scraped Billboard news JSON into MongoDB."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path

from pymongo import MongoClient

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")


def fetch_db():
    client = MongoClient(MONGO_URI)
    return client[DB_NAME]


def normalize_text(text: str | None) -> str:
    return unicodedata.normalize("NFC", text or "")


def insert_data(all_news: list[dict]) -> None:
    collection = fetch_db()["news"]
    for news in all_news:
        news["title"] = normalize_text(news.get("title"))
        news["body"] = normalize_text(news.get("body"))
        if news.get("url"):
            collection.update_one({"url": news["url"]}, {"$set": news}, upsert=True)


def insert_json_file(path: str | Path) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    insert_data(data)


if __name__ == "__main__":
    insert_json_file(Path(__file__).resolve().parent / "billboard_news.json")
