"""Build local playlist embeddings and a FAISS index from MongoDB."""

from __future__ import annotations

import os
from pathlib import Path

import faiss
import numpy as np
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

OUTPUT_DIR = Path(__file__).resolve().parent
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")


def build_playlist_index(batch_size: int = 1024) -> None:
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB_NAME]
    playlists = list(db["playlists"].find({}, {"_id": 1, "name": 1}))

    playlist_ids = [playlist["_id"] for playlist in playlists]
    names = [playlist["name"] for playlist in playlists]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    batches = []
    for i in range(0, len(names), batch_size):
        batches.append(model.encode(names[i : i + batch_size], normalize_embeddings=True))

    embeddings = np.vstack(batches).astype("float32")
    np.save(OUTPUT_DIR / "playlist_embeddings.npy", embeddings)
    np.save(OUTPUT_DIR / "playlist_ids.npy", np.array(playlist_ids))

    index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    faiss.write_index(index, str(OUTPUT_DIR / "playlist_index.faiss"))


if __name__ == "__main__":
    build_playlist_index()
