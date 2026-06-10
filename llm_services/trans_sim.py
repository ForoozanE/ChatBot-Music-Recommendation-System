"""Find similar playlists with a local FAISS index."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from database import check_exist

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "playlist_index.faiss"
EMBEDDINGS_PATH = BASE_DIR / "playlist_embeddings.npy"
IDS_PATH = BASE_DIR / "playlist_ids.npy"


def _load_index():
    if not INDEX_PATH.exists() or not EMBEDDINGS_PATH.exists() or not IDS_PATH.exists():
        raise FileNotFoundError(
            "Playlist embedding files are missing. Run `python llm_services/transformer.py` first."
        )
    index = faiss.read_index(str(INDEX_PATH))
    playlist_ids = np.load(IDS_PATH, allow_pickle=True)
    return index, playlist_ids


def find_similar_playlists(user_query: str, top_k: int = 3000):
    index, playlist_ids = _load_index()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    query_emb = model.encode(user_query, normalize_embeddings=True)
    query_emb = np.array(query_emb, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(query_emb)

    distances, indices = index.search(query_emb, k=top_k)
    top_playlist_ids = playlist_ids[indices[0]].tolist()
    top_playlists = check_exist.find_similar_name_playlist_emded(top_playlist_ids)

    id_to_playlist = {playlist["_id"]: playlist for playlist in top_playlists}
    ordered_playlists = [id_to_playlist[_id] for _id in top_playlist_ids if _id in id_to_playlist]

    track_scores = defaultdict(float)
    lengths = []
    for playlist, sim in zip(ordered_playlists, distances[0]):
        tracks = playlist.get("tracks", [])
        lengths.append(len(tracks))
        for track in tracks:
            track_uri = track.get("track_uri")
            if track_uri:
                track_scores[track_uri] += float(sim)

    desired_length = max(10, sorted(lengths)[len(lengths) // 2]) if lengths else 10
    sorted_tracks = sorted(track_scores.items(), key=lambda item: item[1], reverse=True)
    return [track for track, _ in sorted_tracks], desired_length
