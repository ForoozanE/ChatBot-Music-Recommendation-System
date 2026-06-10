from rank_bm25 import BM25Okapi
import numpy as np
import get_db
# --- Example usage ---
from nltk.corpus import stopwords
import nltk
import re
nltk.download('stopwords')

db = get_db.fetch_db()
tracks_col = db["lyrics_tracks"]

# --- Prepare corpus from stored tokens ---
corpus = []
track_ids = []
track_info = {}

for song in tracks_col.find({"tokens": {"$exists": True}}):
    tokens = song["tokens"]
    if len(tokens) < 1:  # skip empty token lists
        continue
    corpus.append(tokens)
    track_ids.append(song["_id"])
    track_info[song["_id"]] = {
        "track_name": song["track_name"],
        "artist_name": song["artist_name"]
    }

# --- Initialize BM25 ---
bm25 = BM25Okapi(corpus)

# --- Search function ---
def search_lyrics(query_tokens, top_n=10):
    # query_tokens is already tokenized list, e.g., ["music","make","you","lose","control"]
    scores = bm25.get_scores(query_tokens)
    top_indices = np.argsort(scores)[-top_n:][::-1]

    results = []
    for idx in top_indices:
        track_id = track_ids[idx]
        results.append({
            "track_name": track_info[track_id]["track_name"],
            "artist_name": track_info[track_id]["artist_name"],
            "score": scores[idx]
        })
    return results


stop_words = set(stopwords.words('english'))
filler_words = set(["yeah","uh","oh","ah","na","la","hey","yo","woo","ooh","huh","ha", "yoo", "le", "no", "yea", "ye"])
def clean_and_tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and t not in filler_words]
    return tokens
query = "music make you lose control"
query_tokens =  clean_and_tokenize(query) # basic tokenization
results = search_lyrics(query_tokens)

for i, r in enumerate(results, 1):
    print(f"{i}. {r['track_name']} by {r['artist_name']} — Score: {r['score']:.3f}")
