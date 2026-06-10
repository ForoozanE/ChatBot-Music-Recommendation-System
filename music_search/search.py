from pymongo import MongoClient
from collections import defaultdict
import math
from rapidfuzz import fuzz
from nltk.corpus import stopwords
import nltk
import re
import os
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
filler_words = set(["yeah","uh","oh","ah","na","la","hey","yo","woo","ooh","huh","ha", "yoo", "le", "no", "yea", "ye"])

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")

def connect_db():
    client = MongoClient(MONGO_URI)
    return client[DB_NAME]
def fetch_db():
    db = connect_db()
    return db

db = fetch_db()
tracks_col = db["lyrics_tracks"]

k = 1.5
b = 0.75

# Step 1: Build inverted index
inverted_index = defaultdict(dict)  # term -> {track_id: freq}
doc_lengths = {}                     # track_id -> number of tokens
N = 0                                # total number of documents

for song in tracks_col.find({"tokens": {"$exists": True}}):
    tokens = song["tokens"]
    if len(tokens) < 1:
        continue
    track_id = song["_id"]
    doc_lengths[track_id] = len(tokens)
    N += 1
    term_freqs = defaultdict(int)
    for token in tokens:
        term_freqs[token] += 1
    for term, freq in term_freqs.items():
        inverted_index[term][track_id] = freq

avgDL = sum(doc_lengths.values()) / N


idf = {}
for term, doc_dict in inverted_index.items():
    n_qi = len(doc_dict)  # number of documents containing term
    idf[term] = math.log((N - n_qi + 0.5) / (n_qi + 0.5) + 1)


def bm25_score(query_tokens):
    scores = defaultdict(float)  # track_id -> score
    for q in query_tokens:
        if q not in inverted_index:
            continue
        for track_id, f_q_D in inverted_index[q].items():
            DL = doc_lengths[track_id]
            numerator = f_q_D * (k + 1)
            denominator = f_q_D + k * (1 - b + b * DL / avgDL)
            scores[track_id] += idf[q] * (numerator / denominator)
    return scores


def clean_and_tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and t not in filler_words]
    return tokens


def phrase_bonus_fuzzy(lyrics, query):
    lyrics_lc = lyrics.lower()
    query_lc = query.lower()
    max_ratio = 0
    # Check in sliding windows of length ~query length
    words = lyrics_lc.split()
    q_len = len(query_lc.split())
    for i in range(len(words) - q_len + 1):
        snippet = " ".join(words[i:i+q_len])
        ratio = fuzz.ratio(snippet, query_lc)
        if ratio > max_ratio:
            max_ratio = ratio
    # Return a score proportional to similarity
    return max_ratio / 100 * 10  # bonus 0-10



def highlight_snippet_simple_tokens(lyrics, query_tokens, window=150):
    if not lyrics or not query_tokens:
        return "(no lyrics or query tokens)"

    lyrics_lc = lyrics.lower()
    # Escape regex special chars in tokens (e.g., . ? +)
    escaped_tokens = [re.escape(t) for t in query_tokens if t.strip()]

    if not escaped_tokens:
        return "(no valid tokens)"

    # Regex to match any of the tokens as whole words
    pattern = r"\b(" + "|".join(escaped_tokens) + r")\b"

    # Find first match to decide snippet boundaries
    match = re.search(pattern, lyrics_lc)
    if match:
        start = max(0, match.start() - window)
        end = min(len(lyrics), match.end() + window)
        snippet = lyrics[start:end]
    else:
        # fallback: first portion of lyrics
        snippet = lyrics[:window * 2]

    # Highlight all query tokens in the snippet
    highlighted = re.sub(pattern, r"**\1**", snippet, flags=re.IGNORECASE)

    return highlighted

def main(query):
    top_tracks_bouns = []
    query_tokens =  clean_and_tokenize(query)

    scores = bm25_score(query_tokens)
    top_tracks = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    for track_id, score in top_tracks:
        song = tracks_col.find_one({"_id": track_id})
        score += phrase_bonus_fuzzy(song['lyrics'], query)
        top_tracks_bouns.append((track_id, score))
        
    top_tracks_bouns = sorted(top_tracks_bouns, key=lambda x: x[1], reverse=True)
    return top_tracks_bouns[:10]
    # for track_id, score in top_tracks_bouns[:10]:
    #     song = tracks_col.find_one({"_id": track_id})
    #     snippet = highlight_snippet_simple_tokens(song['lyrics'], query_tokens)

    #     print(f"{song['track_name']} by {song['artist_name']} — Score: {score:.3f}")
    #     print(snippet, "\n---\n")
    
    
if __name__ == '__main__':
    query = "loading boxes in my mind"
    main(query)
