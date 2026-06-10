from sentence_transformers import SentenceTransformer, util
import numpy as np
import requests
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_services import llm 

# Load embedding model (small, fast, good for semantic text similarity)
model = SentenceTransformer("ibm-granite/granite-embedding-30m-english")

# Example liked songs and their lyrics

def get_lyrics_from_local_api(track_name, artist_name):
    BASE_URL = "http://localhost:3000"
    ENDPOINT = "/v2/youtube/lyrics"
    params = {
        "title": track_name,
        "artist": artist_name
    }

    full_url = BASE_URL + ENDPOINT
    print(f"-> Searching for: '{track_name}' by '{artist_name}'")

    try:
        response = requests.get(full_url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()

        if data.get("data") and data["data"].get("lyrics"):
            return data["data"]["lyrics"]
        else:
            print(f"   ❌ Lyrics not found for '{track_name}'")
            return None

    except requests.exceptions.HTTPError as err:
        print(f"   ⚠️ HTTP error: {err}")
        return None
    except requests.exceptions.ConnectionError:
        print(f"   🚫 Connection Error: API server might be down at {BASE_URL}")
        return None
    except Exception as e:
        print(f"   ⚠️ Unexpected error: {e}")
        return None
    
def fit_taste(song_name_artist, new_track, new_artist):
    liked_songs = {}
    for song, artist in song_name_artist:
        lyrics = get_lyrics_from_local_api(song, artist)
        liked_songs[song] = lyrics
    

    new_song_lyrics = get_lyrics_from_local_api(new_track, new_artist)

    # 1️⃣ Embed all liked songs
    liked_embeddings = {name: model.encode(lyrics, convert_to_tensor=True)
                        for name, lyrics in liked_songs.items()}

    # 2️⃣ Embed new song
    new_embedding = model.encode(new_song_lyrics, convert_to_tensor=True) # type: ignore

    # 3️⃣ Compute average similarity across liked songs
    similarities = [util.cos_sim(new_embedding, emb).item() for emb in liked_embeddings.values()]
    
    response = llm.explain_taste_fit(song_name_artist, new_track, new_artist, similarities)
    return response
    
