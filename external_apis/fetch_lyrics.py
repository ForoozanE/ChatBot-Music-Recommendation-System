from pymongo import MongoClient
import time
import requests
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database import get_db
# ---- 1️⃣ MongoDB setup ----
db = get_db.fetch_db()
tracks_collection = db["lyrics_tracks"]

# ---- 2️⃣ Local lyrics API function ----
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

# ---- 3️⃣ Main fetch + store loop ----
def fetch_and_store_lyrics():
    tracks_to_update = tracks_collection.find({"lyrics": {"$exists": False}})

    for track in tracks_to_update[:500]:
        track_name = track.get("track_name")
        artist_name = track.get("artist_name")

        if not track_name or not artist_name:
            print(f"Skipping invalid entry: {track}")
            continue

        lyrics = get_lyrics_from_local_api(track_name, artist_name)

        if lyrics:
            tracks_collection.update_one(
                {"_id": track["_id"]},
                {"$set": {"lyrics": lyrics}}
            )
            print(f"   ✅ Lyrics saved for: {track_name}\n")
        else:
            print(f"   ❌ No lyrics found for: {track_name}\n")

        time.sleep(1)  # Avoid overwhelming your local API
        
        


# ---- 4️⃣ Run it ----
if __name__ == "__main__":
    fetch_and_store_lyrics()
