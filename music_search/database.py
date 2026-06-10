from pymongo import MongoClient
import re
from nltk.corpus import stopwords
import nltk
import os
nltk.download('stopwords')
from langdetect  import detect
stop_words = set(stopwords.words('english'))
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")

def connect_db():
    client = MongoClient(MONGO_URI)
    return client[DB_NAME]

db = connect_db()

filler_words = set(["yeah","uh","oh","ah","na","la","hey","yo","woo","ooh","huh","ha", "yoo", "le", "no", "yea", "ye"])
def clean_and_tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and t not in filler_words]
    return tokens


if __name__ == "__main__":
    # Fetch first 1000 tracks
    # tracks_col = db["tracks"]
    # sample_tracks = list(tracks_col.find().limit(1000))
    # db.lyrics_tracks.insert_many(sample_tracks)
    # collection = db['lyrics_tracks']

    # # Remove fields from all documents
    # result = collection.update_many(
    #     {},  # Empty filter matches all documents
    #     {
    #         '$unset': {
    #             'clean_lyrics': "",
    #             'tokens': "",
    #             'language': ""
    #         }
    #     }
    # )

    # print(f"Modified {result.modified_count} documents")
    

    for song in db.lyrics_tracks.find({"lyrics": {"$exists": True}}):
        try:
            lang = detect(song["lyrics"])
        except:
            lang = "unknown"

        # Only index English lyrics
        if lang != "en":
            continue

        tokens = clean_and_tokenize(song["lyrics"])
        if len(set(tokens)) < 5:
            continue  # skip low-value lyrics

        db.lyrics_tracks.update_one(
            {"_id": song["_id"]},
            {"$set": {"clean_lyrics": " ".join(tokens), "tokens": tokens, "language": lang}}
        )
