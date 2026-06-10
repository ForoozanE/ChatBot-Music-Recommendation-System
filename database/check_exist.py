from pymongo import MongoClient
import re
from rapidfuzz import fuzz
import random
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")

def connect_db():
    client = MongoClient(MONGO_URI)
    return client[DB_NAME]

db = connect_db()
# db.playlists.create_index("tracks.track_uri")

def song_exists(artist: str, title: str):
    track = db.tracks.find_one({
        "artist_name": artist, "track_name": title
    }, collation={"locale": "en", "strength": 2})

    return track


def find_by_title(title: str, limit: int = 100):
    if not title:
        return []

    col = db.tracks

    # Direct exact match query
    cursor = col.find({"track_name": title.strip()}).limit(limit)

    return [doc for doc in cursor]



import re

def most_frequent_artist_in_album(album_name: str):

    compilation_keywords = [
        r"best\s+of",
        r"greatest\s+hits",
        r"hits\s+of",
        r"now\s+that('|’)s",
        r"the\s+very\s+best",
        r"ultimate\s+collection",
        r"essentials"
    ]

    # Build a single regex pattern to match any of the keywords, case-insensitive
    pattern = "|".join(compilation_keywords)

    # MongoDB aggregation pipeline
    pipeline = [
        {"$match": {"album_name": {"$regex": pattern, "$options": "i"}}},
        {"$group": {"_id": "$artist_name", "count": {"$sum": 1}}},        
        {"$sort": {"count": -1}},                                          
        {"$limit": 1}                                                      
    ]
    

    result = list(db.tracks.aggregate(pipeline))
    return result


def get_artist_albums(artist):
    """
    Get all unique albums by an artist.
    Returns a list of album names.
    """
    albums = db.tracks.distinct("album_name", {"artist_name": artist})
    return albums


def get_most_popular_artist_album(artist):
    """
    Find which album by an artist appears in the most playlists.
    Returns tuple of (album_name, playlist_count).
    """
    
    # Aggregation pipeline to find most popular album
    pipeline = [
        # Unwind the tracks array in playlists
        {"$unwind": "$tracks"},
        # Lookup track information
        {"$lookup": {
            "from": "tracks",
            "localField": "tracks.track_uri",
            "foreignField": "_id",
            "as": "track_info"
        }},
        # Unwind track_info
        {"$unwind": "$track_info"},
        # Match the specific artist
        {"$match": {"track_info.artist_name": artist}},
        # Group by album and count playlists
        {"$group": {
            "_id": "$track_info.album_name",
            "playlist_count": {"$sum": 1}
        }},
        # Sort by count descending
        {"$sort": {"playlist_count": -1}},
        # Get top result
        {"$limit": 1}
    ]
    
    result = list(db.playlists.aggregate(pipeline))
    
    if result:
        return (result[0]["_id"], result[0]["playlist_count"])
    return (None, 0)


def get_track_playlist_count(track_uri):
    return db.playlists.count_documents(
        {"tracks.track_uri": track_uri},
        hint="tracks.track_uri_1"
    )


def get_artist_track_count(artist):
    count = db.tracks.count_documents({"artist_name": artist})
    return count


def who_sings(title, limit=20):
    cursor = db.tracks.find(
        {"track_name": title},
        collation={"locale": "en", "strength": 2}
    ).limit(limit)
    
    return list(cursor)

def recommend_candidates(artist_set, album_set):
    artist_album_candidates = list(
        db.tracks.find({
            "$or": [
                {"artist_name": {"$in": list(artist_set)}},
                {"album_name": {"$in": list(album_set)}}
            ]
        }).limit(200)
    )

    random_candidates = list(
        db.tracks.find({}).limit(1000)
    )

    candidates = artist_album_candidates + random_candidates
    return candidates




def get_track_on_track_id(track_id):
    track = db.tracks.find_one({
        "_id": track_id
    }, collation={"locale": "en", "strength": 2})

    return track


def recommend_candidates_with_artist_album_bias(user_playlist, taste_profile, category_playlists, total_candidates=200):
    # --- Step 0: collect user artists/albums ---
    artist_set = {t.get("artist") for t in user_playlist if t.get("artist")}
    album_set = {t.get("album") for t in user_playlist if t.get("album")}

    candidates = []

    # --- Step 1: Sample from taste categories ---
    category_tracks = []
    for category, weight in taste_profile.items():
        playlists = category_playlists.get(category, [])
        if not playlists:
            continue

        tracks_pool = []
        for p in playlists:
            tracks_pool.extend(p.get("tracks", []))

        if not tracks_pool:
            continue

        num_to_sample = int(total_candidates * weight)
        sampled = random.sample(tracks_pool, min(len(tracks_pool), num_to_sample))
        category_tracks.extend(sampled)
        candidates.extend(sampled)

    # --- Step 2: Add small random sample from familiar artists/albums ---
    
    if artist_set or album_set:
        artist_album_candidates = list(
            db.tracks.find({
                "$or": [
                    {"artist_name": {"$in": list(artist_set)}},
                    {"album_name": {"$in": list(album_set)}}
                ]
            }).limit(100)  # small sample
        )
        candidates.extend(artist_album_candidates)
    
    # --- Step 3: Optional random tracks for diversity ---
    random_candidates = list(db.tracks.aggregate([{"$sample": {"size": 100}}]))
    candidates.extend(random_candidates)
    
    # --- Step 4: Deduplicate ---
    unique = {}
    for c in candidates:
        key = (c.get("artist_name", ""), c.get("track_name", ""))
        if key not in unique:
            unique[key] = c

    return list(unique.values()), category_tracks



# def take_other_playlists():
#     playlists = list(db.playlists.find({}).limit(1000))
#     return playlists

def take_other_playlists(sample_size=1000):
    pipeline = [
        {'$sample': {'size': sample_size}}, 
        {'$project': {                      
            '_id': 1,
            'tracks': 1
        }}
    ]
    playlists = list(db.playlists.aggregate(pipeline))
    return playlists



def find_best_track_match(artist_name: str, track_name: str, collection_name: str = 'tracks'):
  
    tracks_collection = db[collection_name]
    artist_cleaned = clean_text(artist_name)
    track_cleaned = clean_text(track_name)
    projection = {
        '_id': 0, 
        'track_name': 1,
        'artist_name': 1,
        'score': {'$meta': 'textScore'} # This calculates the relevance score
    }
    artist_name_exact = None
    if artist_name:
        # 1. Define the search query
        query = {
            '$text': {
                '$search': artist_cleaned
            }
        }

        
        best_match_artist_q = tracks_collection.find(query, projection).sort([
            ('score', {'$meta': 'textScore'})
        ]).limit(1000)
       
        
        
        artist_names = []
        
        for best in best_match_artist_q:
            # maybe a song name includes the name of the artist, and therefore we need to filter thme out.
            artist_name_ = best["artist_name"]
            artist_names.append(artist_name_)
        
        if not artist_names:
            query = {'artist_name': {'$regex': artist_cleaned, '$options': 'i'}}
            best_match_artist_q = list(tracks_collection.find(query).limit(100))
        
        for best in best_match_artist_q:
            # maybe a song name includes the name of the artist, and therefore we need to filter thme out.
            artist_name_ = best["artist_name"]
            artist_names.append(artist_name_)
            
        # maybe a song name includes the name of the artist, and therefore we need to filter thme out.
        best_match_artist = None
        best_score_artist = 0
        # artist_cleaned = f"{artist_name}".lower()
        for artist in artist_names:
        
            # combined = f"{artist}".lower()
            cleaned_artist_doc = clean_text(artist)
            score_artist = fuzz.token_sort_ratio(artist_cleaned, cleaned_artist_doc)
            if score_artist > best_score_artist:
                best_score_artist = score_artist
                best_match_artist = artist
            
        artist_name_exact = best_match_artist
        print("Best matched artist name:", artist_name_exact)
        if artist_name_exact is not None:
            query_all = {
                '$text': {'$search': track_cleaned},
                'artist_name': {'$regex': artist_name_exact, '$options': 'i'}
            }
        else:
            query_all = {
                '$text': {'$search': track_cleaned}
            }
    else:
        query_all = {
            '$text': {'$search': track_cleaned}
        }
    best_matches = tracks_collection.find(query_all, projection).sort([
        ('score', {'$meta': 'textScore'})
    ]).limit(1000)

    candidates = list(best_matches)

    best_match = None
    best_score = 0
    if artist_name_exact:
        user_input = f"{track_cleaned} {artist_name_exact}".lower()
    else:
        user_input = f"{track_cleaned} {artist_cleaned}".lower()
    for doc in candidates:
      
        # combined = f"{doc['track_name']} {doc['artist_name']}".lower()
        # cleaned = re.sub(r'[()\-]', '', combined)  
        # cleaned = re.sub(r'\s+', ' ', cleaned).strip() 
        cleaned = clean_text(doc['track_name'] + ' ' + doc['artist_name'])
        score_set = fuzz.token_set_ratio(user_input, cleaned)
        score_sort = fuzz.token_sort_ratio(user_input, cleaned)
        score = 0.5 * score_sort + 0.5 * score_set
        if score > best_score:
            best_score = score
            best_match = doc

    if best_match is None and artist_name_exact is not None:
        return {"artist_name": artist_name_exact, "track_name": track_name}
    elif artist_name_exact is None:
        return {"artist_name": artist_name, "track_name": track_name}
    return best_match

import re

def clean_text(text: str) -> str:
    # Lowercase
    text = text.lower()
    
    # Replace '&' with 'and' (common in artist/track names)
    text = text.replace('&', 'and')

    # Remove 'feat', 'featuring', etc. to unify versions
    text = re.sub(r'\b(feat|ft|featuring)\b', '', text)

    # Replace dots between letters (e.g., "H.U.M.B.L.E." -> "humble")
    text = re.sub(r'(?<=\w)\.(?=\w)', '', text)

    # Remove any remaining non-alphanumeric characters (except spaces)
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # Normalize multiple spaces → single space
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def find_best_track_match_title(track_name: str, collection_name: str = 'tracks'):
    cleaned_user_input = clean_text(track_name)
    tracks_collection = db[collection_name]
    projection = {
        "_id": 1,
        "artist_name": 1,
        "track_name": 1,
        "album_name": 1,
        "duration_ms": 1,
        "track_uri": 1,
        "search_terms": 1,
        'score': {'$meta': 'textScore'} # This calculates the relevance score
    }
    
    query_all = {
        '$text': {'$search': cleaned_user_input}
    }
    best_matches = tracks_collection.find(query_all, projection).sort([
        ('score', {'$meta': 'textScore'})
    ]).limit(1000)

    candidates = list(best_matches)
    # maybe an artist name includes the name of the song, and therefore we need to filter thme out.
    fitlered = []
    
    # user_input = f"{track_name}".lower()
    
    print(cleaned_user_input)
    for doc in candidates:
      
        cleaned = clean_text(doc['track_name'])
    
        
        score_set = fuzz.token_set_ratio(cleaned_user_input, cleaned)
        score_sort = fuzz.token_sort_ratio(cleaned_user_input, cleaned)
        score = 0.5 * score_sort + 0.5 * score_set
        fitlered.append((doc, score))

    filtered_sorted = sorted(fitlered, key=lambda x: x[1], reverse=True)
    return filtered_sorted

def find_similar_name_playlist(regex):
    results = db.playlists.find(
        {"name": regex},
        {"_id": 1, "tracks": 1}
    )
    return results


def suggest_track(artist_name, track_name):
    result = db.tracks.find_one({
        "$or": [
            { "artist_name": re.compile(artist_name, re.IGNORECASE) },
            { "track_name": re.compile(track_name, re.IGNORECASE) }
        ]
    })
    return result




def find_category_playlist(regex):
    results = db.playlists.find(
        {"name": regex},
        {"_id": 1, "tracks": 1}
    ).limit(200)
    return results

def find_similar_name_playlist_emded(ids):
    return list(db.playlists.find({"_id": {"$in": ids}}, {"_id": 1, "tracks": 1}))
    
# def find_tracks_by_ids(ids):
#     return list(db.tracks.find({"_id": {"$in": ids}}, {"track_name": 1,
#                                                        "album_name": 1, "artist_name": 1, "_id": 1,
#                                                        "search_terms": 1,
#                                                        "duration_ms": 1}))

def find_tracks_by_ids(ids):
    if not ids:
        return []

    pipeline = [
        {"$match": {"_id": {"$in": ids}}},
        {"$addFields": {"__order": {"$indexOfArray": [ids, "$_id"]}}},  # preserve order
        {"$sort": {"__order": 1}},  # sort according to original list
        {"$project": {
            "track_name": 1,
            "album_name": 1,
            "artist_name": 1,
            "_id": 1,
            "search_terms": 1,
            "duration_ms": 1
        }}
    ]

    return list(db.tracks.aggregate(pipeline))




if __name__ == "__main__":
    # artist = "Missy Elliott"
    # title = "Lose Control (feat. Ciara & Fat Man Scoop)"
    # track = song_exists(artist, title)
    # if track:
    #     # print(f"Found '{title}' by {artist} in database.")
    #     print(track)
    # else:
    #     print(f"'{title}' by {artist} not found.")
    
    # --- Example of finding the single result ---
    candidates = find_best_track_match_title("H.U.M.B.L.E")

    print(len(candidates))
    for best_track, _ in candidates:
        print(f"✅ Found immediate match: {best_track['track_name']} by {best_track['artist_name']}")
    else:
        print("❌ No confident match found.")
    
    # db.tracks.create_index(
    #     [("search_terms", "text")],  # PyMongo expects a list of (field, type) tuples
    #     name="search_terms_text_index"
    # )
    
    # from metaphone import doublemetaphone

    # print(doublemetaphone("burning spear"))
    # # ('BRTN', 'PR')
    # print(doublemetaphone("britney spears"))

  
    
   
