import re

def generate_search_variations(track_name: str, artist_name: str) -> list:
    """
    Generates a list of simplified search terms for a track and artist.

    :param track_name: The original track name (e.g., "Creepin' (with The Wee.knd & 21 Savage)")
    :param artist_name: The original artist name (e.g., "Metro Boomin")
    :return: A list of unique, simplified strings.
    """
    variations = set()
    
     

    # --- 1. Track Name Variations ---

    # Base Clean: Remove text in parentheses/brackets (e.g., '(with The Wee.knd & 21 Savage)')
    base_name = re.sub(r'\(.*?\)|\[.*?\]', '', track_name).strip()
    
    # Simple Clean: Remove non-alphanumeric characters, convert to lowercase
    # This addresses "Creepin'" -> "creepin"
    simple_clean = re.sub(r'[^a-zA-Z0-9\s]', '', track_name).lower()
    
    # Combined Clean: Base name, stripped of special chars and lowercased
    combined_clean = re.sub(r'[^a-zA-Z0-9\s]', '', base_name).lower()

    # Add variations
    variations.add(base_name.lower())
    variations.add(simple_clean)
    variations.add(combined_clean)
    
    # --- 2. Artist Name Variations ---

    # Base Artist: Lowercase and strip special characters (e.g., "The Wee.knd" -> "the weeknd")
    clean_artist = re.sub(r'[^a-zA-Z0-9\s]', '', artist_name).lower().strip()
    variations.add(clean_artist)

    # Simplified Artist: Remove common articles/connectors (e.g., "The Weeknd" -> "Weeknd")
    noise_words = ['the', 'a', 'an']
    simplified_artist_parts = [
        word for word in clean_artist.split() if word not in noise_words
    ]
    simplified_artist = ' '.join(simplified_artist_parts)
    variations.add(simplified_artist)
   

    # Add common dot-less and punctuation-less variations for common artists
    # Example: "The Wee.knd" -> "the weeknd" (already done), "weeknd" (already done)
    
    # Final cleanup: Remove empty strings and return unique list
    return list(filter(None, variations))

from pymongo import MongoClient
from pymongo.operations import UpdateOne
import os

# Configuration

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")
COLLECTION_NAME = "tracks"
BATCH_SIZE = 1000 # Adjust based on your server's capacity
TEST_LIMIT = 1000

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

bulk_operations = []
count = 0

# print(f"🚀 Starting test run to process the first {TEST_LIMIT} tracks...")

# --- MODIFIED LINE: Adding .limit(TEST_LIMIT) ---
# Retrieve only the necessary fields and limit the count
cursor = collection.find({}, {'track_name': 1, 'artist_name': 1})

for doc in cursor:
    track_name = doc.get('track_name', '')
    artist_name = doc.get('artist_name', '')
    
    # NOTE: The generate_search_variations function (from the previous response) 
    # must be defined here or imported.
    search_terms = generate_search_variations(track_name, artist_name)
    
    # Create the update operation
    update_op = UpdateOne(
        {'_id': doc['_id']},
        {'$set': {'search_terms': search_terms}}
    )
    
    bulk_operations.append(update_op)
    count += 1

    # Execute batch update when BATCH_SIZE is reached (will happen exactly once if BATCH_SIZE=500)
    if len(bulk_operations) >= BATCH_SIZE:
        result = collection.bulk_write(bulk_operations, ordered=False)
        print(f"✅ Committed a batch of {len(bulk_operations)} updates.")
        print(f"   Modified count: {result.modified_count}")
        bulk_operations = [] # Reset batch

# Commit any remaining operations (If TEST_LIMIT wasn't exactly divisible by BATCH_SIZE)
if bulk_operations:
    result = collection.bulk_write(bulk_operations, ordered=False)
    print(f"✅ Committed final batch of {len(bulk_operations)} updates.")
    print(f"   Modified count: {result.modified_count}")

print(f"--- Finished Test Run. Total documents attempted: {count} ---")
