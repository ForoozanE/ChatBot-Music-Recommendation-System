from transformers import AutoTokenizer, pipeline
from optimum.onnxruntime import ORTModelForSequenceClassification
import requests
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_services import llm

model_name_or_path = "onnx-community/bart-large-mnli-ONNX" 
device = "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
model = ORTModelForSequenceClassification.from_pretrained(model_name_or_path)
model.to(device)

# Prepare zero‑shot pipeline
classifier = pipeline(
    "zero-shot-classification",
    model=model,
    tokenizer=tokenizer,
    device=-1
) # type: ignore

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


def analyse(track_name, artist_name, use_llm=False):
    theme_keywords = [
        "love", "romance", "heartbreak", "friendship", "freedom", 
        "empowerment", "party", "celebration", "rebellion", 
        "loneliness", "self-reflection", "nostalgia", "hope", "loss"
    ]
    mood_keywords = [
        "happy", "joyful", "sad", "melancholic", "energetic", 
        "excited", "nostalgic", "angry", "calm", "relaxed", 
        "tense", "romantic", "hopeful", "playful"
    ]
    energy_keywords = [
        "low", "soft", "gentle", 
        "medium", "moderate", "steady", 
        "high", "intense", "energetic", "powerful", "dynamic"
    ]

    lyrics = get_lyrics_from_local_api(track_name, artist_name)
    
    if lyrics:
        if use_llm:
            response = llm.generate_song_insight_short(lyrics)
            return response
        else:
            theme_res  = classifier(lyrics[:500], candidate_labels=theme_keywords)
            mood_res   = classifier(lyrics[:500], candidate_labels=mood_keywords)
            energy_res = classifier(lyrics[:500], candidate_labels=energy_keywords)

            # Get top label each
            theme_label  = theme_res["labels"][0]
            mood_label   = mood_res["labels"][0]
            energy_label = energy_res["labels"][0]
            response = f"This song expresses {mood_label} {theme_label} with a {energy_label} intensity."
            return response
    else:
        return "Not found lyrics"
