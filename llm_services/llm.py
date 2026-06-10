"""LLM prompt helpers used by the MusicCRS agent."""

from __future__ import annotations

import json
import os
from typing import Any

from ollama import Client

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "https://ollama.ux.uis.no")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.3:70b")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")

headers = {"Content-Type": "application/json"}
if OLLAMA_API_KEY:
    headers["Authorization"] = f"Bearer {OLLAMA_API_KEY}"

client = Client(host=OLLAMA_HOST, headers=headers)


def _generate(prompt: str, *, temperature: float = 0.0, max_tokens: int = 150) -> str:
    response = client.generate(
        model=OLLAMA_MODEL,
        prompt=prompt,
        options={"temperature": temperature, "max_tokens": max_tokens},
    )
    return response.get("response", "").strip()


def _parse_json(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def r5(user_input: str) -> dict:
    intents = [
        {"name": "add_song", "desc": "Add a song to the playlist.", "expected_params": "title, artist"},
        {"name": "add_by_title", "desc": "Add a song only by title.", "expected_params": "title"},
        {"name": "remove_song", "desc": "Remove a song from the playlist.", "expected_params": "title, artist"},
        {"name": "clear_playlist", "desc": "Clear all songs.", "expected_params": "{}"},
        {"name": "view_playlist", "desc": "Show all songs in the current playlist.", "expected_params": "{}"},
        {"name": "find_similar_song", "desc": "Find a similar song.", "expected_params": "title, artist"},
        {"name": "farewell", "desc": "Use when the user says goodbye.", "expected_params": "{}"},
        {"name": "unknown", "desc": "Use if no intent matches.", "expected_params": "{}"},
    ]
    intent_list = "\n".join(
        f"- {item['name']}: {item['desc']} - expected params: {item['expected_params']}"
        for item in intents
    )
    prompt = f"""
You are a precise music assistant.

Correct only misspellings. Preserve remix/version details exactly.

Supported intents:
{intent_list}

User message:
"{user_input}"

Return only valid JSON:
{{"intent": "<one_intent>", "params": {{}}}}
"""
    raw = _generate(prompt, temperature=0.0, max_tokens=150)
    return _parse_json(raw, {"intent": "unknown", "params": {}, "raw": raw})


def resolve_user_command_with_context(user_input: str, history: list[dict] | None = None) -> str:
    history = history or []
    chat_context = ""
    for turn in history[-3:]:
        if turn.get("user"):
            chat_context += f"User (past): {turn['user'].strip()}\n"
        if turn.get("assistant"):
            chat_context += f"Assistant (past): {turn['assistant'].strip()}\n"
    chat_context = chat_context or "(no previous messages)"

    prompt = f"""
You clarify user intentions for a music assistant.
Return one short command only, such as:
add song 'Title' by Artist
add 'Title'
find similar song to 'Title' by Artist
remove song 'Title' by Artist
view playlist
clear playlist
recommend a few songs
generate playlist
farewell
sorry, i am not able to understand this music command

Chat so far:
{chat_context}
User (now): {user_input}
"""
    return _generate(prompt, temperature=0.0, max_tokens=50)


def r5_selection(user_input: str, recommendations: list[dict]) -> dict:
    rec_text = "\n".join(
        f"{idx + 1}. {song.get('title')} by {song.get('artist')}"
        for idx, song in enumerate(recommendations)
        if song.get("title") and song.get("artist")
    ) or "No recommended songs available."

    prompt = f"""
Given this numbered recommendation list:
{rec_text}

Interpret the user's selection:
"{user_input}"

Return only valid JSON:
{{
  "intent": "add_song_selection",
  "params": {{
    "indices": [1],
    "selection": "all|some|none|not_found",
    "criteria": "short explanation"
  }}
}}
"""
    raw = _generate(prompt, temperature=0.0, max_tokens=250)
    return _parse_json(
        raw,
        {
            "intent": "add_song_selection",
            "params": {"indices": [], "selection": "unknown", "criteria": raw},
        },
    )


def generate_playlist_name_llm(user_query: str, selected_tracks: list[dict]) -> str:
    track_list = "\n".join(
        f"- {track.get('track_name', track.get('title', ''))} by {track.get('artist_name', track.get('artist', ''))}"
        for track in selected_tracks[:15]
    ) or "No songs available."
    prompt = f"""
Generate a short playlist name, 2 to 5 words, no quotes.

User request: {user_query}
Selected songs:
{track_list}
"""
    return _generate(prompt, temperature=0.7, max_tokens=20) or "My New Playlist"


def extract_artist_name(user_query: str) -> str:
    prompt = f"""
Extract only the artist or band name from this request. Return plain text only.

User: {user_query}
Artist:
"""
    artist = _generate(prompt, temperature=0.0, max_tokens=20)
    return artist.title() if artist else ""


def generate_song_insight_short(lyrics: str) -> str:
    prompt = f"""
Analyze these lyrics and write one concise sentence describing the main emotion, mood, or theme.
Maximum 15 words.

Lyrics:
{lyrics}
"""
    return _generate(prompt, temperature=0.6, max_tokens=25)


def evaluate_song_taste(song_names: list[str], new_song_lyrics: str) -> str:
    prompt = f"""
The user's favorite songs are:
{', '.join(song_names)}

Given these lyrics, say in 1-2 short sentences whether the new song fits their taste and why:
{new_song_lyrics}
"""
    return _generate(prompt, temperature=0.6, max_tokens=60)


def explain_taste_fit(song_name_artist, new_track, new_artist, similarities) -> str:
    pairs = "\n".join(
        f"- {song} by {artist}: similarity {score:.2f}"
        for (song, artist), score in zip(song_name_artist, similarities)
    )
    prompt = f"""
Interpret whether the new song fits the user's taste.

Existing songs and similarity scores:
{pairs}

New song: "{new_track}" by {new_artist}

Give a short natural-language explanation in 1-2 sentences.
"""
    return _generate(prompt, temperature=0.5, max_tokens=100)


def recommend_songs_with_context(user_input: str, current_playlist: list[dict] | None = None) -> list[dict]:
    current_playlist = current_playlist or []
    playlist_summary = "\n".join(
        f"- {song.get('title', '').strip()} by {song.get('artist', '').strip()}"
        for song in current_playlist
        if song.get("title") and song.get("artist")
    ) or "(no current playlist provided)"
    prompt = f"""
Recommend real songs based on the user's request and current playlist.
Return only a JSON array like:
[{{"title": "Song Title", "artist": "Artist Name"}}]

User message:
{user_input}

Current playlist:
{playlist_summary}
"""
    raw = _generate(prompt, temperature=0.8, max_tokens=900)
    parsed = _parse_json(raw, [])
    if isinstance(parsed, list):
        return parsed
    return []


def determine_recommendation_count(user_input: str) -> str:
    prompt = f"""
Does the user want a single recommendation, multiple recommendations, or is it unknown?
Return exactly one word: single, multiple, unknown.

User: "{user_input}"
"""
    answer = _generate(prompt, temperature=0.0, max_tokens=10).lower()
    return answer if answer in {"single", "multiple", "unknown"} else "unknown"


def extract_playlist_keywords(user_input: str) -> str:
    prompt = f"""
Extract 2-6 lowercase keywords describing the playlist mood, activity, or genre.
Return only the keywords.

User: {user_input}
"""
    keywords = _generate(prompt, temperature=0.0, max_tokens=30).lower()
    return " ".join(keywords.replace(",", "").replace(".", "").split())


def regenerate_playlist(user_input: str, previous_playlist: list[dict] | None = None) -> list[dict]:
    previous_playlist = previous_playlist or []
    previous = "\n".join(
        f"- {song.get('title')} by {song.get('artist')}"
        for song in previous_playlist
        if song.get("title") and song.get("artist")
    ) or "(none provided)"
    prompt = f"""
Generate a new real-song playlist based on the user's correction.
Return only a JSON array like:
[{{"title": "Song Title", "artist": "Artist Name"}}]

User command:
{user_input}

Previous playlist:
{previous}
"""
    raw = _generate(prompt, temperature=0.7, max_tokens=2000)
    parsed = _parse_json(raw, [])
    if isinstance(parsed, list):
        return parsed
    return []
