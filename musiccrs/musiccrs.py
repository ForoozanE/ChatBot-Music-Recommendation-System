"""MusicCRS conversational agent."""

import ollama
from dialoguekit.core.annotated_utterance import AnnotatedUtterance
from dialoguekit.core.dialogue_act import DialogueAct
from dialoguekit.core.intent import Intent
from dialoguekit.core.slot_value_annotation import SlotValueAnnotation
from dialoguekit.core.utterance import Utterance
from dialoguekit.participant.agent import Agent
from dialoguekit.participant.participant import DialogueParticipant
from dialoguekit.platforms import FlaskSocketPlatform
import re
import sys, os
import random
import requests
from collections import Counter
import math
import numpy as np
import re
from rapidfuzz import fuzz
from collections import defaultdict
       

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database import check_exist
from external_apis import audio_feat
from music_search import search
from news_search import searching
from lyrics_analysis import analyser, match_analyser
from llm_services import llm #, trans_sim

# Config
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "https://ollama.ux.uis.no")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.3:70b")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")

# Intents
_INTENT_OPTIONS = Intent("OPTIONS")
_INTENT_GREETING = Intent("GREETING")
_INTENT_INFO = Intent("INFO")
_INTENT_HELP = Intent("HELP")
_INTENT_ADD = Intent("ADD_TRACK")
_INTENT_REMOVE = Intent("REMOVE_TRACK")
_INTENT_VIEW = Intent("VIEW_PLAYLIST")
_INTENT_VIEW_NAME = Intent("VIEW_PLAYLIST_NAME")
_INTENT_SUGGESTION = Intent("SUGGESTION")
_INTENT_CLEAR = Intent("CLEAR_PLAYLIST")
_INTENT_CREATE_PLAYLIST = Intent("CREATE_PLAYLIST")
_INTENT_SWITCH_PLAYLIST = Intent("SWITCH_PLAYLIST")
_INTENT_DELETE_PLAYLIST = Intent("DELETE_PLAYLIST")
_INTENT_LIST_PLAYLISTS = Intent("LIST_PLAYLISTS")
_INTENT_QUERY_TRACK = Intent("QUERY_TRACK")
_INTENT_QUERY_ARTIST = Intent("QUERY_ARTIST")
_INTENT_PLAYLIST_STATS = Intent("PLAYLIST_STATS")
_INTENT_ALBUM_QUERY = Intent("ALBUM_QUERY")
_INTENT_GENERATION = Intent("GENERATION")
_INTENT_RECOMMEND = Intent("RECOMMEND")
_INTENT_FIND_BY_LYRICS = Intent("FIND_BY_LYRICS")
_INTENT_NOT_UNDERSTAND = Intent("NOT_UNDERSTAND")
_INTENT_FIND = Intent("FIND")
_INTENT_NEWS = Intent("NEWS")
_INTENT_CLEAR_PENDING = Intent("CLEAR_PENDING")


class MusicCRS(Agent):
    def __init__(self, use_llm: bool = True):
        """Initialize MusicCRS agent."""
        super().__init__(id="MusicCRS")

        if use_llm:
            headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else None
            self._llm = ollama.Client(
                host=OLLAMA_HOST,
                headers=headers,
            )
        else:
            self._llm = None

        self._playlists = {"default": []}
        self._current_playlist = "default"
        self._pending_choices = None
        self._chat_history = []

    # Playlist Logic
    def add_song(self, artist: str, title: str):
        if artist and title:
            track = check_exist.song_exists(artist, title)
            if track:
                song_entry = {
                    "artist": track["artist_name"],
                    "title": track["track_name"],
                    "album": track.get("album_name", ""),
                    "duration_ms": track.get("duration_ms", 0),
                    "track_uri": track.get("_id") or track.get("track_uri", ""),
                    "search_terms": track.get("search_terms", "") 
                }
                if song_entry in self._playlists[self._current_playlist]:
                    resp = f"'{title}' by {artist} is already in playlist '{self._current_playlist}'."
                    return resp, [
                        DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                         SlotValueAnnotation("message", resp)
                                        ],
                        )
            ]

                self._playlists[self._current_playlist].append(song_entry)
                resp = f"Added '{song_entry['title']}' by {song_entry['artist']} to playlist '{self._current_playlist}'."
                return resp, [
                    DialogueAct(
                        intent=_INTENT_ADD,
                        annotations=[
                            SlotValueAnnotation("playlist", self._current_playlist),
                            SlotValueAnnotation("message", resp),
                            SlotValueAnnotation("artist", song_entry["artist"]),
                            SlotValueAnnotation("title", song_entry["title"]),
                        ],
                    )
                ]
            else:
                resp = f"'{title}' by {artist} was not found in the database."
                return resp, [
                DialogueAct(
                    intent=_INTENT_ADD,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                 SlotValueAnnotation("message", resp)],
                )
            ]

        if title and not artist:
            matches = check_exist.find_by_title(title, limit=1000)
            if not matches:
                self._pending_choices = None
                resp = f"No matches found for '{title}'."
                return resp, [
                DialogueAct(
                    intent=_INTENT_ADD,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                 SlotValueAnnotation("message", resp)],
                )
            ]
            candidates = []
            playlist = self._playlists[self._current_playlist]
            for doc in matches:
                # keep whatever useful info is present
                doc["similarity_score"] = self.compute_similarity(doc, playlist)
                track_uri = doc.get("_id") or doc.get("track_uri")
                doc["count"] = check_exist.get_track_playlist_count(track_uri)
            matches.sort(key=lambda x: (x["count"], x["similarity_score"]), reverse=True)
            
            for doc in matches:
                candidates.append({
                        "artist": doc.get("artist_name", "Unknown"),
                        "title": doc.get("track_name", "Unknown"),
                        "album": doc.get("album_name", ""),
                        "duration_ms": doc.get("duration_ms", 0),
                        "track_uri": doc.get("_id") or doc.get("track_uri", ""),
                        "search_terms": doc.get("search_terms", "")
                    })
            self._pending_choices = candidates
            display_count = min(len(candidates), 10)
            display_songs = []
            for s in candidates[:display_count]:
                display_songs.append((s["title"], s["artist"]))
                
            msg = f"Found {len(candidates)} match(es) for '{title}':\n<ol>\n"
            for i, c in enumerate(candidates[:display_count], start=1):
                msg += f"<li>{c['title']} by {c['artist']}</li>\n"
            msg += "</ol>\n"
            msg += "Type `/choose N` to add the corresponding track (e.g. `/choose 1`)."
            return msg, [
                DialogueAct(
                    intent=_INTENT_ADD,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                        SlotValueAnnotation("number of candidates", len(candidates)),
                        SlotValueAnnotation(f"top {display_count} found songs", display_songs),
                        SlotValueAnnotation("message", "Type `/choose N` to add the corresponding track (e.g. `/choose 1`).")],
                )
            ]
        
        resp = "Please provide a song title (either `/add Artist : Title` or `/add Title`)."
        return resp, [
                DialogueAct(
                    intent=_INTENT_ADD,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                 SlotValueAnnotation("message", resp)],
                )
            ]
    
    
    def choose_song(self, cmd: str):
        parts = cmd.split()
        if len(parts) < 2:
            response = "Please provide the number of the choice, e.g. `/choose 1`."
            return response, [
                DialogueAct(
                    intent=_INTENT_ADD,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                 SlotValueAnnotation("message", response)],
                )
            ]
        else:
            try:
                idx = int(parts[1]) - 1
            except ValueError:
                response = "Invalid choice number. Use `/choose 1` for the first suggestion."
                idx = None
                return response, [
                        DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                         SlotValueAnnotation("message", response)],
                        )
                    ]

            if idx is not None:
                if not self._pending_choices:
                    response = "No pending song choices. Try `/add <title>` first."
                elif idx < 0 or idx >= len(self._pending_choices):
                    response = f"Invalid choice. Please select a number between 1 and {len(self._pending_choices)}."
                else:
                    choice = self._pending_choices[idx]
                    if choice in self._playlists[self._current_playlist]:
                        response = f"'{choice['title']}' by {choice['artist']} is already in playlist '{self._current_playlist}'."
                        self._pending_choices = None
                        
                        return response, [
                                DialogueAct(
                                    intent=_INTENT_ADD,
                                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                                 SlotValueAnnotation("message", response)],
                                )
                            ]
                    self._playlists[self._current_playlist].append(choice)
                    self._pending_choices = None
                    response = f"Added '{choice['title']}' by {choice['artist']} to playlist '{self._current_playlist}'."
                    dialogue_acts = [
                        DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[
                                SlotValueAnnotation("playlist", self._current_playlist),
                                SlotValueAnnotation("artist", choice["artist"]),
                                SlotValueAnnotation("title", choice["title"]),
                                SlotValueAnnotation("message", response)
                            ],
                        )
                    ]
                    return response, dialogue_acts
        response = "No pending song choices. Try `/add <title>` first."
        return response, [
                DialogueAct(
                    intent=_INTENT_ADD,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                 SlotValueAnnotation("message", response)],
                )
            ]
    
    
    def remove_song(self, artist: str, title: str):
        playlist = self._playlists[self._current_playlist]
        track = None
        for song in playlist:
            
            if song["artist"].lower() == artist.lower() and song["title"].lower() == title.lower():
                track = song
                break
        if track:
            playlist.remove(track)
            response = f"Removed '{title}' by {artist} from playlist '{self._current_playlist}'."
            return response, [
                DialogueAct(
                    intent=_INTENT_REMOVE,
                    annotations=[
                        SlotValueAnnotation("playlist", self._current_playlist),
                        SlotValueAnnotation("artist", artist),
                        SlotValueAnnotation("title", title),
                        SlotValueAnnotation("message", response)
                    ],
                )
            ]
        else:
            response = f"'{title}' by {artist} is not in playlist '{self._current_playlist}'."
            return response, [
                DialogueAct(
                    intent=_INTENT_REMOVE,
                    annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                SlotValueAnnotation("message", response)],
                )
            ]
        
    
    def view_playlist(self):
        playlist = self._playlists[self._current_playlist]
        if playlist:
            seconds_length = len(playlist) * 150
            hours_length = round((seconds_length / 3600), 2)
            playlist_items = [f"'{song['title']}' by {song['artist']}" for song in playlist[:15]]
            playlist_str = "<ol>\n" + "\n".join([f"<li>{item}</li>" for item in playlist_items]) + "\n</ol>"
            return (
                f"Playlist '{self._current_playlist}' (num_tracks: {len(playlist)} duration: {hours_length} hour(s)):\n{playlist_str}",
                [
                    DialogueAct(
                        intent=_INTENT_VIEW,
                        annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                    SlotValueAnnotation("message", f"number of tracks: {len(playlist)}, number of shown tracks: {len(playlist_items)}")]
                        + [SlotValueAnnotation("track", f"{song['artist']}:{song['title']}") for song in playlist],
                    )
                ]
            )
        else:
            response = f"Playlist '{self._current_playlist}' is empty."
            return (
                response,
                [
                    DialogueAct(
                        intent=_INTENT_VIEW,
                        annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                     SlotValueAnnotation("message", response)]
                    )
                ]
            )

    def clear_playlist(self):
        self._playlists[self._current_playlist].clear()
        response = f"Cleared playlist '{self._current_playlist}'."
        return response, [
            DialogueAct(intent=_INTENT_CLEAR, annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                                           SlotValueAnnotation("message", response)])
        ]

    def create_playlist(self, name: str):
        if not name:
            response = "Please provide a playlist name."
            return response, [
                    DialogueAct(
                        intent=_INTENT_CREATE_PLAYLIST,
                        annotations=[SlotValueAnnotation("message", response)]
                    )
                ]
        if name in self._playlists:
            response = f"Playlist '{name}' already exists."
            return response, [
                    DialogueAct(
                        intent=_INTENT_CREATE_PLAYLIST,
                        annotations=[SlotValueAnnotation("playlist", name),
                                     SlotValueAnnotation("message", response)]
                    )
                ]
        self._playlists[name] = []
        self._current_playlist = name
        response = f"Created and switched to playlist '{name}'."
        return response, [
            DialogueAct(intent=_INTENT_CREATE_PLAYLIST, annotations=[SlotValueAnnotation("playlist", name),
                                                                     SlotValueAnnotation("message", response)])
        ]

    def switch_playlist(self, name: str):
        if name not in self._playlists:
            response = f"Playlist '{name}' does not exist."
            return response, [
                    DialogueAct(
                        intent=_INTENT_SWITCH_PLAYLIST,
                        annotations=[SlotValueAnnotation("message", response)]
                    )
                ]
        self._current_playlist = name
        response = f"Switched to playlist '{name}'."
        return response, [
            DialogueAct(intent=_INTENT_SWITCH_PLAYLIST, annotations=[SlotValueAnnotation("playlist", name),
                                                                     SlotValueAnnotation("message", response)])
        ]

        
    def delete_playlist(self, name: str):
        if name not in self._playlists:
            response = f"Playlist '{name}' does not exist."
            return response, [
            DialogueAct(
                intent=_INTENT_DELETE_PLAYLIST,
                annotations=[SlotValueAnnotation("message", response)]
            )
        ]
        if name == "default":
            response = "Cannot delete the default playlist."
            return response, [
            DialogueAct(
                intent=_INTENT_DELETE_PLAYLIST,
                annotations=[SlotValueAnnotation("playlist", name),
                             SlotValueAnnotation("message", response)]
            )
        ]

        # Delete the playlist
        del self._playlists[name]
        msg = f"Deleted playlist '{name}'.\n"
        dialogue_acts = [
            DialogueAct(
                intent=_INTENT_DELETE_PLAYLIST,
                annotations=[SlotValueAnnotation("playlist", name), 
                             SlotValueAnnotation("message", msg)]
            )
        ]

        # If we deleted the current playlist, switch to default
        
        if self._current_playlist == name:
            self._current_playlist = "default"
            dialogue_acts.append(
                DialogueAct(
                    intent=_INTENT_SWITCH_PLAYLIST,
                    annotations=[SlotValueAnnotation("playlist", "default"),
                                 SlotValueAnnotation("message", "Switched to default playlist")]
                )
            )
        
        return msg, dialogue_acts


    def list_playlists(self):
        names = sorted(self._playlists.keys())
        html = "<ul>\n" + "\n".join([f"<li>{n}</li>" for n in names]) + "\n</ul>"
        response = f"Playlists (current: '{self._current_playlist}'):\n{html}"
        return response, [
            DialogueAct(
                intent=_INTENT_LIST_PLAYLISTS,
                annotations=[SlotValueAnnotation("playlist", n) for n in names]
            )
        ]
        
    
    def most_freq_artist_in_album(self, album_name: str):
        result = check_exist.most_frequent_artist_in_album(album_name)
        if result:
            artist, count = result[0]["_id"], result[0]["count"]
            dialogue_acts = [
                DialogueAct(
                    intent=_INTENT_ALBUM_QUERY,
                    annotations=[SlotValueAnnotation("album", album_name)]
                )
            ]
            return f"The artist appearing most often in compilation album '{album_name}' is {artist} ({count} tracks).", dialogue_acts
        else:
            return f"'{album_name}' doesn’t appear to be a compilation album or has no tracks.",  [
                DialogueAct(
                    intent=_INTENT_ALBUM_QUERY,
                    annotations=[SlotValueAnnotation("album", album_name)]
                )
            ]


    # R3.3: Query Functions

    def query_track_album(self, artist: str, title: str):
        track = check_exist.song_exists(artist, title)
        if not track:
            return f"Track '{title}' by {artist} not found in database.", [
                    DialogueAct(
                        intent=_INTENT_QUERY_TRACK,
                        annotations=[]
                    )
                ]
        
        album = track.get("album_name", "Unknown Album")
        return f"'{title}' by {artist} is from the album '{album}'.", [
            DialogueAct(
                intent=_INTENT_QUERY_TRACK,
                annotations=[
                    SlotValueAnnotation("artist", artist),
                    SlotValueAnnotation("title", title),
                    SlotValueAnnotation("album", album),
                    SlotValueAnnotation("query_type", "album")
                ]
            )
        ]

    def query_track_playlists(self, artist: str, title: str):
        track = check_exist.song_exists(artist, title)
        if not track:
            return f"Track '{title}' by {artist} not found in database.", [
                    DialogueAct(
                        intent=_INTENT_QUERY_TRACK,
                        annotations=[]
                    )
                ]
        
        track_uri = track.get("_id") or track.get("track_uri")
        count = check_exist.get_track_playlist_count(track_uri)
        
        return f"'{title}' by {artist} appears in {count} playlists.", [
            DialogueAct(
                intent=_INTENT_QUERY_TRACK,
                annotations=[
                    SlotValueAnnotation("artist", artist),
                    SlotValueAnnotation("title", title),
                    SlotValueAnnotation("playlist_count", str(count)),
                    SlotValueAnnotation("query_type", "playlists")
                ]
            )
        ]

    def query_track_artist(self, title: str, limit: int):
        """R3.3 Track Q3: Who is the artist of [track]?"""

        tracks = check_exist.who_sings(title, limit=limit)

        if not tracks:
            return f"Track '{title}' not found in database.", [
                    DialogueAct(
                        intent=_INTENT_QUERY_TRACK,
                        annotations=[]
                    )
                ]

        track_items = [f"{t.get('track_name', 'Unknown Track')} — {t.get('artist_name', 'Unknown Artist')}" for t in tracks]

        html = "<ul>\n" + "\n".join([f"<li>{item}</li>" for item in track_items]) + "\n</ul>"

        track_list = [
            {
                "title": t.get("track_name", title),
                "artist": t.get("artist_name", "Unknown Artist")
            }
            for t in tracks
        ]

        dialogue_acts = [
            DialogueAct(
                intent=_INTENT_QUERY_TRACK,
                annotations=[
                    SlotValueAnnotation("title", title),
                    SlotValueAnnotation("tracks", track_list),
                    SlotValueAnnotation("query_type", "artist")
                ]
            )
        ]

        return html, dialogue_acts


    def query_artist_albums(self, artist: str):
        """R3.3 Artist Q1: What albums by [artist] are available?"""
        albums = check_exist.get_artist_albums(artist)
        
        if not albums:
            return f"No albums found for {artist}.", [
                    DialogueAct(
                        intent=_INTENT_QUERY_ARTIST,
                        annotations=[]
                    )
                ]
        
        # Limit to first 20 albums for display
        display_albums = albums[:20]
        albums_html = "<ol>\n" + "\n".join([f"<li>{album}</li>" for album in display_albums]) + "\n</ol>"
        
        more_text = f"\n(Showing {len(display_albums)} of {len(albums)} albums)" if len(albums) > 20 else ""
        
        return f"{artist} has {len(albums)} album(s) available:\n{albums_html}{more_text}", [
            DialogueAct(
                intent=_INTENT_QUERY_ARTIST,
                annotations=[
                    SlotValueAnnotation("artist", artist),
                    SlotValueAnnotation("album_count", str(len(albums))),
                    SlotValueAnnotation("query_type", "albums")
                ]
            )
        ]


    def query_artist_track_count(self, artist: str):
        """R3.3 Artist Q3 (BONUS): How many tracks by [artist]?"""
        count = check_exist.get_artist_track_count(artist)
        
        if count == 0:
            return f"No tracks found for {artist}.", [
                    DialogueAct(
                        intent=_INTENT_QUERY_ARTIST,
                        annotations=[]
                    )
                ]
        
        return f"{artist} has {count} tracks in the database.", [
            DialogueAct(
                intent=_INTENT_QUERY_ARTIST,
                annotations=[
                    SlotValueAnnotation("artist", artist),
                    SlotValueAnnotation("track_count", str(count)),
                    SlotValueAnnotation("query_type", "track_count")
                ]
            )
        ]

    def query_track_duration(self, artist: str, title: str):
        """R3.3 Track Q4 (BONUS): How long is [track]?"""
        track = check_exist.song_exists(artist, title)
        if not track:
            return f"Track '{title}' by {artist} not found in database.", [
                    DialogueAct(
                        intent=_INTENT_QUERY_TRACK,
                        annotations=[]
                    )
                ]
        
        duration_ms = track.get("duration_ms", 0)
        minutes = duration_ms // 60000
        seconds = (duration_ms % 60000) // 1000
        
        return f"'{title}' by {artist} is {minutes}:{seconds:02d} long.", [
            DialogueAct(
                intent=_INTENT_QUERY_TRACK,
                annotations=[
                    SlotValueAnnotation("artist", artist),
                    SlotValueAnnotation("title", title),
                    SlotValueAnnotation("duration", f"{minutes}:{seconds:02d}"),
                    SlotValueAnnotation("query_type", "duration")
                ]
            )
        ]

    def query_artist_in_playlist(self, artist: str):
        """R3.3 Artist Q4: How many [artist] songs are in current playlist?"""
        playlist = self._playlists[self._current_playlist]
        
        # Find all tracks by this artist in current playlist
        artist_tracks = [song for song in playlist if song['artist'] == artist]
        count = len(artist_tracks)
        
        if count == 0:
            return f"No {artist} tracks in '{self._current_playlist}'.", [
                DialogueAct(
                    intent=_INTENT_QUERY_ARTIST,
                    annotations=[
                        SlotValueAnnotation("artist", artist),
                        SlotValueAnnotation("track_count", "0"),
                        SlotValueAnnotation("playlist", self._current_playlist),
                        SlotValueAnnotation("query_type", "in_playlist")
                    ]
                )
            ]
        
        # Build track list
        track_list = "<ul>\n" + "\n".join([f"<li>{song['title']}</li>" for song in artist_tracks]) + "\n</ul>"
        
        return f"{artist} has {count} track(s) in '{self._current_playlist}':\n{track_list}", [
            DialogueAct(
                intent=_INTENT_QUERY_ARTIST,
                annotations=[
                    SlotValueAnnotation("artist", artist),
                    SlotValueAnnotation("track_count", str(count)),
                    SlotValueAnnotation("playlist", self._current_playlist),
                    SlotValueAnnotation("query_type", "in_playlist")
                ]
            )
        ]

    # R3.5: Playlist Statistics

    def get_playlist_stats(self):
        """R3.5: Get statistics for current playlist"""
        playlist = self._playlists[self._current_playlist]
        
        if not playlist:
            return f"Playlist '{self._current_playlist}' is empty. Add some songs first!", [
                    DialogueAct(
                        intent=_INTENT_PLAYLIST_STATS,
                        annotations=[]
                    )
                ]
        
        # Calculate basic statistics
        total_tracks = len(playlist)
        total_duration_ms = sum(song.get("duration_ms", 0) for song in playlist)
        
        # Convert duration to readable format
        total_seconds = total_duration_ms // 1000
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        
        # Format duration
        if hours > 0:
            duration_str = f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            duration_str = f"{minutes}m {seconds}s"
        else:
            duration_str = f"{seconds}s"
        
        # Count artists and find top artist
        artist_count = {}
        for song in playlist:
            artist = song["artist"]
            artist_count[artist] = artist_count.get(artist, 0) + 1
        
        unique_artists = len(artist_count)
        top_artist = max(artist_count, key=artist_count.get) if artist_count else "N/A"
        top_artist_count = artist_count.get(top_artist, 0)
        top_artist_percent = int((top_artist_count / total_tracks) * 100)
        
        # Count unique albums
        unique_albums = len(set(song.get("album", "") for song in playlist if song.get("album")))
        
        # Calculate average track duration
        avg_duration_ms = total_duration_ms // total_tracks if total_tracks > 0 else 0
        avg_minutes = (avg_duration_ms // 60000)
        avg_seconds = ((avg_duration_ms % 60000) // 1000)
        
        # Format response
        stats = f"""<strong> Playlist Statistics: '{self._current_playlist}'</strong><br><br><strong>Overview:</strong><br>• Total Tracks: {total_tracks}<br>• Total Duration: {duration_str}<br>• Average Track Length: {avg_minutes}m {avg_seconds}s<br>• Unique Artists: {unique_artists}<br>• Unique Albums: {unique_albums}<br><br><strong> Top Artist:</strong><br>• {top_artist} - {top_artist_count} track(s) ({top_artist_percent}% of playlist)"""
        
        return stats, [
            DialogueAct(
                intent=_INTENT_PLAYLIST_STATS,
                annotations=[
                    SlotValueAnnotation("playlist", self._current_playlist),
                    SlotValueAnnotation("total_tracks", str(total_tracks)),
                    SlotValueAnnotation("total_duration", duration_str),
                    SlotValueAnnotation("unique_artists", str(unique_artists)),
                    SlotValueAnnotation("unique_albums", str(unique_albums)),
                    SlotValueAnnotation("top_artist", top_artist)
                ]
            )
        ]
        
    # R4 starts here:
    
    def recommend_songs_llm(self, top_recs):
        choices = []
        html_items = []
    
        for doc in top_recs:
            choices.append(doc)
            html_items.append(
                f"<li><b>{doc['title']}</b> by {doc['artist']} "
            )
        self._pending_choices = choices            
        
        html = "<ol>\n" + "\n".join(html_items) + "\n</ol>"


        return f"Recommended song(s) for playlist '{self._current_playlist}':\n{html}", [
            DialogueAct(
                intent=_INTENT_RECOMMEND,
                annotations=[
                    SlotValueAnnotation("playlist", self._current_playlist),
                    SlotValueAnnotation("message", f"{len(choices)} song(s) are recommended"),
                ] + [SlotValueAnnotation("track", f"{song['artist']}:{song['title']}") for song in choices]
            )
        ]
    

    def recommend_songs(self, limit: int = 10, use_meta_features: bool = False):
        playlist = self._playlists.get(self._current_playlist, [])
        if not playlist:
            response = f"Playlist '{self._current_playlist}' is empty. Add songs first."
            return response, [
                    DialogueAct(
                        intent=_INTENT_RECOMMEND,
                        annotations=[
                            SlotValueAnnotation("playlist", self._current_playlist),
                            SlotValueAnnotation("message", response)
                        ]
                    )
                ]
        
        # Gather key attributes
        artist_counts = Counter(t["artist"] for t in playlist if t["artist"] != "Unknown")
        total_tracks = len(playlist)
        artist_freq = {artist: count / total_tracks for artist, count in artist_counts.items()}
        artist_set = {t["artist"] for t in playlist if t["artist"] != "Unknown"}
        album_set = {t["album"] for t in playlist if t["album"]}
        durations = [t["duration_ms"] for t in playlist if t["duration_ms"] > 0]
        avg_duration = sum(durations) / len(durations) if durations else 0

        # Get candidates
    
        candidates = check_exist.recommend_candidates(artist_set, album_set)
        unique_candidates = {}
        for c in candidates:
            key = (c.get("artist_name", ""), c.get("track_name", ""))
            if key not in unique_candidates:
                unique_candidates[key] = c
        candidates = list(unique_candidates.values())
        
        
        # Load other playlists for co-occurrence and popularity
        other_playlists = check_exist.take_other_playlists()
        
        cooccurrence = Counter()
        popularity = Counter()
        for p in other_playlists:
            tracks = [t.get("track_uri") or t.get("_id") for t in p.get("tracks", [])]
            for t in playlist:
                if t["track_uri"] in tracks:
                    for tr in tracks:
                        if tr != t["track_uri"]:
                            cooccurrence[tr] += 1
            for tr in tracks:
                popularity[tr] += 1
        
        # Score candidates
        recommendations = []

        for c in candidates:
            track_id = c.get("_id") or c.get("track_uri", "")
            if any(t["track_uri"] == track_id for t in playlist):
                continue

            artist = c.get("artist_name", "Unknown")
            album = c.get("album_name", "")
            dur = c.get("duration_ms", 0)

            # Compute sub-scores
            # duration_score = 1 - abs(dur - avg_duration) / max(avg_duration, 1)
            durations = [t["duration_ms"] for t in playlist if t["duration_ms"] > 0]
            avg_duration = np.mean(durations)
            std_duration = np.std(durations) or 1

            z_diff = abs(dur - avg_duration) / std_duration
            duration_score = max(0, 1 - min(z_diff / 2.5, 1))
            
            artist_score = math.pow(artist_freq.get(artist, 0.0), 0.5)
            
            album_score = 0.7 if album in album_set else 0.0
            if cooccurrence.values():
                cooccur_score = math.log1p(cooccurrence[track_id]) / math.log1p(max(cooccurrence.values()))
            else:
                cooccur_score = 0
            if popularity.values():
                popularity_score = math.log1p(popularity[track_id]) / math.log1p(max(popularity.values()))
            else:
                popularity_score = 0

            weights = {
                "duration": 0.1,
                "artist": 0.18,
                "album": 0.12,
                "cooccur": 0.3,
                "popularity": 0.3,
            }
            
            total_score = (
                duration_score * weights["duration"] +
                artist_score * weights["artist"] +
                album_score * weights["album"] +
                cooccur_score * weights["cooccur"] +
                popularity_score * weights["popularity"]
            )

            recommendations.append({
                "track": c,
                "score": total_score,
                "components": {
                    "duration_score": round(duration_score * weights["duration"], 3),
                    "artist_score": round(artist_score * weights["artist"], 3),
                    "album_score": round(album_score * weights["album"], 3),
                    "cooccur_score": round(cooccur_score * weights["cooccur"], 3),
                    "popularity_score": round(popularity_score * weights["popularity"], 3),
                    # "weights": weights
                }
            })
            # Score candidates

        # Sort and return top results
        top_candidates = sorted(recommendations, key=lambda x: x["score"], reverse=True)[:limit]
        

        # === 8. Return top 5 final recommendations with explanations ===
        top_recs = sorted(top_candidates, key=lambda x: x["score"], reverse=True)[:5]
        
        choices = []
        for doc in top_recs:
            pos = doc.get("track").get("pos", None)
            if pos:
                track_uri = doc.get("track").get("track_uri")
                doc["track"] = check_exist.get_track_on_track_id(track_uri)
            choices.append({
                    "artist": doc.get("track", {}).get("artist_name", "Unknown"),
                    "title": doc.get("track", {}).get("track_name", "Unknown"),
                    "album": doc.get("track", {}).get("album_name", ""),
                    "duration_ms": doc.get("track", {}).get("duration_ms", 0),
                    "track_uri": doc.get("track", {}).get("_id", "") or doc.get("track", {}).get("track_uri", "")
                })
        self._pending_choices = choices
        html_items = []
        for r in top_recs:
        

            html_items.append(
                f"<li><b>{r['track']['track_name']}</b> by {r['track']['artist_name']} "
            )
        
        html = "<ol>\n" + "\n".join(html_items) + "\n</ol>"


        return f"Recommended songs for playlist '{self._current_playlist}':\n{html}", [
            DialogueAct(
                intent=_INTENT_RECOMMEND,
                annotations=[
                    SlotValueAnnotation("playlist", self._current_playlist),
                    SlotValueAnnotation("message", f"{len(choices)} songs are recommended"),
                ] + [SlotValueAnnotation("track", f"{song['artist']}:{song['title']}") for song in choices]
            )
        ]
        
        
    def generate_playlist_llm(self, top_tracks):
        html_items = []
        for r in top_tracks:
            html_items.append(
                f"<li><b>{r['title']}</b> by {r['artist']} "
            )
        
        html = "<ol>\n" + "\n".join(html_items) + "\n</ol>"
        
        response = f"(Generated {len(top_tracks)} songs and added to your playlist:\n{html})"
        return (
                response,
                [
                    DialogueAct(
                        intent=_INTENT_GENERATION,
                        annotations= [SlotValueAnnotation("message", f"Generated {len(top_tracks)} songs and added to your playlist")] + [SlotValueAnnotation("track", f"{song['artist']}:{song['title']}") for song in top_tracks],
                    )
                ]
            )
    def generate_playlist(self, user_query):
        STOPWORDS = {
            "music", "musics", "song", "songs", "playlist", "mix", "for", "the", "a", "an",
            "and", "to", "of", "on", "at", "in", "with", "by", "from", "session",
            "list", "tunes", "tune", "hits", "collection", "best", "top", "time", "that",
            "generate", "recommend"
        }

        words = re.findall(r"\w+", user_query.lower())
        keywords = [w for w in words if len(w) > 2 and w not in STOPWORDS]

        if not keywords:
            print("No valid keywords found — falling back to full query")
            keywords = re.findall(r"\w+", user_query.lower())

        pattern = "|".join(keywords) 
        regex = re.compile(pattern, re.IGNORECASE)
        
        matched_playlists_cursor = check_exist.find_similar_name_playlist(regex)
        
        track_counts = defaultdict(int)
        lengths = []
        for playlist in matched_playlists_cursor[:2000]:
            tracks = playlist.get("tracks", [])
            lengths.append(len(tracks))

            track_uri_set = set()

            for track in tracks:
                track_uri = track.get("track_uri")
                if track_uri:
                    track_uri_set.add(track_uri)

            for uri in track_uri_set:
                track_counts[uri] += 1
        
        median_length = sorted(lengths)[len(lengths)//2]
        
        desired_length = max(10, median_length)
        
        sorted_tracks = sorted(track_counts.items(), key=lambda x: x[1], reverse=True)
        sorted_tracks_noscore = [track for track, _ in sorted_tracks]
        top_tracks = check_exist.find_tracks_by_ids(sorted_tracks_noscore[:desired_length])
        
        html_items = []
        for r in top_tracks[:10]:
            html_items.append(
                f"<li><b>{r['track_name']}</b> by {r['artist_name']} "
            )
        
        html = "<ol>\n" + "\n".join(html_items) + "\n</ol>"
        
        response = f"(Generated {desired_length} songs and added to your playlist.Some of them:\n{html})"
        return (
                response,
                [
                    DialogueAct(
                        intent=_INTENT_GENERATION,
                        annotations= [SlotValueAnnotation("message", f"Generated {desired_length} songs and added to your playlist")] + [SlotValueAnnotation("track", f"{song['artist_name']}:{song['track_name']}") for song in top_tracks],
                    )
                ], top_tracks
            )
        
    def suggest(self, artist, track):
        track = check_exist.suggest_track(artist, track)
        
        if track:
            response = f"suggested song: {track['track_name']} by {track['artist_name']}"
            return (response,
                    [
                        DialogueAct(
                            intent=_INTENT_SUGGESTION,
                            annotations= [SlotValueAnnotation("message", response), SlotValueAnnotation("playlist", self._current_playlist),
                                        SlotValueAnnotation("artist", track["artist_name"]),
                                        SlotValueAnnotation("title", track["track_name"])],
                        )
                    ])
        response = f"Could not find any suggestion similar to {track} by {artist}"
        dialogueacts = [
                        DialogueAct(
                            intent=_INTENT_SUGGESTION,
                            annotations= [SlotValueAnnotation("message", response)],
                        )
                    ]
        return response, dialogueacts
            
    # def generate_playlist_embed(self, user_query):
    #     results, desired_length = trans_sim.find_similar_playlists(user_query)
    #     top_tracks = check_exist.find_tracks_by_ids(results[:desired_length])
    #     desired_name = llm.generate_playlist_name_llm(user_query, top_tracks)
    #     response, dialogue_acts = self.create_playlist(desired_name)
        
    #     for track in top_tracks:
    #         song_entry = {
    #                 "artist": track["artist_name"],
    #                 "title": track["track_name"],
    #                 "album": track.get("album_name", ""),
    #                 "duration_ms": track.get("duration_ms", 0),
    #                 "track_uri": track.get("_id") or track.get("track_uri", ""),
    #                 "search_terms": track.get("search_terms", "") 
    #             }

    #         self._playlists[self._current_playlist].append(song_entry)
            
    #     return response, dialogue_acts
            
    # TASK 7 STARTS HERE:
    def find_by_lyrics(self, query):
        tops = search.main(query)
        sorted_tracks_noscore = [track for track, _ in tops]
        top_tracks = check_exist.find_tracks_by_ids(sorted_tracks_noscore)
        
        playlist_items = [f"{song['artist_name']}:{song['track_name']}" for song in top_tracks]
        playlist_str = "<ol>\n" + "\n".join([f"<li>{item}</li>" for item in playlist_items]) + "\n</ol>"
        
        return (
                f"{playlist_str}",
                [
                    DialogueAct(
                        intent=_INTENT_FIND_BY_LYRICS,
                        annotations= [SlotValueAnnotation("track", f"{song['artist_name']}:{song['track_name']}") for song in top_tracks],
                    )
                ]
            )
        
    def search_news(self, artist_name):
        results = searching.search_news_bm25f(artist_name)
            
        news_items = [
            f"<div style='margin-bottom: 1em;'>"
            f"<b>Title:</b> {r.get('title', 'N/A')}<br>"
            f"<b>Date:</b> {r.get('date', 'N/A')}<br>"
            f"<b>URL:</b> {r.get('id', 'N/A')}"
            f"</div>"
            for r in results[:10]
        ]

        news_str = "<ol>\n" + "\n".join([f"<li>{item}</li>" for item in news_items]) + "\n</ol>"


        # Prepare the dialog acts
        dialog_acts = [
            DialogueAct(
                intent=_INTENT_NEWS,
                annotations=[
                    SlotValueAnnotation("news_item", f"{r['title']} ({r['date']})") for r in results[:10]
                ]
            )
        ]

        return news_str, dialog_acts
        
    
            


    # Dialogue Flow

    def welcome(self) -> None:
        utterance = AnnotatedUtterance(
            "👋 Hey There! I'm MusicCRS, your personal music discovery assistant🎵",
            participant=DialogueParticipant.AGENT,
        )
        self._dialogue_connector.register_agent_utterance(utterance)

    def goodbye(self) -> None:
        utterance = AnnotatedUtterance(
            " Keep the music playing! 👋",
            dialogue_acts=[DialogueAct(intent=self.stop_intent)],
            participant=DialogueParticipant.AGENT,
        )
        self._dialogue_connector.register_agent_utterance(utterance)

    def receive_utterance(self, utterance: Utterance) -> None:
        response, dialogue_acts = (
            "🤔 Hmm, I didn't quite understand that command. "
            "Try typing <strong>/help</strong> to see what I can do!",
            [
            DialogueAct(
                intent=_INTENT_NOT_UNDERSTAND,
                annotations= [],
            )
        ]
        )

        cmd = utterance.text.strip()
        cmd_resolved = None
        
        if not cmd.startswith("/choose") and cmd.startswith("/"):
            self._pending_choices = None
            self._chat_history = []
        
        if not cmd.startswith("/"):
            if self._pending_choices:
                parsed_s = llm.r5_selection(user_input=cmd, recommendations=self._pending_choices)
                params = parsed_s.get("params", {})
                intent = parsed_s.get("intent", "")
                selection_type = params.get("selection", "")
                indices = params.get("indices", [])
                

                added_songs = []
                dialogue_acts = [DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist)],
                        )]

                for i in indices:
                    song_entry = self._pending_choices[i - 1]
                    self._playlists[self._current_playlist].append(song_entry)
                    added_songs.append(f"'{song_entry['artist']}': {song_entry['title']}")
                    

                if added_songs:
                    response = f"Added {', '.join(added_songs)} to playlist '{self._current_playlist}'."
                    dialogue_acts = [
                        DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[
                                SlotValueAnnotation("playlist", self._current_playlist),
                                SlotValueAnnotation("message", f"Songs you selected are added to playlist '{self._current_playlist}")
                            ] + [SlotValueAnnotation("track", song) for song in added_songs],
                        )
                    ]
                else:
                    if intent == "add_song_selection":
                        if selection_type =="not_found":
                            response = "Sorry, I couldn't find the song in your list."
                            dialogue_acts = [DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                         SlotValueAnnotation("message", response)],
                            )]
                        elif selection_type == "none":
                            response = "No problem. What style or mood are you in the mood for? Let me know so I can suggest something better."
                            dialogue_acts = [DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                         SlotValueAnnotation("message", response)],
                            )]
                    else:
                        response = "Sorry, I didn’t understand that music command."
                        dialogue_acts = [DialogueAct(
                            intent=_INTENT_ADD,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                         SlotValueAnnotation("message", response)],
                            )]
                self._pending_choices = None
                cmd_resolved = cmd
                
            else:  
                self._pending_choices = None 
                cmd_resolved = llm.resolve_user_command_with_context(cmd, self._chat_history)
                
                if "recommend" in cmd_resolved:
                    playlist = self._playlists[self._current_playlist]
                    single = False
                    answer = llm.determine_recommendation_count(cmd)
                    if answer.lower() == "single":
                        single = True
                    songs = llm.recommend_songs_with_context(cmd, playlist)
                    top_tracks = []
                    for s in songs:
                        title = s["title"]
                        artist = s["artist"]
                        
                        track = check_exist.song_exists(artist, title)
                        if track:
                            song_entry = {
                                "artist": track["artist_name"],
                                "title": track["track_name"],
                                "album": track.get("album_name", ""),
                                "duration_ms": track.get("duration_ms", 0),
                                "track_uri": track.get("_id") or track.get("track_uri", ""),
                                "search_terms": track.get("search_terms", "") 
                            }
                            top_tracks.append(song_entry)
                    if len(top_tracks):
                        if single:
                            single_song = [top_tracks[0]]
                            response, dialogue_acts = self.recommend_songs_llm(single_song)
                        else:
                            response, dialogue_acts = self.recommend_songs_llm(top_tracks)
                    else:
                        response  = "Could not find any recommendation in database!"
                        dialogue_acts = [DialogueAct(
                            intent=_INTENT_RECOMMEND,
                            annotations=[SlotValueAnnotation("playlist", self._current_playlist),
                                         SlotValueAnnotation("message", response)],
                            )]
                elif "generate" in cmd_resolved:
                    playlist = self._playlists[self._current_playlist]
                    
                    songs = llm.regenerate_playlist(cmd, playlist)
                    
                    top_tracks = []
                    for s in songs:
                        title = s["title"]
                        artist = s["artist"]
                        
                        track = check_exist.song_exists(artist, title)
                        if track:
                            song_entry = {
                                "artist": track["artist_name"],
                                "title": track["track_name"],
                                "album": track.get("album_name", ""),
                                "duration_ms": track.get("duration_ms", 0),
                                "track_uri": track.get("_id") or track.get("track_uri", ""),
                                "search_terms": track.get("search_terms", "") 
                            }
                            top_tracks.append(song_entry)
                    if len(top_tracks):
                        response, dialogue_acts = self.generate_playlist_llm(top_tracks)
                        
                    else:
                        response  = "Could not find any songs in database!"
                        dialogue_acts = [
                            DialogueAct(
                                intent=_INTENT_GENERATION,
                                annotations= [SlotValueAnnotation("message", response)]
                            )
                        ]
                    
                    for track in top_tracks:
                        self._playlists[self._current_playlist].append(track)
                
                else:   
                    parsed = llm.r5(cmd_resolved)
                    if parsed:
                        intent = parsed.get("intent")
                        
                        if intent == "add_song":
                            params = parsed.get("params", {})
                            artist = params.get("artist", "")
                            title = params.get("title", "")
                        
                            response, dialogue_acts = self.add_song(artist, title)
                            
                        elif intent == "add_by_title":
                            params = parsed.get("params", {})
                            artist = ""
                            title = params.get("title", "")
                        
                            response, dialogue_acts = self.add_song(artist, title)
                            
                        elif intent == "recommend_songs":
                            response, dialogue_acts = self.recommend_songs()

                        elif intent == "remove_song":
                            params = parsed.get("params", {})
                            artist = params.get("artist", "")
                            title = params.get("title", "")
                            response, dialogue_acts = self.remove_song(artist, title)
                            
                        elif intent == "clear_playlist":
                            response, dialogue_acts = self.clear_playlist()

                        elif intent == "view_playlist":
                            response, dialogue_acts = self.view_playlist() 
                        
                        elif intent == "find_similar_song":
                            params = parsed.get("params", {})
                            artist = params.get("artist", "")
                            title = params.get("title", "")
                            response, dialogue_acts = self.suggest(artist, title)  
                            
                        elif intent == "farewell":
                            self.goodbye()
                            return

                        else:
                            response, dialogue_acts = (
                                "Sorry, I didn’t understand that music command.",
                                [
                                    DialogueAct(
                                        intent=_INTENT_NOT_UNDERSTAND,
                                        annotations= [SlotValueAnnotation("message", "Sorry, I didn’t understand that music command.")],
                                    )
                                ]
                            )
                
            self._chat_history.append({"user": cmd_resolved, "assistant": response})
            
            self._dialogue_connector.register_agent_utterance(
                AnnotatedUtterance(
                    response,
                    participant=DialogueParticipant.AGENT,
                    dialogue_acts=dialogue_acts,
                )
            )
            return
            
        if cmd.startswith("/info"):
            response = self._info()
            dialogue_acts = [DialogueAct(intent=_INTENT_INFO)]

        elif cmd.startswith("/ask_llm "):
            prompt = cmd[9:]
            response = self._ask_llm(prompt)
            
        elif cmd.startswith("/suggest"):
            artist, title = self._extract_artist_title(cmd)
            response, dialogue_acts = self.suggest(artist, title)

        elif cmd.startswith("/options"):
            options = [
                "Play some jazz music",
                "Recommend me some pop songs",
                "Create a workout playlist",
            ]
            response = self._options(options)
            dialogue_acts = [
                DialogueAct(
                    intent=_INTENT_OPTIONS,
                    annotations=[SlotValueAnnotation("option", option) for option in options],
                )
            ]
        
        elif cmd.startswith("/Hello!"):
        
            response = "Hello there!"
            dialogue_acts = [
                DialogueAct(
                    intent=_INTENT_GREETING,
                    annotations=[SlotValueAnnotation("message", response)],
                )
            ]
        
        elif cmd.startswith("/add"):
            artist, title = self._extract_artist_title(cmd)
            if not title and not artist:
                title = self._extract_title_only(cmd)
                artist = ""
            
            response, dialogue_acts = self.add_song(artist, title)
            
        elif cmd.startswith("/find"):
            artist, title = self._extract_artist_title(cmd)
            
            if not title and not artist:
                title = self._extract_title_only(cmd)
                
                if not title:
                    response, dialogue_acts = "Please provide a song title (either `/add Artist : Title` or `/add Title`).", [
                            DialogueAct(
                                intent=_INTENT_FIND,
                                annotations=[],
                            )
                        ]
                else:
                    matches = check_exist.find_best_track_match_title(title)
                    if not matches:
                        self._pending_choices = None
                        response, dialogue_acts = f"No matches found for '{title}'.", [
                                DialogueAct(
                                    intent=_INTENT_FIND,
                                    annotations=[],
                                )
                            ]
                    else:
                        candidates = []        
                        for doc, _ in matches:
                            candidates.append({
                                    "artist": doc.get("artist_name", "Unknown"),
                                    "title": doc.get("track_name", "Unknown"),
                                    "album": doc.get("album_name", ""),
                                    "duration_ms": doc.get("duration_ms", 0),
                                    "track_uri": doc.get("_id") or doc.get("track_uri", ""),
                                    "search_terms": doc.get("search_terms", "")
                                })
                       
                        display_count = min(len(candidates), 10)
                        msg = f"Found {len(candidates)} match(es) for '{title}':\n<ol>\n"
                        for i, c in enumerate(candidates[:display_count], start=1):
                            # show a short summary: Title — Artist (Album) [duration if available]
                            
                            msg += f"<li>{c['title']} by {c['artist']}</li>\n"
                        msg += "</ol>\n"
                        
                        response, dialogue_acts = msg, [
                                DialogueAct(
                                    intent=_INTENT_FIND,
                                    annotations=[],
                                )
                            ]
            else:
                match = check_exist.find_best_track_match(artist, title) 
                if match is not None:
                    artist, title = match.get("artist_name", artist), match.get("track_name", title)
                    response, dialogue_acts = f"Best match: track: {title} by artist: {artist}", [
                                DialogueAct(
                                    intent=_INTENT_FIND,
                                    annotations=[SlotValueAnnotation("track", f"{title} by {artist}")],
                                )
                            ]
                else:
                    response, dialogue_acts = f"Could not find best match for {title} by {artist}.", [
                                DialogueAct(
                                    intent=_INTENT_FIND,
                                    annotations=[],
                                )
                            ]
            
            
        elif cmd.startswith("/choose"):
            response, dialogue_acts = self.choose_song(cmd)
            self._chat_history = []
            
            
            
        elif cmd.startswith("/recommend"):
            response, dialogue_acts = self.recommend_songs()
            
        elif cmd.startswith("/generate_playlist"):
            user_query = cmd[len("/generate_playlist "):].strip()
            response, dialogue_acts, top_tracks = self.generate_playlist(user_query)
            desired_name = llm.generate_playlist_name_llm(user_query, top_tracks)
            _, _ = self.create_playlist(desired_name)
            
            for track in top_tracks:
                song_entry = {
                        "artist": track["artist_name"],
                        "title": track["track_name"],
                        "album": track.get("album_name", ""),
                        "duration_ms": track.get("duration_ms", 0),
                        "track_uri": track.get("_id") or track.get("track_uri", ""),
                        "search_terms": track.get("search_terms", "") 
                    }

                self._playlists[self._current_playlist].append(song_entry)
                
        elif cmd.startswith("/by_lyrics"):
            user_query = cmd[len("/by_lyrics "):].strip()
            response, dialogue_acts = self.find_by_lyrics(user_query)
            
        elif cmd.startswith("/news"):
            user_query = cmd[len("/news "):].strip()
            artist_name = llm.extract_artist_name(user_query)
            response, dialogue_acts = self.search_news(artist_name)
            
        elif cmd.startswith("/analyse"):
            artist, title = self._extract_artist_title(cmd)
            
            response = analyser.analyse(title, artist, use_llm=True)
            dialogue_acts = []
            
        elif cmd.startswith("/fit"):
            artist, title = self._extract_artist_title(cmd)
            playlist = self._playlists[self._current_playlist]
            song_names = []
            for s in playlist:
                song_names.append(s["title"])
            lyrics = self.get_lyrics_from_local_api(title, artist)
            if lyrics:
                response = llm.evaluate_song_taste(song_names, lyrics)
            else:
                response = "Not found lyrics"
            dialogue_acts = []
        
        elif cmd.startswith("/taste"):
            artist, title = self._extract_artist_title(cmd)
            playlist = self._playlists[self._current_playlist]
            song_name_artist = []
            for s in playlist:
                song_name_artist.append((s["title"], s["artist"]))
                
            response = match_analyser.fit_taste(song_name_artist, title, artist)
            display_count = []
            
        
        elif cmd.startswith("/remove"):
            artist, title = self._extract_artist_title(cmd)
            response, dialogue_acts = self.remove_song(artist, title)

        elif cmd.startswith("/view_playlist"):
            response, dialogue_acts = self.view_playlist()

        elif cmd.startswith("/clear_playlist"):
            response, dialogue_acts = self.clear_playlist()
            
        elif cmd.startswith("/clear_pending"):
            self._pending_choices = None
            response, dialogue_acts = "cleared pending", [
                    DialogueAct(
                        intent=_INTENT_CLEAR_PENDING,
                        annotations=[],
                    )
                ]

        elif cmd.startswith("/create_playlist "):
            name = cmd[len("/create_playlist "):].strip()
            response, dialogue_acts = self.create_playlist(name)
            list_msg, _ = self.list_playlists()
            response = response + "\n" + list_msg

        elif cmd.startswith("/switch_playlist "):
            name = cmd[len("/switch_playlist "):].strip()
            response, dialogue_acts = self.switch_playlist(name)

        elif cmd.startswith("/delete_playlist "):
            name = cmd[len("/delete_playlist "):].strip()
            response, dialogue_acts = self.delete_playlist(name)

        elif cmd.startswith("/list_playlists"):
            response, dialogue_acts = self.list_playlists()
            
        elif cmd.startswith("/album_top_artist "):
            album_name = cmd[len("/album_top_artist "):].strip()
            if album_name:
                response, dialogue_acts = self.most_freq_artist_in_album(album_name)
            else:
                response = "Please provide the album name, e.g. /album_top_artist Best of 90s"
                dialogue_acts = [
                        DialogueAct(
                            intent=_INTENT_ALBUM_QUERY,
                            annotations=[],
                        )
                    ]

        # R3.3: Track queries
        elif cmd.startswith("/query_track_album "):
            artist, title = self._extract_artist_title(cmd.replace("/query_track_album", "/add"))
            response, dialogue_acts = self.query_track_album(artist, title)
            

        elif cmd.startswith("/query_track_playlists "):
            artist, title = self._extract_artist_title(cmd.replace("/query_track_playlists", "/add"))
            response, dialogue_acts = self.query_track_playlists(artist, title)


        elif cmd.startswith("/query_track_artist "):
            parts = cmd[len("/query_track_artist "):].strip().split()

            limit = 20  

            if len(parts) > 1 and parts[-1].isdigit():
                limit = int(parts[-1])
                title = " ".join(parts[:-1])
            else:
                title = " ".join(parts)

            response, dialogue_acts = self.query_track_artist(title, limit)

        elif cmd.startswith("/query_track_duration "):
            artist, title = self._extract_artist_title(cmd.replace("/query_track_duration", "/add"))
            response, dialogue_acts = self.query_track_duration(artist, title)

        # R3.3: Artist queries
        elif cmd.startswith("/query_artist_albums "):
            artist = cmd[len("/query_artist_albums "):].strip()
            response, dialogue_acts = self.query_artist_albums(artist)

        elif cmd.startswith("/query_artist_count "):
            artist = cmd[len("/query_artist_count "):].strip()
            response, dialogue_acts = self.query_artist_track_count(artist)

        elif cmd.startswith("/query_artist_in_playlist "):
            artist = cmd[len("/query_artist_in_playlist "):].strip()
            response, dialogue_acts = self.query_artist_in_playlist(artist)

        # R3.5: Playlist statistics
        elif cmd.startswith("/stats"):
            response, dialogue_acts = self.get_playlist_stats()

        elif cmd.startswith("/help"):
            response = self._help()
            dialogue_acts = [DialogueAct(intent=_INTENT_HELP)]

        elif cmd == "/quit":
            self.goodbye()
            return

        self._dialogue_connector.register_agent_utterance(
            AnnotatedUtterance(
                response,
                participant=DialogueParticipant.AGENT,
                dialogue_acts=dialogue_acts,
            )
        )
        
    


    # Helper Methods

    def _info(self) -> str:
        return """
<h3>🎵 About MusicCRS</h3>
<p>I'm a conversational music recommender system designed to help you discover and organize music!</p>

<h4>What I can do:</h4>
<ul>
    <li> <strong>Build Playlists:</strong> Create, manage, and organize multiple playlists</li>
    <li> <strong>Search Music:</strong> Find songs and artists from the Spotify Million Playlist Dataset</li>
    <li> <strong>Get Insights:</strong> Learn about album popularity, track counts, and more</li>
    <li> <strong>Chat Naturally:</strong> Ask me questions about music in a conversational way</li>
</ul>

<p><strong>Database:</strong> I have access to thousands of tracks and playlists from Spotify!</p>
<p><strong>Need help?</strong> Type <code>/help</code> to see all available commands.</p>
"""

    def _ask_llm(self, prompt: str) -> str:
        if not self._llm:
            return "The agent is not configured to use an LLM"
        llm_response = self._llm.generate(
            model=OLLAMA_MODEL,
            prompt=prompt,
            options={"stream": False, "temperature": 0.7, "max_tokens": 100},
        )
        return f"LLM response: {llm_response['response']}"

    def _options(self, options: list[str]) -> str:
        return (
            "Here are some options:\n<ol>\n"
            + "\n".join([f"<li>{option}</li>" for option in options])
            + "</ol>\n"
        )

    
    def _extract_artist_title(self, command: str):
        pattern = r"^/(add|remove|find|analyse|fit|taste|suggest)\s+([^:]+)\s*:\s*(.+)$"
        match = re.match(pattern, command)
        return (match.group(2).strip(), match.group(3).strip()) if match else ("", "")
    
    def _extract_title_only(self, command: str):
        pattern = r"^/(add|remove|find)\s+(.+)$"
        match = re.match(pattern, command)
        if not match:
            return ""

        title = match.group(2).strip()
        title = title.rstrip(":").strip()
        return title
    
    def compute_similarity(self, track, playlist):
        score = 0.0
        # Get all artists and albums in the playlist
        playlist_artists = {t["artist"] for t in playlist}
        playlist_albums = {t["album"] for t in playlist}
        playlist_durations = [t["duration_ms"] for t in playlist if "duration_ms" in t]

        # Artist overlap
        if track["artist_name"] in playlist_artists:
            score += 0.625

        # Album overlap
        if track["album_name"] in playlist_albums:
            score += 0.25

        # Duration similarity
        if playlist_durations:
            avg_duration = sum(playlist_durations) / len(playlist_durations)
            diff = abs(track["duration_ms"] - avg_duration) / avg_duration
            if diff < 0.15:
                score += 0.125

        return score
    
    def fetch_song_features(self, track):
        """Return external API audio features."""
        # Assume self._fetch_song_metadata(track_uri) exists and returns dict as you provided
        track_uri = track.get("track_uri") or track.get("_id", "")
        track_uri = track_uri.split(":")[-1]
        meta = audio_feat.fetch_track_audio_features(track_uri)
        if not meta:
            return None
        audio = meta["object"].get("audio", {})
        return {
            "danceability": audio.get("danceability", 0),
            "energy": audio.get("energy", 0),
            "valence": audio.get("valence", 0),
            "tempo": audio.get("tempo", 0)
        }

    
    

    def compute_fuzzy(self, playlist, artist_name, track_name, min_score=65):
        best_match = None
        best_score = 0.0

        # Normalize input
        user_track = re.sub(r'[()\-]', '', track_name.lower()).strip()
        user_artist = artist_name.lower().strip()

        for doc in playlist:
            doc_track = re.sub(r'[()\-]', '', doc.get("track_name", "").lower()).strip()
            doc_artist = doc.get("artist_name", "").lower().strip()
            search_terms = doc.get("search_terms", [])

            # Build all candidate terms for matching
            candidates = [doc_track, f"{doc_artist} {doc_track}"] + search_terms

            # Score based on all candidates
            candidate_best = 0.0
            for term in candidates:
                term_clean = re.sub(r'[()\-]', '', term.lower())
                term_clean = re.sub(r'\s+', ' ', term_clean).strip()

                # Mix track + artist into user input for context
                user_combined = f"{user_artist} {user_track}".strip()

                # Compute fuzzy ratios
                score_set = fuzz.token_set_ratio(user_combined, term_clean)
                score_sort = fuzz.token_sort_ratio(user_combined, term_clean)
                score = 0.5 * score_sort + 0.5 * score_set

                candidate_best = max(candidate_best, score)

            if candidate_best > best_score:
                best_score = candidate_best
                best_match = doc

        # Post-processing fallback logic
        if best_match is None:
            return {
                "artist_name": artist_name,
                "track_name": track_name
            }
        if best_score < min_score:
            return {
                "artist_name": artist_name,
                "track_name": track_name
            }
        return {
                "artist_name": best_match["artist"],
                "track_name": best_match["title"]
        }
        

    def compute_fuzzy_title(self, playlist, artist_name, track_name, min_score=65):
        best_match = None
        best_score = 0.0

        # Normalize input
        user_track = re.sub(r'[()\-]', '', track_name.lower()).strip()

        for doc in playlist:
            doc_track = re.sub(r'[()\-]', '', doc.get("track_name", "").lower()).strip()
            search_terms = doc.get("search_terms", [])

            # Candidates include the track name and all search term variations
            candidates = [doc_track] + [term.lower() for term in search_terms]

            candidate_best = 0.0
            for term in candidates:
                term_clean = re.sub(r'[()\-]', '', term.lower())
                term_clean = re.sub(r'\s+', ' ', term_clean).strip()

                # Compute fuzzy similarity
                score_set = fuzz.token_set_ratio(user_track, term_clean)
                score_sort = fuzz.token_sort_ratio(user_track, term_clean)
                score = 0.5 * score_sort + 0.5 * score_set

                candidate_best = max(candidate_best, score)

            if candidate_best > best_score:
                best_score = candidate_best
                best_match = doc

        # Fallback if nothing matches well
        if best_match is None:
            return {
                "artist_name": artist_name,
                "track_name": track_name
            }
        
        if best_score < min_score:
            return {
                "artist_name": artist_name,
                "track_name": track_name
            }

        return {
            "artist_name": best_match.get("artist", artist_name),
            "track_name": best_match.get("title", track_name)
        }


    ### RECOMMENDATIONS HELP FUNCTIONS ###
    
    def get_category_playlists(self):
        TASTE_CATEGORIES = {
            "sad_love": ["sad", "love", "heartbreak", "emotional", "romantic"],
            "energy": ["energy", "workout", "party", "power", "hype"],
            "chill": ["chill", "relax", "calm", "coffee", "lofi"],
            "pop": ["pop", "dance", "top", "hit"],
            "classical": ["classical", "instrumental", "piano", "orchestra"],
            "focus": ["focus", "study", "concentration"],
        }

        category_playlists = {}
        for category, words in TASTE_CATEGORIES.items():
            regex = re.compile("|".join(words), re.IGNORECASE)
            matched = list(check_exist.find_category_playlist(regex))
            category_playlists[category] = matched
        return category_playlists

    
    def infer_user_taste_from_playlists(self, user_playlist, category_playlists):
        user_track_uris = {t.get("track_uri") or t.get("_id") for t in user_playlist}
        category_counts = Counter()

        for category, playlists in category_playlists.items():
            cat_tracks = set()
            for p in playlists:
                for t in p.get("tracks", []):
                    track_uri = t.get("track_uri") or t.get("_id")
                    if track_uri:
                        cat_tracks.add(track_uri)
            overlap = len(user_track_uris.intersection(cat_tracks))
            if overlap > 0:
                category_counts[category] = overlap

        # Normalize to proportions
        total = sum(category_counts.values()) or 1
        taste_profile = {cat: count / total for cat, count in category_counts.items()}
        return taste_profile
    
    def get_lyrics_from_local_api(self, track_name, artist_name):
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
    #################33
    def _help(self) -> str:
        return """Here's what you can ask me:<br><br>
            <strong> About Artists:</strong><br>
            • How many songs by [Artist Name] are available?<br>
            → <code>/query_artist_count Artist</code><br><br>
            • Show me [Artist Name] tracks in my playlist<br>
            → <code>/query_artist_in_playlist Artist</code><br><br><br>

            <strong> About Songs:</strong><br>
            • What album is [Song] by [Artist] from?<br>
            → <code>/query_track_album Artist : Title</code><br><br>
            • How popular is [Song] by [Artist]?<br>
            → <code>/query_track_playlists Artist : Title</code><br><br>
            • Who sings [Song Name]? (optional limit for results)<br>
            → <code>/query_track_artist Title [limit]</code><br><br><br>

            <strong> Manage Your Playlists:</strong><br>
            • Add a song: <code>/add Artist : Title</code><br>
            • Add by title only (you’ll get suggestions): <code>/add [Title]</code><br>
            • Remove a song: <code>/remove Artist : Title</code><br>
            • View your playlist: <code>/view_playlist</code><br>
            • Clear playlist: <code>/clear_playlist</code><br>
            • Create a new playlist: <code>/create_playlist [name]</code><br>
            • Switch to another playlist: <code>/switch_playlist [name]</code><br>
            • Delete a playlist: <code>/delete_playlist [name]</code><br>
            • List all playlists: <code>/list_playlists</code><br><br><br>

            <strong> Playlist Statistics:</strong><br>
            • View statistics for your current playlist<br>
            → <code>/stats</code><br><br>
            • Show the artist who appears most often in an album<br>
            → <code>/album_top_artist [Album Name]</code><br><br><br>

            <strong> Other Commands:</strong><br>
            • Get information about me: <code>/info</code><br>
            • Ask any question to the LLM: <code>/ask_llm [question]</code><br>
            • Show available options: <code>/options</code><br>
            • Quit the conversation: <code>/quit</code><br><br><br>

            💡 <b>Tip:</b> When adding a song by title only (e.g., <code>/add Lose</code>), 
            the system will search the database and show you a ranked list of possible matches. 
            You can then choose the correct one to add to your playlist."""



if __name__ == "__main__":
    platform = FlaskSocketPlatform(MusicCRS)
    
    # Register custom API endpoints for preview playback (R3.6)
    try:
        from api_endpoints import register_api_routes
        register_api_routes(platform.app)
        print("MusicCRS API endpoints registered successfully")
    except Exception as e:
        print(f"Warning: Could not register API endpoints: {e}")
    
    platform.start()
