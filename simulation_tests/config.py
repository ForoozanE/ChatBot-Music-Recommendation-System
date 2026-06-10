"""Configuration for the MusicCRS simulator."""

import os

MUSICCRS_SERVER_URL = "http://127.0.0.1:5000"  # URL of your MusicCRS agent

GROUP_ID = 10  # TODO: Set to your assigned group ID (int)
UPLOAD_TOKEN = os.getenv("SIMULATION_UPLOAD_TOKEN", "")  # TODO: Set your upload token locally
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")  # TODO: Set your Ollama API key locally

# TODO: Configure the commands recognized by your MusicCRS agent.
# Keys represent intents and must not be changed; only modify the values.
COMMANDS = {
    "ADD_TRACK": "/add [artist]: [track]",
    "GREETING": "/Hello!",
    "QUIT": "/quit",
    "REMOVE_TRACK": "/remove [artist]: [track]",
    "RECOMMEND": "/recommend",
    "SHOW_PLAYLIST": "/view_playlist",
}
