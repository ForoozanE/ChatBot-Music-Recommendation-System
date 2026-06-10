# MusicCRS: Conversational Music Recommender

MusicCRS is a conversational music recommender system that helps users build playlists, search a MongoDB-backed music catalogue, inspect playlist statistics, fetch lyrics/audio metadata, and ask LLM-assisted music questions.

The project combines a Python conversational backend, a React chat frontend, MongoDB data access, external music APIs, and optional LLM/embedding-based recommendation helpers.

![MusicCRS example](musiccrs_example.png)

## Features

- Conversational playlist management: add, remove, create, switch, clear, and inspect playlists.
- Music search over tracks, artists, albums, playlists, and lyric-derived terms.
- Recommendation helpers using playlist overlap, fuzzy matching, LLM prompts, and optional embeddings.
- Lyrics and taste analysis utilities.
- Billboard music news scraping, indexing, and artist news search.
- React chat UI with playlist and audio preview components.

## Project Structure

```text
musiccrs/             Flask/DialogueKit conversational agent and API routes
frontend/             React chat widget frontend
database/             MongoDB setup and query helpers
music_search/         Track and lyric search utilities
lyrics_analysis/      Lyrics classification and taste matching
llm_services/         LLM prompts and optional embedding recommendation helpers
external_apis/        Spotify, SoundCharts, and lyrics API adapters
news_search/          Billboard scraping, MongoDB insertion, and Whoosh search
simulation/           Simulator configuration and runner
simulation_tests/     Additional simulator test configuration
```

Generated datasets, indexes, logs, caches, and dependency folders are intentionally excluded from Git.

## Setup

Requires Python 3.11, Node.js, and MongoDB.

1. Create a Python environment and install backend dependencies:

```bash
pip install -r requirements.txt
```

2. Create a local `.env` file from the example:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Fill in only the credentials you need locally. Do not commit `.env`.

3. Install the frontend dependencies:

```bash
cd frontend
npm install
```

4. Start the backend from the repository root:

```bash
python musiccrs/musiccrs.py
```

5. Start the frontend:

```bash
cd frontend
npm start
```

The backend runs on `http://127.0.0.1:5000` and the frontend runs on `http://localhost:3000`.

## Configuration

The app reads secrets and local endpoints from environment variables:

- `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_API_KEY`
- `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`
- `SOUNDCHARTS_APP_ID`, `SOUNDCHARTS_API_KEY`
- `MONGO_URI`, `MONGO_DB_NAME`
- `SIMULATION_UPLOAD_TOKEN`

Large generated files such as FAISS indexes, NumPy embeddings, Whoosh indexes, scraped news JSON, dialogue exports, and `node_modules` are ignored by `.gitignore`.

## Useful Commands

```text
/add Artist : Title
/add Title
/choose N
/remove Artist : Title
/view_playlist
/create_playlist name
/switch_playlist name
/delete_playlist name
/list_playlists
/stats
/recommend
/news Artist
/analyse Artist : Title
/fit Artist : Title
/quit
```

## Security Notes

This repository is prepared so credentials are loaded from local environment variables instead of source files. Before publishing, rotate any tokens that were previously stored in local files or committed elsewhere.
