# MusicCRS Lyrics API Adapter

This local TypeScript service provides lyrics lookup endpoints used by the Python backend for lyrics analysis and taste matching.

## Setup

```bash
npm install
npm start
```

The service runs on `http://localhost:3000` by default.

## Endpoints

- `GET /v2/youtube/lyrics?title=<title>&artist=<artist>`
- `GET /v2/musixmatch/lyrics?title=<title>&artist=<artist>`

The MusicCRS backend currently calls the YouTube lyrics endpoint from `musiccrs/musiccrs.py` and `external_apis/fetch_lyrics.py`.
