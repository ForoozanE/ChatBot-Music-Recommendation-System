import requests
import os

SOUNDCHARTS_APP_ID = os.getenv("SOUNDCHARTS_APP_ID")
SOUNDCHARTS_API_KEY = os.getenv("SOUNDCHARTS_API_KEY")

def fetch_track_audio_features(track_uri):
    if not SOUNDCHARTS_APP_ID or not SOUNDCHARTS_API_KEY:
        return None

    headers = {
        'x-app-id': SOUNDCHARTS_APP_ID,
        'x-api-key': SOUNDCHARTS_API_KEY,
    }
    response = requests.get(
        f'https://customer.api.soundcharts.com/api/v2.25/song/by-platform/spotify/{track_uri}',
        headers=headers,
    )

    res = response.json()
    return res
