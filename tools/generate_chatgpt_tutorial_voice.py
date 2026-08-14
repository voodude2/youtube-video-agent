#!/usr/bin/env python3
"""Generate one continuous, natural ElevenLabs narration for the tutorial."""

from pathlib import Path
import os

import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "chatgpt-youtube-tutorial"
SCRIPT = OUT / "narration.txt"
VOICE = OUT / "narration-elevenlabs.mp3"


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY is missing")

    voice_id = os.getenv("ELEVENLABS_VOICE_ID") or "TX3LPaxmHKxFdv7VOQHJ"
    script = " ".join(SCRIPT.read_text().split())
    payload = {
        "text": script,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": 0.50,
            "similarity_boost": 0.84,
            "style": 0.20,
            "speed": 1.12,
            "use_speaker_boost": True,
        },
    }
    response = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        headers={
            "xi-api-key": key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json=payload,
        timeout=240,
    )
    response.raise_for_status()
    VOICE.write_bytes(response.content)
    print(VOICE)


if __name__ == "__main__":
    main()
