"""
Voice calibration
=================
Measure how fast a narrator actually reads in each tone, and print the result
as `.env` lines.

The rates in `config.TONES` are not a property of the tags. The same
`[whispers]` reads at 107 words a minute on one voice and 150 on another, and
those rates set the writer's word budget — so a narrator swap without a
recalibration makes every Short the wrong length. There is nothing clever to
do about that except measure it.

    python -m tools.calibrate_voice                    # the configured voice
    python -m tools.calibrate_voice onwK4e9ZLuTAKqWW03F9

Costs seven short TTS calls per tone. That is deliberate: this has to imitate
production exactly — short lines, synthesised separately, with the neighbouring
lines passed as context — or it measures a delivery the pipeline never uses.

Even so, the number to trust is the one a finished run reports. `narrate_scenes`
prints the rate it actually read at, and writes it to project.json.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from config import ELEVENLABS_V3, TONES  # noqa: E402

# Measured the way narration is actually produced: short sentences, each
# synthesised on its own, summed — and at the length real beats are.
#
# Both of those matter, and both were learned the hard way. One long sentence
# put Daniel's `[serious]` at 168 words a minute. Five medium ones put it at
# 156. The real fifteen-beat Short delivered 135, and ran 49 seconds against a
# 40-second target. The fixed cost of starting and stopping a line is spread
# over however many words the line has, so a calibration is only honest if its
# lines are as short as the script's.
#
# Even this is an estimate. The truthful number comes out of a finished run —
# `narrate_scenes` prints the rate it actually read at.
LINES = [
    "The vault was built to survive anything.",
    "It sits inside a frozen mountain.",
    "Then the permafrost began to thaw.",
    "Meltwater ran down the access tunnel.",
    "It froze solid inside the entrance.",
    "No seeds were lost that day.",
    "But the assumption behind them was.",
]
WORDS = sum(len(line.split()) for line in LINES)


def _seconds(mp3: bytes) -> float:
    import imageio_ffmpeg

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as handle:
        handle.write(mp3)
        path = handle.name
    try:
        raw = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "quiet", "-i", path,
             "-f", "f32le", "-ac", "1", "-ar", "22050", "-"],
            capture_output=True,
        ).stdout
        audio = np.frombuffer(raw, np.float32)
        if not len(audio):
            return 0.0
        # Trim the silence either side; leading silence is not reading time.
        loud = np.abs(audio) > np.abs(audio).max() * 0.02
        if loud.any():
            audio = audio[np.argmax(loud):len(loud) - np.argmax(loud[::-1])]
        return len(audio) / 22050
    finally:
        Path(path).unlink(missing_ok=True)


def calibrate(voice_id: str) -> dict[str, float]:
    key = os.getenv("ELEVENLABS_API_KEY", "")
    if not key:
        raise SystemExit("ELEVENLABS_API_KEY is not set.")

    rates: dict[str, float] = {}
    print(f"\n🎚  Calibrating {voice_id} on {len(TONES)} tone(s), "
          f"{len(LINES)} lines / {WORDS} words each\n")

    for name, tone in TONES.items():
        seconds = 0.0
        failed = False

        for i, line in enumerate(LINES):
            text = f"{tone.tag} {line}".strip() if tone.tag else line
            payload = {
                "text": text,
                "model_id": ELEVENLABS_V3 if tone.tag else os.getenv(
                    "ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"),
                "voice_settings": {"stability": tone.stability,
                                   "similarity_boost": 0.85},
            }
            # Production hands the model the lines either side so intonation
            # carries across a cut. It also slows the read considerably —
            # Daniel measured 186 words a minute without it and delivered 111
            # with it. Calibrating without the context measures a voice that
            # is never used.
            if i:
                payload["previous_text"] = LINES[i - 1]
            if i + 1 < len(LINES):
                payload["next_text"] = LINES[i + 1]

            response = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={"xi-api-key": key, "Content-Type": "application/json",
                         "Accept": "audio/mpeg"},
                json=payload,
                timeout=180,
            )
            if response.status_code != 200:
                print(f"  ❌ {name:9} {response.status_code}: {response.text[:90]}")
                failed = True
                break
            seconds += _seconds(response.content)

        if failed or seconds < 1.0:
            continue

        rate = WORDS / seconds * 60
        rates[name] = rate
        drift = rate / tone.wpm - 1
        print(f"  ✅ {name:9} {rate:5.0f} wpm   "
              f"(config says {tone.wpm:.0f}, {drift:+.0%})")

    return rates


def main() -> None:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return

    voice = sys.argv[1] if len(sys.argv) > 1 else os.getenv("ELEVENLABS_VOICE_ID", "")
    if not voice:
        raise SystemExit("No voice id given and ELEVENLABS_VOICE_ID is not set.")

    rates = calibrate(voice)
    if not rates:
        return

    print("\n  Paste into .env:\n")
    print(f"TONE_VOICE={voice}")
    for name, rate in rates.items():
        print(f"TONE_WPM_{name.upper()}={rate:.0f}")
    print()


if __name__ == "__main__":
    main()
