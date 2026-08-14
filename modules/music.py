"""
Music
=====
A bed, generated per film, in the key the film is actually in.

Shorts live on music. A silent clip in a feed reads as an unfinished one, and
the mix already built for it — the ducking that lifts the bed in the pauses,
the −14 LUFS normalisation — has been sitting idle because `MUSIC_TRACK` was
never set and nobody has a folder of royalty-free loops to hand.

ElevenLabs will write one on request, which removes both problems at once:
there is nothing to license and nothing to choose. The prompt comes from the
film's own tone and subject, so a grave piece does not get the same bed as a
cheerful one.

Cached per project. A re-render never pays for it twice.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

from config import TONES, Config

MUSIC_URL = "https://api.elevenlabs.io/v1/music"

# Long enough to cover a Short without looping, short enough not to be billed
# for minutes nobody hears. The mix loops it if a film outlasts it.
MAX_SECONDS = 120

# What each tone should sound like underneath.
#
# The first version of this table asked for "no drums, no melody, unobtrusive,
# even dynamics, no build" — a specification for something nobody can hear. It
# worked: the bed went in at a normal thirteen decibels under the voice,
# correlated with the mix at +0.18, and was inaudible, because a level-less
# drone under speech is indistinguishable from room tone.
#
# A bed still must not compete with a sentence. But it needs a pulse and it
# needs to move, or it is not doing the job the format hires it for.
TONE_MUSIC = {
    "plain": "steady underscore with a quiet pulse, muted strings over a soft "
             "repeating bass note, gentle forward motion, understated",
    "serious": "dark deliberate underscore, low strings and a slow insistent "
               "pulse, restrained percussion far back in the mix, weighty",
    "sad": "slow mournful underscore, cello and piano over a soft heartbeat "
           "pulse, falling phrases, spacious and unhurried",
    "tense": "tense pulsing underscore, low ostinato and ticking rhythm, "
             "rising unease, sparse and taut",
    "cheerful": "light warm underscore, plucked strings and marimba with a "
                "gentle groove, bright and easy",
    "excited": "bright driving underscore, warm arpeggios over a clear beat, "
               "momentum and lift without fanfare",
}


def _prompt(blueprint: dict, cfg: Config) -> str:
    tone = TONES.get(cfg.tone, TONES["plain"])
    bed = TONE_MUSIC.get(cfg.tone, TONE_MUSIC["plain"])
    era = (blueprint.get("style_bible") or cfg.base_style).split(",")[0].strip()
    direction = blueprint.get("music_direction", "")
    arc = (
        f" Structure: {direction.strip()}"
        if direction and direction.strip()
        else ""
    )
    return (
        f"Instrumental background score for a short documentary. {bed}. "
        f"Mood: {tone.blurb.lower()} Visual world: {era}. "
        f"{arc} "
        "It sits under a narrator: no vocals, no lyrics, nothing in the "
        "midrange that fights a speaking voice, no sudden hits. It should "
        "still be clearly audible and hold a steady pulse throughout — a bed "
        "nobody notices is a bed nobody needed. Loopable."
    )


def generate(blueprint: dict, project, cfg: Config, seconds: float) -> Path | None:
    """
    Write a bed for this film and return its path, or None if unavailable.

    Never raises. Music is the one ingredient a finished video is still a
    finished video without, so a failure here is reported and stepped over.
    """
    if not cfg.music_generate:
        return None

    path = project.root / "music.mp3"
    if project.is_cached(path, min_bytes=8192):
        print(f"   🎵 music bed — cached")
        return path

    key = os.getenv("ELEVENLABS_API_KEY", "")
    if not key:
        print("   🎵 no ELEVENLABS_API_KEY — skipping the music bed")
        return None

    length = int(min(MAX_SECONDS, max(10.0, seconds + 2)) * 1000)
    prompt = _prompt(blueprint, cfg)
    print(f"   🎵 writing a {length / 1000:.0f}s bed for a {cfg.tone} cut…")

    try:
        response = requests.post(
            MUSIC_URL,
            headers={"xi-api-key": key, "Content-Type": "application/json"},
            json={"prompt": prompt, "music_length_ms": length},
            timeout=300,
        )
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        print(f"   🎵 could not generate music ({str(exc)[:90]}) — continuing without")
        return None

    if len(response.content) < 8192:
        print("   🎵 music came back empty — continuing without")
        return None

    path.write_bytes(response.content)
    print(f"   🎵 bed ready ({len(response.content) // 1024} KB)")
    return path
