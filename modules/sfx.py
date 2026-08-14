"""
Sound effects
=============
A documentary that is only narration over stills sounds like a slideshow with
a voiceover. What sells the room is the sound *in* it: keys under fingers, a
car door, paper, traffic two floors down.

The writer names one concrete source per shot; ElevenLabs' sound-generation
endpoint renders it; the mix puts it well under the narration — present enough
to feel, quiet enough to ignore. A single room tone runs beneath the whole
film at an even lower level.

Every clip is cached by prompt, so re-rendering costs nothing.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from dotenv import load_dotenv

from config import Config

load_dotenv()

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
SFX_URL = "https://api.elevenlabs.io/v1/sound-generation"

# The endpoint's own bounds.
MIN_SECONDS, MAX_SECONDS = 0.5, 22.0

# How literally to follow the prompt. Lower leaves room for a more natural,
# less "sound effect library" result.
PROMPT_INFLUENCE = float(os.getenv("SFX_PROMPT_INFLUENCE", 0.35))

_gate = threading.Semaphore(int(os.getenv("ELEVENLABS_CONCURRENCY", 2)))
_disabled = threading.Event()


def _fingerprint(prompt: str, seconds: float) -> str:
    return hashlib.sha1(f"{prompt}|{seconds:.1f}".encode()).hexdigest()[:12]


def generate_sfx(prompt: str, seconds: float, out_path: Path) -> Path | None:
    """One sound effect. Returns None if it could not be made."""
    if _disabled.is_set() or not ELEVENLABS_API_KEY:
        return None

    seconds = max(MIN_SECONDS, min(MAX_SECONDS, seconds))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(3):
        try:
            with _gate:
                response = requests.post(
                    SFX_URL,
                    headers={
                        "xi-api-key": ELEVENLABS_API_KEY,
                        "Content-Type": "application/json",
                    },
                    json={
                        "text": prompt,
                        "duration_seconds": round(seconds, 1),
                        "prompt_influence": PROMPT_INFLUENCE,
                    },
                    timeout=180,
                )

            if response.status_code == 200 and len(response.content) > 1024:
                out_path.write_bytes(response.content)
                return out_path.resolve()

            body = response.text[:160]
            if "quota_exceeded" in body or response.status_code == 401:
                # Out of credits — stop asking for the rest of the run.
                if not _disabled.is_set():
                    _disabled.set()
                    print("      ⛔ ElevenLabs sound effects unavailable "
                          "(out of credits) — continuing without them")
                return None

            if response.status_code == 429:
                time.sleep(8 * (attempt + 1))
                continue

            print(f"      ⚠️  sfx “{prompt[:32]}…” → {response.status_code}: {body}")
            return None

        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                print(f"      ⚠️  sfx “{prompt[:32]}…” failed: {exc}")
                return None
            time.sleep(2 * (attempt + 1))

    return None


# ─────────────────────────────────────────────────────────────────────────────
def prepare_sfx(blueprint: dict, timing: list[dict], project, cfg: Config) -> dict:
    """
    Render every shot's sound effect plus the film's room tone.

    Returns `{"shots": {index: path}, "ambience": path | None}`.
    """
    if not cfg.sfx:
        return {"shots": {}, "ambience": None}

    durations = {t["index"]: t["duration"] for t in timing}
    wanted = [
        s for s in blueprint["scenes"]
        if s.get("sfx", "").strip() and durations.get(s["index"], 0) > 1.0
    ]
    ambience_prompt = blueprint.get("ambience", "").strip()

    if not wanted and not ambience_prompt:
        return {"shots": {}, "ambience": None}

    print(f"\n🔊  Sound: {len(wanted)} effect(s)"
          f"{' + room tone' if ambience_prompt else ''}\n")

    cache = project.state.setdefault("sfx_cache", {})
    results: dict[int, Path] = {}

    def render(scene: dict) -> None:
        index = scene["index"]
        prompt = scene["sfx"].strip()
        # Trail off before the shot ends so effects do not collide on the cut.
        seconds = min(durations[index] - 0.4, MAX_SECONDS)
        path = project.root / "sfx" / f"scene_{index:02d}.mp3"
        stamp = _fingerprint(prompt, seconds)

        if project.is_cached(path) and cache.get(str(index)) == stamp:
            print(f"      ♻️  shot {index:02d} — cached")
            results[index] = path.resolve()
            return

        made = generate_sfx(prompt, seconds, path)
        if made:
            cache[str(index)] = stamp
            results[index] = made
            print(f"      ✅ shot {index:02d} — {prompt[:44]}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(render, wanted))

    ambience_path = None
    if ambience_prompt and not _disabled.is_set():
        path = project.root / "sfx" / "ambience.mp3"
        stamp = _fingerprint(ambience_prompt, MAX_SECONDS)
        if project.is_cached(path) and cache.get("ambience") == stamp:
            print("      ♻️  room tone — cached")
            ambience_path = path.resolve()
        else:
            ambience_path = generate_sfx(ambience_prompt, MAX_SECONDS, path)
            if ambience_path:
                cache["ambience"] = stamp
                print(f"      ✅ room tone — {ambience_prompt[:44]}")

    project.save()
    return {"shots": results, "ambience": ambience_path}


def sfx_clips(sounds: dict, timing: list[dict], total: float, cfg: Config) -> list:
    """Position the effects and the room tone on the timeline, ready to mix."""
    from moviepy import AudioFileClip, afx

    clips = []
    starts = {t["index"]: t["start"] for t in timing}

    for index, path in sounds.get("shots", {}).items():
        try:
            clip = AudioFileClip(str(path))
        except Exception:  # noqa: BLE001
            continue
        clip = clip.with_effects([
            afx.MultiplyVolume(cfg.sfx_volume),
            afx.AudioFadeIn(0.25),
            afx.AudioFadeOut(0.6),
        ])
        # A beat after the cut, so the sound feels like it belongs to the shot
        # rather than announcing it.
        clips.append(clip.with_start(starts.get(index, 0.0) + 0.15))

    ambience = sounds.get("ambience")
    if ambience:
        try:
            bed = AudioFileClip(str(ambience))
            if bed.duration < total:
                bed = bed.with_effects([afx.AudioLoop(duration=total)])
            else:
                bed = bed.subclipped(0, total)
            clips.append(
                bed.with_effects([
                    afx.MultiplyVolume(cfg.ambience_volume),
                    afx.AudioFadeIn(3.0),
                    afx.AudioFadeOut(4.0),
                ]).with_start(0)
            )
        except Exception as exc:  # noqa: BLE001
            print(f"   ⚠️  room tone skipped: {exc}")

    return clips
