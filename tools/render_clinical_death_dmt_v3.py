#!/usr/bin/env python3
"""Render the evidence-focused clinical death / DMT Short v3."""

from __future__ import annotations

import json
import math
import os
import sys
import wave
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import render_clinical_death_dmt_short as base


OUT = ROOT / "output" / "clinical-death-dmt-short-v3"
IMAGES = OUT / "images"
SCRIPT_PATH = OUT / "script.txt"
VOICE = OUT / "narration-liam-intriguing.mp3"
WORDS_PATH = OUT / "word-timings.json"
CAPTIONS = OUT / "captions.ass"
MUSIC = OUT / "music.mp3"
FINAL = OUT / "clinical-death-dmt-evidence-v3-vertical-60fps.mp4"
PACE = 1.70
VOICE_TRIM_START = 12.45

SCENES = [
    ("scene_01_hook.png", "What if the light", "push_fast", "none"),
    ("scene_02_brain_flare.png", "When the heart stops", "pull", "flash"),
    ("scene_03_tunnel.png", "some survivors describe", "push_fast", "dip"),
    ("scene_04_out_of_body.png", "leaving the body", "pull", "flash"),
    ("scene_05_beings.png", "entering another realm", "push", "dip"),
    ("scene_06_biochemistry.png", "DMT is one", "push_fast", "flash"),
    ("scene_07_rat_arrest.png", "And in one rat experiment", "pull", "dip"),
    ("scene_08_shared_machinery.png", "That makes a final release", "push", "flash"),
    ("scene_13_missing_human.png", "it has never", "pull", "dip"),
    ("scene_09_thirteen.png", "Now the disturbing part", "push_fast", "flash"),
    ("scene_10_overlap.png", "Their reports overlapped", "pull", "dip"),
    ("scene_11_timelessness.png", "timelessness", "push", "flash"),
    ("scene_12_match.png", "That does not prove", "pull", "dip"),
    ("scene_14_uncertainty.png", "A newer rat study", "push_fast", "flash"),
    ("scene_15_final_door.png", "Chemical hallucination", "push_slow", "dip"),
]


def make_voice() -> None:
    if VOICE.exists() and VOICE.stat().st_size > 10_000:
        return
    load_dotenv(ROOT / ".env")
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY missing")
    performance = (
        "[low, intimate, unsettling curiosity; controlled urgency; clear science narration; "
        "whisper the opening question, then build intensity, brief pause before 'Now the disturbing part', "
        "and end with a quiet haunting challenge] "
    )
    response = requests.post(
        "https://api.elevenlabs.io/v1/text-to-speech/TX3LPaxmHKxFdv7VOQHJ",
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        json={
            "text": performance + base.script_text(),
            "model_id": "eleven_v3",
            "voice_settings": {"stability": 0.34, "similarity_boost": 0.84, "speed": 1.10},
        },
        timeout=240,
    )
    response.raise_for_status()
    VOICE.write_bytes(response.content)


def make_music(_: float) -> None:
    # Reuse the approved restrained dark-science bed; the new hook is driven
    # by custom SFX rather than risking another experimental music generation.
    if not MUSIC.exists() or MUSIC.stat().st_size < 8192:
        raise RuntimeError(f"Missing music bed: {MUSIC}")


def make_sfx(total: float, path: Path, ranges: list[tuple[float, float]]) -> None:
    rate = 48_000
    audio = np.zeros((math.ceil(total * rate), 2), np.float32)
    rng = np.random.default_rng(1975)

    def add(sig: np.ndarray, start: float, gain: float, pan: float = 0.0) -> None:
        pos = int(max(0.0, start) * rate)
        end = min(len(audio), pos + len(sig))
        if end <= pos:
            return
        left = math.sqrt((1.0 - pan) * 0.5)
        right = math.sqrt((1.0 + pan) * 0.5)
        audio[pos:end, 0] += sig[: end - pos] * gain * left
        audio[pos:end, 1] += sig[: end - pos] * gain * right

    def tone(freq: float, seconds: float, decay: float = 0.0) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        env = np.exp(-decay * t) if decay else np.ones_like(t)
        return (np.sin(2 * np.pi * freq * t) * env).astype(np.float32)

    def impact(seconds: float = 0.65) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        low = np.sin(2 * np.pi * (54.0 - 18.0 * t) * t) * np.exp(-5.2 * t)
        noise = rng.normal(0, 1, len(t)).astype(np.float32) * np.exp(-11.0 * t)
        return (low + 0.10 * noise).astype(np.float32)

    def reverse_whoosh(seconds: float = 0.48) -> np.ndarray:
        n = int(seconds * rate)
        noise = rng.normal(0, 1, n).astype(np.float32)
        env = np.linspace(0, 1, n, dtype=np.float32) ** 2
        return noise * env

    # Immediate audio hook: ECG beeps accelerate into a low drop.
    for at, gain in ((0.05, .09), (.52, .10), (.94, .12)):
        add(tone(1040, .11, 22), at, gain)
    add(reverse_whoosh(.52), .82, .030)
    add(impact(.85), 1.23, .24)
    add(tone(71, 1.05, 3.4), ranges[1][0], .14)

    # Scene transitions remain subtle; key evidence beats get stronger hits.
    for i, (start, _) in enumerate(ranges[1:], 1):
        n = int(.085 * rate)
        whoosh = rng.normal(0, 1, n).astype(np.float32) * np.hanning(n).astype(np.float32)
        add(whoosh, start - .025, .018, pan=(-.25 if i % 2 else .25))
    for idx, gain in ((6, .13), (8, .10), (9, .18), (12, .10), (13, .13), (14, .20)):
        add(impact(.58), ranges[idx][0], gain)
    add(tone(42, 1.4, 2.1), max(0, total - 3.0), .13)

    peak = max(1.0, float(np.max(np.abs(audio))) / .90)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def configure() -> None:
    base.OUT = OUT
    base.IMAGES = IMAGES
    base.SCRIPT_PATH = SCRIPT_PATH
    base.VOICE = VOICE
    base.WORDS_PATH = WORDS_PATH
    base.CAPTIONS = CAPTIONS
    base.MUSIC = MUSIC
    base.FINAL = FINAL
    base.PACE = PACE
    base.VOICE_TRIM_START = VOICE_TRIM_START
    base.SCENES = SCENES
    base.make_voice = make_voice
    base.make_music = make_music
    base.make_sfx = make_sfx


if __name__ == "__main__":
    configure()
    base.render()
    manifest = json.loads((OUT / "render-manifest.json").read_text())
    manifest.update({
        "version": "v3 evidence-focused",
        "claim_treatment": "rat cardiac-arrest increase + human plausibility + direct-evidence caveat + 2026 contradiction",
        "visual_style": "dark medical graphic-novel illustration",
        "generated_scenes": 15,
        "audio_hook": "accelerating ECG beeps, reverse whoosh, low impact",
    })
    (OUT / "render-manifest.json").write_text(json.dumps(manifest, indent=2))
