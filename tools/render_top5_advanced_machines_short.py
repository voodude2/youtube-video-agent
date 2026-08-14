#!/usr/bin/env python3
"""Render the minimalist Top 5 advanced physical machines Short."""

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
from tools.render_top5_advanced_technologies_short import write_captions as tech_write_captions

OUT = ROOT / "output" / "top-5-advanced-machines-short"
IMAGES = OUT / "images"
SCRIPT_PATH = OUT / "script.txt"
VOICE = OUT / "narration-liam.mp3"
WORDS_PATH = OUT / "word-timings.json"
CAPTIONS = OUT / "captions.ass"
MUSIC = OUT / "music.mp3"
FINAL = OUT / "top-5-advanced-machines-minimalist-vertical-60fps.mp4"
PACE = 1.43

SCENES = [
    ("scene_01_hook.png", "These are five", "push_fast", "none"),
    ("scene_02_atlas.png", "Number five", "pull", "flash"),
    ("scene_03_atlas_mechanics.png", "It lifts", "push_fast", "dip"),
    ("scene_04_atlas_work.png", "moves through", "pull", "flash"),
    ("scene_05_webb.png", "Number four", "push_fast", "dip"),
    ("scene_06_webb_deploy.png", "Eighteen mirror", "pull", "flash"),
    ("scene_07_webb_optics.png", "aligned as one", "push", "dip"),
    ("scene_08_lhc.png", "Number three", "pull", "flash"),
    ("scene_09_lhc_magnets.png", "chills magnets", "push_fast", "dip"),
    ("scene_10_lhc_collision.png", "smashes opposing", "push", "flash"),
    ("scene_11_iter.png", "Number two", "pull", "dip"),
    ("scene_12_iter_magnets.png", "fusion machine", "push_fast", "flash"),
    ("scene_13_iter_heat.png", "one hundred fifty", "pull", "dip"),
    ("scene_14_asml.png", "Number one ASML's", "push_fast", "flash"),
    ("scene_15_euv_source.png", "extreme-ultraviolet", "pull", "dip"),
    ("scene_16_asml_optics.png", "impossibly precise", "push_fast", "flash"),
    ("scene_17_chip_printing.png", "microscopic features", "push", "dip"),
    ("scene_18_outro.png", "Which machine", "pull", "flash"),
]

RANKS = [
    ("Number five", "NUMBER 5"),
    ("Number four", "NUMBER 4"),
    ("Number three", "NUMBER 3"),
    ("Number two", "NUMBER 2"),
    ("Number one ASML's", "NUMBER 1"),
]


def make_voice() -> None:
    if VOICE.exists() and VOICE.stat().st_size > 10_000:
        return
    load_dotenv(ROOT / ".env")
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY missing")
    response = requests.post(
        "https://api.elevenlabs.io/v1/text-to-speech/TX3LPaxmHKxFdv7VOQHJ",
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        json={
            "text": "[excited, precise engineering countdown] " + base.script_text(),
            "model_id": "eleven_v3",
            "voice_settings": {"stability": 0.36, "similarity_boost": 0.82, "speed": 1.12},
        },
        timeout=240,
    )
    response.raise_for_status()
    VOICE.write_bytes(response.content)


def make_music(seconds: float) -> None:
    if MUSIC.exists() and MUSIC.stat().st_size > 8192:
        return
    load_dotenv(ROOT / ".env")
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY missing")
    prompt = (
        "Clean modern technology documentary background music for a fast YouTube countdown. "
        "A familiar steady electronic beat, warm synth chords, simple bass pulse, restrained kick, snare and hi-hats, "
        "with a smooth conventional build toward the number-one reveal. Polished, accessible and unobtrusive. "
        "No vocals, no lyrics, no experimental sounds, no industrial noises, no mechanical ticking, no glitch effects, "
        "no unusual melody, no dramatic horror mood. Complete musical ending, not an abrupt cut."
    )
    response = requests.post(
        "https://api.elevenlabs.io/v1/music",
        headers={"xi-api-key": key, "Content-Type": "application/json"},
        json={"prompt": prompt, "music_length_ms": int((seconds + 1.2) * 1000)},
        timeout=300,
    )
    response.raise_for_status()
    MUSIC.write_bytes(response.content)


def write_captions(words: list[dict]) -> None:
    import tools.render_top5_advanced_technologies_short as tech
    old_captions, old_ranks = tech.CAPTIONS, tech.RANKS
    try:
        tech.CAPTIONS = CAPTIONS
        tech.RANKS = RANKS
        tech_write_captions(words)
    finally:
        tech.CAPTIONS, tech.RANKS = old_captions, old_ranks


def make_sfx(total: float, path: Path, ranges: list[tuple[float, float]]) -> None:
    rate = 48_000
    audio = np.zeros((math.ceil(total * rate), 2), np.float32)
    rng = np.random.default_rng(5001)

    def add(sig: np.ndarray, start: float, gain: float) -> None:
        pos = int(max(0, start) * rate)
        end = min(len(audio), pos + len(sig))
        if end > pos:
            audio[pos:end] += sig[:end-pos, None] * gain

    def tone(freq: float, seconds: float, decay: float) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)

    def whoosh(seconds: float = .09) -> np.ndarray:
        n = int(seconds * rate)
        return rng.normal(0, 1, n).astype(np.float32) * np.hanning(n).astype(np.float32)

    for i, (start, _) in enumerate(ranges):
        if i in (1, 4, 7, 10, 13):
            add(tone(52 + 2 * i, .40, 7.0), start, .19)
            add(tone(890, .075, 22), start + .012, .045)
        elif i:
            add(whoosh(), start - .02, .020)
    add(tone(1200, .18, 14), ranges[14][0], .035)
    add(tone(68, .55, 5), ranges[16][0], .10)
    peak = max(1.0, float(np.max(np.abs(audio))) / .88)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(rate); wav.writeframes(pcm.tobytes())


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
    base.SCENES = SCENES
    base.make_voice = make_voice
    base.make_music = make_music
    base.write_captions = write_captions
    base.make_sfx = make_sfx


if __name__ == "__main__":
    configure()
    base.render()
    manifest = json.loads((OUT / "render-manifest.json").read_text())
    manifest.update({
        "format": "top-five physical machines countdown",
        "visual_style": "minimalist graphite engineering sketch with muted cyan",
        "machines": ["Atlas", "James Webb", "Large Hadron Collider", "ITER", "ASML EXE:5000"],
    })
    (OUT / "render-manifest.json").write_text(json.dumps(manifest, indent=2))
