#!/usr/bin/env python3
"""Render the minimalist Top 5 advanced-technologies countdown Short."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import wave
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import render_clinical_death_dmt_short as base


OUT = ROOT / "output" / "top-5-advanced-technologies-short"
IMAGES = OUT / "images"
SCRIPT_PATH = OUT / "script.txt"
VOICE = OUT / "narration-liam-fast.mp3"
WORDS_PATH = OUT / "word-timings-fast.json"
CAPTIONS = OUT / "captions.ass"
MUSIC = OUT / "music.mp3"
FINAL = OUT / "top-5-advanced-technologies-minimalist-vertical-60fps.mp4"
PACE = 1.45

SCENES = [
    ("scene_01_hook.png", "These five technologies", "push_fast", "none"),
    ("scene_02_protein.png", "Number five", "pull", "flash"),
    ("scene_03_molecular.png", "predicts how proteins", "push", "dip"),
    ("scene_04_searchable.png", "biology", "push_fast", "flash"),
    ("scene_05_bci.png", "Number four", "pull", "dip"),
    ("scene_06_voice.png", "Electrodes decode", "push", "flash"),
    ("scene_07_expression.png", "intonation", "pull", "dip"),
    ("scene_08_crispr.png", "Number three", "push_fast", "flash"),
    ("scene_09_stem_cells.png", "Casgevy edits", "pull", "dip"),
    ("scene_10_blood_cells.png", "We are treating", "push", "flash"),
    ("scene_11_quantum_chip.png", "Number two", "pull", "dip"),
    ("scene_12_error_correction.png", "Willow crossed", "push_fast", "flash"),
    ("scene_13_quantum_scale.png", "add more physical", "push", "dip"),
    ("scene_14_fusion_chamber.png", "Number one fusion", "pull", "flash"),
    ("scene_15_fusion_compression.png", "lasers crush", "push_fast", "dip"),
    ("scene_16_fusion_output.png", "In 2025", "pull", "flash"),
    ("scene_17_fusion_reality.png", "It is not", "push", "dip"),
    ("scene_18_outro.png", "Which one changes", "push_fast", "flash"),
]

RANKS = [
    ("Number five", "NUMBER 5"),
    ("Number four", "NUMBER 4"),
    ("Number three", "NUMBER 3"),
    ("Number two", "NUMBER 2"),
    ("Number one fusion", "NUMBER 1"),
]


def clean_script() -> str:
    return re.sub(r"\s+", " ", SCRIPT_PATH.read_text().strip())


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
            "text": "[excited, crisp science countdown] " + clean_script(),
            "model_id": "eleven_v3",
            "voice_settings": {"stability": 0.34, "similarity_boost": 0.82, "speed": 1.11},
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
        "Instrumental score for a fast Top 5 future-technology YouTube Short. "
        "Minimal modern electronic pulse, dry ticking percussion, restrained sub bass, "
        "clean scientific atmosphere, five distinct impact accents for countdown entries, "
        "gradually increasing momentum toward a fusion-energy climax. No vocals, no lyrics, "
        "no bright pop melody, no cinematic brass. Cohesive full composition with a definite ending."
    )
    response = requests.post(
        "https://api.elevenlabs.io/v1/music",
        headers={"xi-api-key": key, "Content-Type": "application/json"},
        json={"prompt": prompt, "music_length_ms": int((seconds + 1.5) * 1000)},
        timeout=300,
    )
    response.raise_for_status()
    MUSIC.write_bytes(response.content)


def write_captions(words: list[dict]) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Shorts,Arial,65,&H00F4F0E7,&H00F4F0E7,&H00231E19,&H00000000,-1,0,0,0,100,100,0,0,1,6,1,2,80,80,300,1
Style: Rank,Arial,108,&H002A2520,&H002A2520,&H00F4F0E7,&H00000000,-1,0,0,0,100,100,2,0,1,5,2,8,70,70,215,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    cyan = r"{\c&H00B8A65A&\fscx108\fscy108}"
    bone = r"{\c&H00F4F0E7&\fscx100\fscy100}"
    for chunk in base.caption_chunks(words):
        for active, word in enumerate(chunk):
            start = float(word["start"])
            end = float(chunk[active + 1]["start"] if active + 1 < len(chunk) else word["end"])
            if end <= start + .015:
                continue
            pieces = [
                (cyan if i == active else bone) + base.ass_escape(item["word"])
                for i, item in enumerate(chunk)
            ]
            events.append(
                f"Dialogue: 1,{base.ass_time(start)},{base.ass_time(end)},Shorts,,0,0,0,,{' '.join(pieces)}"
            )
    for phrase, label in RANKS:
        start = base.phrase_start(words, phrase)
        end = start + 1.05
        animation = r"{\fad(45,150)\fscx135\fscy135\t(0,170,\fscx100\fscy100)\c&H002A2520&}"
        events.append(
            f"Dialogue: 2,{base.ass_time(start)},{base.ass_time(end)},Rank,,0,0,0,,{animation}{label}"
        )
    CAPTIONS.write_text(header + "\n".join(events) + "\n")


def make_sfx(total: float, path: Path, ranges: list[tuple[float, float]]) -> None:
    rate = 48_000
    audio = np.zeros((math.ceil(total * rate), 2), np.float32)
    rng = np.random.default_rng(50)

    def add(sig: np.ndarray, start: float, gain: float) -> None:
        pos = int(max(0, start) * rate)
        end = min(len(audio), pos + len(sig))
        if end > pos:
            audio[pos:end] += sig[:end-pos, None] * gain

    def tone(freq: float, seconds: float, decay: float) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)

    def whoosh(seconds: float) -> np.ndarray:
        n = int(seconds * rate)
        return rng.normal(0, 1, n).astype(np.float32) * np.hanning(n).astype(np.float32)

    for i, (start, _) in enumerate(ranges):
        if i in (1, 4, 7, 10, 13):
            add(tone(58 + (i * 1.8), .38, 7.5), start, .20)
            add(tone(730, .10, 18), start + .015, .055)
        elif i:
            add(whoosh(.085), start - .025, .022)
    add(tone(48, .58, 5), ranges[15][0], .12)
    peak = max(1.0, float(np.max(np.abs(audio))) / .88)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def configure_base() -> None:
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
    configure_base()
    base.render()
    manifest = json.loads((OUT / "render-manifest.json").read_text())
    manifest.update({
        "format": "top-five countdown",
        "visual_style": "minimalist graphite, warm paper, muted cyan accent",
        "countdown_labels": [label for _, label in RANKS],
    })
    (OUT / "render-manifest.json").write_text(json.dumps(manifest, indent=2))
