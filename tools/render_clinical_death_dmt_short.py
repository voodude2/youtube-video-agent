#!/usr/bin/env python3
"""Render the clinical-death / DMT Short with flat smooth camera moves."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "output" / "clinical-death-dmt-short"
IMAGES = OUT / "images"
SCRIPT_PATH = OUT / "script.txt"
VOICE = OUT / "narration-liam.mp3"
WORDS_PATH = OUT / "word-timings.json"
CAPTIONS = OUT / "captions.ass"
MUSIC = OUT / "music.mp3"
FALLBACK_MUSIC = ROOT / "output" / "the-svalbard-breach" / "music.mp3"
FINAL = OUT / "clinical-death-dmt-fast-paced-final-v2-vertical-60fps.mp4"
FFMPEG = ROOT / ".venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"
PACE = 1.15
VOICE_TRIM_START = 0.0

SCENES = [
    ("scene_01_flatline.png", "When your heart stops", "push_fast", "none"),
    ("scene_02_brain_still_on.png", "your brain may not", "pull", "flash"),
    ("scene_03_tunnel.png", "Some survivors describe", "push_fast", "dip"),
    ("scene_04_out_of_body.png", "leaving the body", "pull", "flash"),
    ("scene_05_meeting_dead.png", "even meeting the dead", "push", "dip"),
    ("scene_06_dmt_molecule.png", "Then one molecule", "push_fast", "flash"),
    ("scene_06b_body_produces.png", "your body can produce", "pull", "dip"),
    ("scene_07_dmt_trip.png", "Give people DMT", "pull", "dip"),
    ("scene_07b_eerie_overlap.png", "eerily close", "push_fast", "flash"),
    ("scene_08_question.png", "So does your brain", "push_fast", "flash"),
    ("scene_09_rat_study.png", "In rats", "push", "dip"),
    ("scene_10_no_human_proof.png", "In humans", "pull", "flash"),
    ("scene_11_ketamine_closer.png", "And large comparisons", "push_fast", "dip"),
    ("scene_12_oxygen_loss.png", "The final vision", "pull", "flash"),
    ("scene_13_electrical_surge.png", "electrical surges", "push_fast", "dip"),
    ("scene_14_memory.png", "memory", "pull", "flash"),
    ("scene_15_collision.png", "and chemistry colliding", "push", "dip"),
    ("scene_16_eye_fade.png", "Not proof of an afterlife", "push_slow", "flash"),
    ("scene_16b_not_dmt_proof.png", "Not proof of DMT", "pull", "dip"),
    ("scene_16c_mystery.png", "Just a dying brain", "push_fast", "flash"),
]


def script_text() -> str:
    return re.sub(r"\s+", " ", SCRIPT_PATH.read_text().strip())


def probe_duration(path: Path) -> float:
    result = subprocess.run([str(FFMPEG), "-i", str(path)], capture_output=True, text=True)
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", result.stderr)
    if not match:
        raise RuntimeError(f"Cannot probe {path}")
    return int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])


def make_voice() -> None:
    if VOICE.exists() and VOICE.stat().st_size > 10_000:
        return
    from dotenv import load_dotenv
    import requests

    load_dotenv(ROOT / ".env")
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY missing")
    payload = {
        "text": "[tense] " + script_text(),
        "model_id": "eleven_v3",
        "voice_settings": {"stability": 0.38, "similarity_boost": 0.82, "speed": 1.10},
    }
    response = requests.post(
        "https://api.elevenlabs.io/v1/text-to-speech/TX3LPaxmHKxFdv7VOQHJ",
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        json=payload,
        timeout=240,
    )
    response.raise_for_status()
    VOICE.write_bytes(response.content)


def align_words() -> list[dict]:
    if WORDS_PATH.exists() and WORDS_PATH.stat().st_size > 100:
        return json.loads(WORDS_PATH.read_text())
    from config import Config
    from modules import transcriber

    cfg = Config(language="English", whisper_model="base")
    model = transcriber._load(cfg)
    words = transcriber._align(model, transcriber._decode(str(VOICE)), script_text(), cfg)
    if not words:
        raise RuntimeError("Forced alignment returned no words")
    WORDS_PATH.write_text(json.dumps(words, indent=2))
    return words


def norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def phrase_start(words: list[dict], phrase: str) -> float:
    target = [norm(x) for x in phrase.split()]
    source = [norm(x["word"]) for x in words]
    for i in range(len(source) - len(target) + 1):
        if source[i:i + len(target)] == target:
            return float(words[i]["start"])
    raise RuntimeError(f"Cannot locate phrase: {phrase}")


def shot_ranges(words: list[dict], total: float) -> list[tuple[float, float]]:
    starts = [phrase_start(words, phrase) for _, phrase, _, _ in SCENES]
    starts[0] = 0.0
    return [(start, starts[i + 1] if i + 1 < len(starts) else total)
            for i, start in enumerate(starts)]


def ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def ass_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def caption_chunks(words: list[dict]) -> list[list[dict]]:
    chunks, current = [], []
    for word in words:
        candidate = " ".join(x["word"] for x in current + [word])
        if current and (len(candidate) > 25 or word["start"] - current[0]["start"] > 1.35):
            chunks.append(current)
            current = []
        current.append(word)
        if word["word"].endswith((".", "?", "!", "…", ":")):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def write_captions(words: list[dict]) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Shorts,Arial,67,&H00F3F0E8,&H00F3F0E8,&H00120E0A,&H00000000,-1,0,0,0,100,100,0,0,1,6,1,2,80,80,315,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    cyan = r"{\c&H00B89C58&\fscx108\fscy108}"
    bone = r"{\c&H00F3F0E8&\fscx100\fscy100}"
    for chunk in caption_chunks(words):
        for active, word in enumerate(chunk):
            start = float(word["start"])
            end = float(chunk[active + 1]["start"] if active + 1 < len(chunk) else word["end"])
            if end <= start + .015:
                continue
            pieces = [
                (cyan if i == active else bone) + ass_escape(item["word"])
                for i, item in enumerate(chunk)
            ]
            events.append(
                f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Shorts,,0,0,0,,{' '.join(pieces)}"
            )
    CAPTIONS.write_text(header + "\n".join(events) + "\n")


def make_music(seconds: float) -> None:
    if MUSIC.exists() and MUSIC.stat().st_size > 8192:
        return
    from dotenv import load_dotenv
    import requests

    load_dotenv(ROOT / ".env")
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        return
    prompt = (
        "Instrumental background score for a fast-paced dark science documentary Short. "
        "Minimal pulse like a distant heartbeat, low sub bass, sparse dry percussion, "
        "faint clinical electronic texture and rising tension. Restrained monochrome mood, "
        "no vocals, no lyrics, no bright melody, no cinematic brass, no sudden loud hits. "
        "Clearly audible beneath narration, steady forward momentum, complete ending rather than a fade cut."
    )
    response = requests.post(
        "https://api.elevenlabs.io/v1/music",
        headers={"xi-api-key": key, "Content-Type": "application/json"},
        json={"prompt": prompt, "music_length_ms": int((seconds + 1.5) * 1000)},
        timeout=300,
    )
    response.raise_for_status()
    if len(response.content) > 8192:
        MUSIC.write_bytes(response.content)


def make_sfx(total: float, path: Path, ranges: list[tuple[float, float]]) -> None:
    rate = 48_000
    audio = np.zeros((math.ceil(total * rate), 2), np.float32)
    rng = np.random.default_rng(31)

    def add(sig: np.ndarray, start: float, gain: float = 1.0) -> None:
        pos = int(max(0, start) * rate)
        end = min(len(audio), pos + len(sig))
        if end > pos:
            audio[pos:end] += sig[:end-pos, None] * gain

    def tone(freq: float, seconds: float, decay: float) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)

    def whoosh(seconds: float = .10) -> np.ndarray:
        n = int(seconds * rate)
        raw = rng.normal(0, 1, n).astype(np.float32)
        return raw * np.hanning(n).astype(np.float32)

    for beat in (0.10, 0.72, 1.34):
        add(tone(45, .28, 9), beat, .20)
    for start, _ in ranges[1:]:
        add(whoosh(.09), start - .025, .025)
    add(tone(72, .55, 5), ranges[8][0], .10)
    peak = max(1.0, float(np.max(np.abs(audio))) / .88)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(rate); wav.writeframes(pcm.tobytes())


def render() -> None:
    make_voice()
    source_words = align_words()
    words = [
        {
            **word,
            "start": max(0.0, (float(word["start"]) - VOICE_TRIM_START) / PACE),
            "end": max(0.0, (float(word["end"]) - VOICE_TRIM_START) / PACE),
        }
        for word in source_words
    ]
    voice_duration = max(0.1, (probe_duration(VOICE) - VOICE_TRIM_START) / PACE)
    total = voice_duration + .40
    ranges = shot_ranges(words, total)
    write_captions(words)
    make_music(total)
    music = MUSIC if MUSIC.exists() and MUSIC.stat().st_size > 8192 else FALLBACK_MUSIC
    work = OUT / "render-work"
    work.mkdir(parents=True, exist_ok=True)
    sfx = work / "local-sfx.wav"
    make_sfx(total, sfx, ranges)

    inputs, filters = [], []
    for i, ((name, _, motion, arrival), (start, end)) in enumerate(zip(SCENES, ranges)):
        duration = end - start
        inputs += ["-loop", "1", "-t", f"{duration:.5f}", "-i", str(IMAGES / name)]
        frames = max(2, math.ceil(duration * 60))
        if motion == "pull":
            z = f"max(1.0,1.11-0.11*on/{frames})"
        elif motion == "push_fast":
            z = f"min(1.16,1.0+0.16*on/{frames})"
        elif motion == "push_slow":
            z = f"min(1.07,1.0+0.07*on/{frames})"
        else:
            z = f"min(1.11,1.0+0.11*on/{frames})"
        fade = {
            "none": "", "flash": ",fade=t=in:st=0:d=0.055:color=white",
            "dip": ",fade=t=in:st=0:d=0.075:color=black",
        }[arrival]
        filters.append(
            f"[{i}:v]scale=2400:4268:force_original_aspect_ratio=increase,crop=2400:4268,"
            f"zoompan=z='{z}':x='2*floor((iw-iw/zoom)/4)':y='2*floor((ih-ih/zoom)/4)':"
            f"d={frames}:s=2160x3840:fps=60,scale=1080:1920:flags=lanczos,"
            f"trim=duration={duration:.5f},setpts=PTS-STARTPTS{fade}[s{i}]"
        )
    filters.append("".join(f"[s{i}]" for i in range(len(SCENES))) +
                   f"concat=n={len(SCENES)}:v=1:a=0[base]")
    caption_filter_path = CAPTIONS.relative_to(ROOT).as_posix()
    filters.append(f"[base]ass={caption_filter_path}[video]")

    inputs += ["-i", str(VOICE), "-stream_loop", "-1", "-i", str(music), "-i", str(sfx)]
    vi, mi, si = len(SCENES), len(SCENES) + 1, len(SCENES) + 2
    filters.append(
        f"[{vi}:a]atrim=start={VOICE_TRIM_START:.5f},asetpts=PTS-STARTPTS,"
        f"atempo={PACE:.5f},volume=1.06,afade=t=in:st=0:d=0.03,"
        f"afade=t=out:st={voice_duration-.12:.3f}:d=0.12[voice]"
    )
    filters.append(
        f"[{mi}:a]atrim=0:{total:.5f},volume=0.13,afade=t=in:st=0:d=0.25,"
        f"afade=t=out:st={total-.65:.3f}:d=0.65[music]"
    )
    filters.append(f"[{si}:a]atrim=0:{total:.5f},volume=0.48[sfx]")
    filters.append(
        "[voice][music][sfx]amix=inputs=3:duration=longest:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=9[audio]"
    )

    cmd = [str(FFMPEG), "-y", *inputs, "-filter_complex", ";".join(filters),
           "-map", "[video]", "-map", "[audio]", "-t", f"{total:.5f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
           "-r", "60", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(FINAL)]
    subprocess.run(cmd, cwd=ROOT, check=True)
    (OUT / "render-manifest.json").write_text(json.dumps({
        "video": str(FINAL), "duration": total, "fps": 60, "pace": PACE,
        "captions": "forced-aligned word highlight", "camera_only": True,
        "depth": False, "parallax": False, "scenes": SCENES,
    }, indent=2))
    print(FINAL)


if __name__ == "__main__":
    render()
