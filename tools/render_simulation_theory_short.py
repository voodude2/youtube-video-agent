#!/usr/bin/env python3
"""Render a flat-camera simulation-theory Short with forced-aligned captions."""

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

OUT = ROOT / "output" / "simulation-theory-short"
IMAGES = OUT / "images"
SCRIPT_PATH = OUT / "script.txt"
VOICE = OUT / "narration-liam.mp3"
WORDS_PATH = OUT / "word-timings.json"
CAPTIONS = OUT / "captions.ass"
MUSIC = ROOT / "output" / "holographic-principle" / "music.mp3"
FINAL = OUT / "simulation-theory-faster-paced-captioned-v3-60fps.mp4"
PACE = 1.15
FFMPEG = ROOT / ".venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"

SCENES = [
    ("scene_01_hook_mirror.png", "What if you are not real", "push_fast", "none"),
    ("scene_02_not_real.png", "and your entire life", "pull", "flash"),
    ("scene_03_reality_render.png", "computer", "push", "dip"),
    ("scene_03_brain_builds.png", "But your brain has never", "push", "dip"),
    ("scene_04_signals.png", "Your eyes send electrical", "pull", "flash"),
    ("scene_05_fake_room.png", "If a computer sent", "push_slow", "dip"),
    ("scene_06_worlds.png", "Now imagine future humans", "pull", "flash"),
    ("scene_07_odds.png", "If simulated people", "push", "dip"),
    ("scene_07b_probability.png", "the odds say", "pull", "flash"),
    ("scene_08_no_proof.png", "Before you panic", "pull", "flash"),
    ("scene_08b_zero_evidence.png", "and there is zero", "push_fast", "dip"),
    ("scene_09_speed_limit.png", "But physics does behave", "push_fast", "dip"),
    ("scene_10_packets.png", "Energy comes in", "pull", "flash"),
    ("scene_11_math.png", "Mathematics controls", "push_slow", "dip"),
    ("scene_12a_nature_code.png", "Maybe that is just", "pull", "flash"),
    ("scene_12_paused.png", "Or maybe", "push", "dip"),
    ("scene_12b_observer_eye.png", "someone just paused", "push_fast", "flash"),
    ("scene_13_test.png", "What would you do", "pull", "dip"),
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
        "text": "[serious] " + script_text(),
        "model_id": "eleven_v3",
        "voice_settings": {"stability": 0.42, "similarity_boost": 0.82},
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
        if current and (len(candidate) > 27 or word["start"] - current[0]["start"] > 1.55):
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
Style: Shorts,Arial,68,&H00FFFFFF,&H00FFFFFF,&H00100918,&H00000000,-1,0,0,0,100,100,0,0,1,6,1,2,85,180,310,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    # ASS colours are AABBGGRR; this is bright cyan, not RGB-order orange.
    cyan = r"{\c&H00FFF000&\fscx108\fscy108}"
    white = r"{\c&HFFFFFF&\fscx100\fscy100}"
    for chunk in caption_chunks(words):
        for active, word in enumerate(chunk):
            start = float(word["start"])
            end = float(chunk[active + 1]["start"] if active + 1 < len(chunk) else word["end"])
            # Forced alignment can occasionally assign two adjacent words the
            # exact same start. Skip the zero-length highlight instead of
            # extending it and drawing two subtitle events on top of each other.
            if end <= start + .015:
                continue
            pieces = []
            for i, item in enumerate(chunk):
                pieces.append((cyan if i == active else white) + ass_escape(item["word"]))
            text = " ".join(pieces)
            events.append(
                f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Shorts,,0,0,0,,{text}"
            )
    CAPTIONS.write_text(header + "\n".join(events) + "\n")


def make_sfx(total: float, path: Path, ranges: list[tuple[float, float]]) -> None:
    rate = 48_000
    audio = np.zeros((math.ceil(total * rate), 2), np.float32)
    rng = np.random.default_rng(19)

    def add(sig: np.ndarray, start: float, gain: float = 1.0) -> None:
        pos = int(start * rate)
        end = min(len(audio), pos + len(sig))
        if end > pos:
            audio[pos:end] += sig[:end-pos, None] * gain

    def tone(freq: float, seconds: float, decay: float) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)

    def glitch(seconds: float = .12) -> np.ndarray:
        n = int(seconds * rate)
        raw = rng.normal(0, 1, n).astype(np.float32)
        gate = ((np.arange(n) // 180) % 2).astype(np.float32)
        return raw * gate * np.linspace(1, 0, n, dtype=np.float32)

    add(tone(48, .9, 3.2), 0.0, .25)
    add(glitch(.22), ranges[1][0] - .04, .10)
    for start, _ in ranges[2:]:
        add(glitch(.10), max(0, start - .03), .035)
    add(tone(64, .55, 5), ranges[-4][0], .12)
    peak = max(1.0, float(np.max(np.abs(audio))) / .88)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(rate); wav.writeframes(pcm.tobytes())


def render() -> None:
    make_voice()
    source_words = align_words()
    words = [
        {**word, "start": float(word["start"]) / PACE, "end": float(word["end"]) / PACE}
        for word in source_words
    ]
    voice_duration = probe_duration(VOICE) / PACE
    total = voice_duration + .40
    ranges = shot_ranges(words, total)
    write_captions(words)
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
            z = f"max(1.0,1.10-0.10*on/{frames})"
        elif motion == "push_fast":
            z = f"min(1.15,1.0+0.15*on/{frames})"
        elif motion == "push_slow":
            z = f"min(1.07,1.0+0.07*on/{frames})"
        else:
            z = f"min(1.10,1.0+0.10*on/{frames})"
        fade = {
            "none": "", "flash": ",fade=t=in:st=0:d=0.09:color=white",
            "dip": ",fade=t=in:st=0:d=0.11:color=black",
        }[arrival]
        filters.append(
            # Animate on a 2x canvas, lock the crop to even pixels, then downsample.
            # This removes the one-pixel zoompan jitter visible at native resolution.
            f"[{i}:v]scale=2400:4268:force_original_aspect_ratio=increase,crop=2400:4268,"
            f"zoompan=z='{z}':x='2*floor((iw-iw/zoom)/4)':y='2*floor((ih-ih/zoom)/4)':"
            f"d={frames}:s=2160x3840:fps=60,scale=1080:1920:flags=lanczos,"
            f"trim=duration={duration:.5f},"
            f"setpts=PTS-STARTPTS{fade}[s{i}]"
        )
    filters.append("".join(f"[s{i}]" for i in range(len(SCENES))) +
                   f"concat=n={len(SCENES)}:v=1:a=0[base]")
    filters.append("[base]ass=output/simulation-theory-short/captions.ass[video]")

    inputs += ["-i", str(VOICE), "-stream_loop", "-1", "-i", str(MUSIC), "-i", str(sfx)]
    vi, mi, si = len(SCENES), len(SCENES) + 1, len(SCENES) + 2
    filters.append(
        f"[{vi}:a]atempo={PACE:.5f},volume=1.06,afade=t=in:st=0:d=0.03,"
        f"afade=t=out:st={voice_duration-.12:.3f}:d=0.12[voice]"
    )
    filters.append(f"[{mi}:a]atrim=0:{total:.5f},volume=0.10,afade=t=in:st=0:d=0.5,afade=t=out:st={total-.8:.3f}:d=0.8[music]")
    filters.append(f"[{si}:a]atrim=0:{total:.5f},volume=0.55[sfx]")
    filters.append("[voice][music][sfx]amix=inputs=3:duration=longest:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=9[audio]")

    cmd = [str(FFMPEG), "-y", *inputs, "-filter_complex", ";".join(filters),
           "-map", "[video]", "-map", "[audio]", "-t", f"{total:.5f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
           "-r", "60", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(FINAL)]
    subprocess.run(cmd, cwd=ROOT, check=True)
    (OUT / "render-manifest.json").write_text(json.dumps({
        "video": str(FINAL), "duration": total, "fps": 60, "pace": PACE,
        "captions": "forced-aligned word highlight",
        "camera_only": True, "depth": False, "parallax": False,
        "motion_working_resolution": "2160x3840", "scenes": SCENES,
    }, indent=2))
    print(FINAL)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "render"
    if command == "voice":
        make_voice()
    elif command == "align":
        make_voice(); align_words()
    else:
        render()
