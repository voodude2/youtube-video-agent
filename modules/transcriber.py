"""
Word timing — forced alignment
==============================
Captions are only worth having if they sit exactly on the voice.

We already know precisely what was said: the script wrote it and the narrator
read it. So this does not *transcribe* — transcription re-guesses the words and
its guesses drift ("2013" vs "twenty thirteen", a swallowed article, a
misheard name), which is exactly how captions end up out of step. Instead it
**aligns** the known text to the audio, which can only ever return the words
the script contains, each with a real start and end.

Three levels, best first:
  1. stable-ts `align()`  — forced alignment against the script text
  2. Whisper `transcribe()` — if alignment fails outright
  3. length-weighted estimate — so captions still appear no matter what
"""

from __future__ import annotations

import re
import subprocess
import warnings

import numpy as np

from config import Config

SAMPLE_RATE = 16000

# Whisper wants a language code, the config carries a human name.
LANGUAGE_CODES = {
    "english": "en", "georgian": "ka", "russian": "ru", "spanish": "es",
    "french": "fr", "german": "de", "italian": "it", "portuguese": "pt",
    "polish": "pl", "turkish": "tr", "ukrainian": "uk", "arabic": "ar",
    "hindi": "hi", "japanese": "ja", "korean": "ko", "chinese": "zh",
}

_model = None
_aligner_ok = True


def language_code(language: str) -> str:
    key = (language or "english").strip().lower()
    return LANGUAGE_CODES.get(key, key[:2] if len(key) >= 2 else "en")


def _load(cfg: Config):
    """Load the alignment-capable model once, falling back to plain Whisper."""
    global _model, _aligner_ok
    if _model is not None:
        return _model

    try:
        import stable_whisper

        print(f"   ⏳ Loading aligner “{cfg.whisper_model}”…")
        _model = stable_whisper.load_model(cfg.whisper_model)
    except Exception as exc:  # noqa: BLE001
        import whisper

        print(f"   ⚠️  stable-ts unavailable ({exc}) — falling back to transcription")
        _aligner_ok = False
        _model = whisper.load_model(cfg.whisper_model)

    return _model


def _decode(path: str) -> np.ndarray:
    """
    Decode an audio file to the mono 16 kHz float array Whisper wants.

    Whisper would otherwise shell out to a bare `ffmpeg`, which is not on PATH
    here — the binary imageio ships is named for its version
    (`ffmpeg-macos-aarch64-v7.1`), so calling it by name fails. Decoding
    ourselves with the real executable path sidesteps that entirely.
    """
    import imageio_ffmpeg

    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-threads", "0",
            "-i", path,
            "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
            "-ar", str(SAMPLE_RATE), "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0


def _estimate(text: str, start: float, duration: float) -> list[dict]:
    """Length-weighted fallback: longer words get proportionally more time."""
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        return []

    weights = [len(w) + 1 for w in words]
    total = sum(weights)
    out, cursor = [], start
    for word, weight in zip(words, weights):
        span = duration * weight / total
        out.append({"word": word, "start": cursor, "end": cursor + span})
        cursor += span
    return out


def _align(model, audio: np.ndarray, text: str, cfg: Config) -> list[dict]:
    """Forced alignment — returns exactly the words in `text`, timed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.align(
            audio, text, language=language_code(cfg.language), verbose=None
        )

    if result is None:
        return []

    return [
        {"word": word.word.strip(), "start": float(word.start), "end": float(word.end)}
        for segment in result.segments
        for word in segment.words
        if word.word.strip()
    ]


def _transcribe(model, audio: np.ndarray, text: str) -> list[dict]:
    """Last resort before estimating: let Whisper guess the words itself."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.transcribe(
            audio, word_timestamps=True, initial_prompt=text,
            fp16=False, verbose=None,
        )

    segments = result["segments"] if isinstance(result, dict) else result.segments
    out = []
    for segment in segments:
        words = segment["words"] if isinstance(segment, dict) else segment.words
        for word in words:
            text_ = word["word"] if isinstance(word, dict) else word.word
            start = word["start"] if isinstance(word, dict) else word.start
            end = word["end"] if isinstance(word, dict) else word.end
            if text_.strip():
                out.append({"word": text_.strip(), "start": float(start), "end": float(end)})
    return out


def word_timings(blueprint: dict, timing: list[dict], cfg: Config) -> list[dict]:
    """Flat list of `{word, start, end, scene}` on the master timeline."""
    scenes = {s["index"]: s for s in blueprint["scenes"]}
    spoken = [t for t in timing if t["audio"]]
    if not spoken:
        return []

    print(f"\n⏱  Aligning captions across {len(spoken)} shots\n")

    try:
        model = _load(cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"   ⚠️  No alignment model ({exc}) — estimating caption timing")
        model = None

    words: list[dict] = []
    counts = {"aligned": 0, "transcribed": 0, "estimated": 0}

    for entry in timing:
        scene = scenes[entry["index"]]
        text = scene["narration"].strip()
        if not text or not entry["audio"]:
            continue

        offset = entry["audio_start"]
        expected = len(text.split())
        got: list[dict] = []
        how = "estimated"

        if model is not None:
            audio = _decode(entry["audio"])

            if _aligner_ok:
                try:
                    got = _align(model, audio, text, cfg)
                    how = "aligned"
                except Exception as exc:  # noqa: BLE001
                    print(f"      ⚠️  shot {entry['index']:02d} alignment failed ({exc})")

            # A wildly different word count means the alignment did not take.
            if not got or abs(len(got) - expected) > max(2, expected * 0.2):
                try:
                    guessed = _transcribe(model, audio, text)
                    if guessed and (not got or abs(len(guessed) - expected) < abs(len(got) - expected)):
                        got, how = guessed, "transcribed"
                except Exception as exc:  # noqa: BLE001
                    print(f"      ⚠️  shot {entry['index']:02d} transcription failed ({exc})")

        if not got:
            got = _estimate(text, 0.0, entry["speech"])
            how = "estimated"

        counts[how] += 1
        words.extend(
            {
                "word": w["word"],
                "start": offset + w["start"],
                "end": offset + w["end"],
                "scene": entry["index"],
            }
            for w in got
        )

    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    print(f"  ✅ {len(words)} words timed ({summary})")
    return words
