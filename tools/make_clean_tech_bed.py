#!/usr/bin/env python3
"""Create a clean, conventional documentary-tech music bed without an API call."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "top-5-advanced-machines-short" / "music-clean-tech.wav"
RATE = 48_000
DURATION = 58.7
BPM = 104.0
BEAT = 60.0 / BPM


def add(dst: np.ndarray, sig: np.ndarray, start: float, gain: float = 1.0, pan: float = 0.0) -> None:
    pos = max(0, int(start * RATE))
    end = min(len(dst), pos + len(sig))
    if end <= pos:
        return
    left = math.sqrt((1.0 - pan) * 0.5)
    right = math.sqrt((1.0 + pan) * 0.5)
    dst[pos:end, 0] += sig[: end - pos] * gain * left
    dst[pos:end, 1] += sig[: end - pos] * gain * right


def osc(freq: float, seconds: float, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    return np.sin(2.0 * np.pi * freq * t + phase).astype(np.float32)


def kick() -> np.ndarray:
    seconds = 0.34
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    phase = 2.0 * np.pi * (78.0 * t - 28.0 * t * t)
    body = np.sin(phase) * np.exp(-12.0 * t)
    click = np.sin(2.0 * np.pi * 150.0 * t) * np.exp(-42.0 * t)
    return (body + 0.18 * click).astype(np.float32)


def snare(rng: np.random.Generator) -> np.ndarray:
    seconds = 0.22
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    tone = np.sin(2.0 * np.pi * 185.0 * t)
    return (0.48 * noise * np.exp(-20.0 * t) + 0.30 * tone * np.exp(-15.0 * t)).astype(np.float32)


def hat(rng: np.random.Generator, open_hat: bool = False) -> np.ndarray:
    seconds = 0.16 if open_hat else 0.055
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    noise[1:] -= 0.88 * noise[:-1]
    return (noise * np.exp((-28.0 if open_hat else -70.0) * t)).astype(np.float32)


def bass(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    env = np.minimum(1.0, t / 0.018) * np.exp(-2.8 * t)
    sig = np.sin(2 * np.pi * freq * t) + 0.16 * np.sin(4 * np.pi * freq * t)
    return (sig * env).astype(np.float32)


def pluck(freq: float, seconds: float = 0.42) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    env = np.minimum(1.0, t / 0.009) * np.exp(-6.5 * t)
    sig = np.sin(2 * np.pi * freq * t) + 0.24 * np.sin(4 * np.pi * freq * t)
    return (sig * env).astype(np.float32)


def pad(freqs: tuple[float, float, float], seconds: float) -> np.ndarray:
    n = int(seconds * RATE)
    t = np.arange(n, dtype=np.float32) / RATE
    attack = np.minimum(1.0, t / 0.75)
    release = np.minimum(1.0, (seconds - t) / 0.85)
    env = np.clip(attack * release, 0.0, 1.0)
    sig = np.zeros(n, np.float32)
    for i, freq in enumerate(freqs):
        sig += 0.28 * np.sin(2 * np.pi * freq * t + i * 0.35)
        sig += 0.055 * np.sin(2 * np.pi * freq * 2.0 * t + i * 0.6)
    return (sig * env).astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(20260814)
    audio = np.zeros((math.ceil(DURATION * RATE), 2), np.float32)
    chord_bars = [
        (146.83, 174.61, 220.00),  # D minor
        (116.54, 146.83, 174.61),  # B-flat major
        (130.81, 174.61, 220.00),  # F major
        (130.81, 164.81, 196.00),  # C major
    ]
    roots = [73.42, 58.27, 65.41, 65.41]
    bar = BEAT * 4.0

    for bar_index, start in enumerate(np.arange(0.0, DURATION, bar)):
        chord = chord_bars[bar_index % 4]
        add(audio, pad(chord, bar + 0.2), float(start), 0.065, pan=(-0.12 if bar_index % 2 else 0.12))

    total_beats = int(DURATION / BEAT) + 1
    for beat_index in range(total_beats):
        start = beat_index * BEAT
        bar_index = beat_index // 4
        root = roots[bar_index % 4]
        if start < 4.7:
            add(audio, kick(), start, 0.20)
            if beat_index % 2 == 0:
                add(audio, pluck(root * 2), start + 0.035, 0.045, pan=-0.15)
            continue

        strength = 0.30 if start < 14.0 else 0.36 if start < 33.0 else 0.42
        if start >= 42.0:
            strength = 0.48
        add(audio, kick(), start, strength)
        add(audio, bass(root, BEAT * 0.85), start, 0.12 if start < 42.0 else 0.15)

        if beat_index % 4 in (1, 3):
            add(audio, snare(rng), start, 0.105 if start < 33.0 else 0.13)

        if start >= 14.0:
            for half in (0.0, BEAT * 0.5):
                add(audio, hat(rng), start + half, 0.022 if start < 42.0 else 0.029, pan=(-0.25 if half == 0 else 0.25))

        if start >= 24.0 and beat_index % 2 == 0:
            note = chord_bars[bar_index % 4][beat_index % 3]
            add(audio, pluck(note * 2), start + 0.03, 0.035 if start < 42.0 else 0.05, pan=0.18)

    # Tasteful downbeats for the five ranked reveals.
    for start in (4.99, 14.11, 24.06, 33.33, 42.57):
        add(audio, kick(), start, 0.52)
        add(audio, osc(880.0, 0.12) * np.exp(-20.0 * np.arange(int(0.12 * RATE)) / RATE), start, 0.025)

    # Natural outro instead of an abrupt cut.
    fade_start = int((DURATION - 2.0) * RATE)
    audio[fade_start:] *= np.linspace(1.0, 0.0, len(audio) - fade_start, dtype=np.float32)[:, None]
    peak = max(1.0, float(np.max(np.abs(audio))) / 0.92)
    pcm = np.int16(np.clip(audio / peak, -1.0, 1.0) * 32767)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm.tobytes())
    print(OUT)


if __name__ == "__main__":
    main()
