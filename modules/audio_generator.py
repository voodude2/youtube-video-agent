"""
Narration — per-shot TTS
========================
The whole edit is driven by audio, not guesswork: each shot's line is
synthesised as its own file, its real duration is measured, and the picture is
cut to fit. That is why the timing lands instead of drifting the way a single
long voiceover split by character count does.

Backends: ElevenLabs (default) or Gemini TTS. Files are cached per shot, so
re-running after a script tweak only re-synthesises what changed.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from dotenv import load_dotenv

from config import ELEVENLABS_V3, Config

load_dotenv()

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_MODEL_ID = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")

# Ramp on each narration clip's edges, in seconds. See `build_narration_track`
# for why the in and out are different lengths.
#
# 50ms was measured, not guessed. Swept across one 15-shot cut, the energy in
# the first 30ms of a clip falls from 8.5% of its own peak to 4.5% at 50ms,
# while the consonant body at 60-120ms stays at 63.89% — completely untouched.
# Only past 80ms does the ramp start eating the consonant itself (63.89 → 62.47).
NARRATION_FADE_IN = float(os.getenv("NARRATION_FADE_IN", 0.050))
NARRATION_FADE_OUT = float(os.getenv("NARRATION_FADE_OUT", 0.015))
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"

# Documentary delivery: steady, low-affect, minimal vibrato.
#
# `speed` matters more than it looks. Left alone, this voice reads at about
# 185 words a minute; the genre sits at 130–150. Slowing the delivery is not a
# cosmetic preference — it is most of what makes narration sound considered
# rather than hurried.
VOICE_SETTINGS = {
    "stability": float(os.getenv("VOICE_STABILITY", 0.88)),
    "similarity_boost": float(os.getenv("VOICE_SIMILARITY", 0.85)),
    "style": float(os.getenv("VOICE_STYLE", 0.0)),
    "use_speaker_boost": True,
}


def _model_for(cfg: Config) -> str:
    """
    Which ElevenLabs model reads this.

    v3 is the only one that understands an audio tag, so a cut that asks for a
    tone has to use it. Everything else stays on the multilingual model, which
    is cheaper and has the speed control v3 does not.
    """
    if cfg.is_short and cfg.voice_tone.tag:
        return ELEVENLABS_V3
    return ELEVENLABS_MODEL_ID


def _voice_settings(cfg: Config) -> dict:
    """
    Voice settings for this cut.

    On v2 the lever is `speed`: a Short read at the documentary's 0.85 sounds
    like the narrator is stalling, because the words are being stretched over a
    shot that lasts two and a half seconds.

    v3 has no `speed`, no `style` and no speaker boost — its rate comes from
    the tag instead, and sending the extra fields is at best ignored. What it
    does take is `stability`, which the tone sets: a grave read wants less
    variation than a wry one.
    """
    if _model_for(cfg) == ELEVENLABS_V3:
        return {
            "stability": cfg.voice_tone.stability,
            "similarity_boost": VOICE_SETTINGS["similarity_boost"],
        }
    return {**VOICE_SETTINGS, "speed": cfg.pacing.voice_speed}


def _with_tone(text: str, cfg: Config) -> str:
    """Prefix the line with its audio tag. v3 reads it and does not speak it."""
    tag = cfg.voice_tone.tag if cfg.is_short else ""
    return f"{tag} {text}".strip() if tag else text

GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")
GEMINI_VOICE = os.getenv("GEMINI_VOICE", "Charon")

# How the narrator should sound. Steerable, because "documentary voice" covers
# everything from a hushed true-crime read to a brisk explainer.
VOICE_DIRECTION = os.getenv(
    "VOICE_DIRECTION",
    "You are the narrator of a serious documentary. Read in a calm, measured, "
    "slightly grave voice — unhurried, understated, never theatrical.",
)

# The same restraint, at speaking pace. A Short cannot afford the pauses the
# documentary read is built on, but it must not tip into hype either — the
# genre's authority is the whole reason the format works.
SHORTS_VOICE_DIRECTION = os.getenv(
    "SHORTS_VOICE_DIRECTION",
    "You are the narrator of a short documentary clip. Read at a natural, "
    "brisk speaking pace — direct and matter-of-fact, no pauses between "
    "sentences, no theatrics, no announcer energy. Land every sentence.",
)


def _direction(cfg: Config) -> str:
    base = SHORTS_VOICE_DIRECTION if cfg.is_short else VOICE_DIRECTION
    if cfg.is_short and cfg.voice_tone.tag:
        return f"{base} {cfg.voice_tone.direction}"
    return base

# Neither provider likes parallel calls from a small plan: ElevenLabs' lower
# tiers cap concurrent requests, and Gemini's free TTS allows three calls a
# minute. Gate each backend rather than discovering the limit through 429s.
_TTS_GATES = {
    "elevenlabs": threading.Semaphore(int(os.getenv("ELEVENLABS_CONCURRENCY", 2))),
    "gemini": threading.Semaphore(1),
}

# A backend that has run out of credit stays out for the rest of the process.
_dead_backends: set[str] = set()
_dead_lock = threading.Lock()


class _Pace:
    """
    Adaptive spacing between calls to one backend.

    Starts at full speed and only slows down once the provider actually says
    no. A paid Gemini key narrates twenty-five shots in under a minute; a free
    one allows three calls a minute, and without pacing the pool would fire
    twenty and collect seventeen 429s. Learning the limit from the first
    rejection serves both without a config flag.
    """

    def __init__(self, min_interval: float = 0.0, throttled_interval: float = 21.0):
        self.min_interval = min_interval
        self.throttled_interval = throttled_interval
        self._lock = threading.Lock()
        self._last = 0.0

    def slow_down(self) -> None:
        with self._lock:
            if self.min_interval < self.throttled_interval:
                self.min_interval = self.throttled_interval
                print(f"      🐢 rate limit hit — pacing calls "
                      f"{self.throttled_interval:.0f}s apart from here on")

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            gap = self.min_interval - (time.monotonic() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.monotonic()


_TTS_PACE = {
    "elevenlabs": _Pace(float(os.getenv("ELEVENLABS_INTERVAL", 0)), 3.0),
    # 21s ≈ 2.8 calls/minute, just under the free tier's three.
    "gemini": _Pace(float(os.getenv("GEMINI_TTS_INTERVAL", 0)), 21.0),
}


# ─────────────────────────────────────────────────────────────────────────────
#  Backends
# ─────────────────────────────────────────────────────────────────────────────
def _elevenlabs(
    text: str,
    out_path: Path,
    cfg: Config,
    previous_text: str = "",
    next_text: str = "",
) -> None:
    if not ELEVENLABS_API_KEY:
        raise EnvironmentError("ELEVENLABS_API_KEY is not set (see .env.example)")

    payload = {
        "text": _with_tone(text, cfg),
        "model_id": _model_for(cfg),
        "voice_settings": _voice_settings(cfg),
    }
    # Synthesising each shot in isolation is what makes a voiceover sound
    # clipped: every line restarts from a cold, neutral prosody. Handing the
    # model the surrounding sentences lets it carry intonation across the cut
    # without those words being spoken.
    #
    # v3 does not take them, and does not ignore them either — it rejects the
    # whole request with `unsupported_model`. Since a Short with a tone always
    # routes to v3, every one of them failed on the first call and fell through
    # to the other backend, which is why Shorts were quietly narrated by a
    # different voice than the one the run asked for.
    if _model_for(cfg) != ELEVENLABS_V3:
        if previous_text:
            payload["previous_text"] = previous_text
        if next_text:
            payload["next_text"] = next_text

    response = requests.post(
        ELEVENLABS_TTS_URL.format(voice_id=cfg.voice_id),
        headers={
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json=payload,
        timeout=180,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"ElevenLabs {response.status_code}: {response.text[:200]}"
            + (f" retry-after {response.headers['Retry-After']}s"
               if "Retry-After" in response.headers else "")
        )
    out_path.write_bytes(response.content)


def _gemini_tts(
    text: str,
    out_path: Path,
    cfg: Config,
    previous_text: str = "",
    next_text: str = "",
) -> None:
    """Gemini's TTS returns raw PCM; wrap it in a WAV container."""
    from google.genai import types

    from modules.gemini import client

    # Same idea as ElevenLabs' previous_text/next_text, expressed as direction.
    # Verified: the model does not read the context aloud.
    context = ""
    if previous_text:
        context += f'\nThe previous line, already recorded, was: "{previous_text}"'
    if next_text:
        context += f'\nThe line that follows will be: "{next_text}"'
    if context:
        context += "\nMatch their pace and tone. Do NOT speak those lines."

    direction = _direction(cfg)
    response = client().models.generate_content(
        model=GEMINI_TTS_MODEL,
        contents=(
            f"{direction}{context}\n\nSpeak only this:\n\n{text}"
            if context
            else f"{direction}\n\n{text}"
        ),
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=GEMINI_VOICE
                    )
                )
            ),
        ),
    )

    data = None
    for candidate in response.candidates or []:
        for part in candidate.content.parts or []:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                data = part.inline_data.data
    if not data:
        raise RuntimeError("Gemini TTS returned no audio")

    wav_path = out_path.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(data)
    if wav_path != out_path:
        out_path.write_bytes(wav_path.read_bytes())
        wav_path.unlink(missing_ok=True)


def _retry_after(exc: Exception) -> float | None:
    """Both providers tell us how long to wait — listen instead of guessing."""
    text = str(exc)
    for pattern in (
        r"retry in ([\d.]+)s",           # Gemini prose
        r"'retryDelay': '(\d+)s'",       # Gemini structured detail
        r"retry-after ([\d.]+)s",        # ElevenLabs header, captured above
    ):
        match = re.search(pattern, text)
        if match:
            return float(match.group(1)) + 2.0
    return None


def _is_rate_limited(exc: Exception) -> bool:
    text = str(exc)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "rate" in text.lower()


def _brief(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:110] + ("…" if len(text) > 110 else "")


def _is_hard_wall(exc: Exception) -> bool:
    """
    Out of credits or unauthorised — retrying cannot fix it. ElevenLabs answers
    an exhausted character quota with 401 `quota_exceeded`, which is easy to
    mistake for a rate limit and retry pointlessly on every remaining shot.
    """
    text = str(exc).lower()
    return "quota_exceeded" in text or "401" in text or "unauthorized" in text


def _kill_backend(backend: str, reason: str) -> None:
    with _dead_lock:
        if backend not in _dead_backends:
            _dead_backends.add(backend)
            print(f"      ⛔ {backend} TTS unavailable ({reason}) — "
                  f"using the fallback voice for the rest of the run")


def synthesize(
    text: str,
    out_path: Path,
    cfg: Config,
    attempts: int = 4,
    previous_text: str = "",
    next_text: str = "",
) -> Path:
    """One line of narration → one audio file, with real backoff and a fallback."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backends = (
        ["elevenlabs", "gemini"] if cfg.tts_backend == "elevenlabs"
        else ["gemini", "elevenlabs"]
    )

    last_error: Exception | None = None

    for backend in backends:
        with _dead_lock:
            if backend in _dead_backends:
                continue

        for attempt in range(attempts):
            try:
                # Both providers cap concurrency well below our worker count;
                # the gate and the pacer are what keep a burst from turning
                # into 429s.
                with _TTS_GATES[backend]:
                    _TTS_PACE[backend].wait()
                    if backend == "elevenlabs":
                        _elevenlabs(text, out_path, cfg, previous_text, next_text)
                    else:
                        _gemini_tts(text, out_path, cfg, previous_text, next_text)

                if out_path.stat().st_size > 1024:
                    return out_path.resolve()
                raise RuntimeError("empty audio response")

            except Exception as exc:  # noqa: BLE001
                last_error = exc

                if _is_hard_wall(exc):
                    _kill_backend(backend, _brief(exc))
                    break

                if _is_rate_limited(exc):
                    # Teach the pacer, so the rest of the run stops racing
                    # into the same wall.
                    _TTS_PACE[backend].slow_down()

                if attempt == attempts - 1:
                    break

                wait = _retry_after(exc)
                if wait is None:
                    # A free tier allows three calls a minute, so a rate-limit
                    # retry has to be measured in tens of seconds.
                    wait = (min(20 * 2 ** attempt, 90) if _is_rate_limited(exc)
                            else 2.0 * (attempt + 1))
                time.sleep(wait)

        print(f"      ↪ {backend} TTS failed ({_brief(last_error)})")

    raise RuntimeError(f"TTS failed for “{text[:40]}…”: {last_error}")


# ─────────────────────────────────────────────────────────────────────────────
#  Per-shot narration + timeline
# ─────────────────────────────────────────────────────────────────────────────
def _fingerprint(text: str, cfg: Config, context: str = "") -> str:
    # Everything that changes how the line comes out belongs in the key: the
    # words, the neighbouring lines (they steer intonation), the voice, and
    # the delivery settings. Leave the settings out and a re-run after tuning
    # stability quietly serves the old recording back.
    delivery = ",".join(f"{k}={v}" for k, v in sorted(_voice_settings(cfg).items()))
    raw = (f"{text}|{context}|{cfg.voice_id}|{cfg.tts_backend}|{_model_for(cfg)}"
           f"|{cfg.tone if cfg.is_short else ''}|{delivery}").encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def narrate_scenes(blueprint: dict, project, cfg: Config) -> list[dict]:
    """
    Synthesise every shot's line, then lay out the timeline.

    Returns a timing table: one entry per shot with `start`, `end`, `duration`,
    `audio_start` and the audio path — the single source of truth the editor
    and the caption generator both read from.
    """
    scenes = blueprint["scenes"]
    voices = project.state.setdefault("voice_cache", {})

    print(f"\n🎙  Narrating {len(scenes)} shots ({cfg.tts_backend}, voice {cfg.voice_id})\n")

    # An act break is a real pause in the read, so prosody should not carry
    # across it — but within an act, every line should sound like part of the
    # same breath.
    act_first = {a["first_shot"] for a in blueprint.get("acts", [])}
    spoken = [s for s in scenes if s["narration"].strip()]
    order = {s["index"]: i for i, s in enumerate(spoken)}

    def neighbours(scene: dict) -> tuple[str, str]:
        i = order[scene["index"]]
        previous = spoken[i - 1]["narration"].strip() if i > 0 else ""
        following = spoken[i + 1]["narration"].strip() if i + 1 < len(spoken) else ""
        if scene["index"] in act_first:
            previous = ""
        if i + 1 < len(spoken) and spoken[i + 1]["index"] in act_first:
            following = ""
        return previous, following

    failed: list[dict] = []

    def render(scene: dict, quiet: bool = False) -> bool:
        index = scene["index"]
        text = scene["narration"].strip()
        path = project.scene_audio_path(index)
        if not text:
            return True

        previous_text, next_text = neighbours(scene)
        stamp = _fingerprint(text, cfg, f"{previous_text}|{next_text}")
        if project.is_cached(path) and voices.get(str(index)) == stamp:
            print(f"      ♻️  shot {index:02d} — cached")
            return True

        try:
            synthesize(text, path, cfg,
                       previous_text=previous_text, next_text=next_text)
        except Exception as exc:  # noqa: BLE001
            # One shot must never take the whole film down with it.
            if not quiet:
                print(f"      ⚠️  shot {index:02d} not narrated yet ({_brief(exc)})")
            failed.append(scene)
            return False

        voices[str(index)] = stamp
        print(f"      ✅ shot {index:02d} ({path.stat().st_size / 1024:.0f} KB)")
        return True

    with ThreadPoolExecutor(max_workers=max(1, cfg.tts_workers)) as pool:
        list(pool.map(render, scenes))

    # Second pass, one at a time and unhurried: most first-pass failures are
    # rate limits, and they clear once nothing else is competing.
    if failed:
        retry, failed = failed, []
        print(f"\n      ⏳ retrying {len(retry)} shot(s) serially…")
        for scene in retry:
            time.sleep(3)
            render(scene)

    if failed:
        print(f"\n  ⚠️  {len(failed)} shot(s) have no narration and will play as "
              f"silent beats: {', '.join(str(s['index']) for s in failed)}")
        print("      Re-run with --resume once the TTS quota recovers; "
              "everything else is cached.")

    project.save()

    # ── Lay out the timeline from real audio durations ───────────────────
    from moviepy import AudioFileClip

    act_first_shots = {a["first_shot"] for a in blueprint.get("acts", [])}
    pacing = cfg.pacing
    timing: list[dict] = []
    cursor = 0.0

    for scene in scenes:
        index = scene["index"]
        path = project.scene_audio_path(index)

        if path.exists() and path.stat().st_size > 1024:
            with AudioFileClip(str(path)) as clip:
                speech = float(clip.duration)
            audio_file = str(path)
        else:
            # Silent beat: hold on the image for a breath.
            speech = pacing.silent_beat
            audio_file = ""

        # A shot needs a moment before the next line starts, and a longer one
        # when an act turns over. How long depends on the format: a Short's
        # gaps are a twentieth of a documentary's.
        gap = pacing.act_gap if index + 1 in act_first_shots else pacing.scene_gap
        lead_in = pacing.lead_in if audio_file else 0.0

        timing.append(
            {
                "index": index,
                "start": cursor,
                "audio_start": cursor + lead_in,
                "end": cursor + lead_in + speech + gap,
                "duration": lead_in + speech + gap,
                "speech": speech,
                "audio": audio_file,
            }
        )
        cursor += lead_in + speech + gap

    total = cursor

    # The ground truth, free, every run. A synthetic calibration is always a
    # little optimistic — it uses whatever sentence length the calibration
    # script happens to have, and real beats are shorter, so the per-line
    # overhead is proportionally larger. This is the rate that actually
    # happened, on the actual script, in the actual voice.
    speech = sum(t["speech"] for t in timing if t["audio"])
    spoken = sum(
        len(s["narration"].split()) for s in scenes
        if s["narration"].strip()
        and (project.scene_audio_path(s["index"]).exists())
    )
    if speech > 1 and spoken:
        observed = spoken / speech * 60
        project.state["observed_wpm"] = round(observed, 1)
        project.save()
        expected = cfg.words_per_minute
        drift = observed / expected - 1
        note = ""
        if abs(drift) > 0.08:
            # Name the variable this format actually reads. A long documentary
            # has no tone, so telling someone to set TONE_WPM_PLAIN sends them
            # to a setting that will not change anything.
            knob = (f"TONE_WPM_{cfg.tone.upper()}" if cfg.is_short
                    else "NARRATION_WPM")
            note = (f"  ← {abs(drift):.0%} {'slower' if drift < 0 else 'faster'} "
                    f"than budgeted; set {knob}={observed:.0f}")
        print(f"\n  📏 Read at {observed:.0f} wpm "
              f"(budgeted {expected:.0f}){note}")

    print(f"\n  ✅ Narration laid out: {int(total // 60)}:{int(total % 60):02d} total")
    return timing


def build_narration_track(
    timing: list[dict],
    project,
    total_duration: float,
    cfg: Config,
    sounds: dict | None = None,
):
    """Compose narration, sound effects, room tone and music into one track."""
    from moviepy import AudioFileClip, CompositeAudioClip, afx

    # Lines synthesised with `previous_text` do not begin at silence. Asked to
    # read a line as a continuation, ElevenLabs drops the natural lead-in and
    # opens on the consonant: measured on the same sentence, the first 100ms
    # reaches 1.8% of peak without the context and 44.3% with it, and the clip
    # comes back a third of a second shorter. That is the whole artefact — a
    # line arriving at half volume with no approach, which is heard as a glitch
    # on its first letter.
    #
    # Removing the context would fix it and bring back the clipped, line-by-line
    # read it was added to cure, so the ramp goes here instead. The fade-in is
    # long because the onset it has to cover is 60-100ms in; the fade-out is
    # short because nothing is wrong at that end and a long one would swallow
    # the last consonant of the line.
    clips = []
    for entry in timing:
        if not entry["audio"]:
            continue
        clip = AudioFileClip(entry["audio"])
        limit = clip.duration / 4
        fade_in, fade_out = min(NARRATION_FADE_IN, limit), min(NARRATION_FADE_OUT, limit)
        effects = []
        if fade_in > 0:
            effects.append(afx.AudioFadeIn(fade_in))
        if fade_out > 0:
            effects.append(afx.AudioFadeOut(fade_out))
        if effects:
            clip = clip.with_effects(effects)
        clips.append(clip.with_start(entry["audio_start"]))

    if not clips:
        raise RuntimeError("No narration audio was produced")

    if sounds:
        from modules.sfx import sfx_clips

        effects = sfx_clips(sounds, timing, total_duration, cfg)
        if effects:
            clips += effects
            print(f"   🔊 {len(effects)} sound layer(s) under the narration")

    if cfg.music and Path(cfg.music).exists():
        music = AudioFileClip(cfg.music)
        if music.duration < total_duration:
            music = music.with_effects([afx.AudioLoop(duration=total_duration)])
        else:
            music = music.subclipped(0, total_duration)

        gain = _bed_gain(cfg.music, clips, cfg)
        fade_in = min(cfg.pacing.music_fade_in, total_duration * 0.15)
        fade_out = min(4.0, total_duration * 0.25)
        effects = [
            afx.MultiplyVolume(gain),
            *_ducking(timing, total_duration, cfg),
            afx.AudioFadeIn(fade_in),
            afx.AudioFadeOut(fade_out),
        ]
        clips.append(music.with_effects(effects).with_start(0))
        print(f"   🎵 Music bed: {Path(cfg.music).name}, "
              f"{cfg.music_under_db:.0f} dB under the voice (gain {gain:.2f})")

    return CompositeAudioClip(clips).with_duration(total_duration)


def _rms(path: str | Path, seconds: float = 25.0) -> float:
    """Loudness of a file, as plain RMS. 0.0 if it cannot be read."""
    import numpy as np
    from moviepy import AudioFileClip

    try:
        with AudioFileClip(str(path)) as clip:
            frames = clip.subclipped(0, min(seconds, clip.duration)).to_soundarray(
                fps=22050
            )
    except Exception:  # noqa: BLE001
        return 0.0

    data = np.asarray(frames, dtype=np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return float(np.sqrt((data ** 2).mean())) if data.size else 0.0


def _bed_gain(music_path: str, narration_clips: list, cfg: Config) -> float:
    """
    Set the bed relative to the voice, not to a fixed fraction.

    `music_volume` was a flat multiplier, which only works when every bed
    arrives at the same level. Generated ones do not: this one came back at
    -16 dB RMS, and fourteen per cent of it landed about nineteen decibels
    under the narration — present, correlated, and inaudible. The next one
    would land somewhere else.

    Measuring both and solving for the gap makes it the same every time,
    whatever the bed happens to be.
    """
    import numpy as np

    bed = _rms(music_path)
    if bed <= 0:
        return cfg.music_volume

    voices = [_rms(clip.filename) for clip in narration_clips
              if getattr(clip, "filename", None)]
    voices = [v for v in voices if v > 0]
    if not voices:
        return cfg.music_volume

    voice = float(np.median(voices))
    target = voice * (10 ** (-cfg.music_under_db / 20))
    # Bounded: a silent bed must not be amplified into hiss, and a hot one
    # must not be dropped to nothing on one odd measurement.
    return float(min(1.0, max(0.02, target / bed)))


# How much louder the bed gets when nothing is being said.
MUSIC_LIFT = float(os.getenv("MUSIC_LIFT", 2.2))

# Below this, a gap is a breath, not a pause. Lifting into it produces an
# audible swell every few seconds — the pumping that makes a mix sound
# automated. A Short's gaps are 0.05s, so in practice it never lifts at all,
# and its bed simply sits at the one correct level throughout.
MIN_LIFT_GAP = float(os.getenv("MIN_LIFT_GAP", 0.55))

# How long the bed takes to come up and go back down again.
LIFT_RAMP = 0.18


def _ducking(timing: list[dict], total: float, cfg: Config) -> list:
    """
    Let the music breathe in the pauses, rather than ducking it under speech.

    Stated the other way round — a bed at full level that is pulled down every
    time the narrator starts — this is the same thing, but it is the wrong way
    to build it: the ducks are frequent and the lifts are rare, so you get many
    gain changes instead of few. Here the bed lives at its under-narration
    level and only rises where there is a real pause to rise into.

    Each lift is ramped at both ends. A step change in a music bed is audible
    as a click even at fourteen percent.
    """
    from moviepy import afx

    if not timing:
        return []

    # Where the voice actually is, merged into one list of busy spans.
    speech = [
        (entry["audio_start"], entry["audio_start"] + entry["speech"])
        for entry in timing if entry["audio"]
    ]
    if not speech:
        return []
    speech.sort()

    quiet: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in speech:
        if start - cursor >= MIN_LIFT_GAP:
            quiet.append((cursor, start))
        cursor = max(cursor, end)
    if total - cursor >= MIN_LIFT_GAP:
        quiet.append((cursor, total))

    if not quiet:
        return []

    effects = []
    for start, end in quiet:
        ramp = min(LIFT_RAMP, (end - start) / 3)
        # A half-power step at each edge, so the rise is in two stages rather
        # than one — enough to take the click off at this level.
        mid = MUSIC_LIFT ** 0.5
        effects += [
            afx.MultiplyVolume(mid, start_time=start, end_time=start + ramp),
            afx.MultiplyVolume(MUSIC_LIFT, start_time=start + ramp, end_time=end - ramp),
            afx.MultiplyVolume(mid, start_time=end - ramp, end_time=end),
        ]

    print(f"   🎚  music lifts in {len(quiet)} pause(s), "
          f"{cfg.music_volume:.0%} → {min(1.0, cfg.music_volume * MUSIC_LIFT):.0%}")
    return effects
