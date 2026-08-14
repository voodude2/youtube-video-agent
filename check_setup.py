#!/usr/bin/env python3
"""
Setup check
===========
Tells you, in one run, exactly what this machine and these API keys can do —
so a failed render is never a mystery.

    python check_setup.py

It makes one tiny real call per service. That costs a fraction of a cent on a
paid key and nothing on a free one.
"""

import os
import re

from dotenv import load_dotenv

load_dotenv()

OK, WARN, FAIL = "✅", "⚠️ ", "❌"

IMAGE_MODELS = [
    ("gemini-3.1-flash-image", "newest Flash image — the default"),
    ("gemini-2.5-flash-image", 'the original "Nano Banana"'),
    ("gemini-3-pro-image", '"Nano Banana Pro" — best quality'),
]


def configured(name: str) -> bool:
    """Placeholder values copied from .env.example are not real API keys."""
    value = os.getenv(name, "").strip().lower()
    return bool(value) and not value.startswith(("your_", "example", "placeholder"))


def line(status: str, label: str, detail: str = "") -> None:
    print(f"  {status} {label:<34} {detail}")


def tier_of(error: str) -> str:
    """Google reports which quota bucket served the request. That is the answer."""
    if "free_tier" in error:
        return "free tier"
    if "paid_tier" in error:
        return "paid tier"
    return "unknown tier"


# ─────────────────────────────────────────────────────────────────────────────
def check_gemini_text() -> bool:
    from modules.gemini import client

    model = os.getenv("WRITER_MODEL", "gemini-3.5-flash")
    try:
        client().models.generate_content(model=model, contents="say ok")
        line(OK, "Gemini text (script writer)", model)
        return True
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "Gemini text (script writer)", str(exc)[:90])
        return False


def check_gemini_images() -> bool:
    from google.genai import types

    from modules.gemini import client

    any_ok = False

    for model, note in IMAGE_MODELS:
        try:
            client().models.generate_content(
                model=model,
                contents="a red cube on a white background",
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="16:9"),
                ),
            )
            line(OK, model, note)
            any_ok = True
        except Exception as exc:  # noqa: BLE001
            text = str(exc)
            if "limit: 0" in text:
                line(FAIL, model, f"blocked — billing not active ({tier_of(text)})")
            elif "429" in text:
                line(WARN, model, "rate limited right now, but available")
                any_ok = True
            else:
                line(FAIL, model, text[:70])

    return any_ok


def check_gemini_tts() -> bool:
    from google.genai import types

    from modules.gemini import client

    model = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    voice = os.getenv("GEMINI_VOICE", "Charon")
    try:
        client().models.generate_content(
            model=model,
            contents="Testing.",
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                    )
                ),
            ),
        )
        line(OK, "Gemini TTS (fallback voice)", f"{model} / {voice}")
        return True
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        if "429" in text:
            line(WARN, "Gemini TTS (fallback voice)", "rate limited — 3 calls/min on free tier")
            return True
        line(FAIL, "Gemini TTS (fallback voice)", text[:70])
        return False


def check_elevenlabs() -> bool:
    import requests

    key = os.getenv("ELEVENLABS_API_KEY", "")
    if not configured("ELEVENLABS_API_KEY"):
        line(FAIL, "ElevenLabs (natural narrator)", "required key is not configured")
        return False

    voice = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    try:
        response = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
            headers={"xi-api-key": key, "Content-Type": "application/json"},
            json={
                "text": "This is a documentary narration test of moderate length.",
                "model_id": os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"),
            },
            timeout=60,
        )
    except requests.RequestException as exc:
        line(FAIL, "ElevenLabs (narrator)", f"network error: {str(exc)[:55]}")
        return False

    if response.status_code == 200:
        line(OK, "ElevenLabs (narrator)", f"voice {voice}")
        return True
    if "quota_exceeded" in response.text:
        line(FAIL, "ElevenLabs (natural narrator)", "out of narration credits")
    else:
        line(FAIL, "ElevenLabs (narrator)", f"{response.status_code}: {response.text[:60]}")
    return False


def check_local() -> None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        line(OK, "ffmpeg (encoding)", os.path.basename(exe))
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "ffmpeg (encoding)", str(exc)[:70])

    try:
        import whisper  # noqa: F401

        line(OK, "Whisper (caption timing)", os.getenv("WHISPER_MODEL", "base"))
    except Exception as exc:  # noqa: BLE001
        line(WARN, "Whisper (caption timing)", f"unavailable — captions will be estimated ({exc})")

    try:
        import moviepy  # noqa: F401

        line(OK, "MoviePy (the edit)", moviepy.__version__)
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "MoviePy (the edit)", str(exc)[:70])

    try:
        import torch

        if torch.cuda.is_available():
            line(OK, "Local AI acceleration", f"CUDA — {torch.cuda.get_device_name(0)}")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            line(OK, "Local AI acceleration", "Apple Metal / MPS")
        else:
            line(WARN, "Local AI acceleration", "CPU — works, but upscale/depth are slower")
    except Exception as exc:  # noqa: BLE001
        line(WARN, "Local AI acceleration", str(exc)[:70])


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "=" * 70)
    print("  Documentary Agent — setup check")
    print("=" * 70)

    print("\nRequired voice")
    eleven_ok = check_elevenlabs()

    gemini = configured("GEMINI_API_KEY")
    print("\nOptional Gemini automation")
    if gemini:
        text_ok = check_gemini_text()
        images_ok = check_gemini_images()
        gemini_tts_ok = check_gemini_tts()
    else:
        line(WARN, "Gemini API", "not configured — optional for ChatGPT/Codex workflow")
        text_ok = images_ok = gemini_tts_ok = False

    print("\nLocal")
    check_local()

    print("\n" + "-" * 70)
    if not gemini:
        print("  ChatGPT/Codex can still write the script and generate scene images")
        print("  in the conversation. The local web app's Gemini auto-writer is disabled.")
    elif images_ok:
        print("  Images will come from Gemini — character sheets and reference")
        print("  images work, so faces stay consistent across shots.")
    else:
        print("  No Gemini image model is reachable, so stills will fall back to")
        print("  the free Pollinations endpoint: slow, and it cannot accept")
        print("  reference images, so character consistency will be weaker.")
        print()
        print("  If you believe billing IS enabled, the key is almost certainly")
        print("  attached to a different Google Cloud project than the one you")
        print("  enabled it on. In AI Studio, open the key and check which")
        print("  project it belongs to, then enable billing on THAT project")
        print("  (or create a new key inside the project that already has it).")

    if not eleven_ok:
        print("\n  Natural narration is not ready. Add a real ElevenLabs API key")
        print("  in Settings before producing the final voice track.")
        if gemini_tts_ok:
            print("  Gemini TTS is reachable as a fallback, but it is not the")
            print("  natural narration workflow demonstrated in the tutorial.")

    if gemini and not text_ok:
        print("\n  Gemini's local-web auto-writer is unavailable. The ChatGPT/Codex")
        print("  conversation workflow can still prepare the project assets.")
    print("-" * 70 + "\n")


if __name__ == "__main__":
    main()
