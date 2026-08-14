#!/usr/bin/env python3
"""Render the generated parody stills as a flat-camera 60fps Short."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output" / "tmnt-vs-iron-man-roast"
IMAGES = OUT / "images-funnier"
NARRATION = OUT / "narration-funnier-liam.mp3"
MUSIC = ROOT / "output" / "legion-vs-goose" / "music.mp3"
FINAL = OUT / "sewer-frogs-vs-armored-billionaire-smooth-camera-v4-60fps.mp4"
FFMPEG = ROOT / ".venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"

SCRIPT = (
    "Who wins: a billionaire with a nuclear toaster strapped to his back, or four sewer frogs whose "
    "combat diet is ninety percent mozzarella? First, the armored influencer. He owns enough technology "
    "to fight gods, but dresses like a sports car having a midlife crisis. The suit has missiles, lasers, "
    "and the battery life of an old iPhone. One software update, and he becomes a two-ton pigeon bench. "
    "Then we have four sewer frogs named after painters, armed with a broom, dinner forks, a jump rope, "
    "and one emotional-support pepperoni. Their strategy? Throw pizza at the man who can fly. Brilliant. "
    "NASA is calling. The fight begins. He hovers ten meters up and orders an espresso. The frogs "
    "immediately declare airspace unfair. He doesn't shoot them. He shoots the pizza. Suddenly, this isn't "
    "a fight. It's a funeral. Winner: the flying credit card. The sewer frogs crawl home to mourn thirty "
    "dollars of pepperoni. Like and comment: who gets publicly humiliated next?"
)

# Forced-aligned phrase boundaries from narration-liam.mp3.  Every visual beat
# changes on the first phoneme of the phrase it illustrates, not on a guessed
# equal division of the total duration.
SHOTS = [
    # Every file occurs exactly once. file, motion, start, end, arrival.
    ("scene_01_split.png",         "push",      0.00,  3.70, "none"),
    ("scene_09_mozzarella_gym.png","pull",      3.70,  8.66, "flash"),
    ("scene_02_costume.png",       "push_slow", 8.66, 13.26, "snap"),
    ("scene_10_sports_car.png",    "pull",     13.26, 16.46, "dip"),
    ("scene_03_battery.png",       "push",     16.46, 20.78, "red"),
    ("scene_11_pigeon_bench.png",  "pull",     20.78, 24.44, "flash"),
    ("scene_04_frogs.png",         "push_slow",24.44, 27.86, "dip"),
    ("scene_05_arsenal.png",       "pan_left", 27.86, 33.10, "snap"),
    ("scene_12_pizza_pitch.png",   "push_fast",33.10, 38.86, "flash"),
    ("scene_13_airspace_complaint.png","pull", 38.86, 46.18, "dip"),
    ("scene_07_pizza.png",         "push_fast",46.18, 49.35, "flash"),
    ("scene_08_funeral.png",       "push_slow",49.35, 52.26, "dip"),
    ("scene_14_credit_card.png",   "pull",     52.26, 58.50, "flash"),
    ("scene_15_roast_stage.png",   "push",     58.50, 62.46, "dip"),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def title_card(text: str, path: Path) -> None:
    canvas = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    face = font(86 if len(text) < 18 else 66)
    box = draw.textbbox((0, 0), text, font=face, stroke_width=0)
    tw, th = box[2] - box[0], box[3] - box[1]
    x, y = (1080 - tw) // 2, 1370
    pad_x, pad_y = 42, 24
    draw.rounded_rectangle(
        (x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y),
        radius=30, fill=(10, 10, 22, 210), outline=(78, 232, 255, 255), width=7,
    )
    draw.text((x, y), text, font=face, fill=(255, 205, 45, 255),
              stroke_width=7, stroke_fill=(38, 15, 75, 255))
    canvas.save(path)


def probe_duration(path: Path) -> float:
    cmd = [str(FFMPEG), "-i", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    import re
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", result.stderr)
    if not match:
        raise RuntimeError(f"Cannot read duration: {path}")
    return int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])


def make_voice() -> None:
    if NARRATION.exists() and NARRATION.stat().st_size > 10_000:
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import requests

    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY missing")
    voice_id = "TX3LPaxmHKxFdv7VOQHJ"  # Liam — energetic social creator
    payload = {
        "text": "[excited] " + SCRIPT,
        "model_id": "eleven_v3",
        "voice_settings": {"stability": 0.34, "similarity_boost": 0.82},
    }
    response = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        json=payload, timeout=240,
    )
    response.raise_for_status()
    NARRATION.write_bytes(response.content)


def make_sfx(total: float, out: Path) -> None:
    """A quiet local SFX bed: whooshes, battery beeps and comedy impacts."""
    rate = 48_000
    n = math.ceil(total * rate)
    audio = np.zeros((n, 2), np.float32)
    rng = np.random.default_rng(7)

    def add(signal: np.ndarray, start: float, pan: float = 0.0, gain: float = 1.0) -> None:
        pos = int(start * rate)
        end = min(n, pos + len(signal))
        if end <= pos:
            return
        sig = signal[:end - pos] * gain
        audio[pos:end, 0] += sig * math.sqrt((1 - pan) / 2)
        audio[pos:end, 1] += sig * math.sqrt((1 + pan) / 2)

    def whoosh(seconds: float = 0.18) -> np.ndarray:
        count = int(seconds * rate)
        noise = rng.normal(0, 1, count).astype(np.float32)
        # Smoothed noise reads as air rather than hiss.
        kernel = np.ones(21, np.float32) / 21
        smooth = np.convolve(noise, kernel, mode="same")
        env = np.sin(np.linspace(0, np.pi, count)) ** 1.8
        return smooth * env * 0.55

    def tone(freq: float, seconds: float, decay: float = 5.0) -> np.ndarray:
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)

    # Air transitions only at major structural turns; not every cut.
    for start, pan in [(3.66, .45), (8.62, -.35), (16.42, .35), (24.40, -.3),
                       (27.82, .3), (33.06, -.25), (38.82, .25), (46.14, 0),
                       (49.31, -.2), (52.22, .2), (58.46, 0)]:
        add(whoosh(), start, pan, 0.32)
    # Low-battery double beep.
    add(tone(880, .10, 7), 18.38, -.2, .16)
    add(tone(660, .16, 6), 19.30, .2, .15)
    # Pepperoni throw, pizza impact and winner sting.
    add(whoosh(.24), 34.15, .35, .45)
    add(tone(82, .40, 8) + .35 * tone(164, .40, 10), 47.44, 0, .32)
    add(tone(110, .55, 4), 50.78, 0, .15)
    add(tone(220, .55, 3) + .45 * tone(330, .55, 4), 52.26, 0, .18)

    peak = max(1.0, float(np.max(np.abs(audio))) / 0.88)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    with wave.open(str(out), "wb") as wav:
        wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def render() -> None:
    make_voice()
    voice_dur = probe_duration(NARRATION)
    total = max(62.46, voice_dur + 0.65)
    ds = [end - start for _, _, start, end, _ in SHOTS]
    work = OUT / "render-work"
    work.mkdir(parents=True, exist_ok=True)
    sfx = work / "local-sfx.wav"
    make_sfx(total, sfx)

    inputs, filters = [], []
    for i, ((name, motion, _, _, arrival), dur) in enumerate(zip(SHOTS, ds)):
        inputs += ["-loop", "1", "-t", f"{dur:.5f}", "-i", str(IMAGES / name)]
        frames = max(2, math.ceil(dur * 60))
        # Smoothstep gives zero velocity at both ends. Rendering the move at
        # 2160x3840 before a Lanczos downsample also hides zoompan's integer
        # coordinate rounding, which otherwise reads as a one-pixel wobble.
        u = "min(1,on/%d)" % (frames - 1)
        ease = f"(({u})*({u})*(3-2*({u})))"
        if motion == "pull":
            z = f"1.07-0.07*{ease}"
            x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)"
        elif motion == "pan_left":
            z = "1.055"; x = f"(iw-iw/zoom)*(1-{ease})"; y = "ih/2-(ih/zoom/2)"
        elif motion == "push_fast":
            z = f"1.0+0.09*{ease}"
            x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)"
        elif motion == "push_slow":
            z = f"1.0+0.045*{ease}"
            x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)"
        elif motion == "shake":
            # Kept as a compatibility alias, but deliberately contains no shake.
            z = f"1.0+0.06*{ease}"
            x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)"
        elif motion == "focus_right":
            z = f"1.28+0.07*{ease}"
            x = "iw-iw/zoom"; y = "ih/2-(ih/zoom/2)"
        else:
            z = f"1.0+0.06*{ease}"
            x = "iw/2-(iw/zoom/2)"; y = "ih/2-(ih/zoom/2)"
        arrival_fx = {
            "flash": ",fade=t=in:st=0:d=0.10:color=white",
            "dip":   ",fade=t=in:st=0:d=0.12:color=black",
            "red":   ",fade=t=in:st=0:d=0.10:color=0x6b0015",
            "snap":  "",
            "none":  "",
        }[arrival]
        filters.append(
            f"[{i}:v]scale=2400:4268:force_original_aspect_ratio=increase:flags=lanczos,crop=2400:4268,"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s=2160x3840:fps=60,"
            f"scale=1080:1920:flags=lanczos,"
            f"trim=duration={dur:.5f},setpts=PTS-STARTPTS{arrival_fx}[s{i}]"
        )

    # Straight cuts are the base; short transitions are added only at selected
    # comedy beats to avoid the over-processed look the user disliked.
    chain = "".join(f"[s{i}]" for i in range(len(SHOTS)))
    filters.append(f"{chain}concat=n={len(SHOTS)}:v=1:a=0[video]")

    inputs += ["-i", str(NARRATION), "-stream_loop", "-1", "-i", str(MUSIC), "-i", str(sfx)]
    music_idx = len(SHOTS) + 1
    voice_idx = len(SHOTS)
    sfx_idx = len(SHOTS) + 2
    filters.append(
        f"[{voice_idx}:a]volume=1.08,afade=t=in:st=0:d=0.04,afade=t=out:st={max(0, voice_dur-0.12):.3f}:d=0.12[voice]"
    )
    filters.append(
        f"[{music_idx}:a]atrim=0:{total:.5f},volume=0.115,afade=t=in:st=0:d=0.5,"
        f"afade=t=out:st={max(0,total-0.8):.3f}:d=0.8[music]"
    )
    filters.append(f"[{sfx_idx}:a]atrim=0:{total:.5f},volume=0.48[sfx]")
    filters.append("[voice][music][sfx]amix=inputs=3:duration=longest:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=9[audio]")

    cmd = [str(FFMPEG), "-y", *inputs, "-filter_complex", ";".join(filters),
           "-map", "[video]", "-map", "[audio]", "-t", f"{total:.5f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
           "-r", "60", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(FINAL)]
    subprocess.run(cmd, check=True)
    (OUT / "script-final.txt").write_text(SCRIPT + "\n")
    (OUT / "render-manifest.json").write_text(json.dumps({
        "video": str(FINAL), "duration": total, "fps": 60,
        "parallax": False, "depth": False, "micro_animation": False,
        "camera_only": True, "narrator": "Liam", "shots": SHOTS,
    }, indent=2))
    print(FINAL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("voice", "render"))
    args = parser.parse_args()
    make_voice() if args.command == "voice" else render()


if __name__ == "__main__":
    main()
