#!/usr/bin/env python3
"""Build a vertical tutorial Short from a real Codex screen recording."""

from __future__ import annotations

import math
import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "chatgpt-youtube-tutorial"
CAPTURE_DIR = OUT / "capture"
TECH = ROOT / "output" / "top-5-advanced-technologies-short" / "top-5-advanced-technologies-minimalist-vertical-60fps.mp4"
GENERATED_DIR = ROOT / "output" / "simulation-theory-short" / "images"
GENERATED_CLIPS = [
    GENERATED_DIR / "Holographic_head_and_rotating_coin_202608140205.mp4",
    GENERATED_DIR / "Man_illuminates_holographic_cube_202608140205.mp4",
    GENERATED_DIR / "Energy_sphere_pulses_in_laboratory_202608140204.mp4",
]
VOICE = OUT / "narration-elevenlabs.mp3"
MUSIC = ROOT / "output" / "top-5-advanced-machines-short" / "music-clean-tech.wav"
FINAL = OUT / "how-i-make-youtube-shorts-with-chatgpt-vertical-60fps.mp4"
FFMPEG = ROOT / ".venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v7.1"
ASSETS = OUT / "render-assets"

W, H, FPS = 1080, 1920, 60
TOTAL = 55.54


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


BLACK = ROOT / "assets" / "fonts" / "Montserrat-Black.ttf"
SEMI = ROOT / "assets" / "fonts" / "Montserrat-SemiBold.ttf"


def rounded(draw: ImageDraw.ImageDraw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, width: int) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = word if not current else current + " " + word
        if draw.textbbox((0, 0), candidate, font=fnt)[2] <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def base_card(label: str, step: str, accent=(101, 234, 188, 255)):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rounded(d, (55, 115, 1025, 250), 42, (8, 11, 17, 238), (70, 78, 94, 255), 2)
    d.text((92, 145), step, font=font(BLACK, 37), fill=accent)
    d.text((92, 194), label, font=font(SEMI, 27), fill=(205, 211, 224, 255))
    return img, d


def make_overlays() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    img, d = base_card("NO PREMIERE. NO CAPCUT.", "I MADE THIS SHORT IN ONE CHAT")
    rounded(d, (70, 490, 1010, 1120), 44, (13, 17, 25, 246), (78, 88, 109, 255), 3)
    rounded(d, (115, 555, 965, 1010), 38, (36, 42, 53, 255))
    d.ellipse((145, 595, 215, 665), fill=(101, 234, 188, 255))
    d.text((169, 609), "AI", anchor="ma", font=font(BLACK, 18), fill=(5, 18, 15, 255))
    d.text((240, 600), "ChatGPT", font=font(BLACK, 28), fill="white")
    hook = "Turn one idea into a finished YouTube Short."
    for i, line in enumerate(wrap(d, hook, font(BLACK, 52), 700)):
        d.text((145, 710 + i * 72), line, font=font(BLACK, 52), fill="white")
    rounded(d, (145, 905, 460, 965), 24, (101, 234, 188, 255))
    d.text((302, 936), "WATCH THE PROCESS", anchor="mm", font=font(BLACK, 21), fill=(6, 21, 17, 255))
    img.save(ASSETS / "hook.png")

    img, d = base_card("START WITH THE OUTCOME", "STEP 1 — WRITE ONE CLEAR PROMPT")
    rounded(d, (70, 430, 1010, 1220), 44, (13, 17, 25, 248), (73, 84, 104, 255), 3)
    d.text((115, 485), "YOU", font=font(BLACK, 25), fill=(101, 234, 188, 255))
    rounded(d, (110, 545, 970, 1080), 34, (35, 41, 52, 255))
    prompt = (
        "Create a fast-paced YouTube Short about the five most futuristic "
        "technologies. Make it vertical, add captions, music, sound effects, "
        "and export at 60 FPS."
    )
    for i, line in enumerate(wrap(d, prompt, font(SEMI, 39), 760)):
        d.text((155, 610 + i * 59), line, font=font(SEMI, 39), fill=(242, 245, 250, 255))
    d.text((115, 1145), "↳ Be specific about pace, format and finish.", font=font(SEMI, 26), fill=(166, 177, 197, 255))
    img.save(ASSETS / "prompt.png")

    img, d = base_card("SCRIPT → SHOTS → ASSETS", "STEP 2 — LET THE AI BUILD")
    rounded(d, (70, 405, 1010, 1325), 44, (13, 17, 25, 248), (73, 84, 104, 255), 3)
    tasks = [
        ("✓", "Writing the hook and script", "COMPLETE"),
        ("✓", "Planning 18 vertical shots", "COMPLETE"),
        ("✓", "Generating consistent visuals", "COMPLETE"),
        ("●", "Building narration and captions", "WORKING"),
    ]
    y = 485
    for icon, title, state in tasks:
        rounded(d, (112, y, 968, y + 150), 28, (30, 36, 47, 255))
        d.ellipse((145, y + 43, 205, y + 103), fill=(101, 234, 188, 255) if icon == "✓" else (255, 191, 85, 255))
        d.text((175, y + 73), icon, anchor="mm", font=font(BLACK, 24), fill=(8, 20, 17, 255))
        d.text((235, y + 42), title, font=font(SEMI, 31), fill="white")
        d.text((235, y + 94), state, font=font(BLACK, 20), fill=(101, 234, 188, 255) if icon == "✓" else (255, 191, 85, 255))
        y += 185
    img.save(ASSETS / "build.png")

    img, d = base_card("VOICE + CAPTIONS + MUSIC + SFX", "STEP 3 — AUTOMATIC EDIT")
    rounded(d, (70, 420, 1010, 1260), 44, (13, 17, 25, 248), (73, 84, 104, 255), 3)
    rounded(d, (120, 500, 960, 690), 30, (30, 36, 47, 255))
    d.text((160, 548), "NARRATION", font=font(BLACK, 23), fill=(101, 234, 188, 255))
    bars = [32, 67, 44, 90, 58, 75, 40, 83, 52, 66, 35, 80, 46, 70]
    x = 160
    for value in bars:
        d.rounded_rectangle((x, 625 - value // 2, x + 23, 625 + value // 2), radius=8, fill=(235, 240, 248, 255))
        x += 50
    specs = [("9:16", "VERTICAL"), ("60", "FPS"), ("−14", "LUFS")]
    for i, (value, label) in enumerate(specs):
        x0 = 120 + i * 280
        rounded(d, (x0, 755, x0 + 250, 1010), 32, (30, 36, 47, 255))
        d.text((x0 + 125, 840), value, anchor="mm", font=font(BLACK, 60), fill=(101, 234, 188, 255))
        d.text((x0 + 125, 938), label, anchor="mm", font=font(BLACK, 22), fill="white")
    d.text((120, 1110), "Everything lands on the same timeline.", font=font(SEMI, 31), fill=(220, 226, 237, 255))
    img.save(ASSETS / "edit.png")

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rounded(d, (84, 1195, 996, 1435), 42, (9, 13, 20, 238), (101, 234, 188, 255), 3)
    d.text((540, 1270), "READY TO UPLOAD", anchor="mm", font=font(BLACK, 50), fill="white")
    d.text((540, 1355), "1080 × 1920  •  60 FPS", anchor="mm", font=font(BLACK, 28), fill=(101, 234, 188, 255))
    img.save(ASSETS / "finish.png")


def ass_time(seconds: float) -> str:
    cs = round(seconds * 100)
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def make_captions() -> Path:
    path = ASSETS / "captions.ass"
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial,62,&H00FFFFFF,&H00FFFFFF,&H00110D09,&H80000000,-1,0,0,0,100,100,0,0,1,6,1,2,78,78,270,1
Style: Step,Arial,42,&H00FFFFFF,&H00FFFFFF,&H00110D09,&H900B1019,-1,0,0,0,100,100,1,0,3,4,0,8,70,70,120,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    words = json.loads((OUT / "word-timings.json").read_text())
    chunks, current = [], []
    for word in words:
        candidate = " ".join(x["word"] for x in current + [word])
        if current and (len(candidate) > 27 or len(current) >= 5 or word["start"] - current[0]["start"] > 1.45):
            chunks.append(current)
            current = []
        current.append(word)
        if word["word"].endswith((".", "?", "!")):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)

    events = []
    cyan = r"{\c&H00BCEA65&\fscx108\fscy108}"
    white = r"{\c&H00FFFFFF&\fscx100\fscy100}"
    for chunk in chunks:
        for active, word in enumerate(chunk):
            start = float(word["start"])
            end = float(chunk[active + 1]["start"] if active + 1 < len(chunk) else word["end"])
            if end <= start + 0.015:
                continue
            text = " ".join((cyan if i == active else white) + item["word"] for i, item in enumerate(chunk))
            events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{text}")

    steps = [
        (0.00, 4.28, "HOW I MAKE YOUTUBE SHORTS WITH AI"),
        (4.28, 11.66, "STEP 1  •  PROMPT"),
        (11.66, 15.74, "STEP 2  •  SCRIPT + VISUALS"),
        (15.74, 23.14, "STEP 3  •  VOICE + CAPTIONS + SOUND"),
        (23.14, 28.10, "STEP 4  •  RENDER"),
        (28.10, 31.36, "STEP 5  •  REVIEW"),
        (31.36, 35.26, "PROJECT FOLDER  •  FINAL VIDEO"),
        (35.26, 39.96, "PROJECT FOLDER  •  YOUTUBE.TXT + SCRIPT"),
        (39.96, 42.08, "PROJECT FOLDER  •  GENERATED VISUALS"),
        (42.08, 44.84, "PROJECT FOLDER  •  AUDIO"),
        (44.84, 48.44, "PROJECT FOLDER  •  CAPTIONS + QA"),
        (48.44, 50.88, "ACTUAL AI-GENERATED VIDEO"),
        (50.88, TOTAL, "THIS TUTORIAL WAS CREATED ENTIRELY WITH AI"),
    ]
    events += [f"Dialogue: 1,{ass_time(a)},{ass_time(b)},Step,,0,0,0,,{text}" for a, b, text in steps]
    path.write_text(header + "\n".join(events) + "\n")
    return path


def make_sfx() -> Path:
    rate = 48_000
    audio = np.zeros((math.ceil(TOTAL * rate), 2), np.float32)
    rng = np.random.default_rng(420)

    def add(sig: np.ndarray, start: float, gain: float):
        p = int(start * rate)
        e = min(len(audio), p + len(sig))
        if e > p:
            audio[p:e] += sig[:e-p, None] * gain

    def hit(seconds=.45):
        t = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return np.sin(2 * np.pi * (72 - 30 * t) * t) * np.exp(-7 * t)

    def whoosh(seconds=.15):
        n = int(seconds * rate)
        return rng.normal(0, 1, n).astype(np.float32) * np.hanning(n).astype(np.float32)

    add(hit(.75), .02, .24)
    for t in (4.28, 9.80, 11.66, 15.74, 19.02, 23.14, 28.10, 31.36,
              35.26, 39.96, 42.08, 44.84, 48.44, 50.88, 53.18):
        add(whoosh(.16), max(0, t - .07), .035)
        add(hit(.38), t, .10)
    peak = max(1.0, float(np.max(np.abs(audio))) / .9)
    pcm = np.int16(np.clip(audio / peak, -1, 1) * 32767)
    path = ASSETS / "sfx.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    return path


def render() -> None:
    captures = [
        CAPTURE_DIR / "step-00-plan.mp4",
        CAPTURE_DIR / "step-01-prompt.mp4",
        CAPTURE_DIR / "step-02-script-visuals.mp4",
        CAPTURE_DIR / "step-03-automatic-edit.mp4",
        CAPTURE_DIR / "step-04-final-render.mp4",
        CAPTURE_DIR / "step-05-project-folder-fixed.mp4",
        CAPTURE_DIR / "step-05b-youtube-folder.mp4",
        CAPTURE_DIR / "step-05c-generated-visuals.mp4",
        CAPTURE_DIR / "step-05d-audio-folder.mp4",
        CAPTURE_DIR / "step-05e-captions-folder.mp4",
    ]
    for path in (*captures, TECH, *GENERATED_CLIPS, VOICE, MUSIC, FFMPEG):
        if not path.exists():
            raise FileNotFoundError(path)
    make_overlays()
    captions = make_captions()
    sfx = make_sfx()

    inputs = []
    for capture in captures:
        inputs += ["-i", str(capture)]
    inputs += ["-i", str(TECH)]
    for clip in GENERATED_CLIPS:
        inputs += ["-i", str(clip)]
    inputs += ["-i", str(VOICE), "-stream_loop", "-1", "-i", str(MUSIC), "-i", str(sfx)]

    filters = [
        "[0:v]trim=0:4.28,setpts=PTS-STARTPTS,crop=971:1726:580:68,scale=1080:1920:flags=lanczos,eq=brightness=0.03:saturation=1.06,drawbox=x=0:y=0:w=1080:h=250:color=0x171915:t=fill,drawbox=x=0:y=1620:w=1080:h=300:color=0x171915:t=fill,fps=60[s0]",
        "[1:v]trim=0:5.52,setpts=PTS-STARTPTS,crop=971:1726:580:68,scale=1080:1920:flags=lanczos,eq=brightness=0.03:saturation=1.06,drawbox=x=0:y=700:w=1080:h=235:color=0x171915:t=fill,fps=60[s1]",
        "[10:v]trim=0.20:2.06,setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos,drawbox=x=0:y=1490:w=1080:h=300:color=black:t=fill,fps=60[s2]",
        "[2:v]trim=0:4.08,setpts=PTS-STARTPTS,crop=971:1726:580:68,scale=1080:1920:flags=lanczos,eq=brightness=0.03:saturation=1.06,drawbox=x=0:y=300:w=1080:h=220:color=0x171915:t=fill,fps=60[s3]",
        "[3:v]trim=0:3.28,setpts=PTS-STARTPTS,crop=971:1726:580:68,scale=1080:1920:flags=lanczos,eq=brightness=0.03:saturation=1.06,fps=60[s4]",
        "[10:v]trim=34.00:38.12,setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos,drawbox=x=0:y=1490:w=1080:h=300:color=black:t=fill,fps=60[s5]",
        "[4:v]trim=0:4.96,setpts=PTS-STARTPTS,crop=971:1726:580:68,scale=1080:1920:flags=lanczos,eq=brightness=0.03:saturation=1.06,fps=60[s6]",
        "[10:v]trim=42.00:45.26,setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos,drawbox=x=0:y=1490:w=1080:h=300:color=black:t=fill,fps=60[s7]",
        "[5:v]trim=0:3.90,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s8]",
        "[6:v]trim=0:2.78,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s9]",
        "[5:v]trim=4.00:5.92,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s10]",
        "[7:v]trim=0:2.12,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s11]",
        "[8:v]trim=0:2.76,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s12]",
        "[9:v]trim=0:2.16,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s13]",
        "[5:v]trim=6.00:7.44,setpts=PTS-STARTPTS,crop=971:1726:350:68,scale=1080:1920:flags=lanczos,eq=brightness=0.04:saturation=1.04,fps=60[s14]",
        "[11:v]trim=1.00:3.44,setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos,fps=60[s15]",
        "[12:v]trim=1.40:3.70,setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos,fps=60[s16]",
        "[13:v]trim=1.00:3.36,setpts=PTS-STARTPTS,scale=1080:1920:flags=lanczos,fps=60[s17]",
        "[s0][s1][s2][s3][s4][s5][s6][s7][s8][s9][s10][s11][s12][s13][s14][s15][s16][s17]concat=n=18:v=1:a=0[base]",
        f"[base]ass='{captions.relative_to(ROOT).as_posix()}'[video]",
        f"[14:a]volume=1.06,afade=t=in:st=0:d=0.04,afade=t=out:st=55.20:d=0.30[voice]",
        f"[15:a]atrim=0:{TOTAL},volume=0.13,afade=t=in:st=0:d=0.25,afade=t=out:st=54.80:d=0.70[music]",
        f"[16:a]atrim=0:{TOTAL},volume=0.50[sfx]",
        "[voice][music][sfx]amix=inputs=3:duration=longest:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=8[audio]",
    ]
    # Normalize display aspect metadata before concat. Screen captures and
    # generated clips arrive with different SAR tags even after scaling.
    filters = [
        item.replace(",fps=60[s", ",setsar=1,fps=60[s")
        if ",fps=60[s" in item else item
        for item in filters
    ]
    cmd = [
        str(FFMPEG), "-y", *inputs, "-filter_complex", ";".join(filters),
        "-map", "[video]", "-map", "[audio]", "-t", str(TOTAL),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-r", "60",
        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(FINAL),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(FINAL)


if __name__ == "__main__":
    render()
