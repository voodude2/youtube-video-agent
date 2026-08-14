"""
Loudness
========
Normalise a finished render to the loudness every platform is going to
normalise it to anyway.

YouTube plays everything back at roughly -14 LUFS. A file that arrives quieter
is left alone and simply sounds quiet next to the clip before it; a file that
arrives louder is turned down, and because the turning-down happens after
whatever limiting was baked in, a hot master ends up both quieter *and* flatter
than one that was mixed to the target. On Shorts, where clips play back to back
with no gap and no chance to reach for the volume, that difference is the
difference between sounding professional and sounding like an upload.

This runs ffmpeg's `loudnorm` (an EBU R128 implementation) in two passes: one to
measure, one to correct with the measurements in hand. Two passes matter — the
single-pass form works dynamically, riding the gain as it goes, which pumps.
Given real measurements it applies one linear gain to the whole track instead.

Video is stream-copied, so the picture is bit-identical and the pass costs
seconds rather than a re-encode.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

# What YouTube normalises to. TP is the true-peak ceiling — -1.5 dBTP leaves
# room for the encoder's own overshoot, which is why it is not 0.
TARGET_LUFS = -14.0
TARGET_TP = -1.5
TARGET_LRA = 11.0


def _ffmpeg() -> str | None:
    """The bundled imageio-ffmpeg binary, or whatever is on PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def measure(path: Path, ffmpeg: str | None = None) -> dict | None:
    """Run loudnorm's analysis pass and return its JSON, or None if it failed."""
    ffmpeg = ffmpeg or _ffmpeg()
    if not ffmpeg:
        return None

    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-vn",
            "-af", f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True,
    )
    # The JSON is the last object printed to stderr, after the filter's log.
    blocks = re.findall(r"\{[^{}]*\}", proc.stderr, re.S)
    for block in reversed(blocks):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if "input_i" in data:
            return data
    return None


def normalise(path: Path, quiet: bool = False) -> Path:
    """
    Bring `path` to -14 LUFS in place. Returns the same path.

    Any failure — no ffmpeg, an unparseable measurement, a non-zero exit — is
    reported and swallowed. A correctly cut video that is three decibels quiet
    is worth infinitely more than no video, so this never fails a run.
    """
    ffmpeg = _ffmpeg()
    if not ffmpeg:
        print("   🔇 ffmpeg not found — skipping loudness normalisation")
        return path

    stats = measure(path, ffmpeg)
    if not stats:
        print("   🔇 could not measure loudness — leaving the mix as rendered")
        return path

    measured_i = float(stats["input_i"])
    if not quiet:
        print(f"   🔊 measured {measured_i:.1f} LUFS, "
              f"true peak {float(stats['input_tp']):.1f} dBTP "
              f"→ normalising to {TARGET_LUFS:.0f} LUFS")

    # An all-silence track measures -inf and cannot be corrected into anything.
    if measured_i < -70:
        print("   🔇 track is effectively silent — nothing to normalise")
        return path

    filters = (
        f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}"
        f":measured_I={stats['input_i']}"
        f":measured_TP={stats['input_tp']}"
        f":measured_LRA={stats['input_lra']}"
        f":measured_thresh={stats['input_thresh']}"
        f":offset={stats['target_offset']}"
        ":linear=true:print_format=summary"
    )

    temp = path.with_name(f"{path.stem}.norm{path.suffix}")
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-loglevel", "error", "-y",
            "-i", str(path),
            "-map", "0", "-c:v", "copy",
            "-af", filters, "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(temp),
        ],
        capture_output=True, text=True,
    )

    if proc.returncode != 0 or not temp.exists() or temp.stat().st_size < 1024:
        print(f"   🔇 normalisation failed, keeping the original mix "
              f"({proc.stderr.strip()[:120]})")
        temp.unlink(missing_ok=True)
        return path

    temp.replace(path)
    return path
