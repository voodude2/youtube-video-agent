"""
Reframe
-------
Turn a 16:9 clip into a 9:16 one without losing the thing worth watching.

A centre crop is the obvious approach and it is wrong for anything that moves.
A 1920x1080 frame cut to 9:16 keeps a 608-pixel-wide slice — under a third of
the width — so on a fight, a match, a chase, the subject spends most of the
clip outside the frame while the crop stares at the middle of the canvas.

So the crop follows the action. For each frame the difference from the previous
one is collapsed to a single row of column energy, and its centroid is where
things are happening. That signal is far too jittery to point a camera with, so
it is smoothed hard and rate-limited: a real operator pans smoothly and late,
never in twitches, and a crop that snaps to every flicker is more distracting
than one that misses the subject occasionally.

No model, no download, no API. It is arithmetic on frame differences.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Analysis runs on a tiny greyscale copy — the centroid of motion does not need
# pixels, and at full resolution this would read gigabytes to learn one number
# per frame.
ANALYSIS_W, ANALYSIS_H = 160, 90

# How much of the past each smoothed sample keeps. High, deliberately: the aim
# is a slow drift that arrives after the action, not a camera that chases it.
SMOOTHING = 0.94

# Hardest the crop may move, in fractions of the source width per frame. At
# 30fps this is a full pan across the frame in about four seconds.
MAX_STEP = 0.008


def _motion_centres(src: Path, width: int) -> list[float]:
    """Where the action is, per frame, as a fraction of the width (0…1)."""
    import numpy as np

    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(src), "-vf",
         f"scale={ANALYSIS_W}:{ANALYSIS_H}", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"],
        capture_output=True).stdout

    frames = np.frombuffer(raw, np.uint8)
    count = len(frames) // (ANALYSIS_W * ANALYSIS_H)
    frames = frames[:count * ANALYSIS_W * ANALYSIS_H].reshape(
        count, ANALYSIS_H, ANALYSIS_W).astype(np.float32)

    columns = np.arange(ANALYSIS_W) + 0.5
    centres = []
    previous = 0.5
    for i in range(count):
        if i == 0:
            centres.append(0.5)
            continue
        energy = np.abs(frames[i] - frames[i - 1]).sum(axis=0)
        total = energy.sum()
        # A still frame has no centroid worth having — hold the last one.
        centre = (float((energy * columns).sum() / total) / ANALYSIS_W
                  if total > 1e-3 else previous)
        centres.append(centre)
        previous = centre
    return centres


def _smooth(centres: list[float], keep: float, max_step: float) -> list[float]:
    """Heavy low-pass, then a hard speed limit. Both matter."""
    smoothed, value = [], centres[0] if centres else 0.5
    for c in centres:
        value = keep * value + (1.0 - keep) * c
        smoothed.append(value)

    limited, previous = [], smoothed[0] if smoothed else 0.5
    for v in smoothed:
        step = max(-max_step, min(max_step, v - previous))
        previous += step
        limited.append(previous)
    return limited


def to_vertical(src: Path, dst: Path, out_w: int = 1080, out_h: int = 1920,
                crf: int = 16, track: bool = True, scale: bool = True) -> Path:
    """
    Crop `src` to a 9:16 frame that follows the action, and write `dst`.

    `scale=False` leaves the result at the crop's own size — 608x1080 out of a
    1080p source. That is the right output when an upscaler runs next: doing a
    lanczos enlargement here and a neural one afterwards means the model spends
    its capacity reconstructing detail that lanczos already smeared, which is
    both slower and worse than handing it the original pixels.
    """
    from modules.upscale import _probe

    meta = _probe(src)
    w, h = meta["width"], meta["height"]
    crop_w = min(w, int(round(h * out_w / out_h)))
    crop_w -= crop_w % 2
    travel = w - crop_w

    # The crop offset changes every frame, and ffmpeg's `crop` takes an
    # expression rather than a table. Expressing a six-hundred-entry path as
    # nested `if(between(n,…))` terms produces a filter string ffmpeg simply
    # refuses. So the crop is done here instead, frame by frame, and ffmpeg is
    # left to do what it is good at: decode on one side, encode on the other.
    import numpy as np

    if track and travel > 0:
        centres = _smooth(_motion_centres(src, w), SMOOTHING, MAX_STEP)
        xs = [min(travel, max(0, int(round(c * w - crop_w / 2)))) for c in centres]
    else:
        xs = []

    default_x = travel // 2
    decode = subprocess.Popen(
        [FFMPEG, "-v", "error", "-i", str(src), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    encode = subprocess.Popen(
        [FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{crop_w}x{h}", "-r", f"{meta['fps']:.6f}", "-i", "-",
         "-i", str(src), "-map", "0:v", "-map", "1:a?",
         *(("-vf", f"scale={out_w}:{out_h}:flags=lanczos") if scale else ()),
         "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
         str(dst), "-y"], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_bytes = w * h * 3
    index = moves = 0
    previous_x = None
    try:
        while True:
            raw = decode.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            x = xs[index] if index < len(xs) else default_x
            if previous_x is not None and x != previous_x:
                moves += 1
            previous_x = x
            frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            encode.stdin.write(np.ascontiguousarray(frame[:, x:x + crop_w]).tobytes())
            index += 1
    finally:
        if encode.stdin:
            encode.stdin.close()
        encode.wait()
        decode.stdout.close()
        decode.wait()

    final = f"{out_w}x{out_h}" if scale else f"{crop_w}x{h}"
    print(f"   {w}x{h} → {final}  window {crop_w}px wide, "
          f"{'tracking the action' if xs else 'centred'}, "
          f"{index} frames, {moves} camera moves")
    return dst
