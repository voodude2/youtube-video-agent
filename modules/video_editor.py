"""
The edit
========
Assembles the stills, the narration and the word timings into a finished
documentary:

  · directed Ken Burns — each shot gets the move the script asked for, eased,
    never linear, at comic-panel speed
  · comic-noir finishing — halftone screen, chromatic aberration, film grain,
    vignette, optional letterbox
  · crossfades / dips to black on act turns
  · title card, location & name lower thirds, comic speech bubbles
  · phrase captions locked to the voice, plus an .srt for YouTube

Everything is composited on an absolute timeline built from real audio
durations, so picture and voice cannot drift apart.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
from moviepy import (
    ColorClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    VideoClip,
    vfx,
)
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import (
    BLINK_DURATION,
    BLINK_EVERY,
    DEBUG_SAFE_AREA,
    LOOP_HZ,
    MOTION_INTENSITY,
    SAFE_AREAS,
    Config,
)
from modules.font_manager import get_font_path

# Transition and tail lengths live in `cfg.pacing` (config.PACING), because a
# Short needs different ones: a third the crossfade, a quarter-second tail
# instead of 1.6s of black, and no fade-up at all. Reading them off the config
# is what keeps a documentary's rhythm out of a Short and vice versa.


# ─────────────────────────────────────────────────────────────────────────────
#  Safe area
# ─────────────────────────────────────────────────────────────────────────────
class Safe(NamedTuple):
    """The rectangle nothing on screen may leave, in pixels."""

    left: int
    top: int
    right: int      # x of the right edge, not a width
    bottom: int     # y of the bottom edge

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def _safe(cfg: Config) -> Safe:
    """
    Where the player's own interface is not.

    On Shorts the bottom fifth carries the title, the channel and the
    description, and the right-hand edge carries the like/comment/share rail.
    Text placed there is not "a bit tight" — it is behind a button.
    """
    w, h = cfg.render.width, cfg.render.height
    box = SAFE_AREAS.get(cfg.orientation, SAFE_AREAS["landscape"])
    side = int(w * box["side"])
    return Safe(side, int(h * box["top"]), w - side, int(h * (1 - box["bottom"])))


def _safe_outline(cfg: Config, duration: float) -> ImageClip:
    """A visible safe-area box, for checking a render before uploading it."""
    box = _safe(cfg)
    img, draw = _plate(cfg)
    draw.rectangle([box.left, box.top, box.right - 1, box.bottom - 1],
                   outline=(255, 0, 128, 210), width=4)
    return _clip_from(img, duration, 0)


# ─────────────────────────────────────────────────────────────────────────────
#  Entry transitions (Shorts)
# ─────────────────────────────────────────────────────────────────────────────
# Applied to the finished frame rather than inside the layer compositing, so a
# parallax shot and a flat one behave identically and neither pays for it once
# the entry is over.
#
#   zoom   extra scale at t=0, decaying to 0
#   dx     horizontal offset at t=0, as a fraction of the extra room the zoom
#          bought — this is what makes a whip read as arriving from one side
#   blur   peak horizontal smear, as a fraction of frame width
#   flash  how far toward white the first frame is pushed
#   dur    how long the whole thing lasts
#
# The whips zoom much harder than they appear to. A translation can only use
# the room the zoom bought — at 12% that is six percent of the width per side,
# which is invisible. The smear is what actually reads as a whip; the zoom is
# there to give it somewhere to travel.
ENTRIES: dict[str, dict[str, float]] = {
    "snap_zoom":  {"zoom": 0.20, "dx": 0.00, "blur": 0.000, "flash": 0.00, "dur": 0.26},
    "whip_left":  {"zoom": 0.34, "dx": -1.00, "blur": 0.055, "flash": 0.00, "dur": 0.22},
    "whip_right": {"zoom": 0.34, "dx": 1.00, "blur": 0.055, "flash": 0.00, "dur": 0.22},
    "flash":      {"zoom": 0.06, "dx": 0.00, "blur": 0.000, "flash": 0.80, "dur": 0.16},
}

# Taps in the smear. Five is enough to stop it reading as five copies and
# cheap enough that a 0.22s entry costs nothing worth measuring.
_BLUR_TAPS = 5


def _smear(arr: np.ndarray, span: int) -> np.ndarray:
    """Average a few horizontally shifted copies — a directional blur."""
    w = arr.shape[1]
    index = np.arange(w)
    acc = np.zeros(arr.shape, dtype=np.float32)
    for i in range(_BLUR_TAPS):
        shift = int(-span / 2 + span * i / (_BLUR_TAPS - 1))
        # Clamped rather than wrapped: a roll would drag the far edge of the
        # picture in from the other side, which is the one artefact of a fake
        # whip that is unmistakable.
        acc += arr[:, np.clip(index + shift, 0, w - 1), :]
    return acc / _BLUR_TAPS


def _entry_frame(out: np.ndarray, spec: dict, t: float) -> np.ndarray:
    """
    Re-frame one frame partway through an entry animation.

    `k` runs 1 → 0 over the entry, quadratically, so the shot decelerates into
    place instead of sliding to a linear stop. Past the entry the frame is
    returned untouched and the shot costs nothing for the rest of its life.
    """
    k = 1.0 - t / spec["dur"]
    if k <= 0:
        return out
    k *= k

    h, w = out.shape[:2]
    zoom = 1.0 + spec["zoom"] * k
    crop_w, crop_h = w / zoom, h / zoom
    room_x = (w - crop_w) / 2

    x0 = room_x + spec["dx"] * k * room_x
    y0 = (h - crop_h) / 2
    box = (x0, y0, x0 + crop_w, y0 + crop_h)

    frame = np.asarray(Image.fromarray(out).resize((w, h), Image.BILINEAR, box=box))

    span = int(w * spec.get("blur", 0.0) * k)
    if span >= 2:
        return _smear(frame.astype(np.float32), span).astype(np.uint8)

    if spec["flash"] > 0:
        arr = frame.astype(np.float32)
        arr += (255.0 - arr) * (spec["flash"] * k)
        return arr.astype(np.uint8)

    return frame


# ─────────────────────────────────────────────────────────────────────────────
#  Stills
# ─────────────────────────────────────────────────────────────────────────────
def _resample(cfg: Config):
    return Image.LANCZOS if cfg.render.resample == "lanczos" else Image.BILINEAR


def _cover(
    img: Image.Image, width: int, height: int, cfg: Config, focus_x: float = 0.5
) -> Image.Image:
    """
    Fill the frame with no bars: scale to cover, then crop.

    `focus_x` is where the interesting part of the picture sits horizontally.
    It only matters when the crop is severe — turning a 16:9 still into a 9:16
    one throws away two thirds of the width, and a blind centre crop will
    happily cut the subject in half.
    """
    scale = max(width / img.width, height / img.height)
    img = img.resize(
        (max(width, int(img.width * scale)), max(height, int(img.height * scale))),
        _resample(cfg),
    )
    left = int((img.width - width) * min(max(focus_x, 0.0), 1.0))
    top = (img.height - height) // 2
    return img.crop((left, top, left + width, top + height))


def _chromatic(img: Image.Image, shift: int) -> Image.Image:
    """Nudge the red and blue channels apart — cheap print-misregistration feel."""
    if shift < 1:
        return img
    r, g, b = img.split()
    r = r.transform(r.size, Image.AFFINE, (1, 0, -shift, 0, 1, 0), Image.BILINEAR)
    b = b.transform(b.size, Image.AFFINE, (1, 0, shift, 0, 1, 0), Image.BILINEAR)
    return Image.merge("RGB", (r, g, b))


def _halftone(img: Image.Image, strength: float = 0.16, pitch: int = 4) -> Image.Image:
    """
    Overlay a fine dot screen. The dots ride the image's own luminance so they
    read as printing texture in the shadows rather than a flat pattern.
    """
    w, h = img.size
    ys, xs = np.mgrid[0:h, 0:w]
    # Two offset sine grids make a rounded dot lattice at ~45°.
    grid = (np.sin(xs / pitch * math.pi) * np.sin(ys / pitch * math.pi))
    grid = (grid + 1.0) / 2.0

    arr = np.asarray(img).astype(np.float32) / 255.0
    luma = arr.mean(axis=2)
    # Strongest in the mid-shadows, invisible in highlights and pure black.
    mask = (1.0 - luma) * luma * 4.0
    modulation = 1.0 + strength * mask * (grid - 0.5) * 2.0
    out = np.clip(arr * modulation[..., None], 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8))


def _prepare(path: Path, cfg: Config, headroom: float, focus_x: float = 0.5) -> np.ndarray:
    """
    Load a still, bake in the finishing look, and size it with `headroom`
    spare pixels so the camera move has somewhere to travel.
    """
    width = int(cfg.render.width * (1 + headroom))
    height = int(cfg.render.height * (1 + headroom))

    img = Image.open(path).convert("RGB")
    img = _cover(img, width, height, cfg, focus_x)

    if cfg.chromatic:
        img = _chromatic(img, max(1, round(cfg.render.width / 900)))
    if cfg.halftone:
        img = _halftone(img, pitch=max(3, round(cfg.render.width / 420)))

    return np.asarray(img)


# ─────────────────────────────────────────────────────────────────────────────
#  Motion
# ─────────────────────────────────────────────────────────────────────────────
def _ease(p: float) -> float:
    """Smoothstep — eases in and out, so a move never starts or stops abruptly."""
    p = min(max(p, 0.0), 1.0)
    return p * p * (3.0 - 2.0 * p)


# ── Micro-animation ──────────────────────────────────────────────────────────
def _weave(t: float, amount: float = 0.9) -> tuple[float, float]:
    """
    Film gate float: a sub-pixel wander of the whole frame.

    Real film never sits perfectly still in the gate. Under a second of
    watching it is invisible; over a minute it is the difference between
    "footage" and "a slideshow".
    """
    x = math.sin(t * 2.31) * 0.6 + math.sin(t * 5.77) * 0.4
    y = math.sin(t * 1.87 + 1.3) * 0.6 + math.sin(t * 4.19 + 0.7) * 0.4
    return x * amount, y * amount


def _breath(t: float) -> float:
    """A slow rise and fall — roughly one breath every four seconds."""
    return math.sin(t * math.pi / 2.0)


def _motion_state(
    t: float, duration: float, rhythm: str, states: int, seed: int
) -> tuple[int, float]:
    """
    Which alternate state is showing at time `t`, and how strongly (0–1).

    Three rhythms cover almost everything a still needs:
      blink  at rest, with a quick return every few seconds
      loop   continuous back and forth — typing, a cursor, a turning page
      once   one deliberate action partway through the shot
    """
    if states <= 0:
        return 0, 0.0

    if rhythm == "loop":
        # One full cycle per 1/LOOP_HZ seconds, split evenly between the base
        # state and each alternate. Holding each briefly reads as movement;
        # sliding continuously between them would just read as a blur.
        slots = states + 1
        period = 1.0 / max(LOOP_HZ, 0.1)
        slot = (t / period * slots) % slots
        index = int(slot) - 1
        if index < 0:
            return 0, 0.0

        # Trapezoid: up, hold, down — so keys press rather than flicker.
        edge = slot - int(slot)
        if edge < 0.25:
            strength = _ease(edge / 0.25)
        elif edge > 0.75:
            strength = 1.0 - _ease((edge - 0.75) / 0.25)
        else:
            strength = 1.0
        return min(index, states - 1), strength

    if rhythm == "build":
        # Step through the states in order and stay on the last one. For
        # anything that accumulates — a swarm growing, a crowd filling a
        # square — going back to the start would undo the point.
        start = duration * 0.18
        span = max(0.7, (duration * 0.70) / states)
        if t < start:
            return 0, 0.0
        index = min(states - 1, int((t - start) / span))
        into = (t - start) - index * span
        # Each step arrives quickly: a count that fades up reads as a blur.
        return index, _ease(min(1.0, into / 0.12))

    if rhythm == "once":
        # A single action about two fifths in, held, then released.
        #
        # Deliberately close to a hard cut. A "once" usually means something
        # enters the frame — a hand takes hold of the gavel — and dissolving
        # into that shows both states at the same time, which reads as a ghost
        # rather than a movement. Two frames is enough to avoid a jolt.
        start = duration * 0.38
        attack, hold, release = 0.06, min(1.4, duration * 0.25), 0.10
        if t < start:
            return 0, 0.0
        if t < start + attack:
            return 0, _ease((t - start) / attack)
        if t < start + attack + hold:
            return 0, 1.0
        fade = 1.0 - (t - start - attack - hold) / release
        return 0, max(0.0, fade)

    # blink — irregular but deterministic, so a re-render is identical
    rng = random.Random(seed)
    cursor = rng.uniform(0.7, 2.4)
    while cursor < t + BLINK_EVERY[1]:
        if cursor <= t < cursor + BLINK_DURATION:
            phase = (t - cursor) / BLINK_DURATION
            # Down fast, hold shut, up a little slower — how a lid moves.
            if phase < 0.3:
                strength = _ease(phase / 0.3)
            elif phase < 0.6:
                strength = 1.0
            else:
                strength = 1.0 - _ease((phase - 0.6) / 0.4)
            return 0, strength
        cursor += rng.uniform(*BLINK_EVERY)
    return 0, 0.0


def _flicker(t: float, seed: int) -> float:
    """A nervous, electrical wobble — CRTs, failing fluorescents."""
    rng = random.Random(seed)
    base = rng.random() * 10
    wobble = (
        math.sin((t + base) * 11.3) * 0.5
        + math.sin((t + base) * 27.1) * 0.3
        + math.sin((t + base) * 3.7) * 0.2
    )
    return 1.0 + wobble * 0.13


def _glow(t: float, seed: int) -> float:
    """
    A slow swell instead of a wobble.

    A monitor lighting a dark room does not stutter; it brightens and dims as
    what is on it changes. Slower and deeper than flicker, and it reads as the
    screen doing something rather than the power failing.
    """
    rng = random.Random(seed)
    base = rng.random() * 10
    swell = (
        math.sin((t + base) * 0.9) * 0.6
        + math.sin((t + base) * 2.3) * 0.3
        + math.sin((t + base) * 5.1) * 0.1
    )
    return 1.0 + swell * 0.22


def _screen_weight(frame: np.ndarray) -> np.ndarray:
    """
    How much each pixel behaves like a lit screen.

    Brightness alone catches white walls and paper as readily as monitors.
    Screens in this kind of image are bright *and* strongly coloured, so
    weighting by saturation as well keeps the effect on the glowing surfaces
    where it belongs — and it follows them automatically as the camera moves,
    with no mask to keep in register.
    """
    arr = frame.astype(np.float32) / 255.0
    luma = arr.mean(axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    bright = np.clip((luma - 0.30) / 0.55, 0.0, 1.0)
    coloured = np.clip((chroma - 0.06) / 0.30, 0.0, 1.0)
    return bright * (0.35 + 0.65 * coloured)


def _apply_light(frame: np.ndarray, factor: float, weight: np.ndarray) -> np.ndarray:
    """Push the lit surfaces up or down without touching the shadows."""
    if abs(factor - 1.0) < 1e-3:
        return frame
    arr = frame.astype(np.float32)
    return np.clip(arr * (1.0 + (factor - 1.0) * weight[..., None]), 0, 255).astype(
        np.uint8
    )


def _particle_layer(size: tuple[int, int], t: float, seed: int, count: int = 42):
    """Slow motes drifting through the air, drawn straight onto the frame."""
    width, height = size
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    rng = random.Random(seed)

    for _ in range(count):
        speed = rng.uniform(0.012, 0.05)
        drift = rng.uniform(-0.01, 0.01)
        x0, y0 = rng.random(), rng.random()
        radius = rng.uniform(0.9, 2.6) * (width / 1920)
        alpha = int(rng.uniform(28, 80))

        x = ((x0 + drift * t) % 1.0) * width
        y = ((y0 + speed * t) % 1.0) * height
        draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                     fill=(235, 240, 245, alpha))

    return overlay


def _camera_path(motion: str, p: float) -> tuple[float, float, float]:
    """
    Where the virtual camera is at progress `p`: (x, y, push).

    x and y are in [-1, 1] — fractions of however much room the shot has to
    slide, not absolute pixels, so a move can never run off the plate. `push`
    is in [0, 1]: how far the camera has dollied in. Everything is eased, so a
    move never starts or stops abruptly.
    """
    e = _ease(p)

    if motion == "push_in":
        return 0.0, 0.0, e
    if motion == "pull_out":
        return 0.0, 0.0, 1.0 - e
    if motion == "pan_left":
        return 1.0 - 2 * e, 0.0, 0.45
    if motion == "pan_right":
        return 2 * e - 1.0, 0.0, 0.45
    if motion == "drift_down":
        return 0.0, 2 * e - 1.0, 0.45
    if motion == "drift_up":
        return 0.0, 1.0 - 2 * e, 0.45

    # static — not frozen: a slow arc, the way a held shot still breathes.
    angle = p * math.pi
    return 0.45 * math.sin(angle), 0.25 * math.sin(angle * 0.7), 0.25 + 0.25 * e


def _change_patch(frame: np.ndarray, variant: np.ndarray):
    """
    Isolate what actually changed between a still and one of its variants.

    The mask is built from the difference itself, pixel by pixel, rather than
    from a rectangle around it. That distinction matters: a rectangular patch
    swaps everything inside it, so a desk, a mug and a monitor all jump
    slightly along with the fingers that were supposed to move. Keying on the
    difference means only the pixels that genuinely changed are replaced and
    everything around them stays exactly as it was.
    """
    delta = np.abs(frame.astype(np.int16) - variant.astype(np.int16)).mean(axis=2)

    # Ramp rather than threshold, so edges of the moving thing fade in.
    mask = np.clip((delta - 9.0) / 26.0, 0.0, 1.0)
    if mask.max() <= 0 or (mask > 0.35).sum() < 40:
        return None

    # Soften, then re-normalise so the core of the change stays fully opaque.
    blur = max(1.0, frame.shape[1] / 900)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(blur)
    )
    mask = np.clip(np.asarray(mask_img).astype(np.float32) / 255.0 * 1.35, 0.0, 1.0)

    ys, xs = np.where(mask > 0.04)
    pad = max(3, int(frame.shape[1] * 0.003))
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(frame.shape[1], int(xs.max()) + pad)
    y1 = min(frame.shape[0], int(ys.max()) + pad)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return None

    patch = Image.fromarray(variant[y0:y1, x0:x1]).convert("RGBA")
    patch.putalpha(Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)))
    return {"image": patch, "box": (x0, y0, x1, y1)}


def _parallax_clip(
    layers: list[tuple[np.ndarray, float]],
    duration: float,
    motion: str,
    intensity: float,
    cfg: Config,
    fx: tuple[str, ...] = (),
    motions: list[dict] | None = None,
    seed: int = 0,
    entry: dict | None = None,
) -> VideoClip:
    """
    A still rendered as a shallow 3D set.

    Each depth layer gets its own translation and scale, so near things sweep
    past far things exactly as they would if a camera really moved. That
    separation — not the amount of movement — is what stops a still from
    looking like a still.
    """
    out_w, out_h = cfg.render.width, cfg.render.height

    # The plates are built once, so they get the good filter. The per-frame
    # sampling is always a mild *downscale* out of that oversized plate, where
    # bilinear is visually indistinguishable under grain and halftone — and
    # twice as fast, which matters 9,000 frames in a row.
    plate_filter = _resample(cfg)
    frame_filter = Image.BILINEAR

    # Plates are built oversized so there is always somewhere to move to.
    overscan = 1.0 + intensity * 7.0
    plate_w, plate_h = int(out_w * overscan), int(out_h * overscan)

    plates: list[tuple[Image.Image, float]] = []
    for rgba, depth in layers:
        image = Image.fromarray(rgba, "RGBA").resize((plate_w, plate_h), plate_filter)
        plates.append((image, depth))

    # Zoom 1.0 frames the whole plate — the same widest view the flat Ken Burns
    # starts from, so switching between them does not reframe the shot.
    dolly = intensity * 2.6

    # The blink patch is expressed in prepared-frame pixels; the same scale
    # takes it into plate space, and the subject always sits on the near layer.
    patch_scale = plate_w / layers[0][0].shape[1] if layers else 1.0
    near_depth = max((d for _, d in plates), default=1.0)

    def make_frame(t):
        p = t / duration if duration > 0 else 0.0
        cam_x, cam_y, push = _camera_path(motion, p)
        weave_x, weave_y = _weave(t)
        breath = _breath(t) if "breathe" in fx else 0.0
        canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))
        near_box = None

        for image, depth in plates:
            # The near layer zooms harder and slides further than the far one.
            # That difference between layers *is* the effect — not the amount
            # of movement, which stays as restrained as the flat version.
            zoom = (1.0 + dolly * push) ** (0.5 + depth)
            # Breathing rides on the subject only, so the room stays still.
            zoom *= 1.0 + breath * 0.004 * (depth / max(near_depth, 1e-6))
            window_w = min(plate_w, plate_w / zoom)
            window_h = min(plate_h, plate_h / zoom)

            # Shift is a fraction of the room actually available, so the window
            # can never leave the plate. `reach` tops out at 1.0 — the nearest
            # layer uses all of the room, the furthest only a third of it, and
            # that gap is the parallax.
            room_x = (plate_w - window_w) / 2
            room_y = (plate_h - window_h) / 2
            reach = 0.35 + 0.65 * min(depth, 1.0)

            centre_x = plate_w / 2 + cam_x * room_x * reach + weave_x
            centre_y = plate_h / 2 + cam_y * room_y * reach + weave_y

            box = (
                max(0.0, centre_x - window_w / 2),
                max(0.0, centre_y - window_h / 2),
                min(float(plate_w), centre_x + window_w / 2),
                min(float(plate_h), centre_y + window_h / 2),
            )
            frame = image.resize((out_w, out_h), frame_filter, box=box)
            canvas.paste(frame, (0, 0), frame)

            if depth >= near_depth:
                near_box = box

        # ── Micro-motion ──────────────────────────────────────────────────
        # Each patch is pasted through the same transform its layer just used,
        # so a moving element stays locked to the picture however the camera
        # moves.
        if motions and near_box:
            scale = out_w / max(near_box[2] - near_box[0], 1e-6)

            for animation in motions:
                which, strength = _motion_state(
                    t, duration, animation["rhythm"], len(animation["patches"]),
                    seed + animation["offset"],
                )
                if strength <= 0.02:
                    continue

                patch_data = animation["patches"][which]
                px0, py0, px1, py1 = patch_data["box"]
                x = (px0 * patch_scale - near_box[0]) * scale
                y = (py0 * patch_scale - near_box[1]) * scale
                w = (px1 - px0) * patch_scale * scale
                h = (py1 - py0) * patch_scale * scale

                if w < 2 or h < 2 or not (-w < x < out_w and -h < y < out_h):
                    continue

                patch = patch_data["image"].resize((int(w), int(h)), Image.BILINEAR)
                if strength < 0.99:
                    # Fade the new state in rather than snapping to it.
                    alpha = patch.getchannel("A").point(lambda v: int(v * strength))
                    patch.putalpha(alpha)
                canvas.paste(patch, (int(x), int(y)), patch)

        if "particles" in fx:
            motes = _particle_layer((out_w, out_h), t, seed)
            canvas.paste(motes, (0, 0), motes)

        out = np.asarray(canvas)
        if "flicker" in fx or "glow" in fx:
            weight = _screen_weight(out)
            if "glow" in fx:
                out = _apply_light(out, _glow(t, seed), weight)
            if "flicker" in fx:
                out = _apply_light(out, _flicker(t, seed), weight)
        if entry and t < entry["dur"]:
            out = _entry_frame(out, entry, t)
        return out

    return VideoClip(make_frame, duration=duration).with_fps(cfg.render.fps)


def _motion_clip(
    frame: np.ndarray,
    duration: float,
    motion: str,
    intensity: float,
    cfg: Config,
    fx: tuple[str, ...] = (),
    seed: int = 0,
    entry: dict | None = None,
) -> VideoClip:
    """One still + one directed camera move = one shot."""
    out_w, out_h = cfg.render.width, cfg.render.height
    base_h, base_w = frame.shape[:2]
    slack_x = max(base_w - out_w, 1)
    slack_y = max(base_h - out_h, 1)
    resample = _resample(cfg)
    source = Image.fromarray(frame)

    def geometry(p: float) -> tuple[int, int, int, int]:
        e = _ease(p)
        if motion == "push_in":
            crop_w = base_w - (base_w - out_w) * e
        elif motion == "pull_out":
            crop_w = out_w + (base_w - out_w) * e
        elif motion == "static":
            crop_w = base_w - (base_w - out_w) * e * 0.35
        else:
            crop_w = out_w

        crop_w = max(out_w, min(base_w, crop_w))
        crop_h = crop_w * out_h / out_w
        crop_h = min(crop_h, base_h)

        if motion == "pan_left":
            x = (base_w - crop_w) * (1.0 - e)
            y = (base_h - crop_h) / 2
        elif motion == "pan_right":
            x = (base_w - crop_w) * e
            y = (base_h - crop_h) / 2
        elif motion == "drift_down":
            x = (base_w - crop_w) / 2
            y = (base_h - crop_h) * e
        elif motion == "drift_up":
            x = (base_w - crop_w) / 2
            y = (base_h - crop_h) * (1.0 - e)
        else:
            x = (base_w - crop_w) / 2
            y = (base_h - crop_h) / 2

        return int(x), int(y), int(x + crop_w), int(y + crop_h)

    def make_frame(t):
        p = t / duration if duration > 0 else 0.0
        x0, y0, x1, y1 = geometry(p)
        weave_x, weave_y = _weave(t)
        box = (x0 + weave_x, y0 + weave_y, x1 + weave_x, y1 + weave_y)
        # A weave of under a pixel can still push the box past the edge.
        if box[0] < 0 or box[1] < 0 or box[2] > base_w or box[3] > base_h:
            box = (x0, y0, x1, y1)

        canvas = Image.fromarray(
            np.asarray(source.resize((out_w, out_h), resample, box=box))
        )

        if "particles" in fx:
            motes = _particle_layer((out_w, out_h), t, seed)
            canvas = canvas.convert("RGB")
            canvas.paste(motes, (0, 0), motes)

        out = np.asarray(canvas)
        if "flicker" in fx or "glow" in fx:
            weight = _screen_weight(out)
            if "glow" in fx:
                out = _apply_light(out, _glow(t, seed), weight)
            if "flicker" in fx:
                out = _apply_light(out, _flicker(t, seed), weight)
        if entry and t < entry["dur"]:
            out = _entry_frame(out, entry, t)
        return out

    return VideoClip(make_frame, duration=duration).with_fps(cfg.render.fps)


# ─────────────────────────────────────────────────────────────────────────────
#  Grain & vignette (one cycling overlay for the whole film)
# ─────────────────────────────────────────────────────────────────────────────
def _grain_overlay(cfg: Config, duration: float) -> VideoClip | None:
    if not (cfg.grain or cfg.vignette):
        return None

    w, h = cfg.render.width, cfg.render.height
    rng = np.random.default_rng(cfg.seed)

    vignette = np.zeros((h, w), dtype=np.float32)
    if cfg.vignette:
        ys, xs = np.mgrid[0:h, 0:w]
        cx, cy = w / 2, h / 2
        radius = np.sqrt(((xs - cx) / cx) ** 2 + ((ys - cy) / cy) ** 2)
        vignette = np.clip((radius - 0.62) / 0.85, 0, 1) ** 1.6 * 0.62

    # Each tile is a premixed plate: grey grain at low opacity, plus the black
    # vignette. Alpha-over compositing of the two is folded in here so the
    # renderer only has to blend one layer per frame.
    grain_opacity = 0.055 if cfg.grain else 0.0
    tiles: list[np.ndarray] = []

    for _ in range(10 if cfg.grain else 1):
        if cfg.grain:
            small = rng.normal(128, 34, (h // 2, w // 2)).clip(0, 255).astype(np.uint8)
            noise = np.asarray(
                Image.fromarray(small)
                .resize((w, h), Image.BILINEAR)
                .filter(ImageFilter.GaussianBlur(0.4))
            ).astype(np.float32)
        else:
            noise = np.full((h, w), 128, dtype=np.float32)

        a_grain = np.full((h, w), grain_opacity, dtype=np.float32)
        alpha = a_grain + vignette - a_grain * vignette          # alpha-over
        safe = np.maximum(alpha, 1e-5)
        colour = (a_grain * noise) / safe                        # vignette is black

        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = colour.clip(0, 255).astype(np.uint8)
        rgba[..., 3] = (alpha.clip(0, 1) * 255).astype(np.uint8)
        tiles.append(rgba)

    fps = 12  # grain that changes every frame at 30fps just looks like static

    def make_frame(t):
        return tiles[int(t * fps) % len(tiles)][..., :3]

    def make_mask(t):
        return tiles[int(t * fps) % len(tiles)][..., 3] / 255.0

    mask = VideoClip(make_mask, duration=duration, is_mask=True).with_fps(cfg.render.fps)
    return (
        VideoClip(make_frame, duration=duration)
        .with_fps(cfg.render.fps)
        .with_mask(mask)
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Text plates
# ─────────────────────────────────────────────────────────────────────────────
def _font(role: str, size: int) -> ImageFont.FreeTypeFont:
    path = get_font_path(role)
    try:
        return ImageFont.truetype(path, size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _fit_font(role: str, text: str, max_width: int, start: int, floor: int = 20):
    """
    Largest size of `role` at which `text` still fits `max_width`.

    Sizes were previously derived from frame height, which is fine at 16:9 and
    badly wrong at 9:16 — the same rule that gives a comfortable heading on a
    1920-wide frame gives one nearly twice the width of a 1080-wide one, and
    the longest word simply runs off both edges.
    """
    measure = _scratch()
    size = start
    while size > floor:
        font = _font(role, size)
        if _text_size(measure, text, font)[0] <= max_width:
            return font
        size -= 4
    return _font(role, floor)


def _text_size(draw, text, font) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _wrap(draw, text: str, font, max_width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if _text_size(draw, trial, font)[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _plate(cfg: Config) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (cfg.render.width, cfg.render.height), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _scratch() -> ImageDraw.ImageDraw:
    """A throwaway canvas for measuring text before the real plate is sized."""
    return ImageDraw.Draw(Image.new("RGBA", (8, 8)))


def _clip_from(img: Image.Image, duration: float, start: float) -> ImageClip:
    return ImageClip(np.asarray(img), duration=duration).with_start(start)


def _region_clip(
    img: Image.Image, pos: tuple[int, int], duration: float, start: float
) -> ImageClip:
    """
    A clip covering only the pixels it actually paints.

    Captions and lower thirds occupy a fraction of the frame; sizing their
    plates to the frame would cost ~8 MB each at 1080p and hundreds of
    megabytes across a five-minute film.
    """
    return (
        ImageClip(np.asarray(img), duration=duration)
        .with_start(start)
        .with_position(pos)
    )


# ── Captions ─────────────────────────────────────────────────────────────────
def _phrases(words: list[dict], max_chars: int = 78, max_seconds: float = 3.4) -> list[dict]:
    """Group words into readable caption phrases that break on punctuation."""
    phrases: list[dict] = []
    current: list[dict] = []

    def flush():
        if current:
            phrases.append(
                {
                    "text": " ".join(w["word"] for w in current),
                    "start": current[0]["start"],
                    "end": current[-1]["end"],
                    "words": list(current),
                }
            )
            current.clear()

    for word in words:
        if current and (
            len(" ".join(w["word"] for w in current)) + len(word["word"]) > max_chars
            or word["start"] - current[0]["start"] > max_seconds
            or word["scene"] != current[0]["scene"]
        ):
            flush()
        current.append(word)
        if word["word"].endswith((".", "?", "!", "…")):
            flush()
    flush()
    return phrases


def _caption_clips(words: list[dict], cfg: Config) -> list[ImageClip]:
    if cfg.caption_style == "none" or not words:
        return []

    w, h = cfg.render.width, cfg.render.height

    if cfg.caption_style == "shorts":
        return _shorts_captions(words, cfg)

    font = _font("body", max(26, int(h * 0.036)))
    clips: list[ImageClip] = []

    measure = _scratch()

    for phrase in _phrases(words):
        lines = _wrap(measure, phrase["text"], font, int(w * 0.74))[:2]
        line_h = int(font.size * 1.42)
        block_h = line_h * len(lines)
        top = int(h * 0.855) - block_h

        # A gradient scrim along the bottom keeps white text legible over a
        # bright frame without stamping a visible box on the picture.
        band_top = max(0, top - int(line_h * 1.6))
        band_h = h - band_top

        ramp = np.linspace(0, 165, band_h, dtype=np.uint8)
        plate_arr = np.zeros((band_h, w, 4), dtype=np.uint8)
        plate_arr[..., 3] = ramp[:, None]
        plate = Image.fromarray(plate_arr)
        draw = ImageDraw.Draw(plate)

        for i, line in enumerate(lines):
            tw, _ = _text_size(draw, line, font)
            x = (w - tw) // 2
            y = (top - band_top) + i * line_h
            draw.text((x + 2, y + 3), line, font=font, fill=(0, 0, 0, 190))
            draw.text((x, y), line, font=font, fill=(255, 255, 255, 245))

        duration = max(phrase["end"] - phrase["start"] + 0.18, 0.4)
        clips.append(
            _region_clip(plate, (0, band_top), duration, phrase["start"]).with_effects(
                [vfx.CrossFadeIn(0.12), vfx.CrossFadeOut(0.12)]
            )
        )

    return clips


def _shorts_captions(words: list[dict], cfg: Config) -> list[ImageClip]:
    """
    Word-by-word highlight, sitting on the floor of the safe area.

    The band used to be placed at a flat 72% of the frame height, which on a
    1080×1920 render put its lower edge within a few pixels of the Shorts
    title bar — sometimes clear, sometimes behind it, depending on how tall the
    line wrapped. It is now anchored to the safe rectangle instead, so the
    captions sit as low as they can without ever being covered.
    """
    w, h = cfg.render.width, cfg.render.height
    box = _safe(cfg)
    base_size = max(36, int(min(w, h) * 0.062))
    # Centred text is centred on the whole frame, so the inset has to apply to
    # both sides or a long line reaches the button rail on the right.
    max_text_w = w - 2 * (w - box.right) - int(w * 0.04)

    font = _font("heading", base_size)
    clips: list[ImageClip] = []

    measure = _scratch()
    stroke = max(4, font.size // 12)
    band_h = int(font.size * 2.0) + stroke * 2
    band_top = box.bottom - band_h

    for phrase in _phrases(words, max_chars=26, max_seconds=1.6):
        chunk = phrase["words"]
        font = _fit_font("heading", " ".join(x["word"] for x in chunk),
                         max_text_w, base_size)
        stroke = max(3, font.size // 12)
        widths = [_text_size(measure, x["word"], font)[0] for x in chunk]
        space = _text_size(measure, " ", font)[0]
        total = sum(widths) + space * (len(chunk) - 1)

        for active, word in enumerate(chunk):
            plate = Image.new("RGBA", (w, band_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(plate)
            x = (w - total) // 2

            for i, item in enumerate(chunk):
                colour = (255, 214, 10) if i == active else (255, 255, 255)
                draw.text((x, stroke), item["word"], font=font, fill=colour,
                          stroke_width=stroke, stroke_fill=(0, 0, 0))
                x += widths[i] + space

            end = chunk[active + 1]["start"] if active + 1 < len(chunk) else word["end"]
            clips.append(
                _region_clip(plate, (0, band_top), max(end - word["start"], 0.06),
                             word["start"])
            )

    return clips


# ── Title card ───────────────────────────────────────────────────────────────
def _title_clip(blueprint: dict, cfg: Config) -> list[ImageClip]:
    w, h = cfg.render.width, cfg.render.height
    img, draw = _plate(cfg)

    draw.rectangle([0, 0, w, h], fill=(0, 0, 0, 118))

    longest = max(blueprint["title"].upper().split(), key=len, default="")
    title_font = _fit_font("heading", longest, int(w * 0.86), int(min(w, h) * 0.10))
    sub_font = _font("body", int(min(w, h) * 0.030))

    lines = _wrap(draw, blueprint["title"].upper(), title_font, int(w * 0.8))[:3]
    line_h = int(title_font.size * 1.16)
    block_h = line_h * len(lines)
    top = int(h * 0.42) - block_h // 2

    for i, line in enumerate(lines):
        tw, _ = _text_size(draw, line, title_font)
        x = (w - tw) // 2
        y = top + i * line_h
        draw.text((x + 3, y + 4), line, font=title_font, fill=(0, 0, 0, 200))
        draw.text((x, y), line, font=title_font, fill=(244, 244, 240, 255))

    rule_y = top + block_h + int(h * 0.032)
    draw.rectangle([w // 2 - int(w * 0.05), rule_y, w // 2 + int(w * 0.05), rule_y + 3],
                   fill=(214, 64, 52, 235))

    subtitle = blueprint.get("subtitle", "") or blueprint.get("logline", "")
    if subtitle:
        sub_lines = _wrap(draw, subtitle, sub_font, int(w * 0.62))[:2]
        for i, line in enumerate(sub_lines):
            tw, _ = _text_size(draw, line, sub_font)
            draw.text(((w - tw) // 2, rule_y + int(h * 0.035) + i * int(sub_font.size * 1.5)),
                      line, font=sub_font, fill=(214, 214, 208, 235))

    return [
        _clip_from(img, 4.6, 0.2).with_effects(
            [vfx.CrossFadeIn(0.8), vfx.CrossFadeOut(1.0)]
        )
    ]


# ── Hook (Shorts) ────────────────────────────────────────────────────────────
HOOK_SECONDS = 2.2


def _hook_clip(text: str, duration: float, cfg: Config) -> list[ImageClip]:
    """
    The claim, on screen, from frame one.

    A Short has no title card — the opening second has to be the content. But
    the narration only reaches the claim a beat and a half in, and a caption
    arrives one word at a time. The hook is the whole claim, legible at a
    glance, in the moment the viewer is deciding: it is read before the first
    sentence has finished being spoken, and gone before it is in the way.

    It lives in the upper third, where the word-pop captions are not.
    """
    if not text.strip():
        return []

    w, h = cfg.render.width, cfg.render.height
    box = _safe(cfg)
    measure = _scratch()

    font = _fit_font("heading", max(text.upper().split(), key=len, default=text),
                     int(box.width * 0.94), int(min(w, h) * 0.095))
    lines = _wrap(measure, text.upper(), font, int(box.width * 0.94))[:3]

    line_h = int(font.size * 1.2)
    stroke = max(4, font.size // 10)
    pad = stroke * 2
    band_h = line_h * len(lines) + pad * 2
    band_top = box.top + int(box.height * 0.06)

    plate = Image.new("RGBA", (w, band_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(plate)

    for i, line in enumerate(lines):
        tw, _ = _text_size(draw, line, font)
        draw.text(((w - tw) // 2, pad + i * line_h), line, font=font,
                  fill=(255, 255, 255, 255),
                  stroke_width=stroke, stroke_fill=(0, 0, 0, 235))

    hold = max(0.8, min(HOOK_SECONDS, duration))
    return [
        _region_clip(plate, (0, band_top), hold, 0.0).with_effects(
            [vfx.CrossFadeOut(0.35)]
        )
    ]


# ── Lower thirds ─────────────────────────────────────────────────────────────
def _lower_third_clip(text: str, start: float, cfg: Config) -> ImageClip:
    w, h = cfg.render.width, cfg.render.height
    font = _font("body", int(h * 0.030))
    pad_x, pad_y = int(h * 0.024), int(h * 0.016)
    tw, th = _text_size(_scratch(), text, font)

    box_w = tw + pad_x * 2 + 8
    box_h = th + pad_y * 2
    plate = Image.new("RGBA", (box_w, box_h), (8, 10, 14, 190))
    draw = ImageDraw.Draw(plate)
    draw.rectangle([0, 0, 6, box_h], fill=(214, 64, 52, 255))
    draw.text((pad_x + 6, pad_y - 2), text, font=font, fill=(246, 246, 242, 255))

    pos = (int(w * 0.055), int(h * 0.10))
    return _region_clip(plate, pos, 4.0, start).with_effects(
        [vfx.CrossFadeIn(0.4), vfx.CrossFadeOut(0.5)]
    )


# ── Comic speech bubbles ─────────────────────────────────────────────────────
def _bubble_clip(bubble: dict, start: float, duration: float, cfg: Config) -> ImageClip:
    w, h = cfg.render.width, cfg.render.height
    img, draw = _plate(cfg)

    font = _font("comic", int(h * 0.046))
    tag_font = _font("body", int(h * 0.019))

    max_text_w = int(w * 0.30)
    lines = _wrap(draw, bubble["text"], font, max_text_w)[:4]
    line_h = int(font.size * 1.12)
    text_w = max(_text_size(draw, line, font)[0] for line in lines)
    text_h = line_h * len(lines)

    pad = int(h * 0.030)
    bx1 = int(w * 0.93)
    bx0 = bx1 - (text_w + pad * 2)
    by0 = int(h * 0.13)
    by1 = by0 + text_h + pad * 2

    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=int(pad * 1.4),
                           fill=(248, 246, 240, 246), outline=(12, 12, 14, 255),
                           width=max(3, int(h * 0.005)))
    # Tail pointing down-left, toward whoever is speaking.
    tail = [
        (bx0 + int((bx1 - bx0) * 0.22), by1 - 4),
        (bx0 + int((bx1 - bx0) * 0.40), by1 - 4),
        (bx0 + int((bx1 - bx0) * 0.10), by1 + int(h * 0.055)),
    ]
    draw.polygon(tail, fill=(248, 246, 240, 246), outline=(12, 12, 14, 255))
    draw.line([tail[0], tail[2]], fill=(12, 12, 14, 255), width=max(3, int(h * 0.005)))
    draw.line([tail[1], tail[2]], fill=(12, 12, 14, 255), width=max(3, int(h * 0.005)))

    for i, line in enumerate(lines):
        tw, _ = _text_size(draw, line, font)
        draw.text((bx0 + (bx1 - bx0 - tw) // 2, by0 + pad + i * line_h),
                  line, font=font, fill=(16, 16, 20, 255))

    # Honesty tag: any line that is not a documented quote says so on screen.
    label = bubble.get("speaker", "")
    if not bubble.get("verbatim", False):
        label = f"{label} — dramatised reenactment".strip(" —")
    if label:
        tw, th = _text_size(draw, label, tag_font)
        pad = int(h * 0.010)
        ly = by1 + int(h * 0.014)
        draw.rounded_rectangle(
            [bx1 - tw - pad * 2, ly, bx1, ly + th + pad * 2],
            radius=pad, fill=(12, 12, 14, 190),
        )
        draw.text((bx1 - tw - pad, ly + pad - 1), label,
                  font=tag_font, fill=(232, 232, 226, 235))

    return _clip_from(img, duration, start).with_effects(
        [vfx.CrossFadeIn(0.25), vfx.CrossFadeOut(0.35)]
    )


# ── Letterbox ────────────────────────────────────────────────────────────────
def _letterbox_clip(cfg: Config, duration: float) -> ImageClip:
    w, h = cfg.render.width, cfg.render.height
    img, draw = _plate(cfg)
    bar = int(h * 0.055)
    draw.rectangle([0, 0, w, bar], fill=(0, 0, 0, 255))
    draw.rectangle([0, h - bar, w, h], fill=(0, 0, 0, 255))
    return _clip_from(img, duration, 0)


# ─────────────────────────────────────────────────────────────────────────────
#  Assembly
# ─────────────────────────────────────────────────────────────────────────────
# A sourced beat can be either. A stock photograph is still a photograph: it
# wants the same Ken Burns treatment as a generated one, not to be handed to a
# video decoder.
VIDEO_SUFFIXES = {".webm", ".mp4", ".mov", ".m4v", ".ogv", ".mkv"}


def is_video(path: Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


def _footage_clip(path: Path, duration: float, cfg: Config):
    """
    A licensed clip, cropped to the frame and cut to the beat.

    Cropped, never letterboxed: a landscape clip in a 9:16 Short with bars top
    and bottom wastes a third of the screen on nothing, and the format has no
    third to spare. Muted, always — the bed and the narration own the audio,
    and a stock clip's own sound is a room nobody is in.

    Looped if the clip is shorter than the beat, which is rare at two and a
    half seconds but not impossible.
    """
    from moviepy import VideoFileClip, vfx

    out_w, out_h = cfg.render.width, cfg.render.height
    clip = VideoFileClip(str(path), audio=False)

    if clip.duration < duration:
        clip = clip.with_effects([vfx.Loop(duration=duration)])
    else:
        # Skip the first moment: stock clips often open on a settling camera.
        start = min(0.4, max(0.0, clip.duration - duration))
        clip = clip.subclipped(start, min(start + duration, clip.duration))

    scale = max(out_w / clip.w, out_h / clip.h)
    clip = clip.resized(scale)
    return clip.cropped(
        x_center=clip.w / 2, y_center=clip.h / 2, width=out_w, height=out_h
    ).with_duration(duration)


def build_video(
    blueprint: dict,
    timing: list[dict],
    words: list[dict],
    image_paths: list[Path],
    audio_clip,
    out_path: Path,
    cfg: Config,
    motions: dict[int, list[dict]] | None = None,
    focus: dict[int, float] | None = None,
    footage: dict[int, Path] | None = None,
) -> Path:
    scenes = blueprint["scenes"]
    motions = motions or {}
    footage = footage or {}
    # Where to centre a severe crop, per shot. Only vertical cuts need it.
    focus = focus or {}
    pacing = cfg.pacing
    total = timing[-1]["end"] + pacing.tail
    headroom = MOTION_INTENSITY.get(cfg.motion_intensity, 0.035)

    print(f"\n🎞  Cutting {len(scenes)} shots → "
          f"{int(total // 60)}:{int(total % 60):02d} at "
          f"{cfg.render.width}×{cfg.render.height}/{cfg.render.fps}fps\n")

    layers = [
        ColorClip((cfg.render.width, cfg.render.height), color=(0, 0, 0), duration=total)
    ]
    overlays: list[ImageClip] = []

    depth_dir = (Path(image_paths[0]).parent.parent / "depth") if image_paths else None
    parallax_used = 0

    # `image_paths` only covers the shots that were drawn, so it cannot be
    # zipped against the scenes any more — a beat carrying footage has no
    # entry in it. Walk the drawn ones with their own cursor instead.
    drawn = iter(image_paths)

    for scene, entry in zip(scenes, timing):
        sourced = footage.get(scene["index"])
        clip_path = sourced if (sourced and is_video(sourced)) else None
        # A sourced still replaces the generated one and travels the ordinary
        # path from here — cropped, moved over, finished like any other frame.
        image = sourced if (sourced and not clip_path) else (
            None if clip_path else next(drawn, None)
        )
        if image is None and clip_path is None:
            print(f"   ⚠️  shot {scene['index']:02d} has neither a still nor "
                  f"footage — skipping it")
            continue

        intensity = MOTION_INTENSITY.get(scene["motion_intensity"], headroom)
        focus_x = focus.get(scene["index"], 0.5)
        frame = None if clip_path else _prepare(
            Path(image), cfg, max(intensity, 0.02), focus_x
        )

        # Try for real depth first; a flat Ken Burns is the fallback, not the plan.
        plates = None
        if cfg.parallax and frame is not None:
            from modules import depth as depth_module

            cache = depth_dir / f"scene_{scene['index']:02d}.png" if depth_dir else None
            field = depth_module.depth_map(Path(image), cache)
            if field is not None:
                plates = depth_module.build_layers(
                    frame, field, count=cfg.parallax_layers
                )
                parallax_used += 1

        start, duration = entry["start"], entry["duration"]
        transition = scene["transition"]
        effects = []

        # A Short's transitions happen inside the incoming shot, not between
        # two of them. The first shot gets none: there is nothing to arrive
        # from, and a whip on frame one reads as a glitch.
        arrival = ENTRIES.get(transition) if scene is not scenes[0] else None

        if transition == "crossfade" and start > 0:
            start = max(0.0, start - pacing.crossfade)
            duration += pacing.crossfade
            effects.append(vfx.CrossFadeIn(pacing.crossfade))
        elif transition == "dip_to_black":
            effects.append(vfx.FadeIn(pacing.dip))
        # Compare against the actual ends of this cut, not shot numbers — a
        # Shorts edit reuses a handful of shots and keeps their original
        # numbering so the cached stills and animations still resolve.
        #
        # A Short opens on nothing at all: `open_fade` is zero, because a
        # second of fading up is a second of the viewer deciding to scroll.
        if scene is scenes[0] and pacing.open_fade > 0:
            effects.append(vfx.FadeIn(pacing.open_fade))
        if scene is scenes[-1]:
            duration += pacing.tail
            if pacing.tail > 0.4:
                effects.append(vfx.FadeOut(min(2.0, pacing.tail)))

        fx = tuple(scene.get("fx", [])) if cfg.micro_animation else ()
        seed = cfg.seed * 977 + scene["index"]

        # Each variant goes through exactly the same preparation as the still,
        # so the two frames differ only where the element moved.
        shot_motions = []
        for offset, meta in enumerate(motions.get(scene["index"], [])):
            patches = []
            for path in meta["frames"]:
                twin = _prepare(Path(path), cfg, max(intensity, 0.02), focus_x)
                patch = _change_patch(frame, twin)
                if patch:
                    patches.append(patch)
            if patches:
                shot_motions.append({
                    "rhythm": meta["rhythm"],
                    "patches": patches,
                    "offset": offset * 131,
                    "element": meta.get("element", ""),
                })

        if clip_path:
            # Already moving. A Ken Burns move on top of real motion is two
            # camera moves fighting, and depth parallax on footage is nonsense.
            clip = _footage_clip(Path(clip_path), duration, cfg)
        elif plates:
            clip = _parallax_clip(plates, duration, scene["motion"], intensity, cfg,
                                  fx=fx, motions=shot_motions, seed=seed,
                                  entry=arrival)
        else:
            clip = _motion_clip(frame, duration, scene["motion"], intensity, cfg,
                                fx=fx, seed=seed, entry=arrival)

        layers.append(clip.with_start(start).with_effects(effects) if effects
                      else clip.with_start(start))

        if scene["lower_third"]:
            overlays.append(_lower_third_clip(scene["lower_third"], entry["start"] + 0.6, cfg))
        if scene.get("bubble") and cfg.bubbles:
            overlays.append(
                _bubble_clip(
                    scene["bubble"], entry["start"] + 0.5,
                    max(2.5, entry["duration"] - 0.7), cfg,
                )
            )

        notes = []
        if clip_path:
            notes.append(f"footage: {Path(clip_path).stem[:26]}")
        if plates:
            notes.append("parallax")
        notes += list(fx)
        notes += [f"{m['rhythm']}: {m['element'][:24]}" for m in shot_motions]
        print(f"   🎬 shot {scene['index']:02d}  {entry['start']:6.1f}s  "
              f"{duration:5.1f}s  {scene['motion']:<10} {transition}"
              f"{'  ·  ' + ', '.join(notes) if notes else ''}")

    if cfg.parallax:
        print(f"\n   🧊 {parallax_used}/{len(scenes)} shots rendered with depth parallax")

    grain = _grain_overlay(cfg, total)
    if grain is not None:
        layers.append(grain.with_start(0))

    if cfg.letterbox:
        layers.append(_letterbox_clip(cfg, total))

    if cfg.title_card:
        layers += _title_clip(blueprint, cfg)
    if cfg.is_short and blueprint.get("hook_text"):
        layers += _hook_clip(blueprint["hook_text"], timing[0]["duration"], cfg)
    layers += overlays
    layers += _caption_clips(words, cfg)

    if DEBUG_SAFE_AREA:
        print("   📐 safe-area outline burned in — do not upload this render")
        layers.append(_safe_outline(cfg, total))

    print(f"\n   🔗 Compositing {len(layers)} layers…")
    video = CompositeVideoClip(layers, size=(cfg.render.width, cfg.render.height))
    # Wrapping the track in a composite pads it with silence, so the tail of
    # black after the last word never runs off the end of the audio.
    track = CompositeAudioClip([audio_clip.with_start(0)]).with_duration(total)
    video = video.with_duration(total).with_audio(track)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    video.write_videofile(
        str(out_path),
        fps=cfg.render.fps,
        codec="libx264",
        audio_codec="aac",
        preset=cfg.render.preset,
        bitrate=cfg.render.bitrate,
        threads=8,
        logger="bar",
    )
    video.close()

    if cfg.loudness:
        from modules import loudness

        loudness.normalise(out_path)

    return out_path.resolve()


# ─────────────────────────────────────────────────────────────────────────────
#  Side deliverables
# ─────────────────────────────────────────────────────────────────────────────
def _srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(words: list[dict], path: Path) -> Path:
    blocks = []
    for i, phrase in enumerate(_phrases(words), 1):
        blocks.append(
            f"{i}\n{_srt_time(phrase['start'])} --> {_srt_time(phrase['end'])}\n"
            f"{phrase['text']}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def write_metadata(blueprint: dict, timing: list[dict], path: Path,
                   cfg: Config | None = None) -> Path:
    if cfg is not None and cfg.is_short:
        return _write_shorts_metadata(blueprint, path)

    meta = blueprint.get("metadata", {})
    starts = {t["index"]: t["start"] for t in timing}

    # YouTube requires the first chapter to sit at 0:00.
    chapters = []
    for act in blueprint.get("acts", []):
        start = starts.get(act["first_shot"])
        if start is None:
            continue
        if not chapters:
            start = 0.0
        # `.title()` mangles roman numerals — "ACT III" becomes "Act Iii" — so
        # capitalise word by word, leaving only actual numerals shouting.
        label = " ".join(
            word if re.fullmatch(r"[IVXLCDM]+:?", word) else word.capitalize()
            for word in act["title"].split()
        )
        chapters.append(f"{int(start // 60)}:{int(start % 60):02d} {label}")

    body = [
        meta.get("youtube_title", blueprint["title"]),
        "",
        meta.get("description", blueprint.get("logline", "")),
        "",
        "CHAPTERS",
        *chapters,
        "",
        "TAGS",
        ", ".join(meta.get("tags", [])),
        "",
        "PINNED COMMENT",
        meta.get("pinned_comment", ""),
        "",
        "ACCURACY NOTE",
        blueprint.get("accuracy_note", ""),
    ]
    path.write_text("\n".join(body), encoding="utf-8")
    return path


# Shorts titles are read in a feed, at a glance, next to a thumbnail-sized
# frame. YouTube truncates around here and the reader gives up before that.
SHORTS_TITLE_LIMIT = 60


def _write_shorts_metadata(blueprint: dict, path: Path) -> Path:
    """
    The upload package for a Short.

    Not the documentary's with fewer words in it. Chapters are meaningless on a
    clip nobody can scrub, the description is read one line deep or not at all,
    and #Shorts is the one tag that does structural work.
    """
    meta = blueprint.get("metadata", {})

    title = meta.get("youtube_title", blueprint["title"]).strip()
    if len(title) > SHORTS_TITLE_LIMIT:
        title = title[:SHORTS_TITLE_LIMIT].rsplit(" ", 1)[0].rstrip(" ,;:—-")

    hashtags = meta.get("hashtags") or ["#Shorts"]
    if not any(h.lower() == "#shorts" for h in hashtags):
        hashtags = ["#Shorts", *hashtags]

    description = meta.get("description", blueprint.get("logline", "")).strip()
    # The hashtags may already have been folded in by the writer; do not repeat
    # them, but guarantee they are there.
    if "#Shorts" not in description:
        description = f"{description}\n\n{' '.join(hashtags)}".strip()

    body = [
        title,
        f"({len(title)}/{SHORTS_TITLE_LIMIT} characters)",
        "",
        "DESCRIPTION  — only the first line is shown in the feed",
        description,
        "",
        "HASHTAGS",
        " ".join(hashtags),
        "",
        "TAGS",
        ", ".join(meta.get("tags", [])),
        "",
        "HOOK  — on screen over the opening shot",
        blueprint.get("hook_text", ""),
        "",
        "LOOP",
        blueprint.get("loop_note", ""),
        "",
        "PINNED COMMENT",
        meta.get("pinned_comment", ""),
        "",
        "ACCURACY NOTE",
        blueprint.get("accuracy_note", ""),
    ]
    path.write_text("\n".join(body), encoding="utf-8")
    return path
