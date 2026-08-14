"""
Micro-motion
============
The cheapest way to make an illustrated shot stop looking like a slideshow is
to let one thing in it move.

Regenerating the whole frame in a new state does not work — the model
recomposes everything, and cutting between two different compositions reads as
a glitch, not a movement. So instead, for each element the script says should
move:

  1. Gemini's vision model returns a tight box around that element.
  2. Only that crop is sent back to the image model, redrawn in its new state.
  3. The patch is feathered into the original, leaving every other pixel alone.

The result is two frames that differ nowhere except the thing that moved — a
blink, fingers pressing keys, a gavel coming down. The mechanism does not care
which; the script names the element and the states, so it works on any subject.

Boxes and patches are cached, so a shot is paid for once.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from config import MAX_BLINKS_PER_FILM, MAX_MOTIONS_PER_FILM, Config

# How much context to include around the element so the patch has something to
# blend into. Generous horizontally, more generous vertically — most moving
# things (a hand, a gavel, an eyelid) travel up and down.
PAD_X = 0.30
PAD_Y = 0.45


def _locate(image_path: Path, element: str, cfg: Config):
    """
    Find `element` in the picture.

    Returns `(crop, inner)` — the padded region we send to the image model, and
    the tight box around the element itself. The ring between them is context
    that must survive the edit untouched; that is what tells an edit apart from
    a re-render. None if the element is not clearly there.
    """
    from google.genai import types

    from modules.gemini import client

    from modules import usage

    try:
        usage.record("vision")
        response = client().models.generate_content(
            model=cfg.writer_model,
            contents=[
                f"Find this in the image: {element}\n\n"
                'Return JSON only: {"found": true|false, "box_2d": [ymin, xmin, '
                'ymax, xmax]} with coordinates normalised 0-1000, tightly around '
                "that element and nothing more.\n\n"
                "Answer found=false only if the thing genuinely is not in the "
                "picture. Do not decline because it looks small, partly hidden "
                "or imperfectly lit — whether it is big enough to animate is "
                "decided afterwards, and a box is more useful than a refusal.",
                types.Part.from_bytes(
                    data=image_path.read_bytes(), mime_type="image/png"
                ),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json", temperature=0.0
            ),
        )
        data = json.loads(response.text)
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  could not look for “{element[:36]}”: {exc}")
        return None

    if not data.get("found"):
        return None

    try:
        ymin, xmin, ymax, xmax = data["box_2d"]
    except (KeyError, ValueError, TypeError):
        return None

    with Image.open(image_path) as img:
        width, height = img.size

    box_w = (xmax - xmin) / 1000 * width
    box_h = (ymax - ymin) / 1000 * height

    # Too small to read as movement once it is on screen.
    if box_w < width * 0.035 or box_h < height * 0.03:
        return None
    # Covering most of the frame means the model found "the scene", not a thing
    # — and leaves no context ring to verify the edit against.
    if (box_w * box_h) > (width * height * 0.55):
        return None

    centre_x = (xmin + xmax) / 2000 * width
    centre_y = (ymin + ymax) / 2000 * height

    inner = (
        max(0, int(centre_x - box_w / 2)),
        max(0, int(centre_y - box_h / 2)),
        min(width, int(centre_x + box_w / 2)),
        min(height, int(centre_y + box_h / 2)),
    )
    crop = (
        max(0, int(centre_x - box_w * (1 + PAD_X) / 2)),
        max(0, int(centre_y - box_h * (1 + PAD_Y) / 2)),
        min(width, int(centre_x + box_w * (1 + PAD_X) / 2)),
        min(height, int(centre_y + box_h * (1 + PAD_Y) / 2)),
    )
    return crop, inner


def _redraw(image_path: Path, box: tuple[int, int, int, int], change: str, cfg: Config):
    """Ask the image model for the same crop with the element in its new state."""
    import io

    from google.genai import types

    from modules.gemini import client

    with Image.open(image_path) as img:
        crop = img.convert("RGB").crop(box)

    buffer = io.BytesIO()
    crop.save(buffer, "PNG")

    try:
        response = client().models.generate_content(
            model=cfg.patch_image_model,
            contents=[
                "This is a close crop from an illustration. Return the identical "
                f"crop with exactly one change: {change}.\n\n"
                "Everything else must be pixel-for-pixel the same: the same "
                "framing and scale, the same colours, line work, texture and "
                "lighting, and every other object exactly where it is now. Do "
                "not zoom, do not recompose, do not add or remove objects, do "
                "not add extra hands or figures. Only that one change.",
                types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  redraw failed for “{change[:36]}”: {exc}")
        return None

    for candidate in response.candidates or []:
        for part in candidate.content.parts or []:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    patch = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                return patch.resize(crop.size, Image.LANCZOS)

    return None


# A usable edit changes enough to see and little enough to still be the same
# picture. Measured across real cases, inside the element's own box: a gavel
# lifting or a hand pressing keys changes tens of per cent, a cat's eyes
# closing about four; a model that handed the crop straight back comes in
# under two, and one that quietly recomposed the scene changes nearly all of
# it. The floor sits between the smallest real movement seen and the largest
# no-op seen.
MIN_CHANGE = 0.025
MAX_CHANGE = 0.65


def _change_amount(
    crop: Image.Image,
    patch: Image.Image,
    crop_box: tuple[int, int, int, int] | None = None,
    inner_box: tuple[int, int, int, int] | None = None,
) -> float:
    """
    Fraction of the *element* the model actually altered.

    Measured inside the located element, not across the padded crop. A cat's
    eyes are a small part of a cat's face: closing them changes perhaps two
    per cent of the crop, which reads as "nothing happened" and gets a real
    animation thrown away. Measured against the eyes' own region it is
    obviously a change.
    """
    import numpy as np

    a = np.asarray(crop).astype(np.int16)
    b = np.asarray(patch).astype(np.int16)
    if a.shape != b.shape:
        return 1.0

    delta = np.abs(a - b).mean(axis=2) > 26

    if crop_box and inner_box:
        x0 = max(0, inner_box[0] - crop_box[0])
        y0 = max(0, inner_box[1] - crop_box[1])
        x1 = min(delta.shape[1], inner_box[2] - crop_box[0])
        y1 = min(delta.shape[0], inner_box[3] - crop_box[1])
        if x1 - x0 > 4 and y1 - y0 > 4:
            delta = delta[y0:y1, x0:x1]

    return float(delta.mean())


# How far the change may spread across the crop, as a fraction of its width and
# height.
#
# The two guards above ask *how much* changed. Neither asks *where*, and that
# is the gap every bad animation came through: a hand that grows and shrinks, a
# head that leaves its shoulders, hands that blink in and out. In each case the
# amount was tiny — one to four per cent — and passed, but those few per cent
# were smeared across forty to fifty per cent of the frame, because the model
# cannot redraw a crop stroke for stroke and every line lands a little
# differently. Swapping half a picture between two nearly-identical drawings on
# a two-second loop is exactly what "the hand is growing" looks like.
#
# A real micro-animation is compact by definition: an eyelid, a needle, a pen
# tip, a gavel. If the change is not compact, the model recomposed rather than
# edited, and there is nothing worth keeping.
MAX_SPREAD = 0.34


def _change_spread(crop: Image.Image, patch: Image.Image) -> tuple[float, float]:
    """How wide and tall the changed region is, as fractions of the crop."""
    import numpy as np

    a = np.asarray(crop).astype(np.int16)
    b = np.asarray(patch).astype(np.int16)
    if a.shape != b.shape:
        return 1.0, 1.0

    delta = np.abs(a - b).mean(axis=2) > 26
    ys, xs = np.nonzero(delta)
    if not len(xs):
        return 0.0, 0.0
    return ((xs.max() - xs.min() + 1) / delta.shape[1],
            (ys.max() - ys.min() + 1) / delta.shape[0])


def _verdict(amount: float, spread: tuple[float, float] = (0.0, 0.0)) -> str:
    if amount < MIN_CHANGE:
        return "nothing moved"
    if amount > MAX_CHANGE:
        return "redrew the whole crop"
    if max(spread) > MAX_SPREAD:
        return (f"change spread over {100 * spread[0]:.0f}%×{100 * spread[1]:.0f}% "
                f"of the crop — a redraw, not a movement")
    return ""


def _feather(size: tuple[int, int]) -> Image.Image:
    """A soft-edged mask, so a pasted patch has no seam."""
    mask = Image.new("L", size, 0)
    inset_x, inset_y = size[0] * 0.10, size[1] * 0.12
    ImageDraw.Draw(mask).rounded_rectangle(
        [inset_x, inset_y, size[0] - inset_x, size[1] - inset_y],
        radius=int(min(size) * 0.25),
        fill=255,
    )
    return mask.filter(ImageFilter.GaussianBlur(max(1.0, min(size) * 0.07)))


def build_motion(
    image_path: Path, motion: dict, out_dir: Path, tag: str, cfg: Config
) -> dict | None:
    """
    Build every alternate state of one element as a full-frame twin.

    Returns `{"rhythm": ..., "frames": [path, ...]}` — each frame identical to
    the still except for the element. None when the element is not findable.
    """
    meta_path = out_dir / f"{tag}.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            # A remembered failure is worth as much as a remembered success:
            # without it, every re-run pays again to rediscover that this face
            # is too small or that this change draws nothing.
            if meta.get("failed"):
                print(f"      ♻️  {meta['failed']} (remembered)")
                return None
            if all(Path(p).exists() for p in meta["frames"]):
                return meta
        except Exception:  # noqa: BLE001
            pass

    def remember_failure(reason: str) -> None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({"failed": reason, "element": motion["element"]}))

    located = _locate(image_path, motion["element"], cfg)
    if located is None:
        remember_failure("not in frame")
        return None
    box, inner = located

    with Image.open(image_path) as img:
        base = img.convert("RGB")
        crop = base.crop(box)

        frames = []
        for i, change in enumerate(motion["changes"]):
            patch, problem = None, ""

            for attempt in range(2):
                candidate = _redraw(image_path, box, change, cfg)
                if candidate is None:
                    problem = "no image returned"
                    continue

                amount = _change_amount(crop, candidate, box, inner)
                problem = _verdict(amount, _change_spread(crop, candidate))
                if not problem:
                    patch = candidate
                    break

                # Retry only when it nearly worked. A model that handed back
                # the crop untouched will almost always do it again, and a
                # second image call to confirm that is money for nothing.
                if amount < MIN_CHANGE * 0.5:
                    break

            if patch is None:
                print(f"      ↩︎ “{change[:38]}” — {problem or 'unusable'}, skipped")
                continue

            twin = base.copy()
            twin.paste(patch, box[:2], _feather(patch.size))
            path = out_dir / f"{tag}_{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            twin.save(path, "PNG")
            frames.append(str(path.resolve()))

    if not frames:
        remember_failure("nothing usable to animate")
        return None

    meta = {
        "rhythm": motion["rhythm"],
        "element": motion["element"],
        "frames": frames,
        "box": list(box),
    }
    meta_path.write_text(json.dumps(meta))
    return meta


BLINK = {
    "element": "the face of the person in the foreground: their eyes",
    "changes": ["the eyes are fully closed, mid-blink"],
    "rhythm": "blink",
}


def _with_blinks(scenes: list[dict], enabled: bool) -> list[tuple[dict, dict]]:
    """
    Every shot with a person gets a blink, whether the script asked or not.

    A face that never blinks reads as a photograph of a person rather than a
    person, and the writer reliably forgets — it spends its one choice on the
    screens and the props. Blinks come first in the queue for the same reason.
    The locator decides later whether the face is actually close enough to be
    worth animating.
    """
    blinks, others = [], []

    for scene in scenes:
        wants = scene.get("motions", [])
        if enabled and scene.get("characters") and not any(
            m.get("rhythm") == "blink" and "eye" in m.get("element", "").lower()
            for m in wants
        ):
            blinks.append((scene, BLINK))
        others += [(scene, m) for m in wants]

    return blinks + others


def prepare_motions(blueprint: dict, project, cfg: Config) -> dict[int, list[dict]]:
    """Build every animated element this film needs."""
    if not cfg.micro_animation:
        return {}

    # Blinks are budgeted separately from everything else, and deliberately.
    # `MAX_MOTIONS` exists to limit the writer's element animations, which on
    # illustrated styles are unreliable — the model cannot redraw a crop stroke
    # for stroke, so half the picture ends up swapping. A blink is the opposite
    # case: an eyelid is the most compact edit there is, it has always worked,
    # and it is the difference between a person and a photograph of a person.
    # Setting MAX_MOTIONS to 0 to stop the bad ones used to silently stop these
    # too, which threw away the one kind that was fine.
    requests = _with_blinks(blueprint["scenes"], cfg.blinks)
    blinks = [r for r in requests if r[1] is BLINK]
    others = [r for r in requests if r[1] is not BLINK]
    requests = blinks[:MAX_BLINKS_PER_FILM] + others[:MAX_MOTIONS_PER_FILM]

    if not requests:
        return {}

    print(f"\n🎭  Animating {len(requests)} element(s)\n")
    out: dict[int, list[dict]] = {}

    for scene, motion in requests:
        index = scene["index"]
        tag = f"scene_{index:02d}_{len(out.get(index, []))}"
        try:
            meta = build_motion(
                project.image_path(index), motion, project.root / "motion", tag, cfg
            )
        except Exception as exc:  # noqa: BLE001
            # An animation is a bonus, never a reason to lose the film.
            print(f"      – shot {index:02d} — {type(exc).__name__}, skipping")
            meta = None
        if meta:
            out.setdefault(index, []).append(meta)
            print(f"      ✅ shot {index:02d} — {motion['element'][:44]} "
                  f"({motion['rhythm']}, {len(meta['frames'])} state(s))")
        else:
            print(f"      – shot {index:02d} — “{motion['element'][:40]}” "
                  f"could not be animated")

    return out
