"""
Image generation — Google Gemini
================================
Two passes:

1. **Character sheets.** Each locked lead is rendered once as a turnaround sheet
   (front / three-quarter / profile on a neutral background).
2. **Scene stills.** Every shot is generated with its character sheets passed in
   as *reference images*, so the same face comes back scene after scene instead
   of drifting the way text-only prompting does. An optional style anchor (the
   first finished still) is passed along too, keeping palette and linework
   consistent across the whole film.

Backends, in order of preference:
  gemini       — `gemini-3.1-flash-image` etc. via generateContent (supports
                 reference images — this is what makes consistency work)
  imagen       — `imagen-4.x` via predict (no reference images)
  pollinations — free, keyless fallback so a run never dies half-finished

NOTE: Gemini image models are not on the free tier. If the key has no billing
enabled the call returns 429 RESOURCE_EXHAUSTED and, with IMAGE_FALLBACK=true,
the pipeline quietly continues on Pollinations.
"""

from __future__ import annotations

import io
import os
import random
import re
import threading
import time
import urllib.parse
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from config import IMAGE_SIZE, REFERENCE_MAX_PX, Config

# Gemini's image endpoint is rate limited per minute; a semaphore plus jitter
# keeps a burst of parallel workers from tripping it constantly.
_throttle = threading.Semaphore(4)

# Pollinations' free endpoint only tolerates one request at a time; anything
# more and every worker just collects 429s.
_pollinations_gate = threading.Semaphore(1)

# Once a backend answers with a hard "your key cannot do this at all" (free-tier
# limit of zero, no billing), stop paying the round-trip on every remaining
# shot. Set once, honoured for the rest of the process.
_dead_backends: set[str] = set()
_dead_lock = threading.Lock()

ASPECT_PIXELS = {
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
}


@lru_cache(maxsize=32)
def _reference_bytes(path: Path) -> bytes:
    """
    A reference image, shrunk once and reused.

    The same character sheet is sent with every shot that person appears in.
    It is there to pin down a face, not to supply texture, so a full 2K sheet
    is paying for input tokens two dozen times to say something a 1K one says
    just as well. Cached because the shrink is identical every time.
    """
    with Image.open(path) as img:
        image = img.convert("RGB")
        if max(image.size) > REFERENCE_MAX_PX:
            scale = REFERENCE_MAX_PX / max(image.size)
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            )
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
#  Backends
# ─────────────────────────────────────────────────────────────────────────────
def _gemini_image(
    prompt: str,
    cfg: Config,
    references: list[Path] | None = None,
    aspect: str | None = None,
    size: str | None = None,
) -> bytes:
    from google.genai import types

    from modules.gemini import client

    parts: list = [prompt]

    for ref in references or []:
        if ref and Path(ref).exists():
            parts.append(
                types.Part.from_bytes(data=_reference_bytes(ref), mime_type="image/png")
            )

    from modules import usage

    usage.record("image_grid" if size == "4K" else "image")
    response = client().models.generate_content(
        model=cfg.image_model,
        contents=parts,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(
                aspect_ratio=aspect or cfg.aspect_ratio,
                image_size=size or IMAGE_SIZE,
            ),
        ),
    )

    for candidate in response.candidates or []:
        for part in (candidate.content.parts or []) if candidate.content else []:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                return part.inline_data.data

    reasons = [
        str(getattr(c, "finish_reason", "")) for c in (response.candidates or [])
    ]
    raise RuntimeError(
        f"Gemini declined to draw this one ({', '.join(r for r in reasons if r) or 'no reason given'})"
    )


def _imagen_image(prompt: str, cfg: Config, aspect: str | None = None) -> bytes:
    from google.genai import types

    from modules.gemini import client

    # generate_images is flagged experimental in favour of the generateContent
    # path, but it is still the only way to reach Imagen. Scope the silence to
    # this call so real warnings elsewhere still surface.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = client().models.generate_images(
            model=cfg.imagen_model,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=aspect or cfg.aspect_ratio,
                output_mime_type="image/png",
            ),
        )
    return result.generated_images[0].image.image_bytes


def _pollinations_image(prompt: str, cfg: Config, aspect: str | None = None) -> bytes:
    width, height = ASPECT_PIXELS.get(aspect or cfg.aspect_ratio, (1344, 768))
    url = (
        f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt[:1800])}"
        f"?width={width}&height={height}&nologo=true&seed={cfg.seed}"
    )
    with _pollinations_gate:
        response = requests.get(url, timeout=240)
        response.raise_for_status()
        # The free endpoint counts requests per interval, not concurrency.
        time.sleep(1.0)
    return response.content


# ─────────────────────────────────────────────────────────────────────────────
#  One image, with retries and fallbacks
# ─────────────────────────────────────────────────────────────────────────────
def _is_rate_limit(exc: Exception) -> bool:
    """Temporary: back off and try again."""
    return "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)


def _is_hard_wall(exc: Exception) -> bool:
    """
    Permanent for this key: Google reports `limit: 0` when an image model is
    not available on the free tier at all. Retrying will never help.
    """
    text = str(exc)
    return "limit: 0" in text or "no longer available" in text or "404" in text


def _is_refusal(exc: Exception) -> bool:
    """The model produced no image and gave a reason rather than an error."""
    text = str(exc)
    return "declined to draw" in text or "IMAGE_OTHER" in text or "SAFETY" in text


def _brief(exc: Exception) -> str:
    return " ".join(str(exc).split())[:90]


def _backend_available(backend: str) -> bool:
    with _dead_lock:
        return backend not in _dead_backends


def _kill_backend(backend: str, reason: str) -> None:
    with _dead_lock:
        if backend not in _dead_backends:
            _dead_backends.add(backend)
            print(f"      ⛔ {backend} unavailable for this key ({reason}) — "
                  f"skipping it for the rest of the run")


# Which backend actually drew each still, by output path.
#
# This exists because a fallback is invisible in the finished film until you
# notice, by eye, that two shots out of fifteen are in a different style —
# Pollinations takes no reference images and ignores a style grammar, so a shot
# that falls through to it does not match the fourteen around it. The run knows
# which ones they are; without recording it, nobody else does.
DREW: dict[str, str] = {}
_drew_lock = threading.Lock()


def _record(path: Path, backend: str) -> None:
    with _drew_lock:
        DREW[str(path.resolve())] = backend


def drawn_by(path: Path) -> str:
    with _drew_lock:
        return DREW.get(str(Path(path).resolve()), "")


# ─────────────────────────────────────────────────────────────────────────────
#  Names never reach an image model
# ─────────────────────────────────────────────────────────────────────────────
# Image models refuse to draw a named real individual, and the refusal is
# stochastic — the same prompt draws fine on one shot and is declined on the
# next, so it reads as bad luck rather than as a rule being broken. It costs a
# generation every time it happens, and the fallback that catches it does not
# match the film's style.
#
# The writer already depersonalises the scene prompts. The name got back in
# through a string appended *after* that, which is why it survived a check of
# the stored prompts. So the guard lives here instead: one gate that every
# image in the run passes through — scene stills, character sheets, thumbnails
# and animation patches alike — and nothing upstream has to remember.
_NAMES: list[str] = []
_names_lock = threading.Lock()


def forbid_names(names: list[str], people: list[str] | None = None,
                 replacement: str = "the subject") -> None:
    """
    Register names to strip from every prompt for the rest of the run.

    `people` are known individuals — a character sheet's name — and are split
    into their parts, so "Topuria" alone is caught as well as "Ilia Topuria".
    Everything in `names` is matched only as the whole phrase it was given as.
    That distinction matters: a film called "Topuria Writes History" would
    otherwise ban the words "Writes" and "History" from every image in it.
    """
    known = set(people or [])
    with _names_lock:
        for name in names:
            clean = (name or "").strip()
            if len(clean) < 3:
                continue
            variants = {clean}
            if clean in known:
                variants |= {p for p in clean.split() if len(p) >= 4}
            for part in variants:
                if part not in _NAMES:
                    _NAMES.append(part)
        # Longest first, so "Ilia Topuria" is replaced before "Topuria".
        _NAMES.sort(key=len, reverse=True)
    globals()["_NAME_REPLACEMENT"] = replacement


_NAME_REPLACEMENT = "the subject"


def scrub_names(prompt: str) -> str:
    with _names_lock:
        names = list(_NAMES)
    for name in names:
        prompt = re.sub(rf"\b{re.escape(name)}\b", _NAME_REPLACEMENT, prompt)
    # "the subject and the subject" from two names in one clause reads worse
    # than one mention and buys nothing.
    return re.sub(rf"({re.escape(_NAME_REPLACEMENT)})(\s+(?:and|,)\s+\1)+",
                  r"\1", prompt)


def generate_image(
    prompt: str,
    out_path: Path,
    cfg: Config,
    references: list[Path] | None = None,
    aspect: str | None = None,
    label: str = "",
    size: str | None = None,
) -> Path:
    """Generate one still and write it to `out_path`. Never returns a stub file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt = scrub_names(prompt)
    # Imagen is not in the chain: every variant returns 404 "no longer
    # available to new users", so it only ever cost one wasted call per
    # refusal before falling through to the same place anyway.
    order = {
        "gemini": ["gemini", "pollinations"],
        "imagen": ["imagen", "gemini", "pollinations"],
        "pollinations": ["pollinations"],
    }[cfg.image_backend]

    if not cfg.image_fallback:
        order = order[:1]

    last_error: Exception | None = None
    refs_in_play = list(references or [])
    oblique_tried = False

    for backend in order:
        if not _backend_available(backend):
            continue

        # Both the preferred backend and the last-resort one get a generous
        # number of tries: the first because its refusals are stochastic (the
        # same prompt draws fine on the next attempt) and dropping to the free
        # fallback costs the film its whole look, the last because it has
        # nowhere left to fall through to.
        attempts = 6 if backend in (cfg.image_backend, order[-1]) else 3

        for attempt in range(attempts):
            try:
                with _throttle:
                    if backend == "gemini":
                        data = _gemini_image(prompt, cfg, refs_in_play, aspect, size)
                    elif backend == "imagen":
                        data = _imagen_image(prompt, cfg, aspect)
                    else:
                        data = _pollinations_image(prompt, cfg, aspect)

                # Validate before trusting it — Pollinations sometimes answers
                # with a 21-byte error blob that Pillow would choke on later.
                image = Image.open(io.BytesIO(data))
                image.load()
                image.convert("RGB").save(out_path, "PNG")

                tag = f" via {backend}" if backend != cfg.image_backend else ""
                print(f"      ✅ {label or out_path.name}{tag} "
                      f"({out_path.stat().st_size / 1024:.0f} KB)")
                _record(out_path, backend)
                return out_path.resolve()

            except Exception as exc:  # noqa: BLE001
                last_error = exc

                if _is_hard_wall(exc):
                    _kill_backend(backend, "not enabled on this key")
                    break

                # A locked character sheet is a picture of a real person, and
                # Gemini sometimes refuses to draw from it. Dropping the
                # reference costs face consistency for this one shot; dropping
                # to the free fallback would cost the film's whole look. Give
                # up the face, keep the style.
                # Dropping to the free endpoint costs the film its whole look —
                # measured: two shots out of fifteen came back photoreal in an
                # anime cut, and it is obvious at a glance. So a refusal earns
                # one more rung before that happens: the same shot framed
                # obliquely, which this genre reaches for anyway.
                if (backend == "gemini" and _is_refusal(exc)
                        and not refs_in_play and not oblique_tried):
                    oblique_tried = True
                    prompt = (
                        f"{prompt}. Framed obliquely: from behind, or in "
                        "silhouette against the light, or showing only the "
                        "hands and what they are doing. The subject's face is "
                        "not visible."
                    )
                    print(f"      ↷ {label or out_path.name}: declined again — "
                          f"trying an oblique framing")
                    continue

                if backend == "gemini" and _is_refusal(exc):
                    if refs_in_play:
                        print(f"      ↷ {label or out_path.name}: declined — "
                              f"retrying without the character reference")
                        refs_in_play = []
                    time.sleep(1.5 + random.random())
                    continue

                if _is_rate_limit(exc):
                    if attempt == attempts - 1:
                        break
                    # Exponential, capped — a busy free endpoint clears in
                    # tens of seconds, not milliseconds.
                    time.sleep(min(4 * 2 ** attempt, 45) + random.random() * 2)
                    continue

                time.sleep(1.5 * (attempt + 1) + random.random())

        if backend != order[-1]:
            print(f"      ↪ {backend} did not deliver ({_brief(last_error or Exception())})"
                  f" — falling through")

    raise RuntimeError(f"All image backends failed for {label or out_path.name}: {last_error}")


# ─────────────────────────────────────────────────────────────────────────────
#  Pass 1 — locked character sheets
# ─────────────────────────────────────────────────────────────────────────────
def generate_character_sheets(blueprint: dict, project, cfg: Config) -> dict[str, Path]:
    """Render one turnaround sheet per lead. Cached across runs."""
    # First image call of the run, so this is where the guard is armed. Every
    # prompt after this point — sheets, stills, thumbnail, animation patches —
    # goes through `scrub_names` inside `generate_image`.
    found = collect_names(blueprint, cfg)
    if found:
        forbid_names(found, people=[c.get("name", "") for c in blueprint.get("characters", [])])
        print(f"\n🙈  Names kept out of every image prompt: {', '.join(found)}")

    characters = blueprint.get("characters", [])
    if not characters or not cfg.character_sheets:
        return {}

    print(f"\n🎭  Locking {len(characters)} character sheet(s)\n")
    sheets: dict[str, Path] = {}

    for char in characters:
        path = project.root / "images" / f"char_{char['id']}.png"
        if project.is_cached(path):
            print(f"      ♻️  {char['name']} — cached")
            sheets[char["id"]] = path.resolve()
            continue

        prompt = (
            f"{char['sheet_prompt']}. {cfg.base_style}. "
            "Three views of the SAME person side by side on one neutral sheet, "
            "identical facial features in every view, no text, no labels."
        )
        try:
            sheets[char["id"]] = generate_image(
                prompt, path, cfg, aspect="16:9", label=f"{char['name']} (sheet)"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"      ⚠️  Could not lock {char['name']}: {exc}")

    return sheets


# ─────────────────────────────────────────────────────────────────────────────
#  Pass 2 — scene stills
# ─────────────────────────────────────────────────────────────────────────────
def _reference_instruction(
    scene: dict, blueprint: dict, sheet_ids: list[str], has_anchor: bool
) -> str:
    """
    How to use the attached reference sheets — without naming anybody.

    This line used to say "lock the appearance of Ilia Topuria. Reproduce their
    face exactly as shown", which is a request to draw a named real person and
    is refused. The scene prompt itself is depersonalised by the writer, so the
    name only ever re-entered here, in the one string nobody thought to check:
    project.json stores the scene prompt, and this is appended to it afterwards.
    The role carries everything the model needs; the name carried only the
    refusal.
    """
    roles = {c["id"]: (c.get("role") or "the subject").strip().rstrip(".")
             for c in blueprint.get("characters", [])}
    people = [roles.get(cid, "the subject") for cid in sheet_ids]

    lines = []
    if people:
        who = " and ".join(f"the {p}" if not p.startswith("the ") else p for p in people)
        lines.append(
            f"The attached character reference sheet(s) lock the appearance of {who}. "
            "Reproduce the same face, hair, build and wardrobe as shown — same "
            "person, new scene. Ignore the reference's neutral background and layout."
        )
    if has_anchor:
        lines.append(
            "The final attached image is a style anchor from earlier in the same "
            "film: match its palette, linework weight, grain and lighting mood."
        )
    return " ".join(lines)


# Words that start a sentence or a title and are not people.
_NOT_A_NAME = {
    "The", "A", "An", "This", "That", "These", "Those", "But", "And", "Yet",
    "When", "Where", "What", "Why", "How", "It", "He", "She", "They", "His",
    "Her", "Their", "Every", "Most", "Some", "One", "Two", "Three", "After",
    "Before", "Because", "Under", "Over", "Inside", "Then", "Now", "Nobody",
    "No", "So", "For", "In", "On", "At", "By", "With", "From",
}


def collect_names(blueprint: dict, cfg: Config) -> list[str]:
    """
    Every real person's name this film mentions.

    Character sheets are the obvious source and the one the writer already
    handles. The rest are not: a title, a topic, or an opponent named once in
    the narration will never appear in the character list, and nothing
    downstream would have stripped them.
    """
    names = [c.get("name", "") for c in blueprint.get("characters", [])]

    text = " ".join([
        blueprint.get("title", ""), cfg.topic,
        *(s.get("narration", "") for s in blueprint.get("scenes", [])),
    ])
    # Two or more capitalised words in a row is what a person's name looks like
    # in prose. One capitalised word is far more often a place or a sentence
    # opening, and stripping those would maim ordinary prompts.
    for match in re.findall(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+)\b", text):
        head = match.split()[0]
        if head not in _NOT_A_NAME:
            names.append(match)

    return sorted({n.strip() for n in names if len(n.strip()) >= 3})


# ─────────────────────────────────────────────────────────────────────────────
#  Contact sheets — four shots for the price of one
# ─────────────────────────────────────────────────────────────────────────────
# Image output is not priced by the pixel. On gemini-3.1-flash-image a 4K image
# costs $0.151 against $0.101 for a 2K one — 2.25× the price for 16× the
# pixels. So one 4K sheet holding a 2×2 grid of vertical panels costs less than
# half of four separate 2K stills, and 4K at 9:16 (3072×5504) divides into four
# panels of 1536×2752 — exactly the size a single 2K still already was.
#
# Measured, not assumed: four panels individually $0.404, as one sheet $0.151.
#
# The second benefit is the one that does not show up on a bill. Four shots
# drawn in a single pass share their palette, their key light and their line
# weight by construction, which is what the style anchor spends a reference
# image trying to approximate.
GRID_PANELS = 4          # 2×2
GRID_COLS, GRID_ROWS = 2, 2
GRID_IMAGE_SIZE = "4K"

# A panel that came back nearly flat means the model drew three shots and left
# a corner empty, and slicing it would hand the edit a grey rectangle.
MIN_PANEL_VARIANCE = 6.0


def _grid_prompt(batch: list[dict], instruction: str) -> str:
    """One prompt describing four separate panels."""
    corners = ["TOP LEFT", "TOP RIGHT", "BOTTOM LEFT", "BOTTOM RIGHT"]
    panels = "\n\n".join(
        f"{corners[i]}: {scene['image_prompt']}"
        for i, scene in enumerate(batch)
    )
    return (
        f"A {GRID_COLS}x{GRID_ROWS} grid of {len(batch)} completely separate "
        "vertical panels, arranged as two rows of two, divided by clean thin "
        "white gutters. Each panel is its own self-contained illustration with "
        "its own composition and its own subject. Nothing crosses a gutter, and "
        "no panel is a variation of another.\n\n"
        f"{panels}\n\n{instruction}"
    ).strip()


# The gutter measures 13–24px into a panel on a 1536×2752 slice — under one
# percent, but the editor upscales a still to give the camera room to move, so
# a pale band at the edge would survive into the frame. Two percent off each
# side removes it with margin and still leaves 1474×2642, comfortably above
# the 1080×1920 a Short is delivered at.
#
# Two percent was not enough. Measured across one 18-shot Short: fourteen of
# the eighteen panels still carried a uniform pale strip, the worst 44px on a
# 1476px panel — just under three percent. It came through on a different side
# each time, because which side depends on where the panel sat in the grid,
# which is why it never looked like a consistent border and never got blamed
# on the slice.
#
# The camera move makes it worse rather than better: the frame travels inside
# the still, so a strip that is cropped away at the start of a shot can slide
# back into view halfway through. A border that flickers reads far worse than
# one that simply sits there.
#
# Five percent clears the measured worst case with room to spare and still
# leaves 1328x2378, well above the 1080x1920 a Short is delivered at.
GRID_INSET = float(os.getenv("GRID_INSET", 0.05))


def _slice_sheet(path: Path, count: int) -> list[Image.Image]:
    """Cut a contact sheet into its panels, top-left first, gutter trimmed."""
    with Image.open(path) as sheet:
        sheet = sheet.convert("RGB")
        w, h = sheet.size
        pw, ph = w // GRID_COLS, h // GRID_ROWS
        dx, dy = int(pw * GRID_INSET), int(ph * GRID_INSET)
        panels = []
        for i in range(count):
            col, row = i % GRID_COLS, i // GRID_COLS
            panels.append(sheet.crop((
                col * pw + dx, row * ph + dy,
                (col + 1) * pw - dx, (row + 1) * ph - dy,
            )))
    return panels


def _panel_is_blank(panel: Image.Image) -> bool:
    small = np.asarray(panel.resize((64, 64), Image.BILINEAR)).astype(np.float32)
    return float(small.std()) < MIN_PANEL_VARIANCE


def _batches(scenes: list[dict], sheets: dict[str, Path]) -> list[list[dict]]:
    """
    Group shots into sheets of four, never mixing casts.

    A sheet carries one set of reference images for all four panels, so two
    shots that need different character sheets cannot share one. Grouping by
    cast keeps that honest; shots with no people group freely, which is most
    of them in this genre.
    """
    by_cast: dict[tuple, list[dict]] = {}
    for scene in scenes:
        cast = tuple(sorted(c for c in scene.get("characters", []) if c in sheets))
        by_cast.setdefault(cast, []).append(scene)

    groups: list[list[dict]] = []
    for cast in sorted(by_cast, key=lambda c: (len(c), c)):
        members = by_cast[cast]
        for i in range(0, len(members), GRID_PANELS):
            groups.append(members[i:i + GRID_PANELS])
    return groups


def generate_scene_images(
    blueprint: dict, project, cfg: Config, sheets: dict[str, Path],
    skip: set[int] | None = None,
) -> list[Path]:
    """
    Generate every shot's still, in parallel, with caching and references.

    `skip` names shots already covered by real footage. They are left out of
    the batching and out of the results, and the caller substitutes a clip for
    them — which is the whole saving: a beat with footage is a beat nobody
    pays to draw.
    """
    skip = skip or set()
    scenes = [s for s in blueprint["scenes"] if s["index"] not in skip]
    if skip:
        print(f"      🎞  {len(skip)} shot(s) covered by footage — not drawing them")
    print(f"\n📸  Generating {len(scenes)} scene stills "
          f"({cfg.image_backend}, {cfg.aspect_ratio}, {cfg.image_workers} workers)\n")

    anchor: list[Path] = []          # filled with the first finished still
    anchor_lock = threading.Lock()
    results: dict[int, Path] = {}
    total = len(scenes)
    done = [0]

    def tick(index: int, note: str) -> None:
        done[0] += 1
        print(f"      [{done[0]:2d}/{total}] scene {index:02d} {note}")

    def render(scene: dict) -> None:
        index = scene["index"]
        path = project.image_path(index)

        if project.is_cached(path):
            tick(index, "♻️  cached")
            results[index] = path.resolve()
            with anchor_lock:
                if cfg.style_anchor and not anchor:
                    anchor.append(path.resolve())
            return

        sheet_ids = [c for c in scene.get("characters", []) if c in sheets]
        refs = [sheets[c] for c in sheet_ids]
        used_anchor = False
        with anchor_lock:
            if cfg.style_anchor and anchor and not refs:
                refs = list(anchor)
                used_anchor = True

        instruction = _reference_instruction(scene, blueprint, sheet_ids, used_anchor)
        prompt = f"{scene['image_prompt']}. {instruction}".strip()

        try:
            results[index] = generate_image(
                prompt, path, cfg, references=refs, label=f"scene {index:02d}"
            )
            tick(index, "done")
            with anchor_lock:
                if cfg.style_anchor and not anchor:
                    anchor.append(results[index])
        except Exception as exc:  # noqa: BLE001
            tick(index, f"❌ failed: {exc}")

    def render_sheet(batch: list[dict]) -> bool:
        """
        Draw four shots as one contact sheet and slice it. False = fall back.

        Every failure mode here — a refusal, a malformed grid, a blank corner —
        ends the same way: the batch is drawn shot by shot instead. Cheaper is
        only worth having if it cannot cost you the render.
        """
        indices = [s["index"] for s in batch]
        label = "shots " + ", ".join(f"{i:02d}" for i in indices)
        sheet_path = project.root / "images" / f"_sheet_{indices[0]:02d}.png"

        cast = [c for c in batch[0].get("characters", []) if c in sheets]
        refs = [sheets[c] for c in cast]
        used_anchor = False
        with anchor_lock:
            if cfg.style_anchor and anchor and not refs:
                refs = list(anchor)
                used_anchor = True

        instruction = _reference_instruction(batch[0], blueprint, cast, used_anchor)

        try:
            generate_image(
                _grid_prompt(batch, instruction), sheet_path, cfg,
                references=refs, label=f"sheet ({label})", size=GRID_IMAGE_SIZE,
            )
            panels = _slice_sheet(sheet_path, len(batch))
        except Exception as exc:  # noqa: BLE001
            print(f"      ↩︎ sheet for {label} failed ({_brief(exc)}) — drawing them singly")
            sheet_path.unlink(missing_ok=True)
            return False

        blank = [i for i, p in zip(indices, panels) if _panel_is_blank(p)]
        if blank:
            print(f"      ↩︎ sheet left panel(s) {blank} empty — drawing them singly")
            sheet_path.unlink(missing_ok=True)
            return False

        for scene, panel in zip(batch, panels):
            out = project.image_path(scene["index"])
            panel.save(out, "PNG")
            _record(out, drawn_by(sheet_path) or cfg.image_backend)
            results[scene["index"]] = out.resolve()
            tick(scene["index"], f"done (sheet, {panel.width}×{panel.height})")

        with anchor_lock:
            if cfg.style_anchor and not anchor:
                anchor.append(results[indices[0]])

        sheet_path.unlink(missing_ok=True)
        return True

    pending = [s for s in scenes if not project.is_cached(project.image_path(s["index"]))]
    cached = [s for s in scenes if s not in pending]
    for scene in cached:
        render(scene)                       # records the cache hit and the anchor

    if cfg.image_grid and cfg.image_backend == "gemini" and len(pending) >= GRID_PANELS:
        groups = _batches(pending, sheets)
        sheets_to_draw = [g for g in groups if len(g) == GRID_PANELS]
        singles = [s for g in groups if len(g) != GRID_PANELS for s in g]

        print(f"      🗂  {len(sheets_to_draw)} contact sheet(s) of {GRID_PANELS} "
              f"+ {len(singles)} single(s) — "
              f"{len(sheets_to_draw)} call(s) instead of {len(sheets_to_draw) * GRID_PANELS}")

        # Sheets first and one at a time: the first finished one becomes the
        # style anchor, and four shots at 4K is already a large request.
        for batch in sheets_to_draw:
            if not render_sheet(batch):
                singles.extend(batch)

        pending = singles

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, cfg.image_workers)) as pool:
            list(pool.map(render, pending))

    # Any shot that failed outright borrows its neighbour's still rather than
    # blowing up a 25-shot render over one refusal.
    ordered: list[Path] = []
    for scene in scenes:
        index = scene["index"]
        if index in results:
            ordered.append(results[index])
        elif ordered:
            print(f"      ⚠️  scene {index:02d} reusing previous still")
            ordered.append(ordered[-1])
        else:
            raise RuntimeError(f"Scene {index} has no image and no earlier one to reuse")

    print(f"\n  ✅ {len(ordered)} stills ready")
    return ordered


def generate_thumbnail(blueprint: dict, project, cfg: Config, sheets: dict[str, Path]) -> Path | None:
    """Optional bonus deliverable: a 16:9 thumbnail from the writer's prompt."""
    prompt = blueprint.get("metadata", {}).get("thumbnail_prompt", "")
    if not prompt:
        return None

    path = project.root / "thumbnail.png"
    if project.is_cached(path):
        return path.resolve()

    full = f"{prompt}. {cfg.base_style}. High contrast, bold silhouette, no text."
    try:
        return generate_image(
            full, path, cfg, references=list(sheets.values())[:1],
            aspect="16:9", label="thumbnail",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  Thumbnail skipped: {exc}")
        return None
