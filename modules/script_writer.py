"""
Script writer — Gemini
======================
Turns a one-line topic (plus optional research notes) into a complete
armchair-documentary blueprint:

  Stage 1  Outline      — title, logline, style bible, colour logic, motif bank,
                          LOCKED CHARACTER SHEETS, act structure with timecodes
  Stage 2  Shot lists   — per act: narration + shots (visual, image prompt,
                          motion, transition, lower third, speech bubble)
  Stage 3  Metadata     — YouTube title, description, tags, thumbnail prompt

The output mirrors the hand-written treatment format: narration script with
act timecodes, a shot list table, and production notes.
"""

from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel, Field

from config import (
    FX_TYPES,
    MAX_MOTIONS_PER_SHOT,
    MAX_WORDS_PER_SCENE,
    MOTION_RHYTHMS,
    MOTION_TYPES,
    NARRATION_WPM,
    STYLE_PRESETS,
    TRANSITIONS,
    Config,
)

# Max comic speech bubbles in a 5-minute cut. More than this and it stops
# feeling like punctuation and starts feeling like a cartoon.
MAX_BUBBLES = 3


# ─────────────────────────────────────────────────────────────────────────────
#  Schemas
# ─────────────────────────────────────────────────────────────────────────────
class LightingVariant(BaseModel):
    id: str = Field(description="Short slug, e.g. 'nob'.")
    when: str = Field(description="When this variant is used.")
    prompt: str = Field(
        description="Lighting/colour shift only — the face must stay unchanged."
    )


class CharacterSheet(BaseModel):
    id: str = Field(description="Slug, e.g. 'carl_force'.")
    name: str
    role: str = Field(description="Who they are in one short line.")
    appearance: str = Field(
        description=(
            "Concrete details. For a person: age, build, hair, dress. For a "
            "creature or machine: height, anatomy, silhouette, surface, "
            "markings, what it carries."
        )
    )
    sheet_prompt: str = Field(
        description=(
            "Full character reference sheet prompt: 'character reference sheet, "
            "<style>, front view, 3/4 view and side profile of the same subject, "
            "<appearance>, consistent features across all angles, neutral "
            "studio background'."
        )
    )
    lighting_variants: list[LightingVariant] = Field(
        description="Usually empty. Only for alter-egos or era shifts."
    )


class Act(BaseModel):
    id: str = Field(description="Slug: 'cold_open', 'act_1' …")
    title: str = Field(description="COLD OPEN / SETUP / ESCALATION / TWIST / CLOSE …")
    start_seconds: float
    end_seconds: float
    goal: str = Field(description="What this act must land on the viewer.")
    key_points: list[str] = Field(description="Facts this act has to cover, in order.")
    shot_count: int = Field(description="How many stills this act needs.")


class Outline(BaseModel):
    title: str
    subtitle: str = Field(description="One line under the title, e.g. the genre note.")
    logline: str
    style_bible: str = Field(
        description="The visual grammar every single image inherits. One paragraph."
    )
    color_logic: str = Field(description="How colour encodes meaning across the film.")
    motif_bank: list[str] = Field(
        description="Reusable prompt fragments for recurring visual motifs."
    )
    characters: list[CharacterSheet] = Field(
        description=(
            "Only true recurring on-camera leads. Two or three at most. "
            "A non-human subject the film exists to show — a creature, a "
            "machine, a hypothetical opponent — counts as a lead and needs a "
            "sheet like anyone else."
        )
    )
    offscreen_notes: str = Field(
        description="People deliberately kept silhouetted/off-camera, and why."
    )
    acts: list[Act]
    accuracy_note: str = Field(
        description="Which beats are documented record and which are dramatised."
    )
    ambience: str = Field(
        description=(
            "A single room-tone prompt that sits under the whole film — "
            "'quiet government office at night, distant hum of servers'. "
            "Kept very low in the mix."
        )
    )


class MicroMotion(BaseModel):
    element: str = Field(
        description=(
            "The one thing in frame that moves, described so it can be found in "
            "the picture: 'the man's eyes', 'the fingers resting on the "
            "keyboard', 'the judge's hand holding the gavel', 'the cursor in "
            "the chat window'. One element, not a scene."
        )
    )
    changes: list[str] = Field(
        description=(
            "One or two alternate states of that element, each written as a "
            "complete instruction for redrawing it: 'the eyes are fully closed, "
            "mid-blink'; 'the fingers are pressed down onto the keys'; 'the "
            "gavel has struck the block, hand low'. Describe only the element."
        )
    )
    rhythm: str = Field(
        description=(
            "blink — at rest, with a quick return every few seconds (eyes). "
            "loop — continuous back and forth (fingers typing, a flickering "
            "cursor). once — one deliberate action partway through the shot "
            "(a gavel coming down, a stamp landing)."
        )
    )


class Shot(BaseModel):
    beat: str = Field(description="Short beat label, e.g. 'Escalation'.")
    narration: str = Field(
        description=f"The exact words spoken over this shot. Max {MAX_WORDS_PER_SCENE} words."
    )
    visual: str = Field(description="Plain-English description of what is on screen.")
    image_prompt: str = Field(
        description=(
            "Image generator prompt for this shot — subject, composition, lighting. "
            "Do NOT repeat the style bible; it is appended automatically."
        )
    )
    characters: list[str] = Field(
        description="Character ids visible in this shot. Empty for object/place shots."
    )
    lighting_variant: str = Field(description="Variant id, or empty string.")
    motion: str = Field(description=f"One of: {', '.join(MOTION_TYPES)}.")
    motion_intensity: str = Field(description="subtle | medium | strong")
    transition: str = Field(description=f"One of: {', '.join(TRANSITIONS)}.")
    lower_third: str = Field(
        description="On-screen name card, e.g. 'Carl Force — DEA'. Empty if none."
    )
    bubble_text: str = Field(description="Comic speech bubble line, or empty string.")
    bubble_speaker: str = Field(description="Who says it. Empty if no bubble.")
    bubble_verbatim: bool = Field(
        description="True only if it is a documented quote. False = dramatised."
    )
    fx: list[str] = Field(
        description=(
            "Ambient effects for this shot, from: flicker (a screen or practical "
            "light is in frame), particles (rain, dust or smoke in the air), "
            "breathe (a held shot of a person). Usually one, often none."
        )
    )
    motions: list[MicroMotion] = Field(
        description=(
            "Things in this shot that actually move. Zero, one, or at most two. "
            "Only pick an element that is clearly visible and large enough to "
            "read — a face in close-up, hands on a keyboard, an object being "
            "used. Leave empty for wide shots, landscapes and pure graphics."
        )
    )
    sfx: str = Field(
        description=(
            "A short sound-effect prompt for what is audibly happening in this "
            "shot — 'fingers typing on a mechanical keyboard, dry room', 'a car "
            "door closing in a quiet street'. Empty when the shot is silent."
        )
    )


class ShotList(BaseModel):
    shots: list[Shot]


class Metadata(BaseModel):
    youtube_title: str = Field(description="Under 70 characters, curiosity-driven.")
    description: str = Field(description="2–3 paragraphs, no clickbait lies.")
    tags: list[str]
    thumbnail_prompt: str
    pinned_comment: str = Field(description="Sources and the accuracy caveat.")


# ─────────────────────────────────────────────────────────────────────────────
#  Gemini plumbing
# ─────────────────────────────────────────────────────────────────────────────
def _client():
    from modules.gemini import client

    return client()


# Errors that will not clear by waiting. Retrying an empty balance four times
# with exponential backoff wastes fifteen seconds and buries the one sentence
# that actually tells you what to do.
_BILLING = ("credits are depleted", "billing", "quota", "exceeded your current")


def _is_out_of_credit(exc: Exception) -> bool:
    text = str(exc).lower()
    return "resource_exhausted" in text and any(t in text for t in _BILLING)


class OutOfCredit(RuntimeError):
    """The key is valid; the balance is not."""


# Two different failures wearing the same word "retry".
#
# A malformed response clears on the next attempt or never, so a few seconds of
# backoff is the whole budget. A 503 is the service saying "come back later",
# and it means minutes — waiting fifteen seconds and giving up throws away a
# run that would have succeeded on its own, which is what happened.
_SERVER_BUSY = ("503", "UNAVAILABLE", "500", "INTERNAL", "overloaded", "high demand")

BUSY_WAITS = (20, 45, 90, 150, 240)     # ~9 minutes in total
QUICK_WAITS = (1, 2, 4, 8)


def _is_server_busy(exc: Exception) -> bool:
    text = str(exc)
    return any(marker in text for marker in _SERVER_BUSY)


def _ask(cfg: Config, system: str, prompt: str, schema, temperature: float = 0.85):
    """One structured Gemini call, with retries on transient failures."""
    from google import genai

    client = _client()
    last_error = None
    busy_waits = list(BUSY_WAITS)
    quick_waits = list(QUICK_WAITS)

    while quick_waits or busy_waits:
        try:
            response = client.models.generate_content(
                model=cfg.writer_model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=temperature,
                ),
            )
            return schema.model_validate(json.loads(response.text))
        except Exception as exc:  # noqa: BLE001 — retry anything transient
            if _is_out_of_credit(exc):
                raise OutOfCredit(
                    "Gemini has no credit left on this key, so nothing can be "
                    "written or drawn. Top up the project's balance at "
                    "https://ai.studio/projects — the key itself is fine, and "
                    "every asset already on disk is kept."
                ) from exc
            last_error = exc

            if _is_server_busy(exc):
                if not busy_waits:
                    break
                wait = busy_waits.pop(0)
                print(f"      ⏳ the model is busy — waiting {wait}s "
                      f"({len(busy_waits)} longer wait(s) left)")
            else:
                if not quick_waits:
                    break
                wait = quick_waits.pop(0)
                print(f"      ↻ writer retry in {wait}s ({type(exc).__name__})")

            time.sleep(wait)

    raise RuntimeError(f"Gemini writer failed: {last_error}")


# ─────────────────────────────────────────────────────────────────────────────
#  House rules shared by every stage
# ─────────────────────────────────────────────────────────────────────────────
# The straight register is the house default and the reason the format works.
# The wry one is still factual and still third person — the comedy is in what
# is noticed and how it is placed, never in the narrator trying to be funny.
# A narrator who signals a joke has spent the authority that made the joke land.
VOICE_BLOCKS = {
    "straight": """HOUSE VOICE
- Third person, past tense, plain declarative sentences. No hype, no "buckle up",
  no rhetorical questions, no addressing the viewer, no "in this video".
- Short sentences carry the turns. A one-line paragraph is a weapon; use it for
  the reveal in each act.""",
    "wry": """HOUSE VOICE — DRY COMIC
- Third person, past tense, plain declarative sentences, delivered absolutely
  straight. Everything below depends on the narrator never once acknowledging
  that any of it is funny.
- The comedy is in the facts and their arrangement: an absurd detail stated
  flatly next to a grand one; an understatement where the subject expects awe;
  a deadpan aside that undercuts the sentence before it.
- Still true. Never exaggerate a fact to make it land better — the joke only
  works if the audience knows it happened.
- BANNED: exclamation marks, "literally", "basically", puns, addressing the
  viewer, jokes about the narrator, anything that signals a joke is coming.
  A signalled joke is a dead one.
- Short sentences carry the turns, and the shortest carries the punchline.""",
}


def _voice_block(cfg: Config) -> str:
    return VOICE_BLOCKS.get(getattr(cfg, "register", "straight"), VOICE_BLOCKS["straight"])


def _house_rules(cfg: Config) -> str:
    return f"""
You write "armchair documentary" YouTube videos: calm, factual, tightly
structured true-story narration over slow-moving illustrated stills.

{_voice_block(cfg)}
- Never invent quotes, names, dates or dollar amounts. If a beat is dramatised
  rather than documented, say so in the accuracy note.
- Language: {cfg.language}.

THE FIRST TEN SECONDS
The very first sentence must state the film's central turn — the thing that
makes this story worth telling — in plain words. Not a preamble, not the
historical background, not the wider category the subject belongs to. The turn
itself.

The instinct is to build chronologically: set the scene, establish the norm,
then reveal the exception. That reads well on paper and fails on a screen. The
viewer arrived because of the exception; if it has not appeared by the time
they have watched a few seconds of scene-setting, they are gone, and nothing
later in the film gets a chance.

  Wrong: "For ten thousand years, humanity bent the wild world to its will.
          Dogs became our defenders, horses bore our burdens…"
          — and the cat, the reason anyone is watching, arrives twenty
          seconds later.

  Right: "Every animal we domesticated, we changed. Except one. And it
          changed us instead."
          — the background then follows as context, and is now interesting
          because we know what it is background *to*.

Say the turn first. Explain it afterwards.

VISUAL GRAMMAR (locked)
{cfg.base_style}

Every shot inherits that grammar — do not restate it in shot prompts. Shot
prompts describe subject, framing, lighting and props only.

MOTION
Everything is slow and eased: comic-panel stillness, barely perceptible drift,
held moments. Allowed values: {', '.join(MOTION_TYPES)}. Prefer 'push_in' and
'static'; use pans sparingly. Intensity is almost always 'subtle'.

SAFETY / TASTE — imply, never depict
This genre handles violent events constantly, and it handles them by pointing
the camera somewhere else. Never describe a body, an injury, blood, a
restrained person, a weapon in use, or a death in progress. Shoot the
aftermath instead: the empty chair, the sealed file, the unmade bed, the
police tape at the end of a corridor, the photograph face-down on a table.
Also: no real-person claims beyond the public record, no minors, and no
on-screen text inside generated images.
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1 — outline, characters, act structure
# ─────────────────────────────────────────────────────────────────────────────
def _plan_outline(cfg: Config) -> Outline:
    acts_hint = max(4, min(6, round(cfg.minutes)))
    brief_block = (
        f"\n\nSOURCE MATERIAL FROM THE PRODUCER — treat as authoritative and cover it:\n{cfg.brief}"
        if cfg.brief.strip()
        else ""
    )

    prompt = f"""
Plan a {cfg.minutes:.0f}-minute armchair documentary about:

{cfg.topic}{brief_block}

Deliver:
1. Title and a one-line subtitle describing the format.
2. A logline.
3. A style bible: extend the locked visual grammar with what is specific to THIS
   story (palette, era, recurring textures). One paragraph, comma-separated
   phrases, usable as a prompt suffix.
4. Colour logic: how colour encodes meaning (present tense vs flashback vs a
   character's alter-ego, etc).
5. A motif bank: {4 + acts_hint} reusable prompt fragments for objects, screens,
   documents, locations this story returns to.
6. LOCKED CHARACTER SHEETS for the true recurring on-camera leads only — two,
   at most three. Anyone who is "the case" rather than "a character" belongs in
   offscreen_notes as silhouetted/off-camera instead of getting a sheet.
   If the story has no recurring people at all (a place, a system, an event),
   return an empty character list and say so in offscreen_notes.

   A subject the viewer came to LOOK AT is a character, whatever it is: the
   creature in a monster breakdown, the machine in a machine breakdown, the
   fighter in a matchup. Being non-human, fictional or hypothetical does not
   make it "the case" — the test is whether the film is worth watching if it
   never appears. If it is not, give it a sheet and describe its anatomy,
   silhouette and surface concretely enough to draw the same one twice.
   Otherwise every shot is written around an absence: a mask, a footprint,
   a heat blur — and the film never delivers the thing it promised.
7. An act structure: a cold open plus {acts_hint} acts, covering exactly
   0 to {cfg.target_seconds:.0f} seconds with no gaps or overlaps. Give each act
   its key points in order and a shot_count. Total shot_count across all acts
   must be {cfg.target_scenes} (± 2).
8. An accuracy note separating documented record from dramatised reenactment.

The whole narration must fit {cfg.target_words} spoken words
(~{NARRATION_WPM:.0f} words per minute).
""".strip()

    return _ask(cfg, _house_rules(cfg), prompt, Outline, temperature=0.9)


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2 — shot list per act
# ─────────────────────────────────────────────────────────────────────────────
def _write_act(
    cfg: Config, outline: Outline, act: Act, recap: str, wants_bubble: bool = False
) -> list[Shot]:
    duration = max(1.0, act.end_seconds - act.start_seconds)
    word_budget = int(duration / 60.0 * NARRATION_WPM)
    shot_count = max(1, act.shot_count)

    char_block = "\n".join(
        f"- {c.id} — {c.name}, {c.role}. {c.appearance}"
        + (
            "  Lighting variants: "
            + ", ".join(f"{v.id} ({v.when})" for v in c.lighting_variants)
            if c.lighting_variants
            else ""
        )
        for c in outline.characters
    ) or "- (no recurring on-camera characters)"

    motif_block = "\n".join(f"- {m}" for m in outline.motif_bank)

    prompt = f"""
FILM: {outline.title}
LOGLINE: {outline.logline}
STYLE BIBLE (already applied to every image — do not repeat it):
{outline.style_bible}
COLOUR LOGIC: {outline.color_logic}

CHARACTERS (use these ids in the `characters` field):
{char_block}

MOTIF BANK (reuse these fragments where they fit):
{motif_block}

STORY SO FAR (do not repeat any of it):
{recap or "(this is the opening — nothing has been shown yet)"}

NOW WRITE: {act.title} — {act.start_seconds:.0f}s to {act.end_seconds:.0f}s.{
  chr(10) + "This is the opening. Shot one must state the central turn outright — see "
            "THE FIRST TEN SECONDS. Background comes after it, never before."
  if act.start_seconds < 1 else ""}
Goal: {act.goal}
Key points, in order:
{chr(10).join(f"  {i + 1}. {p}" for i, p in enumerate(act.key_points))}

RULES
- Exactly {shot_count} shots.
- Total narration across these shots: {word_budget} words, and never fewer than
  {int(word_budget * 0.92)} — this act has to fill its slot on the timeline.
  Max {MAX_WORDS_PER_SCENE} words in any single shot. Every shot needs
  narration except at most one intentional silent beat.
- The narration of the shots, read back to back, must be continuous prose —
  each shot is one or two sentences of the same paragraph, not a summary.
- `image_prompt` = subject + framing + lighting + props for that single moment.
  When a character is in frame, refer to them the way a person would — "the DEA
  agent", "the younger agent" — and put their id in the `characters` field.
  NEVER write a raw id like `carl_force` into prompt or narration text; the
  ids exist only to attach their locked reference image.
- Prefer close-ups of objects, screens and documents over crowds and faces —
  they generate more reliably and cut better.
- `lower_third` only on a character's first appearance, or for a place/date card.
- {"This act carries EXACTLY ONE comic speech bubble — pick the shot where a "
   "line of dialogue genuinely lands, keep it under twelve words, and set "
   "`bubble_verbatim` honestly (true only for a documented quote)."
   if wants_bubble else
   "No speech bubbles in this act — leave `bubble_text` empty everywhere."}
- `transition` is 'cut' by default; 'crossfade' for time passing; 'dip_to_black'
  only on a hard act break.
- `fx` is ambient life: 'flicker' when a screen or practical light is in frame,
  'particles' only when the air itself has something in it (rain, dust, smoke),
  'breathe' for a held shot of a person. Often none.

- `motions` is the difference between an illustrated slideshow and something
  that feels alive, so it must come from THIS shot's own subject matter. Look
  at what you just described in `image_prompt` and ask: what in that picture
  would be moving if this were footage?

  A courtroom shot → the judge's hand brings the gavel down (`once`).
  Someone at a keyboard → the fingers press and lift (`loop`).
  A dial or gauge → the needle twitches against its stop (`loop`).
  A hand signing → the pen moves along the line (`once`).
  A wall of monitors → nothing; it is already covered by `flicker`.

  Do NOT list eyes blinking — every face gets that automatically. Spend your
  choice on whatever else in the frame would be moving.

  Never invent a motion for something not visibly in the frame, and never pick
  a person's whole body — only a specific, readable part. `changes` must
  describe the element alone, never the room around it.

- `sfx` is what a microphone in that room would pick up, and it must match this
  shot specifically — a gavel shot gets the strike and the room's echo, a
  keyboard shot gets the keys, a street gets that street. Never a generic hum
  or "room tone" (there is already one under the whole film). No music, no
  speech, and no body sounds (breathing, heartbeats) — under a narrator those
  read as someone standing too close to the microphone. Roughly half the shots
  should have none at all; silence is a texture too.
""".strip()

    result = _ask(cfg, _house_rules(cfg), prompt, ShotList, temperature=0.85)
    return result.shots


def _recap_of(shots: list[Shot], limit: int = 700) -> str:
    text = " ".join(s.narration for s in shots if s.narration.strip())
    return text[-limit:]


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 3 — YouTube metadata
# ─────────────────────────────────────────────────────────────────────────────
def _write_metadata(cfg: Config, outline: Outline, narration: str) -> Metadata:
    prompt = f"""
Write the YouTube package for this finished documentary.

TITLE: {outline.title}
LOGLINE: {outline.logline}
ACCURACY NOTE: {outline.accuracy_note}

FULL NARRATION:
{narration}

The description must summarise the story honestly, and the pinned comment must
state which beats are dramatised and point at the kind of public sources used.
The thumbnail prompt inherits the film's visual grammar and carries no text.
""".strip()

    return _ask(cfg, _house_rules(cfg), prompt, Metadata, temperature=0.7)


# ─────────────────────────────────────────────────────────────────────────────
#  Normalisation
# ─────────────────────────────────────────────────────────────────────────────
# Prompts that would produce an image YouTube demonetises and this genre never
# needs. The clause containing the term is dropped, not argued with — appending
# "no blood please" to a prompt that asks for blood does not work.
GRAPHIC_TERMS = (
    "blood", "bloody", "corpse", "dead body", "body lying", "lying dead",
    "bound man", "bound woman", "tied up", "gore", "wound", "wounded",
    "stabbing", "shooting", "gunshot", "strangled", "beaten", "torture",
    "hanging body", "dark stains", "bruised", "dismember", "execution",
)


def _soften(prompt: str) -> tuple[str, bool]:
    """Drop any clause describing a body or an injury. Returns (prompt, changed)."""
    parts = [p for p in re.split(r"(?<=[.;])\s+|,\s*", prompt) if p.strip()]
    kept = [p for p in parts if not any(t in p.lower() for t in GRAPHIC_TERMS)]

    if len(kept) == len(parts):
        return prompt, False

    cleaned = ", ".join(kept).strip(" ,.") or "an empty room, low-key lighting"
    return (
        f"{cleaned}, the event implied through objects and empty space, "
        "no people harmed, no bodies, no blood, no weapons",
        True,
    )


def _strip_ids(text: str, characters: list[CharacterSheet]) -> str:
    """Swap any leaked `carl_force` style id for the name a viewer would hear."""
    for char in characters:
        if char.id and char.id in text:
            text = text.replace(char.id, char.name)
    return text


def _closest(value: str, allowed: tuple[str, ...], default: str) -> str:
    v = (value or "").strip().lower().replace(" ", "_").replace("-", "_")
    if v in allowed:
        return v
    for a in allowed:
        if a in v or v in a:
            return a
    return default


def _descriptor(char: CharacterSheet) -> str:
    """What to call a character in an image prompt — a role, never a name."""
    role = char.role.strip().rstrip(".")
    # "DEA Field Agent" → "the DEA field agent". Keep acronyms shouting.
    words = [w if w.isupper() else w.lower() for w in role.split()]
    return f"the {' '.join(words)}" if words else "the person"


def _depersonalise(text: str, characters: list[CharacterSheet]) -> str:
    """
    Swap real people's names for their roles.

    Image models refuse to draw a *named* real individual — the request comes
    back with no picture and no useful error. The name buys nothing here: the
    locked character sheet already carries who this is, and the appearance
    carries what they look like. Saying "the DEA agent" instead gets the same
    image and does not trip the refusal.
    """
    for char in characters:
        name = char.name.strip()
        if not name:
            continue
        descriptor = _descriptor(char)
        for variant in sorted({name, *name.split()}, key=len, reverse=True):
            if len(variant) < 3:
                continue
            text = re.sub(rf"\b{re.escape(variant)}\b", descriptor, text)
    return text


def _compose_prompt(shot: Shot, outline: Outline, cfg: Config) -> str:
    """Shot prompt + character look + lighting variant + the locked style bible."""
    parts = [_depersonalise(shot.image_prompt.strip().rstrip(","), outline.characters)]

    by_id = {c.id: c for c in outline.characters}
    for cid in shot.characters:
        char = by_id.get(cid)
        if char:
            parts.append(f"{_descriptor(char)}: {char.appearance}")
            if shot.lighting_variant:
                variant = next(
                    (v for v in char.lighting_variants if v.id == shot.lighting_variant),
                    None,
                )
                if variant:
                    parts.append(variant.prompt)

    parts.append(outline.style_bible.strip().rstrip("."))
    parts.append(STYLE_PRESETS.get(cfg.style_preset, ""))
    parts.append(f"{cfg.aspect_ratio} cinematic framing")
    body = ", ".join(p for p in parts if p)

    # The medium goes first. Appended after a paragraph of subject description
    # it is the last thing read and the first thing dropped, which is how
    # "stick figure illustration" produced twenty-five photographs.
    lead = cfg.style.lead.strip()
    if not lead:
        return body
    # The lead opens the sentence, so the body no longer does: "An anime key
    # visual of A close-up of hands" reads as two beginnings glued together.
    return f"{lead} {body[0].lower()}{body[1:]}" if body else lead


def _normalise(shots: list[Shot], outline: Outline, cfg: Config) -> list[dict]:
    known_chars = {c.id for c in outline.characters}
    bubbles_used = 0
    softened = 0
    scenes: list[dict] = []

    for shot in shots:
        chars = [c for c in shot.characters if c in known_chars]

        # Ids are plumbing, not prose — never let one reach a prompt or the voice.
        shot.image_prompt = _strip_ids(shot.image_prompt, outline.characters)
        shot.visual = _strip_ids(shot.visual, outline.characters)
        shot.narration = _strip_ids(shot.narration, outline.characters)

        shot.image_prompt, changed = _soften(shot.image_prompt)
        softened += int(changed)

        # Trim runaway narration so no single still overstays its welcome.
        words = shot.narration.split()
        if len(words) > MAX_WORDS_PER_SCENE + 10:
            shot.narration = " ".join(words[: MAX_WORDS_PER_SCENE + 10])

        # Keep only fx we can actually render, and only where they make sense:
        # breathing needs someone on screen, not just a wish for one.
        fx = []
        for raw in shot.fx[:2]:
            name = _closest(raw, FX_TYPES, "")
            if not name or name in fx:
                continue
            if name == "breathe" and not chars:
                continue
            fx.append(name)

        # Note: a blink is added for every shot with a face at render time
        # (see liveliness.prepare_motions), so the writer never has to ask.
        motions = []
        for motion in shot.motions[:MAX_MOTIONS_PER_SHOT]:
            changes = [c.strip() for c in motion.changes if c.strip()][:2]
            if not motion.element.strip() or not changes:
                continue
            rhythm = _closest(motion.rhythm, MOTION_RHYTHMS, "blink")
            # Eyes are handled automatically and always as a blink. The writer
            # picks them anyway, and often with the wrong rhythm — eyes on a
            # 'loop' read as a nervous tic, on 'once' as falling asleep. Drop
            # them whatever rhythm was asked for.
            if any(word in motion.element.lower() for word in ("eye", "eyelid", "blink")):
                continue
            if len(motions) >= MAX_MOTIONS_PER_SHOT:
                break
            motions.append({
                "element": _strip_ids(motion.element.strip(), outline.characters),
                "changes": [_strip_ids(c, outline.characters) for c in changes],
                "rhythm": rhythm,
            })

        bubble = None
        if cfg.bubbles and shot.bubble_text.strip() and bubbles_used < MAX_BUBBLES:
            bubbles_used += 1
            bubble = {
                "text": shot.bubble_text.strip(),
                "speaker": shot.bubble_speaker.strip(),
                "verbatim": bool(shot.bubble_verbatim),
            }

        scenes.append(
            {
                "index": len(scenes) + 1,
                "act": shot.beat,
                "beat": shot.beat,
                "narration": shot.narration.strip(),
                "visual": shot.visual.strip(),
                "image_prompt": _compose_prompt(shot, outline, cfg),
                "raw_prompt": shot.image_prompt.strip(),
                "characters": chars,
                "lighting_variant": shot.lighting_variant.strip(),
                "motion": _closest(shot.motion, MOTION_TYPES, "push_in"),
                "motion_intensity": _closest(
                    shot.motion_intensity, ("subtle", "medium", "strong"), "subtle"
                ),
                "transition": _closest(shot.transition, TRANSITIONS, "cut"),
                "lower_third": shot.lower_third.strip(),
                "bubble": bubble,
                "fx": fx,
                "motions": motions,
                "sfx": shot.sfx.strip(),
            }
        )

    if softened:
        print(f"      🛡  softened {softened} prompt(s) away from graphic imagery")

    return scenes


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────
def write_documentary(cfg: Config, checkpoint=None) -> dict:
    """
    Plan → write → package. Returns the full blueprint dict.

    `checkpoint(partial_blueprint)` is called after the outline and after every
    act, so a run that dies on act five doesn't throw away acts one to four.
    """
    print(f"\n🧠  Planning a {cfg.minutes:.0f}-minute documentary: “{cfg.topic}”")
    print(f"    Budget: ~{cfg.target_words} words across ~{cfg.target_scenes} shots\n")

    def save(partial: dict) -> None:
        if checkpoint:
            try:
                checkpoint(partial)
            except Exception as exc:  # noqa: BLE001 — never lose the script to a save bug
                print(f"      ⚠️  checkpoint failed: {exc}")

    outline = _plan_outline(cfg)
    print(f"  ✅ Outline: “{outline.title}”")
    if outline.characters:
        print(f"     Locked characters: {', '.join(c.name for c in outline.characters)}")
    print(f"     Acts: {' → '.join(a.title for a in outline.acts)}")

    all_shots: list[Shot] = []
    act_spans: list[dict] = []

    def assemble(metadata: Metadata | None = None) -> dict:
        scenes = _normalise(all_shots, outline, cfg)

        from modules import variety

        spread = variety.apply(scenes, is_short=False, keep_static=True)
        print(f"  🎥 Camera: {spread['motion_changed']}/{spread['shots']} moves and "
              f"{spread['transition_changed']}/{spread['shots']} transitions varied")
        narration = "\n\n".join(s["narration"] for s in scenes if s["narration"])
        return {
            "title": outline.title,
            "subtitle": outline.subtitle,
            "logline": outline.logline,
            "style_bible": outline.style_bible,
            "color_logic": outline.color_logic,
            "motif_bank": outline.motif_bank,
            "characters": [c.model_dump() for c in outline.characters],
            "offscreen_notes": outline.offscreen_notes,
            "accuracy_note": outline.accuracy_note,
            "ambience": outline.ambience,
            "acts": list(act_spans),
            "scenes": scenes,
            "metadata": metadata.model_dump() if metadata else {},
            "word_count": len(narration.split()),
            "complete": metadata is not None,
        }

    save(assemble())

    # Bubbles are punctuation, not decoration: give them to the two acts in the
    # middle of the story, where the dialogue actually turns.
    bubble_acts = set()
    if cfg.bubbles and len(outline.acts) >= 3:
        middle = len(outline.acts) // 2
        bubble_acts = {outline.acts[middle].id, outline.acts[min(middle + 1, len(outline.acts) - 1)].id}

    for act in outline.acts:
        print(f"  ✍️  {act.title} ({act.start_seconds:.0f}s–{act.end_seconds:.0f}s, "
              f"{act.shot_count} shots)…")
        shots = _write_act(cfg, outline, act, _recap_of(all_shots), act.id in bubble_acts)
        act_spans.append(
            {
                "id": act.id,
                "title": act.title,
                "goal": act.goal,
                "first_shot": len(all_shots) + 1,
                "last_shot": len(all_shots) + len(shots),
            }
        )
        all_shots.extend(shots)
        print(f"      → {len(shots)} shots, {sum(len(s.narration.split()) for s in shots)} words")
        save(assemble())

    blueprint = assemble()
    word_count = blueprint["word_count"]
    print(f"\n  ✅ Script complete: {len(blueprint['scenes'])} shots, {word_count} words "
          f"(~{word_count / NARRATION_WPM * 60:.0f}s of narration)")

    narration = "\n\n".join(s["narration"] for s in blueprint["scenes"] if s["narration"])
    metadata = _write_metadata(cfg, outline, narration)
    print(f"  ✅ YouTube package: “{metadata.youtube_title}”")

    blueprint = assemble(metadata)
    save(blueprint)
    return blueprint


# ─────────────────────────────────────────────────────────────────────────────
#  Treatment document (same shape as a hand-written script.md)
# ─────────────────────────────────────────────────────────────────────────────
def _timecode(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def to_markdown(blueprint: dict, timing: list[dict] | None = None) -> str:
    """Render the blueprint as a readable treatment + shot list."""
    bp = blueprint
    starts = {t["index"]: t["start"] for t in (timing or [])}
    ends = {t["index"]: t["end"] for t in (timing or [])}

    out: list[str] = [
        f'# "{bp["title"]}"',
        f'### {bp.get("subtitle", "")}',
        "",
        f'**Logline:** {bp["logline"]}',
        "",
        "---",
        "",
    ]

    if bp.get("hook_text"):
        out += ["## HOOK", "", f'**On screen:** {bp["hook_text"]}', ""]
        if bp.get("loop_note"):
            out += [f'**Loop:** {bp["loop_note"]}', ""]
        out += ["---", ""]

    if bp.get("characters"):
        out += ["## LOCKED CHARACTER SHEETS",
                "*(generated once, then used as the reference image for every scene they appear in)*",
                ""]
        for c in bp["characters"]:
            out += [f'**{c["name"]}** — {c["role"]}', "", f'`{c["sheet_prompt"]}`', ""]
            for v in c.get("lighting_variants", []):
                out += [f'*Variant «{v["id"]}» — {v["when"]}:* `{v["prompt"]}`', ""]
        if bp.get("offscreen_notes"):
            out += [f'**Kept off-camera:** {bp["offscreen_notes"]}', ""]
        out += ["---", ""]

    out += ["## NARRATION SCRIPT", ""]
    for act in bp.get("acts", []):
        first, last = act["first_shot"], act["last_shot"]
        span = ""
        if starts.get(first) is not None and ends.get(last) is not None:
            span = f" — {_timecode(starts[first])}–{_timecode(ends[last])}"
        out += [f'### {act["title"]}{span}', ""]
        for scene in bp["scenes"]:
            if first <= scene["index"] <= last and scene["narration"]:
                out.append(f'> {scene["narration"]}')
                out.append(">")
        out += ["", "---", ""]

    out += ["## SHOT LIST", "",
            "| # | Time | Beat | Visual | Image prompt | Motion |",
            "|---|------|------|--------|--------------|--------|"]
    for scene in bp["scenes"]:
        i = scene["index"]
        tc = (
            f'{_timecode(starts[i])}–{_timecode(ends[i])}'
            if i in starts and i in ends
            else "—"
        )
        prompt = scene["raw_prompt"].replace("|", "/")
        refs = "".join(f"[{c}] " for c in scene["characters"])
        out.append(
            f'| {i} | {tc} | {scene["beat"]} | {scene["visual"].replace("|", "/")} '
            f'| {refs}`{prompt}` | {scene["motion"]} ({scene["motion_intensity"]}) |'
        )

    animated = [s for s in bp["scenes"] if s.get("motions")]
    if animated:
        out += ["", "---", "", "## ANIMATED ELEMENTS", "",
                "| # | Rhythm | Element | States |",
                "|---|--------|---------|--------|"]
        for scene in animated:
            for motion in scene["motions"]:
                states = " / ".join(motion["changes"]).replace("|", "/")
                out.append(f'| {scene["index"]} | {motion["rhythm"]} '
                           f'| {motion["element"].replace("|", "/")} | {states} |')

    sounds = [s for s in bp["scenes"] if s.get("sfx")]
    if sounds or bp.get("ambience"):
        out += ["", "---", "", "## SOUND", ""]
        if bp.get("ambience"):
            out += [f'**Room tone:** {bp["ambience"]}', ""]
        for scene in sounds:
            out.append(f'- Shot {scene["index"]} — {scene["sfx"]}')

    out += ["", "---", "", "## PRODUCTION NOTES", ""]
    out += [f'**Style bible:** {bp["style_bible"]}', ""]
    out += [f'**Colour logic:** {bp["color_logic"]}', ""]
    if bp.get("motif_bank"):
        out += ["**Motif bank:**", ""] + [f"- `{m}`" for m in bp["motif_bank"]] + [""]
    bubbles = [s for s in bp["scenes"] if s.get("bubble")]
    if bubbles:
        out += ["**Speech bubbles:**", ""]
        for s in bubbles:
            tag = "documented quote" if s["bubble"]["verbatim"] else "dramatised reenactment"
            out.append(f'- Shot {s["index"]} — {s["bubble"]["speaker"]}: '
                       f'"{s["bubble"]["text"]}" *({tag})*')
        out.append("")
    out += [f'**Accuracy note:** {bp["accuracy_note"]}', ""]

    meta = bp.get("metadata", {})
    if meta:
        out += ["---", "", "## YOUTUBE", "",
                f'**Title:** {meta.get("youtube_title", "")}', "",
                meta.get("description", ""), "",
                f'**Tags:** {", ".join(meta.get("tags", []))}', "",
                f'**Thumbnail:** `{meta.get("thumbnail_prompt", "")}`', ""]

    return "\n".join(out)
