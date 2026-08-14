"""
Shorts writer — Gemini
======================
A Short is not a short documentary. It is a different format that happens to
share a channel, and writing it with the long form's machinery produces
something that is wrong in every dimension at once: a forty-second clip with
four acts, twelve-second shots, a locked cast of three and a narrator reading
at 145 words a minute.

So this is its own writer.

  · One call, not seven. Forty seconds of narration is one paragraph of
    thought, and splitting it across act-by-act calls is how you get a Short
    that reads like five disconnected sentences.
  · One beat per shot, one sentence per beat, hard-capped at a few words.
  · The structure is HOOK → TURN → ESCALATION → PAYOFF → BUTTON, and the
    button rhymes with the hook so the replay is seamless. Shorts are watched
    on loop; a clip that ends on a full stop ends.
  · The same restrained voice as the documentaries. The channel's authority is
    the whole reason the format works, and "you won't BELIEVE what happened"
    spends it.

The output is a blueprint dict of exactly the same shape the long-form writer
produces, so images, narration, alignment, sound and the edit all run
unchanged — plus two extra keys, `hook_text` and `loop_note`, which the Shorts
render uses.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from config import (
    FX_TYPES,
    MOTION_RHYTHMS,
    MOTION_TYPES,
    SHORTS_TRANSITIONS,
    STYLE_PRESETS,
    TONES,
    Config,
)

# Reused wholesale from the long-form writer. These are format-agnostic — a
# graphic prompt is graphic at any length, and a leaked character id reads just
# as badly in a fifteen-word line as in a five-minute one.
from modules.script_writer import (
    CharacterSheet,
    MicroMotion,
    _ask,
    _closest,
    _depersonalise,
    _descriptor,
    _soften,
    _strip_ids,
)

# How far the camera is. Measured on real runs before this existed: nine of
# thirteen shots in one Short were close-ups, because the house rules said to
# prefer them — they generate more reliably than crowds and wide vistas. The
# reliability was real and the result was fifteen near-identical framings in a
# row, which is monotonous however good each one is. An edit needs a rhythm of
# distance the same way it needs a rhythm of cuts.
SHOT_SIZES = ("wide", "medium", "close", "macro")

SHOT_SIZE_PROMPTS = {
    "wide": "wide establishing shot, the whole space visible, small figures",
    "medium": "medium shot, subject from the waist up or a whole object in "
              "its setting",
    "close": "close-up, the subject filling most of the frame",
    "macro": "extreme macro detail, one small thing filling the frame",
}

# At most this many of the same size in a row.
MAX_SAME_SIZE_RUN = 2

# Structural roles a beat can play. The writer must open on `hook` and close on
# `button`; everything in between carries the middle.
BEAT_ROLES = ("hook", "turn", "escalation", "detail", "payoff", "button")

# Micro-animation costs a vision call plus an image call per element, and a
# 2.6-second shot barely has time to show one. A handful, on the shots that
# hold longest, is the whole budget.
MAX_MOTIONS_PER_SHORT = 3

# Snaps, whips and flashes are punctuation. Past a handful they stop marking
# anything and the clip reads as a slideshow with effects on it.
MAX_EFFECT_TRANSITIONS = 3

# On-screen hook text. Long enough to state a claim, short enough to read in
# the time it takes a thumb to decide.
MAX_HOOK_WORDS = 7

# How far off the word budget the draft may land before it is rewritten once.
WORD_TOLERANCE = 0.18


# ─────────────────────────────────────────────────────────────────────────────
#  Schema
# ─────────────────────────────────────────────────────────────────────────────
class ShortBeat(BaseModel):
    role: str = Field(description=f"One of: {', '.join(BEAT_ROLES)}.")
    narration: str = Field(
        description="One sentence. The exact words spoken over this shot."
    )
    visual: str = Field(description="Plain-English description of what is on screen.")
    image_prompt: str = Field(
        description=(
            "Image generator prompt for this shot — subject, framing, lighting, "
            "props. Vertical 9:16 composition. Do NOT repeat the style bible; "
            "it is appended automatically."
        )
    )
    characters: list[str] = Field(
        description="Character ids visible in this shot. Usually empty."
    )
    shot_size: str = Field(
        description=(
            f"How far the camera is: {', '.join(SHOT_SIZES)}. Vary it — never "
            f"more than {MAX_SAME_SIZE_RUN} of the same size in a row. A wide "
            "shot every few beats is what stops the clip feeling like one "
            "long close-up."
        )
    )
    motion: str = Field(description=f"One of: {', '.join(MOTION_TYPES)}.")
    motion_intensity: str = Field(description="subtle | medium | strong")
    transition: str = Field(
        description=(
            f"How this shot arrives. One of: {', '.join(SHORTS_TRANSITIONS)}. "
            "'cut' for most beats."
        )
    )
    fx: list[str] = Field(
        description="Ambient effects: flicker, particles, breathe. Usually none."
    )
    motions: list[MicroMotion] = Field(
        description=(
            "Almost always empty. Only the two or three shots that hold longest "
            "and have one obviously moving element get one."
        )
    )
    footage_query: str = Field(
        description=(
            "A short search phrase, IF real filmed footage of this exists and "
            "would beat an illustration — a train leaving a platform, waves "
            "against a harbour wall, a factory line running, a city at night. "
            "Three or four plain words, the kind a stock library is indexed "
            "by.\n"
            "Empty for anything that cannot be filmed: a historical scene, an "
            "abstraction, a document, an imagined moment, a named person. "
            "Empty is the common case and the safe one — a generic clip that "
            "only loosely matches is worse than a drawing that matches exactly."
        )
    )
    sfx: str = Field(
        description=(
            "A short sound-effect prompt for what is audibly happening. One "
            "hard, percussive sound reads on a phone; ambience does not. "
            "Empty for most shots."
        )
    )


class ShortPlan(BaseModel):
    title: str = Field(description="Working title, for the folder and the treatment.")
    logline: str = Field(description="One line: what this Short claims, plainly.")
    hook_text: str = Field(
        description=(
            f"On-screen text over the opening shot. At most {MAX_HOOK_WORDS} "
            "words, no full stop, no question mark. It states the claim, it "
            "does not tease it."
        )
    )
    style_bible: str = Field(
        description=(
            "GRAMMAR ONLY — how the pictures are made, never what is in them. "
            "Palette, ink, texture, light, era, mood. One paragraph of "
            "comma-separated phrases.\n"
            "Right: 'monochrome sepia, dense cross-hatching, aged paper, hard "
            "low sun'.\n"
            "Wrong: 'featuring chisels, woven baskets and papyrus fibers' — "
            "this paragraph is appended to EVERY shot, so naming an object "
            "puts that object in all fifteen of them, including the ones it "
            "has no business being in. Never name a prop, a place or a person."
        )
    )
    characters: list[CharacterSheet] = Field(
        description=(
            "Usually empty — a Short has no time to establish a face. At most "
            "ONE recurring on-camera lead, and only if that subject is "
            "genuinely what the clip is about. A creature, an animal or a "
            "machine counts: the test is whether the viewer came to look at "
            "it, not whether it is human. TWO are allowed only for a matchup, "
            "where the whole clip is one thing measured against another and "
            "both are on screen throughout."
        )
    )
    beats: list[ShortBeat]
    tone: str = Field(
        description=(
            "How this should be read, matched to what it is about. One of: "
            + " | ".join(f"{k} ({v.blurb})" for k, v in TONES.items())
            + ". Pick on the subject, not on how interesting you find it — "
            "most stories are 'plain', and a tone used everywhere stops "
            "meaning anything."
        )
    )
    loop_note: str = Field(
        description=(
            "One line on how the final shot rhymes with the opening one, so the "
            "replay reads as continuous."
        )
    )
    accuracy_note: str = Field(
        description="Which claims are documented record and which are simplified."
    )
    ambience: str = Field(
        description="A single room-tone prompt for the whole clip. Kept very low."
    )


class ShortsMetadata(BaseModel):
    youtube_title: str = Field(
        description="Under 60 characters. States the claim, does not tease it."
    )
    description: str = Field(
        description=(
            "Three or four sentences. The first line is the only one anyone "
            "sees, so it has to carry the claim on its own."
        )
    )
    hashtags: list[str] = Field(
        description="Three to five, including #Shorts. No spaces, no punctuation."
    )
    tags: list[str]
    cover_prompt: str = Field(
        description="Vertical 9:16 cover frame in the clip's own visual grammar. No text."
    )
    pinned_comment: str = Field(description="Sources and the accuracy caveat, in one line.")


# ─────────────────────────────────────────────────────────────────────────────
#  House rules
# ─────────────────────────────────────────────────────────────────────────────
def _house_rules(cfg: Config) -> str:
    pacing = cfg.pacing
    return f"""
You write vertical Shorts for a documentary channel: one true claim, told
straight, over illustrated stills that cut every couple of seconds.

THE FORMAT
This is watched on a phone, in a feed, by someone whose thumb is already
moving. Nothing here is an introduction. There is no room to build to
anything, and there is no viewer who has agreed to be patient. Every second
either earns the next one or loses them.

HOUSE VOICE
- Third person, past tense, plain declarative sentences. Language: {cfg.language}.
- The SAME restraint as a serious documentary. No hype, no "buckle up", no
  "wait for it", no "here's the crazy part", no rhetorical questions, no
  addressing the viewer, no "in this video", no imperative openers.
  The channel's authority is why this format works. Spending it on hype is a
  bad trade at any retention number.
- Never invent quotes, names, dates or amounts.

STRUCTURE — five roles, in order
  hook        The claim itself, flat, in the first sentence. Not the setup for
              the claim, not the category it belongs to. The claim.
  turn        The word "but" made structural: the thing that makes the claim
              strange. This is the open loop that holds them.
  escalation  Two to four beats, each one raising the stakes or narrowing in.
              Every beat must contain something the previous one did not.
  payoff      The answer the turn promised. It must actually land.
  button      One line that closes it AND rhymes with the hook, so the replay
              is seamless. The last image should echo the first.

THE FIRST SENTENCE
Wrong: "For ten thousand years, humanity domesticated animals…"
       — background. They are gone.
Right: "Every animal we domesticated, we changed. Except the cat."
       — the claim, stated. Background can follow, and now it is interesting.

Say the claim first. Explain it afterwards. Never the other way round.

PACING (hard limits)
- One sentence per beat. At most {pacing.max_words_per_scene} words in any
  beat, and the hook is shorter than that.
- The narration read back to back is continuous prose — one paragraph broken
  across shots, not a list.
- No beat is a pause. There is no silent beat in a Short.

VISUAL GRAMMAR (locked)
{cfg.base_style}

Every shot inherits that grammar — do not restate it in shot prompts.

VERTICAL COMPOSITION
The frame is 9:16 and the bottom quarter is covered by captions and the app's
own interface. Compose for it: the subject sits in the upper-middle of the
frame, framed tighter than you would for widescreen — a close-up, an object,
a face, a document — with clean, uncluttered space along the bottom. Wide
establishing shots do not read at this size. Do not put anything that matters
in the bottom quarter or the right-hand edge.

MOTION
Shots hold for about {pacing.seconds_per_scene:.1f} seconds, so a subtle drift
is invisible — it never has time to travel. Use 'push_in' and 'pull_out' at
'medium' or 'strong'. Allowed values: {', '.join(MOTION_TYPES)}.

TRANSITIONS — how each shot arrives
  cut          The default. Most beats. Silence about a transition is a
               choice in its favour.
  snap_zoom    Lands slightly too close and settles. For a beat that raises
               the stakes — a number, a reveal, the word "but".
  whip_left    Arrives sliding in from one side. For a hard change of subject
  whip_right   — a new place, a new decade, the other side of an argument.
  flash        One bright frame. For a shock: the moment something breaks.
  crossfade    Only where time genuinely passes.

At most three of the beats get anything other than 'cut'. Used on every beat
they stop being punctuation and the clip reads as a slideshow with effects.

SAFETY / TASTE — imply, never depict
Never describe a body, an injury, blood, a restrained person, a weapon in use,
or a death in progress. Shoot the aftermath: the empty chair, the sealed file,
the police tape at the end of a corridor. No real-person claims beyond the
public record, no minors, and no on-screen text inside generated images.
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1 — the whole clip, in one call
# ─────────────────────────────────────────────────────────────────────────────
def _plan(cfg: Config) -> ShortPlan:
    brief_block = (
        f"\n\nSOURCE MATERIAL FROM THE PRODUCER — treat as authoritative and cover it:\n{cfg.brief}"
        if cfg.brief.strip()
        else ""
    )

    prompt = f"""
Write a {cfg.target_seconds:.0f}-second vertical Short about:

{cfg.topic}{brief_block}

Deliver exactly {cfg.target_scenes} beats totalling {cfg.target_words} spoken
words (~{cfg.pacing.wpm:.0f} words per minute). Never fewer than
{int(cfg.target_words * 0.9)} — the clip has to fill its runtime — and never
more than {int(cfg.target_words * 1.1)}.

Beat one is the `hook`. Beat {cfg.target_scenes} is the `button`. In between,
one `turn`, then escalation, then the `payoff`.

Also deliver:
- `hook_text`: the on-screen line over beat one. At most {MAX_HOOK_WORDS} words.
- `style_bible`: the locked grammar extended with what is specific to THIS
  subject — palette, era, recurring textures.
- `characters`: usually empty — shoot objects, documents and places instead.
  At most one, and only if that subject is genuinely what the clip is about;
  a creature, an animal or a machine counts, since the test is whether the
  viewer came to look at it rather than whether it is human. Two only for a
  matchup, where the clip is one thing measured against another and both are
  on screen throughout — without sheets, a matchup redraws both sides fifteen
  times and no two shots agree on what either of them looks like.
- `loop_note`: how the last image rhymes with the first.
- `ambience`: one room-tone prompt for the whole clip.

Per beat:
- `image_prompt` = subject + framing + lighting + props, composed vertically.
  When a character is in frame, refer to them the way a person would — "the
  DEA agent" — and put their id in `characters`. NEVER write a raw id into
  prompt or narration text.
- Prefer close-ups of objects, screens, hands and documents over crowds and
  wide shots. They generate more reliably and they read on a phone.
- `sfx` on roughly a third of the beats, and only where something concrete
  makes a sound — a lock, a key, a slammed drawer. One hard sound, no ambience.
- `motions` on at most {MAX_MOTIONS_PER_SHORT} beats across the whole clip, and
  only where one element is unmistakably moving. Never eyes; blinks are added
  automatically.
""".strip()

    return _ask(cfg, _house_rules(cfg), prompt, ShortPlan, temperature=0.9)


def _retune(cfg: Config, plan: ShortPlan, spoken: int) -> ShortPlan:
    """
    One corrective pass when the draft misses its word budget.

    The timeline is built from real measured audio, so a Short that comes in
    30% long is simply a Short that runs 30% long — past the point where the
    format's retention curve has already collapsed. Cheaper to ask once for the
    same clip at the right length than to render the wrong one.
    """
    direction = (
        "TOO LONG — cut, do not summarise. Remove whole beats' worth of "
        "qualification, keep every fact that carries the turn."
        if spoken > cfg.target_words
        else "TOO SHORT — the clip will not fill its runtime. Add substance to "
             "the escalation beats: another concrete fact, not more adjectives."
    )

    prompt = f"""
This draft is {spoken} spoken words. The target is {cfg.target_words}.

{direction}

Return the SAME clip — same claim, same structure, same beats in the same
order, same images — rewritten to {cfg.target_words} words. Keep exactly
{len(plan.beats)} beats. Do not change the hook's claim.

CURRENT DRAFT:
{chr(10).join(f'{i + 1}. [{b.role}] {b.narration}' for i, b in enumerate(plan.beats))}

HOOK TEXT: {plan.hook_text}
STYLE BIBLE: {plan.style_bible}
IMAGE PROMPTS, in order:
{chr(10).join(f'{i + 1}. {b.image_prompt}' for i, b in enumerate(plan.beats))}
""".strip()

    return _ask(cfg, _house_rules(cfg), prompt, ShortPlan, temperature=0.7)


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2 — the upload package
# ─────────────────────────────────────────────────────────────────────────────
def _write_metadata(cfg: Config, plan: ShortPlan, narration: str) -> ShortsMetadata:
    prompt = f"""
Write the YouTube Shorts package for this finished clip.

TITLE: {plan.title}
LOGLINE: {plan.logline}
ACCURACY NOTE: {plan.accuracy_note}

FULL NARRATION:
{narration}

A Shorts listing is not a video page. The title is read in a feed at a glance,
so it must state the claim in under 60 characters rather than tease it. The
first line of the description is the only line anyone sees. Hashtags must
include #Shorts. The cover prompt inherits the clip's visual grammar, is
composed vertically, and carries no text.
""".strip()

    return _ask(cfg, _house_rules(cfg), prompt, ShortsMetadata, temperature=0.7)


# ─────────────────────────────────────────────────────────────────────────────
#  Normalisation — into the shape the rest of the pipeline already speaks
# ─────────────────────────────────────────────────────────────────────────────
# Everything on screen has to survive a phone's bottom quarter being covered by
# captions and the app's own chrome, so it is stated in the prompt itself
# rather than hoped for.
VERTICAL_FRAMING = (
    "vertical 9:16 full-bleed composition, the picture fills the whole frame "
    "edge to edge, subject framed in the upper middle of the tall frame, tight "
    "crop, the lower third is part of the same scene — floor, ground, shadow, "
    "depth — and simply carries nothing that matters"
)


# A style bible is grammar. When the writer slips a shopping list into it —
# "featuring desert canyons, bronze chisels, woven baskets and papyrus fibers"
# — that list is appended to every shot, and every shot dutifully contains a
# basket. Asked for a factory floor, the model drew a factory floor with grain
# baskets in it. The prompt says not to; this is what catches it when it does.
_PROP_LIST = re.compile(
    r"[,;]?\s*\b(?:featuring|including|with recurring|recurring motifs?|motifs?"
    r"|props?|objects?)\b[^.]*",
    re.IGNORECASE,
)


def _grammar_only(bible: str) -> str:
    """Drop any clause that starts listing things rather than describing look."""
    return _PROP_LIST.sub("", bible).strip(" ,;.")


def _only_new(bible: str, preset: str) -> str:
    """
    The part of the writer's style bible the preset does not already say.

    Asked to "extend the locked visual grammar", the writer reliably returns
    the grammar *plus* its additions — so the preset ends up in the prompt
    twice, once from the bible and once appended. That is input tokens paid
    twice on every image, and a subject description competing with two copies
    of the same paragraph.
    """
    known = {c.strip().lower() for c in preset.split(",") if c.strip()}
    kept = [c.strip() for c in bible.split(",")
            if c.strip() and c.strip().lower() not in known]
    return ", ".join(kept)


def _compose_prompt(beat: ShortBeat, plan: ShortPlan, cfg: Config) -> str:
    parts = [_depersonalise(beat.image_prompt.strip().rstrip(","), plan.characters)]

    size = _closest(getattr(beat, "shot_size", "") or "", SHOT_SIZES, "")
    if size:
        parts.append(SHOT_SIZE_PROMPTS[size])

    by_id = {c.id: c for c in plan.characters}
    for cid in beat.characters:
        char = by_id.get(cid)
        if char:
            parts.append(f"{_descriptor(char)}: {char.appearance}")

    preset = STYLE_PRESETS.get(cfg.style_preset, "")
    bible = _grammar_only(plan.style_bible.strip().rstrip("."))
    parts.append(_only_new(bible, preset))
    parts.append(preset)
    parts.append(VERTICAL_FRAMING)
    body = ", ".join(p for p in parts if p)

    # The medium goes first. Appended after a paragraph of subject description
    # it is the last thing read and the first thing dropped.
    lead = cfg.style.lead.strip()
    if not lead:
        return body
    # The lead opens the sentence, so the body no longer does: "An anime key
    # visual of A close-up of hands" reads as two beginnings glued together.
    return f"{lead} {body[0].lower()}{body[1:]}" if body else lead


def recompose(blueprint: dict, cfg: Config, world: str = "",
              skip: set[int] | None = None, bible: str | None = None) -> int:
    """
    Rebuild every image prompt from the writer's original subject line.

    Nothing here calls an API. The prompt sent to the image model is assembled
    from parts — the shot, the cast, the style, the framing — and only the
    assembled string is stored. So when one of those parts is corrected, the
    prompts on disk keep the old wording forever unless they are rebuilt, and
    a redraw faithfully reproduces the fault it was meant to fix.

    Returns how many prompts changed. Narration, timing and audio are
    untouched, so a rebuild costs images and nothing else.
    """
    characters = [CharacterSheet(**c) for c in blueprint.get("characters", [])]
    # The style bible was written for whichever look the clip started with. It
    # names that medium in its own words — "steel plate engraving, sepia ink" —
    # so carrying it into a different style leaves two mediums arguing inside
    # one prompt. Pass bible="" when the style changes.
    plan = ShortPlan.model_construct(
        style_bible=blueprint.get("style_bible", "") if bible is None else bible,
        characters=characters,
    )
    changed = 0

    skip = skip or set()
    for scene in blueprint.get("scenes", []):
        subject = scene.get("raw_prompt", "")
        # `world` anchors every shot in one place and period. Some shots are
        # deliberately somewhere else — a Short that opens "not in a factory"
        # needs a factory — so those are named and left alone.
        if world and scene["index"] not in skip:
            subject = f"{subject.rstrip('. ')}, {world}"
        beat = ShortBeat.model_construct(
            image_prompt=subject, characters=scene.get("characters", []),
            shot_size=scene.get("shot_size", ""),
            footage_query=scene.get("footage_query", ""),
        )
        fresh = _compose_prompt(beat, plan, cfg)
        if fresh != scene.get("image_prompt"):
            scene["image_prompt"] = fresh
            changed += 1

    return changed


class _ShotMotion(BaseModel):
    index: int = Field(description="Which shot this belongs to.")
    motion: MicroMotion


class _MotionPass(BaseModel):
    motions: list[_ShotMotion]


def add_motions(blueprint: dict, cfg: Config, limit: int = 10) -> int:
    """
    Find something that moves in shots that do not have one yet.

    One text call for the whole clip. It is separate from the writer because
    animation is the one thing worth buying *after* the pictures exist: the
    cost is per element, so how many a clip can afford depends on what the
    stills cost, and that is not known when the script is written.

    Returns how many were added. Each one still costs a vision call and an
    image call at render time — this only decides what to spend it on.
    """
    have = {s["index"] for s in blueprint["scenes"] if s.get("motions")}
    open_shots = [s for s in blueprint["scenes"] if s["index"] not in have]
    if not open_shots:
        return 0

    listing = "\n".join(
        f"  {s['index']}: {s['visual'] or s['raw_prompt']}" for s in open_shots
    )
    prompt = f"""
These shots are already drawn. For each one, name the single thing in it that
would be moving if this were footage, and describe that element's other state.

{listing}

RULES
- At most {limit} in total. Pick the shots where something obviously moves and
  skip the rest — a still landscape gets nothing, and a shot with no answer is
  better left alone than given a made-up one.
- The element must be clearly visible and large enough to read: a hand, a tool,
  a flame, a needle, falling grain, cloth in wind. Never a whole figure, never
  something not described above.
- `changes` describes ONLY that element in its new state, never the scene.
- Never eyes; blinks are added automatically.
- rhythm: {', '.join(MOTION_RHYTHMS)}.
""".strip()

    try:
        result = _ask(cfg, _house_rules(cfg), prompt, _MotionPass, temperature=0.6)
    except Exception as exc:  # noqa: BLE001 — animation is a bonus, never a blocker
        print(f"      ⚠️  could not plan animations: {exc}")
        return 0

    by_index = {s["index"]: s for s in blueprint["scenes"]}
    added = 0
    for item in result.motions[:limit]:
        scene = by_index.get(item.index)
        motion = item.motion
        changes = [c.strip() for c in motion.changes if c.strip()][:2]
        if not scene or scene.get("motions") or not changes:
            continue
        if any(w in motion.element.lower() for w in ("eye", "eyelid", "blink")):
            continue
        scene["motions"] = [{
            "element": motion.element.strip(),
            "changes": changes,
            "rhythm": _closest(motion.rhythm, MOTION_RHYTHMS, "loop"),
        }]
        added += 1
        print(f"      + shot {item.index:02d} [{scene['motions'][0]['rhythm']}] "
              f"{motion.element.strip()[:52]}")

    return added


def _normalise(plan: ShortPlan, cfg: Config) -> list[dict]:
    known_chars = {c.id for c in plan.characters}
    max_words = cfg.pacing.max_words_per_scene
    motions_left = MAX_MOTIONS_PER_SHORT
    effects_left = MAX_EFFECT_TRANSITIONS
    softened = trimmed = forced = 0
    scenes: list[dict] = []

    for beat in plan.beats:
        chars = [c for c in beat.characters if c in known_chars]

        beat.image_prompt = _strip_ids(beat.image_prompt, plan.characters)
        beat.visual = _strip_ids(beat.visual, plan.characters)
        beat.narration = _strip_ids(beat.narration, plan.characters)

        beat.image_prompt, changed = _soften(beat.image_prompt)
        softened += int(changed)

        # A beat that runs long does not just read badly — it eats the runtime
        # of the beat after it, and the clip's total is a hard ceiling.
        words = beat.narration.split()
        if len(words) > max_words + 4:
            beat.narration = " ".join(words[: max_words + 4]).rstrip(",;:") + "."
            trimmed += 1

        fx = []
        for raw in beat.fx[:1]:
            name = _closest(raw, FX_TYPES, "")
            if name and name not in fx and not (name == "breathe" and not chars):
                fx.append(name)

        motions = []
        for motion in beat.motions:
            if motions_left <= 0:
                break
            changes = [c.strip() for c in motion.changes if c.strip()][:2]
            if not motion.element.strip() or not changes:
                continue
            # Eyes are animated automatically for every face; spending one of
            # three slots on them wastes the budget.
            if any(w in motion.element.lower() for w in ("eye", "eyelid", "blink")):
                continue
            motions.append({
                "element": _strip_ids(motion.element.strip(), plan.characters),
                "changes": [_strip_ids(c, plan.characters) for c in changes],
                "rhythm": _closest(motion.rhythm, MOTION_RHYTHMS, "loop"),
            })
            motions_left -= 1
            break   # at most one per beat

        # Punctuation only. Asked for a snap on every beat — and the writer
        # will, given the chance — the effects stop marking anything and the
        # clip reads as a slideshow with a filter on it.
        transition = _closest(beat.transition, SHORTS_TRANSITIONS, "cut")
        if transition != "cut":
            if effects_left <= 0:
                transition = "cut"
            else:
                effects_left -= 1

        # The writer is told to vary the distance and mostly does; when it
        # slips into a run of close-ups anyway, break the run rather than ship
        # a clip that is one framing fifteen times.
        size = _closest(getattr(beat, "shot_size", "") or "", SHOT_SIZES, "medium")
        recent = [s["shot_size"] for s in scenes[-MAX_SAME_SIZE_RUN:]]
        if len(recent) == MAX_SAME_SIZE_RUN and all(r == size for r in recent):
            size = "wide" if size != "wide" else "medium"
            forced += 1

        role = _closest(beat.role, BEAT_ROLES, "escalation")
        scenes.append({
            "index": len(scenes) + 1,
            "act": "short",
            "beat": role,
            "role": role,
            "narration": beat.narration.strip(),
            "visual": beat.visual.strip(),
            "image_prompt": _compose_prompt(beat, plan, cfg),
            "raw_prompt": beat.image_prompt.strip(),
            "characters": chars,
            "shot_size": size,
            "lighting_variant": "",
            "motion": _closest(beat.motion, MOTION_TYPES, "push_in"),
            # A subtle move over 2.6 seconds never arrives. Whatever the writer
            # asked for, a Short's floor is medium.
            "motion_intensity": _closest(
                beat.motion_intensity, ("medium", "strong"), "medium"
            ),
            "transition": transition,
            "lower_third": "",     # no room, and the captions already own that band
            "bubble": None,
            "fx": fx,
            "motions": motions,
            "sfx": beat.sfx.strip(),
            # Only a photographic look can take real footage; a licensed clip
            # cut into an anime or a fresco reads as a mistake, not variety.
            "footage_query": (getattr(beat, "footage_query", "") or "").strip()
            if cfg.style.photographic else "",
        })

    if softened:
        print(f"      🛡  softened {softened} prompt(s) away from graphic imagery")
    if trimmed:
        print(f"      ✂️  trimmed {trimmed} over-long beat(s) to {max_words} words")
    if forced:
        print(f"      🎞  broke {forced} run(s) of the same shot size")

    sizes = [s["shot_size"] for s in scenes]
    print(f"      📐 framing: " + ", ".join(
        f"{n}×{s}" for s, n in
        sorted(((s, sizes.count(s)) for s in set(sizes)), key=lambda x: -x[1])))

    return scenes


def _assemble(plan: ShortPlan, cfg: Config, metadata: ShortsMetadata | None) -> dict:
    scenes = _normalise(plan, cfg)

    # The writer picks a camera move per beat with no memory of the last one
    # and converges on "static" and "cut". Deal them out instead.
    from modules import variety

    spread = variety.apply(scenes, is_short=True)
    print(f"  🎥 Camera: {spread['motion_changed']}/{spread['shots']} moves and "
          f"{spread['transition_changed']}/{spread['shots']} transitions varied")
    narration = " ".join(s["narration"] for s in scenes if s["narration"])

    meta: dict = {}
    if metadata:
        meta = metadata.model_dump()
        # The rest of the pipeline reads `thumbnail_prompt`; a Short calls the
        # same thing a cover frame.
        meta["thumbnail_prompt"] = metadata.cover_prompt
        meta["description"] = (
            metadata.description.rstrip() + "\n\n" + " ".join(metadata.hashtags)
        ).strip()

    return {
        "title": plan.title,
        "subtitle": "Vertical Short",
        "logline": plan.logline,
        "hook_text": " ".join(plan.hook_text.split()[:MAX_HOOK_WORDS]).strip(" .?!"),
        "loop_note": plan.loop_note,
        "tone": _closest(getattr(plan, "tone", "") or "plain", tuple(TONES), "plain"),
        "style_bible": plan.style_bible,
        "color_logic": "",
        "motif_bank": [],
        "characters": [c.model_dump() for c in plan.characters],
        "offscreen_notes": "",
        "accuracy_note": plan.accuracy_note,
        "ambience": plan.ambience,
        # One act, spanning everything. This is load-bearing: the timeline puts
        # the longer `act_gap` before the first shot of each act, and a Short
        # has no act breaks to pause on.
        "acts": [{
            "id": "short",
            "title": "SHORT",
            "goal": plan.logline,
            "first_shot": 1,
            "last_shot": len(scenes),
        }] if scenes else [],
        "scenes": scenes,
        "metadata": meta,
        "word_count": len(narration.split()),
        "mode": "short",
        "complete": metadata is not None,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────
def write_short(cfg: Config, checkpoint=None) -> dict:
    """
    Plan → retune → package. Returns a blueprint in the long form's own shape.

    `checkpoint(partial_blueprint)` is called as soon as there is anything worth
    keeping, so a failure in the metadata call never costs the script.
    """
    print(f"\n🧠  Writing a {cfg.target_seconds:.0f}-second Short: “{cfg.topic}”")
    print(f"    Budget: ~{cfg.target_words} words across {cfg.target_scenes} beats "
          f"(~{cfg.pacing.seconds_per_scene:.1f}s each)\n")

    def save(partial: dict) -> None:
        if checkpoint:
            try:
                checkpoint(partial)
            except Exception as exc:  # noqa: BLE001 — never lose the script to a save bug
                print(f"      ⚠️  checkpoint failed: {exc}")

    plan = _plan(cfg)
    spoken = sum(len(b.narration.split()) for b in plan.beats)
    print(f"  ✅ “{plan.title}” — {len(plan.beats)} beats, {spoken} words")
    print(f"     Hook: “{plan.hook_text}”")

    # The writer picks the tone in the same call it writes the beats, so the
    # budget it wrote against was the default tone's. Adopt the choice now,
    # before measuring the drift — otherwise the script is judged against a
    # reading speed it will not be read at, and the retune pass either fires
    # for no reason or fails to fire when it should.
    chosen = _closest(getattr(plan, "tone", "") or "plain", tuple(TONES), "plain")
    if chosen != cfg.tone:
        before = cfg.target_words
        cfg.tone = chosen
        print(f"     Tone: {chosen} — budget {before} → {cfg.target_words} words "
              f"({TONES[chosen].wpm:.0f} wpm)")

    drift = abs(spoken - cfg.target_words) / max(cfg.target_words, 1)
    if drift > WORD_TOLERANCE:
        print(f"  ↻  {spoken} words against a {cfg.target_words} target "
              f"({drift:+.0%}) — rewriting once")
        retuned = _retune(cfg, plan, spoken)
        if retuned.beats:
            plan = retuned
            spoken = sum(len(b.narration.split()) for b in plan.beats)
            print(f"     → {spoken} words")

    save(_assemble(plan, cfg, None))

    runtime = spoken / cfg.words_per_minute * 60 + len(plan.beats) * cfg.pacing.scene_gap
    print(f"  ⏱  Projected runtime ≈ {runtime:.0f}s")
    print(f"  🔁 Loop: {plan.loop_note}")

    narration = " ".join(b.narration for b in plan.beats)
    metadata = _write_metadata(cfg, plan, narration)
    print(f"  ✅ Package: “{metadata.youtube_title}” {' '.join(metadata.hashtags)}")

    blueprint = _assemble(plan, cfg, metadata)
    save(blueprint)
    return blueprint
