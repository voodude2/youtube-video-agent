"""
Central configuration for the documentary video agent.
========================================================
Everything tunable lives here: render profiles, model names, pacing targets,
caption styling and the visual "house look" that keeps every scene coherent.

Values can be overridden from `.env` (see .env.example) or from CLI flags.
"""

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent.resolve()
PROJECTS_DIR = Path(os.getenv("PROJECTS_DIR", ROOT / "output"))
ASSETS_DIR = ROOT / "assets"


# ─────────────────────────────────────────────────────────────────────────────
#  Pacing
# ─────────────────────────────────────────────────────────────────────────────
# Armchair-documentary narration is deliberately slower than Shorts narration.
NARRATION_WPM = float(os.getenv("NARRATION_WPM", 145))

# How long an average scene (one still) holds. Drives the shot count.
# The reference cut holds 6–15s per shot; 12s is a good middle for 5 minutes.
SECONDS_PER_SCENE = float(os.getenv("SECONDS_PER_SCENE", 12.0))

# Silence inserted between shots / at act boundaries, in seconds.
SCENE_GAP = float(os.getenv("SCENE_GAP", 0.30))
ACT_GAP = float(os.getenv("ACT_GAP", 0.90))

# Hard limit for a single shot's narration, so no image outstays its welcome.
MAX_WORDS_PER_SCENE = 40


@dataclass(frozen=True)
class Pacing:
    """
    Everything about a cut's rhythm, in one place, keyed by mode.

    These used to be module constants, which meant a Short was produced with a
    five-minute documentary's clock: 145 words a minute, twelve seconds a shot,
    a third of a second of silence between them and 1.6 seconds of black at the
    end. On a phone that reads as broken. A Short is not a small documentary —
    it has its own tempo, and this is where that tempo is written down.
    """

    name: str

    # Writing
    wpm: float                  # words a minute the writer budgets against
    seconds_per_scene: float    # how long one still holds — drives the shot count
    min_scenes: int
    max_words_per_scene: int
    speaking_fraction: float    # share of the runtime that is actually speech

    # Timeline
    scene_gap: float            # silence after a shot's last word
    act_gap: float              # the longer breath on an act turn
    lead_in: float              # silence before a shot's first word
    silent_beat: float          # how long a shot with no audio holds

    # The edit
    tail: float                 # black after the final word
    open_fade: float            # fade up on the first shot
    music_fade_in: float        # how long the bed takes to arrive
    crossfade: float
    dip: float

    # Delivery
    voice_speed: float          # TTS rate multiplier


PACING: dict[str, Pacing] = {
    # The armchair documentary. Unhurried on purpose.
    "long": Pacing(
        name="long",
        wpm=NARRATION_WPM,
        seconds_per_scene=SECONDS_PER_SCENE,
        min_scenes=6,
        max_words_per_scene=MAX_WORDS_PER_SCENE,
        speaking_fraction=0.92,
        scene_gap=SCENE_GAP,
        act_gap=ACT_GAP,
        lead_in=0.25,
        silent_beat=2.4,
        tail=1.6,
        open_fade=1.0,
        music_fade_in=float(os.getenv("MUSIC_FADE_IN", 2.0)),
        crossfade=0.65,
        dip=0.45,
        voice_speed=float(os.getenv("VOICE_SPEED", 0.85)),
    ),
    # A Short. Every number here exists to remove dead air: the viewer's thumb
    # is already moving, and a held pause is an invitation to use it.
    "short": Pacing(
        name="short",
        wpm=float(os.getenv("SHORTS_WPM", 175)),
        seconds_per_scene=float(os.getenv("SHORTS_SECONDS_PER_SCENE", 2.6)),
        min_scenes=8,
        max_words_per_scene=int(os.getenv("SHORTS_MAX_WORDS", 14)),
        speaking_fraction=0.97,
        scene_gap=float(os.getenv("SHORTS_SCENE_GAP", 0.05)),
        act_gap=float(os.getenv("SHORTS_ACT_GAP", 0.12)),
        lead_in=0.06,
        silent_beat=1.0,
        # A Short is watched on loop. 1.6 seconds of black at the end is where
        # the loop dies, so the tail is only long enough to avoid a hard clip.
        tail=float(os.getenv("SHORTS_TAIL", 0.25)),
        open_fade=0.0,          # frame one is already the content
        # A documentary can afford two seconds of bed arriving. A Short cannot:
        # two seconds is five per cent of the runtime and it is spent on the
        # hook, the one moment the music most needs to already be there.
        music_fade_in=float(os.getenv("SHORTS_MUSIC_FADE_IN", 0.15)),
        crossfade=0.22,
        dip=0.18,
        voice_speed=float(os.getenv("SHORTS_VOICE_SPEED", 1.0)),
    ),
}

# YouTube allows three minutes, but the format's retention curve does not.
SHORTS_MAX_SECONDS = float(os.getenv("SHORTS_MAX_SECONDS", 59.0))
SHORTS_DEFAULT_SECONDS = float(os.getenv("SHORTS_SECONDS", 40.0))


# ─────────────────────────────────────────────────────────────────────────────
#  Tone
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Tone:
    """
    How a piece is read, matched to what it is about.

    `wpm` is the load-bearing field and the one that is easy to forget. These
    are not stylistic labels the model interprets loosely — a tag changes the
    delivery rate substantially, measured on one line at 150 words a minute
    for `grave` against 201 for `urgent`. The timeline is built from real
    measured audio so nothing drifts out of sync, but the *word budget* is
    written before a syllable is recorded. Budget a grave Short at the brisk
    rate and it comes back a third longer than asked for, which on a format
    with a 59-second ceiling is not a rounding error.
    """

    label: str
    blurb: str
    tag: str          # ElevenLabs v3 audio tag, inline in the text
    direction: str    # Gemini TTS, which is steered in prose instead
    wpm: float
    stability: float


# Everything here stays inside a documentary register. There is no `dramatic`
# and no announcer energy: the channel's authority is the whole reason the
# format works, and spending it is a bad trade at any retention number.
#
# The tags are ElevenLabs v3's own vocabulary, and that matters more than it
# sounds. An invented tag — `[grave]`, `[wry]`, `[urgent]` — is not rejected,
# it is silently ignored: measured across three voices those moved the delivery
# by three per cent, which is noise. The documented ones move it by thirty to
# fifty.
#
# `wpm` is measured, not guessed, and it is measured PER VOICE. The same tag
# reads at 107 words a minute on one narrator and 150 on another, so these
# numbers belong to whichever voice they were calibrated on — currently Daniel
# (onwK4e9ZLuTAKqWW03F9). Change the narrator and they are wrong again; see
# `python -m tools.calibrate_voice`.
TONES: dict[str, Tone] = {
    "plain": Tone(
        "Plain", "Level and even. Most stories are this.",
        "", "Read plainly and evenly, with no particular colour.",
        wpm=float(os.getenv("TONE_WPM_PLAIN", 156)), stability=0.4,
    ),
    "serious": Tone(
        "Serious", "Firm and direct. Corruption, negligence, a hard finding.",
        "[serious]",
        "Read firmly and directly, with no warmth and no hedging.",
        wpm=float(os.getenv("TONE_WPM_SERIOUS", 168)), stability=0.4,
    ),
    "sad": Tone(
        "Sad", "Falling and unhurried. Loss, waste, things that cost people.",
        "[sad]",
        "Read slowly and low, letting each sentence fall. This cost people "
        "something.",
        wpm=float(os.getenv("TONE_WPM_SAD", 159)), stability=0.35,
    ),
    "tense": Tone(
        "Tense", "Quiet and close. Something is closing in.",
        "[whispers]",
        "Read quietly and close to the microphone, as though not to be "
        "overheard.",
        wpm=float(os.getenv("TONE_WPM_TENSE", 107)), stability=0.35,
    ),
    "cheerful": Tone(
        "Cheerful", "Light and open. Ingenuity, absurdity, something that worked.",
        "[cheerful]",
        "Read lightly and openly, as though the subject is a pleasure to "
        "recount.",
        wpm=float(os.getenv("TONE_WPM_CHEERFUL", 121)), stability=0.35,
    ),
    "excited": Tone(
        "Excited", "Bright and quick. A discovery, a record broken.",
        "[excited]",
        "Read brightly and with momentum, without tipping into hype.",
        wpm=float(os.getenv("TONE_WPM_EXCITED", 153)), stability=0.35,
    ),
}
DEFAULT_TONE = os.getenv("TONE", "plain")

# The voice these rates were measured on. If the narrator changes and this does
# not, every word budget is quietly wrong.
TONE_CALIBRATED_VOICE = os.getenv("TONE_VOICE", "onwK4e9ZLuTAKqWW03F9")

ELEVENLABS_V3 = "eleven_v3"


# ─────────────────────────────────────────────────────────────────────────────
#  Render profiles
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RenderProfile:
    name: str
    width: int
    height: int
    fps: int
    bitrate: str
    preset: str
    image_size: str      # unused — see IMAGE_SIZE below
    resample: str        # "lanczos" (pretty) or "bilinear" (fast)


# How large generated stills are, independent of which profile is rendering.
#
# These used to be tied together, so a draft run produced 1K stills — and then
# cached them. A later --final render either reused those small images (a
# silent quality loss) or regenerated them (paying twice). Generating once at
# full size and rendering cheaply is both better and cheaper.
IMAGE_SIZE = os.getenv("IMAGE_SIZE", "2K")

# Character sheets are passed as references on every shot they appear in.
# They exist to fix identity, not to supply detail, so sending them at full
# resolution just buys input tokens 24 times over.
REFERENCE_MAX_PX = int(os.getenv("REFERENCE_MAX_PX", 1024))


# A note on `high`, because it looks like upscaling and is the opposite of it.
#
# Stills are generated at 1476x2642 and `final` renders them at 1080x1920. The
# camera move needs perhaps a tenth of the frame as headroom, which still
# leaves about 1300 usable pixels of width — so `final` is throwing away real,
# already-paid-for detail and then, on upload, YouTube re-encodes the result.
# `high` renders nearer the source instead. Nothing is invented; the pixels
# were always there.
#
# 60fps is the other half, and on this pipeline it is close to free quality.
# The camera move is computed per frame rather than sampled from footage, so
# every one of those extra frames is a genuinely new image, not a duplicate.
# That is the smoothness people reach for frame interpolation to fake.
#
# It costs render time and file size, nothing else. Sourced FOOTAGE is the
# exception: a 24fps clip does not gain real motion from a 60fps container,
# so a film cut mostly from clips should stay on `final`.
PROFILES: dict[str, RenderProfile] = {
    # Full quality YouTube upload.
    "final": RenderProfile("final", 1920, 1080, 30, "10000k", "medium", "2K", "lanczos"),
    # Nearer the resolution the stills were drawn at, at 60fps.
    "high": RenderProfile("high", 2560, 1440, 60, "28000k", "medium", "2K", "lanczos"),
    # Quick look — same edit, cheaper pixels. Use while iterating on a script.
    "draft": RenderProfile("draft", 1280, 720, 24, "3000k", "veryfast", "1K", "bilinear"),
}

# Vertical variants (Shorts / Reels) — same pipeline, different frame.
VERTICAL_PROFILES: dict[str, RenderProfile] = {
    "final": RenderProfile("final", 1080, 1920, 30, "10000k", "medium", "2K", "lanczos"),
    "high": RenderProfile("high", 1440, 2560, 60, "24000k", "medium", "2K", "lanczos"),
    "draft": RenderProfile("draft", 720, 1280, 24, "3000k", "veryfast", "1K", "bilinear"),
}


# ─────────────────────────────────────────────────────────────────────────────
#  Look & feel — the "house style"
# ─────────────────────────────────────────────────────────────────────────────
# Appended to every image prompt, unchanged, so that twenty-five separately
# generated stills read as one film rather than twenty-five pictures. The
# writer extends it with what is specific to its story; it never replaces it.
#
# Image models will letter a sign, a document or a screen unprompted, and a
# generated word is almost always misspelled, so the refusal is stated once
# here, in every style, and stated broadly.
# The border half of this is not fussiness. Ask a model for "clean space along
# the bottom edge" and several of these styles — the engraving especially, with
# its aged paper — will hand back a framed antique plate with a third of the
# height given over to an empty caption margin. Measured on a real run: 19% of
# the frame on the first sheet, 30% by the third, because the style anchor fed
# each margin into the next. It has to be refused explicitly.
NO_LETTERING = (
    "no text, no lettering, no written words, no numbers, no signage, no labels, "
    "no watermark, no logo, no captions, no signature, "
    "full bleed to the edges, no border, no frame, no paper margin, "
    "no matting, no empty caption area"
)


@dataclass(frozen=True)
class Style:
    """
    A complete look: the prompt grammar *and* the finishing that belongs to it.

    Finishing used to be global, which meant every style was silently given a
    comic's treatment — a halftone screen over a watercolour is a print
    artefact stamped on a painting, and chromatic aberration on flat vector art
    is a lens error in a drawing that never went through a lens.

    `parallax` is here for the same reason. Depth estimation on deliberately
    flat art — a stick figure, a blueprint, a silhouette — returns noise, and
    slicing a picture along noise produces layers that tear as the camera
    moves. Those looks get a clean Ken Burns instead.
    """

    label: str
    blurb: str
    # `lead` goes at the FRONT of the prompt and `prompt` at the back. That
    # split matters more than the wording of either. A style clause appended
    # after a long subject description is the last thing an image model reads
    # and the first thing it drops: ask for "an engineer at a server rack, …,
    # stick figure illustration" and you get a photograph of an engineer.
    # Naming the medium first — "a stick figure drawing of an engineer …" —
    # makes it the thing being drawn rather than a note about it.
    lead: str
    prompt: str
    halftone: bool = False
    chromatic: bool = False
    grain: bool = True
    parallax: bool = True
    # Whether real footage can be cut in alongside the generated stills. Only
    # true for looks that are already photographic — a licensed clip of a train
    # dropped into an anime or a fresco cut does not read as variety, it reads
    # as a mistake.
    photographic: bool = False
    # Whether element micro-animation — a blink, a moving hand — can work here.
    #
    # It cannot on flat art, and this was measured three times before it became
    # a setting: game_vector, silhouette and explainer each rejected every
    # patch the model returned, 28 attempts in total, because reproducing clean
    # vector linework stroke for stroke is exactly what an image model cannot
    # do. Every one of those was billed. The camera move is the animation on
    # these looks; the ambient effects are free and work everywhere.
    micro_animation: bool = True


STYLES: dict[str, Style] = {
    "comic_noir": Style(
        "Comic noir", "Inked panels, halftone, cyan-and-amber shadow",
        "A comic book noir panel of",
        "comic book noir illustration style, bold ink outlines on the subject, "
        "thin loose linework in the background, halftone dot texture, cool "
        "cyan-purple ambient light against warm skin tones, moody desaturated "
        "palette, dramatic low-key lighting with deep shadows, cinematic composition",
        halftone=True, chromatic=True,
    ),
    "photo_doc": Style(
        "Photographic", "35mm realism, hard key light, shallow focus",
        "A cinematic documentary photograph of",
        "cinematic documentary still, 35mm photographic realism, dramatic low-key "
        "lighting, single hard key light with deep shadows, muted desaturated "
        "palette, shallow depth of field, subtle film grain",
        photographic=True,
    ),
    "archival": Style(
        "Archival", "Faded 1970s film stock, halation, imperfect focus",
        "A faded archival photograph of",
        "archival documentary photograph, grainy 1970s film stock, slightly faded "
        "colours, soft halation on highlights, imperfect focus, period-accurate detail",
        photographic=True,
    ),
    "sketchbook": Style(
        "Sketchbook", "Marker strokes, construction lines left showing",
        "A hand-drawn animated feature frame of",
        "hand-drawn animated feature style, visible pencil and marker strokes, "
        "sketchy uneven linework with construction lines left showing, bold "
        "saturated colours, expressive exaggerated shapes, textured paper grain, "
        "warm rim lighting against cool shadows, playful energetic composition",
        halftone=True, chromatic=True,
    ),
    "stickman": Style(
        "Stick figures", "Thick black strokes on off-white, one accent colour",
        "A minimalist stick-figure drawing of",
        "minimalist stick figure illustration, thick uniform black brush strokes "
        "on a plain off-white background, round heads and straight-line limbs, "
        "faces reduced to two dots and a single line, one bold accent colour used "
        "sparingly, large areas of empty space, hand-drawn marker texture, "
        "deliberately naive and simple",
        grain=False, parallax=False,
        micro_animation=False,
    ),
    "infographic": Style(
        "Flat vector", "Bold geometric shapes, four colours, no gradients",
        "A flat vector illustration of",
        "flat vector illustration, bold simple geometric shapes, thick uniform "
        "outlines, strictly limited four-colour palette, no gradients and no "
        "shading, generous negative space, clean and diagrammatic",
        grain=False, parallax=False,
        micro_animation=False,
    ),
    "blueprint": Style(
        "Blueprint", "Cyan line work on prussian blue, drafting grid",
        "A technical blueprint drawing of",
        "technical blueprint drawing, fine pale cyan line work on deep prussian "
        "blue paper, orthographic projection, drafting grid, dimension lines and "
        "measurement ticks, cross-sections, engineering precision",
        grain=False, parallax=False,
        micro_animation=False,
    ),
    "silhouette": Style(
        "Silhouette", "Solid black figures against a saturated sky",
        "A high-contrast silhouette illustration of",
        "high contrast silhouette illustration, solid black shapes with no "
        "interior detail, set against a single deeply saturated gradient sky, "
        "strong horizon line, minimal and graphic",
        parallax=False,
        micro_animation=False,
    ),
    "paper_cutout": Style(
        "Paper cutout", "Layered construction paper, torn edges, soft shadows",
        "A cut-paper collage of",
        "layered cut-paper collage, construction paper with visible fibre texture "
        "and torn deckled edges, elements stacked in distinct planes with soft "
        "drop shadows, flat matte colours, handmade and tactile",
    ),
    "claymation": Style(
        "Claymation", "Plasticine models, thumbprints, tiny handmade sets",
        "A stop-motion claymation photograph of",
        "stop-motion claymation still, plasticine models with visible thumbprints "
        "and sculpting tool marks, slightly lumpy imperfect forms, tiny handmade "
        "set built from real materials, warm practical lighting, macro lens with "
        "shallow depth of field",
    ),
    "watercolour": Style(
        "Watercolour", "Wet bleeding edges, paper tooth, pale washes",
        "A loose watercolour painting of",
        "loose watercolour illustration, wet-on-wet bleeding edges, visible cold "
        "press paper tooth, granulating pigment settling in the texture, pale "
        "translucent washes with a few deeply saturated accents, generous "
        "untouched white paper, confident economical brushwork",
    ),
    "oil_painting": Style(
        "Oil painting", "Thick impasto, palette knife, chiaroscuro",
        "An oil painting of",
        "oil painting on canvas, thick impasto brushwork with visible palette "
        "knife texture, chiaroscuro lighting with a single warm source, rich "
        "earth palette of umber ochre and deep green, painterly edges, "
        "old master composition",
    ),
    "engraving": Style(
        "Engraving", "Steel-plate cross-hatching, sepia, aged paper",
        "A nineteenth century steel engraving of",
        "nineteenth century steel plate engraving, dense cross-hatching and fine "
        "parallel line shading building all tone, monochrome sepia ink on aged "
        "foxed paper, meticulous detail, antique scientific illustration",
    ),
    "risograph": Style(
        "Risograph", "Two overprinted inks, misregistration, coarse grain",
        "A two-colour risograph print of",
        "risograph print, two spot inks overprinted with visible misregistration, "
        "coarse paper grain, flat bold shapes, limited fluorescent pink and blue "
        "palette, blotchy uneven ink coverage, indie zine printing",
        halftone=True,
    ),
    "anime": Style(
        "Anime", "Cel shading, crisp lines, dramatic rim light",
        "An anime key visual of",
        "modern anime key visual, clean cel shading with hard shadow shapes, "
        "crisp confident linework, dramatic rim lighting, richly coloured skies "
        "with volumetric light, detailed painted backgrounds, feature animation "
        "production quality",
    ),
    # Cel-shaded vector art, the way a modern 2D game ships it. Distinct from
    # `anime`, which paints its backgrounds: here the background is flat by
    # design and all the detail is spent on the characters, which is what makes
    # the depth pass work — a flat field behind a dense figure separates
    # cleanly, where an evenly detailed frame does not.
    #
    # Halftone and chromatic aberration stay off. Both are artefacts of a lens
    # or a printing press, and clean vector linework never went through either.
    "game_vector": Style(
        "Game vector", "Cel-shaded vector art, clean lines, flat backgrounds",
        "A 2D vector illustration in game art style of",
        "2D vector illustration, game art style, clean vector lines, soft cell "
        "shading, detailed character design, flat background",
        parallax=False,
        micro_animation=False,
    ),
    # The modern science-explainer look: flat vector, very saturated, tiny
    # round characters on a deep field, everything glowing slightly.
    #
    # Parallax is OFF, like every other flat look here.
    #
    # It was briefly on, on the theory that a glowing shape against deep navy
    # gives the depth model an unusually strong figure/ground signal. That was
    # a guess, and watching a finished cut settled it: the layers tear and the
    # picture visibly stretches as the camera moves, exactly as the note on
    # `Style` says it will. A flat drawing has no depth to estimate no matter
    # how clean its edges are, and slicing it along a noisy depth map is what
    # produces the warping. Plain Ken Burns is the right move here and looks
    # better besides.
    #
    # Grain and halftone stay off: both are artefacts of film and print, and
    # this look has never been near either.
    "explainer": Style(
        "Explainer", "Flat vector science, saturated glow on deep navy",
        "A flat vector science-explainer illustration of",
        "flat vector science illustration, bold saturated colour against a deep "
        "navy background, simple rounded geometric shapes with no outlines, "
        "small characters with large expressive eyes and short limbs, soft inner "
        "glow and rim light, faint star field and floating particles, generous "
        "negative space, crisp graphic clarity, no gradients on the shapes "
        "themselves",
        grain=False,
        parallax=False,
        micro_animation=False,
    ),
    "pixel_art": Style(
        "Pixel art", "16-bit, limited palette, chunky dithering",
        "16-bit pixel art of",
        "16-bit pixel art, strictly limited palette, chunky visible pixels with "
        "hard edges, dithering used for gradients, isometric or side-on framing, "
        "retro game aesthetic",
        grain=False, parallax=False,
        micro_animation=False,
    ),
    "low_poly": Style(
        "Low poly", "Faceted flat-shaded 3D, pastel, studio light",
        "A low-poly 3D render of",
        "low-poly 3D render, faceted flat-shaded geometry with visible triangles, "
        "soft studio lighting, muted pastel palette, clean neutral background, "
        "shallow depth of field",
    ),
    "neon_3d": Style(
        "Neon 3D", "Glossy render, magenta-cyan rim light, volumetric haze",
        "A glossy neon 3D render of",
        "glossy 3D product render, dark reflective surfaces, neon rim lighting in "
        "magenta and cyan, volumetric haze and light shafts, subtle refraction, "
        "dramatic studio composition, high production value",
        chromatic=True,
    ),
    "vhs": Style(
        "VHS", "Scanlines, chroma bleed, blown highlights",
        "A grainy VHS video still of",
        "analogue VHS video still, horizontal scanlines, chroma bleed and colour "
        "smearing, tracking noise along the edges, soft blown highlights, "
        "1980s home video colour, slightly out of focus",
        chromatic=True,
        photographic=True,
    ),
    "sunlit_fresco": Style(
        "Sunlit fresco", "Ochre and lapis on plaster, hard desert sun",
        "A sunlit fresco painting of",
        "fresco painted on lime plaster, warm ochre sand and terracotta against "
        "deep lapis blue and turquoise, gold and malachite green accents, hard "
        "high desert sunlight throwing sharp cool shadows, visible brushwork and "
        "plaster grain, saturated mineral pigment, ancient Mediterranean warmth",
    ),
    "storybook": Style(
        "Storybook", "Gouache, warm and rounded, children's-book light",
        "A children's storybook illustration of",
        "classic children's storybook illustration, gouache on board, warm "
        "rounded shapes, soft edges, gentle golden light, muted nostalgic "
        "palette, hand-lettered era charm without any lettering, cosy and calm",
    ),
}

# The pipeline reads prompts from here; `STYLES` carries everything else.
STYLE_PRESETS: dict[str, str] = {
    name: f"{style.prompt}, {NO_LETTERING}" for name, style in STYLES.items()
}

DEFAULT_STYLE = os.getenv("STYLE_PRESET", "comic_noir")

# Ask for a different look on every video. The picker offers it explicitly;
# resolved once, when a project is created, so the choice is recorded and a
# resumed run does not change its own style halfway through.
RANDOM_STYLE = "random"


# ─────────────────────────────────────────────────────────────────────────────
#  Image models
# ─────────────────────────────────────────────────────────────────────────────
# Verified against models.list() on 2026-08-09. The marketing names are what
# everyone actually says, so they are what the picker shows; the ids are what
# the API wants.
IMAGE_MODELS: list[dict] = [
    {"id": "gemini-3-pro-image", "backend": "gemini",
     "label": "Nano Banana Pro",
     "blurb": "Best frames, strongest reference adherence. The expensive one."},
    {"id": "gemini-3.1-flash-image", "backend": "gemini",
     "label": "Nano Banana 2",
     "blurb": "Fast and much cheaper. The sensible default for drafts."},
    {"id": "gemini-3.1-flash-lite-image", "backend": "gemini",
     "label": "Nano Banana 2 Lite",
     "blurb": "Cheapest Gemini image model. Fine for rough looks."},
    {"id": "gemini-2.5-flash-image", "backend": "gemini",
     "label": "Nano Banana (2.5)",
     "blurb": "The original. Kept for comparison."},
    {"id": "", "backend": "pollinations",
     "label": "Pollinations (free)",
     "blurb": "No key, no cost — but no reference images and it ignores the "
              "style, so every look comes out the same."},
]

# Imagen is deliberately absent. All three variants are listed by models.list()
# and all three return, when actually called:
#
#   404 — This model is no longer available to new users.
#
# Verified on this key, 2026-08-10. Offering them in a picker would produce a
# run that 404s on every shot and falls through to the free endpoint, which is
# exactly the silent style break this catalogue exists to avoid. The `imagen`
# backend itself still works in image_generator, so an account that does have
# access can reach it with IMAGE_BACKEND=imagen and IMAGEN_MODEL=… in .env.
IMAGEN_MODELS_CLOSED = (
    "imagen-4.0-generate-001",
    "imagen-4.0-ultra-generate-001",
    "imagen-4.0-fast-generate-001",
)

# Micro-animation patches are a two-hundred-pixel crop pasted back into the
# frame. Paying Pro to redraw an eyelid buys nothing anyone can see.
PATCH_IMAGE_MODELS = [m for m in IMAGE_MODELS if m["backend"] == "gemini" and m["id"]]

# Motion vocabulary the writer is allowed to use. Everything is eased, never
# linear, and intentionally slow — comic-panel stillness, not camera moves.
MOTION_TYPES = (
    "push_in",      # slow zoom toward the subject — tension, intimacy
    "pull_out",     # slow zoom out — reveal, isolation
    "pan_left",
    "pan_right",
    "drift_down",   # reading down a screen or a document
    "drift_up",
    "static",       # near-frozen, with a whisper of drift so it never feels dead
)
# How far the frame travels across a shot, as a fraction of its width.
#
# The first three are documentary speeds: at 0.13 a two-second shot moves an
# eighth of the frame, which reads as stillness with intent and is exactly
# right for the long form.
#
# `kinetic` and `frantic` exist for one reason. At 60fps a slow drift looks
# identical to the same drift at 30, because the per-frame step is already far
# below what the eye resolves — so the extra frames are real and invisible.
# Doubling the distance travelled doubles that step and puts the smoothness
# somewhere it can actually be seen. They are for Shorts, and they will look
# frantic on a documentary, which is what they are called.
MOTION_INTENSITY = {
    "subtle": 0.035, "medium": 0.075, "strong": 0.13,
    "kinetic": 0.28, "frantic": 0.42,
}
DEFAULT_INTENSITY = os.getenv("MOTION_INTENSITY", "subtle")

TRANSITIONS = ("cut", "crossfade", "dip_to_black")

# Shorts cut differently. A dissolve is a way of saying "time passed", and at
# two and a half seconds a shot there is no time to pass — what a Short needs
# is impact on the cut itself. These are entry animations rather than blends:
# the incoming shot arrives already moving and settles within a fifth of a
# second, which reads as energy instead of as a transition.
SHORTS_TRANSITIONS = (
    "cut",
    "snap_zoom",     # lands slightly too close and settles back — a punch in
    "whip_left",     # arrives sliding from the right, decelerating hard
    "whip_right",
    "flash",         # a single bright frame on the cut
    "crossfade",     # kept for the rare beat where time really does pass
)


# ─────────────────────────────────────────────────────────────────────────────
#  Safe areas
# ─────────────────────────────────────────────────────────────────────────────
# The Shorts player draws its own interface over the video: the title, channel
# name and description along the bottom, and the like / comment / share / sound
# rail up the right-hand side. Anything the edit puts there is covered.
#
# Fractions of the frame, per orientation. The horizontal inset is applied to
# BOTH sides for centred elements, so a caption centred on the full width still
# stops short of the rail.
SAFE_AREAS: dict[str, dict[str, float]] = {
    "vertical": {
        "top": float(os.getenv("SAFE_TOP", 0.06)),
        "bottom": float(os.getenv("SAFE_BOTTOM", 0.20)),
        "side": float(os.getenv("SAFE_SIDE", 0.13)),
    },
    # A normal player only overlays controls on hover, and YouTube's own
    # chrome sits outside the frame. A small margin is still good manners.
    "landscape": {"top": 0.03, "bottom": 0.06, "side": 0.04},
}

# Draw the safe area as a visible outline. For checking a render, never for an
# upload — it is baked into the pixels.
DEBUG_SAFE_AREA = os.getenv("DEBUG_SAFE_AREA", "false").lower() == "true"

# Ambient effects — procedural, free, and applied to the whole frame.
#   flicker    a nervous electrical wobble — CRTs, failing fluorescents
#   glow       a slow swell of screen light, as what is on it changes
#   particles  dust, rain or embers drifting through the air
#   breathe    the subject rises and falls, very slightly
# Film weave (a sub-pixel gate float) is always on and is not listed here.
FX_TYPES = ("flicker", "glow", "particles", "breathe")

# Micro-motion rhythms — how an element moves between its states.
#   blink   mostly at rest, a quick return every few seconds (eyes, a cursor)
#   loop    continuous back and forth (fingers typing, a turning page)
#   once    a single deliberate action partway through (a gavel coming down)
#   build   steps forward through the states and stays there — something that
#           accumulates rather than repeats (a swarm growing, a stain spreading)
MOTION_RHYTHMS = ("blink", "loop", "once", "build")

# A real blink is roughly a quarter of a second. Shorter than this and the
# viewer never consciously registers it.
BLINK_EVERY = (2.8, 5.5)
BLINK_DURATION = 0.30

# Typing hands and similar cycles, in alternations per second.
LOOP_HZ = 2.6

# At most this many animated elements per shot, and per film — each one costs
# a vision call and an image call.
MAX_MOTIONS_PER_SHOT = 2
MAX_MOTIONS_PER_FILM = int(os.getenv("MAX_MOTIONS", 20))

# Blinks have their own budget. They are the one animation that reliably works
# — an eyelid is the smallest possible edit, and a face that never blinks reads
# as a photograph of a person rather than a person. Turning MAX_MOTIONS down to
# stop the unreliable element animations must not take these with it.
MAX_BLINKS_PER_FILM = int(os.getenv("MAX_BLINKS", 12))

# Caption styles: "documentary" = calm phrase captions, "shorts" = word pop.
CAPTION_STYLES = ("documentary", "shorts", "none")


# ─────────────────────────────────────────────────────────────────────────────
#  Runtime config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    # ── Content ──────────────────────────────────────────────────────────
    topic: str = ""
    brief: str = ""                     # extra facts / angle / must-include notes
    minutes: float = 5.0
    language: str = "English"
    # "long" = the armchair documentary. "short" = a vertical Short, which is a
    # different format rather than a shorter film: its own writer, its own
    # rhythm, its own rules about what the first second has to do.
    mode: str = "long"

    # ── Models ───────────────────────────────────────────────────────────
    writer_model: str = os.getenv("WRITER_MODEL", "gemini-3.5-flash")
    image_backend: str = os.getenv("IMAGE_BACKEND", "gemini")   # gemini|imagen|pollinations
    image_model: str = os.getenv("IMAGE_MODEL", "gemini-3.1-flash-image")
    # Micro-animation patches are tiny — an eyelid, a few fingers, a gavel —
    # and get pasted back at a fraction of the frame. Paying the premium model
    # to redraw a 200×100 crop buys nothing visible, so they have their own
    # model even when the stills use the expensive one.
    patch_image_model: str = os.getenv("PATCH_IMAGE_MODEL", "gemini-3.1-flash-image")
    imagen_model: str = os.getenv("IMAGEN_MODEL", "imagen-4.0-generate-001")
    # If the Gemini image call fails (quota/billing), fall back to the free
    # Pollinations endpoint so a run never dies half-finished.
    image_fallback: bool = os.getenv("IMAGE_FALLBACK", "true").lower() == "true"

    tts_backend: str = os.getenv("TTS_BACKEND", "elevenlabs")   # elevenlabs | gemini
    whisper_model: str = os.getenv("WHISPER_MODEL", "base")

    # ── Look ─────────────────────────────────────────────────────────────
    profile: str = "final"
    orientation: str = "landscape"      # landscape | vertical
    style_preset: str = DEFAULT_STYLE
    style_bible: str = ""               # filled by the writer; falls back to preset
    # Off unless asked for. Burnt-in captions are a decision about the finished
    # upload — they fight a lower third, they are wrong in the wrong language,
    # and YouTube will caption the thing itself. The form has a checkbox; set
    # CAPTION_STYLE to make one of them the standing default.
    caption_style: str = os.getenv("CAPTION_STYLE", "none")
    # How it is read. Matched to the subject by the writer; drives the audio
    # tag, the delivery settings and — critically — the word budget.
    tone: str = DEFAULT_TONE
    # How the long form is written. The house voice is deliberately restrained
    # — that restraint is the channel's authority — so anything else has to be
    # asked for rather than smuggled in through the brief, which the rules
    # would simply overrule.
    register: str = os.getenv("REGISTER", "straight")
    motion_intensity: str = DEFAULT_INTENSITY
    # 2.5D parallax: estimate depth per still and move its layers separately,
    # so the picture has volume instead of being a flat pan. Falls back to
    # plain Ken Burns if the depth model is unavailable.
    # Flat camera motion is the safe default. Depth is opt-in because it is
    # slower and can tear illustrated characters when the estimated layers cut
    # through a face or body.
    parallax: bool = os.getenv("PARALLAX", "false").lower() == "true"
    parallax_layers: int = int(os.getenv("PARALLAX_LAYERS", 4))
    # Micro-animations: blinks, screen flicker, drifting particles, breathing.
    # Extra regenerated patches can cost cloud credits and may wobble between
    # frames, so the default edit uses camera motion and transitions only.
    micro_animation: bool = os.getenv("MICRO_ANIMATION", "false").lower() == "true"
    blinks: bool = os.getenv("BLINKS", "false").lower() == "true"
    grain: bool = True
    vignette: bool = True
    halftone: bool = os.getenv("HALFTONE", "true").lower() == "true"
    chromatic: bool = os.getenv("CHROMATIC", "true").lower() == "true"
    letterbox: bool = os.getenv("LETTERBOX", "false").lower() == "true"
    bubbles: bool = os.getenv("BUBBLES", "true").lower() == "true"
    # A title card is right for a film someone chose to watch, and wrong
    # for a Short, where the first second has to already be the content.
    title_card: bool = True

    # Locked character sheets: render each lead once, then feed that image back
    # into every scene they appear in so the face never drifts.
    character_sheets: bool = os.getenv("CHARACTER_SHEETS", "true").lower() == "true"
    style_anchor: bool = os.getenv("STYLE_ANCHOR", "true").lower() == "true"
    reference_images: list[str] = field(default_factory=list)

    # ── Audio ────────────────────────────────────────────────────────────
    music: str = os.getenv("MUSIC_TRACK", "")
    # Write a bed per film instead of reusing one file. Shorts live on music
    # and nobody has a folder of cleared loops to hand; this removes both the
    # licensing question and the choosing. Ignored when `music` names a file.
    music_generate: bool = os.getenv("MUSIC_GENERATE", "true").lower() == "true"
    music_volume: float = float(os.getenv("MUSIC_VOLUME", 0.06))
    # How far under the narration the bed sits, in decibels. Replaces the flat
    # multiplier for generated beds, whose own level varies from one to the
    # next — a fixed fraction of an unknown level is an unknown result.
    # Documentary beds live around 12-16 dB under; below about 18 the bed is
    # measurably present and nobody hears it.
    music_under_db: float = float(os.getenv("MUSIC_UNDER_DB", 13.0))
    voice_id: str = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
    # Diegetic sound: typing, traffic, a door, room tone. Sits well under the
    # narration — loud enough to feel present, quiet enough to ignore.
    sfx: bool = os.getenv("SFX", "true").lower() == "true"
    sfx_volume: float = float(os.getenv("SFX_VOLUME", 0.16))
    ambience_volume: float = float(os.getenv("AMBIENCE_VOLUME", 0.07))
    # Normalise the finished file to -14 LUFS, which is what YouTube plays
    # everything back at. Off, a clip is quiet next to the one before it in the
    # feed; there is no upside to skipping it except a few seconds of ffmpeg.
    loudness: bool = os.getenv("LOUDNESS", "true").lower() == "true"
    # Check the finished narration against search. One grounded text call; it
    # never edits the script, only reports. The writer asserts its own accuracy
    # and cannot know, which is not the same thing as being right.
    fact_check: bool = os.getenv("FACT_CHECK", "true").lower() == "true"
    # Search the subject before writing it. `brief` has always meant "the
    # producer did the reading", which is right for a subject you know and
    # useless for a recent one — the writer's knowledge stops at its cutoff and
    # has no way to know that it stopped. Skipped when a brief is supplied.
    research: bool = os.getenv("RESEARCH", "true").lower() == "true"

    # ── Machinery ────────────────────────────────────────────────────────
    # Draw four shots as one 4K contact sheet and slice it, instead of four
    # separate stills. Measured on gemini-3.1-flash-image: $0.151 against
    # $0.404, for panels of exactly the same 1536×2752 a single 2K still gave.
    # Falls back to drawing them singly whenever a sheet does not come back
    # clean, so the saving can never cost a render.
    image_grid: bool = os.getenv("IMAGE_GRID", "true").lower() == "true"
    # Cut in real licensed footage where it exists and the look allows it.
    # Free — and every beat it covers is one fewer image to pay for.
    footage: bool = os.getenv("FOOTAGE", "true").lower() == "true"
    # A separate mode, not a setting on the normal one. Everything visible
    # comes from the free stock libraries — video where it exists, a stock
    # still where it does not — and no image is ever generated. The script and
    # the voice still cost what they cost; the pictures cost nothing.
    #
    # Deliberately its own switch rather than a tweak to `footage`: the paid
    # path is tuned and working, and this must not be able to change it.
    free_media: bool = os.getenv("FREE_MEDIA", "false").lower() == "true"
    image_workers: int = int(os.getenv("IMAGE_WORKERS", 3))
    tts_workers: int = int(os.getenv("TTS_WORKERS", 3))
    seed: int = int(os.getenv("SEED", 7))

    # ── Derived ──────────────────────────────────────────────────────────
    @property
    def render(self) -> RenderProfile:
        table = VERTICAL_PROFILES if self.orientation == "vertical" else PROFILES
        return table[self.profile]

    @property
    def aspect_ratio(self) -> str:
        return "9:16" if self.orientation == "vertical" else "16:9"

    @property
    def voice_tone(self) -> Tone:
        return TONES.get(self.tone, TONES["plain"])

    @property
    def pacing(self) -> Pacing:
        """The rhythm this cut is built on. Everything timing-related reads it."""
        return PACING.get(self.mode, PACING["long"])

    @property
    def is_short(self) -> bool:
        return self.mode == "short"

    @property
    def target_seconds(self) -> float:
        return self.minutes * 60.0

    @property
    def words_per_minute(self) -> float:
        """
        The rate the narration will actually be read at.

        The pacing table sets the format's baseline; the tone moves it, and by
        a lot. Budgeting against the baseline while reading in a tone that runs
        a third slower is how a 40-second Short comes back at 53.
        """
        if self.is_short and self.tone in TONES:
            return self.voice_tone.wpm
        return self.pacing.wpm

    @property
    def target_words(self) -> int:
        """Word budget for the whole narration, minus room for the pauses."""
        speaking_seconds = self.target_seconds * self.pacing.speaking_fraction
        return int(speaking_seconds / 60.0 * self.words_per_minute)

    @property
    def target_scenes(self) -> int:
        pacing = self.pacing
        return max(pacing.min_scenes, round(self.target_seconds / pacing.seconds_per_scene))

    @property
    def base_style(self) -> str:
        """The style grammar every image prompt inherits."""
        return self.style_bible or STYLE_PRESETS.get(
            self.style_preset, STYLE_PRESETS["comic_noir"]
        )

    @property
    def style(self) -> Style:
        return STYLES.get(self.style_preset, STYLES["comic_noir"])

    def apply_style(self, name: str) -> "Config":
        """
        Adopt a look, including the finishing that belongs to it.

        `random` is resolved here rather than at render time, so the choice is
        written into project.json and a resumed run keeps the style it started
        with instead of picking a new one halfway through.
        """
        import random as _random

        if name == RANDOM_STYLE:
            name = _random.choice(list(STYLES))
        if name not in STYLES:
            return self

        style = STYLES[name]
        self.style_preset = name
        self.halftone = style.halftone
        self.chromatic = style.chromatic
        self.grain = style.grain
        # Only ever turns parallax off. A flat look cannot use it; a rich one
        # should still respect the user having switched it off for speed.
        self.parallax = self.parallax and style.parallax
        # Same rule, same reason: never turns it on, only off.
        self.micro_animation = self.micro_animation and style.micro_animation
        return self

    @property
    def motion_scale(self) -> float:
        return MOTION_INTENSITY.get(self.motion_intensity, MOTION_INTENSITY["subtle"])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["render_profile"] = asdict(self.render)
        d["pacing"] = asdict(self.pacing)
        d["target_words"] = self.target_words
        d["target_scenes"] = self.target_scenes
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    # ── Presets ──────────────────────────────────────────────────────────
    @classmethod
    def short(cls, topic: str = "", seconds: float | None = None, **overrides) -> "Config":
        """
        A vertical Short, configured the way the format actually wants.

        Every default below is a decision the long form makes differently: no
        title card (frame one has to be the content), harder motion because a
        2.5-second shot has no time for a subtle drift, and no speech bubbles.

        Captions are off here as everywhere else, but the style this format
        wants is "shorts" — word pop, not the long form's calm phrases — so
        anything switching them on has to say which, not merely that.
        """
        seconds = min(SHORTS_MAX_SECONDS, seconds or SHORTS_DEFAULT_SECONDS)
        cfg = cls(
            topic=topic,
            mode="short",
            minutes=seconds / 60.0,
            orientation="vertical",
            caption_style=os.getenv("SHORTS_CAPTION_STYLE", "none"),
            motion_intensity=os.getenv("SHORTS_MOTION", "medium"),
            title_card=False,
            bubbles=False,
            music_volume=float(os.getenv("SHORTS_MUSIC_VOLUME", 0.14)),
        )
        for name, value in overrides.items():
            if value is not None and hasattr(cfg, name):
                setattr(cfg, name, value)
        return cfg
