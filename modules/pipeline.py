"""
Pipeline
========
The production line, one stage at a time, with the wiring between the stages
made explicit.

`main.py` used to hold this sequence inline. It moved here for two reasons.
The app needs to drive the same stages without shelling out to the CLI, and it
needs to *stop* between them — write the script, let someone read and fix the
narration, and only then spend money on images and voice. A sequence written
inline can only ever be run start to finish.

Every stage announces itself through `on_event`, so a caller can draw a
progress bar or stream stage changes to a browser. The detailed chatter each
module prints to stdout is untouched; this layer is deliberately coarse.

    from modules import pipeline

    project, blueprint = pipeline.plan(cfg)          # stops after the script
    result = pipeline.produce(project, cfg, blueprint)

or, for a resumed run:

    project, cfg, blueprint = pipeline.open_project("output/the-laundromat")
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from config import TONES, Config

# ─────────────────────────────────────────────────────────────────────────────
#  Stages
# ─────────────────────────────────────────────────────────────────────────────
# Ordered. `stop_after` names one of these and everything past it is skipped.
STAGES: tuple[tuple[str, str], ...] = (
    ("script",       "Writing the treatment"),
    ("images",       "Drawing the shots"),
    ("narration",    "Recording the narration"),
    ("captions",     "Aligning every word"),
    ("liveliness",   "Building the small movements"),
    ("sfx",          "Rendering the sound"),
    ("deliverables", "Script, captions, metadata, thumbnail"),
    ("render",       "Cutting the video"),
)
STAGE_ORDER: tuple[str, ...] = tuple(name for name, _ in STAGES)
STAGE_LABELS: dict[str, str] = dict(STAGES)

# Names a caller is likely to reach for that are not stages themselves.
STOP_ALIASES = {
    "script-only": "script",
    "assets": "deliverables",
    "no-render": "deliverables",
    "all": None,
    "": None,
}


@dataclass
class Event:
    """One stage changing state. The whole vocabulary a progress bar needs."""

    stage: str
    status: str                       # start | done | skipped | failed
    label: str = ""
    detail: str = ""
    step: int = 0                     # 1-based position within STAGE_ORDER
    total: int = len(STAGE_ORDER)
    payload: dict = field(default_factory=dict)

    @property
    def fraction(self) -> float:
        done = self.step if self.status in ("done", "skipped") else max(self.step - 1, 0)
        return done / self.total


Listener = Callable[[Event], None]


@dataclass
class Result:
    """Everything a completed (or half-completed) run produced."""

    project: Any
    cfg: Config
    blueprint: dict
    timing: list[dict] = field(default_factory=list)
    words: list[dict] = field(default_factory=list)
    image_paths: list[Path] = field(default_factory=list)
    footage: dict = field(default_factory=dict)
    video: Path | None = None
    stopped_after: str | None = None
    checks: list = field(default_factory=list)
    # Set by the render stage. Longer than the last shot's end by the tail the
    # edit leaves after the final word, which is what an upload's runtime is.
    total_seconds: float = 0.0

    @property
    def duration(self) -> float:
        if self.total_seconds:
            return self.total_seconds
        return self.timing[-1]["end"] if self.timing else 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  Event plumbing
# ─────────────────────────────────────────────────────────────────────────────
def console_listener(event: Event) -> None:
    """The default: a one-line banner per stage, in the CLI's existing voice."""
    if event.status == "start":
        print(f"\n▶  [{event.step}/{event.total}] {event.label}…")
    elif event.status == "skipped":
        print(f"⏭  {event.label} — {event.detail or 'skipped'}")
    elif event.status == "failed":
        print(f"❌  {event.label} — {event.detail}")


def _emitter(on_event: Listener | None) -> Listener:
    listener = console_listener if on_event is None else on_event

    def emit(event: Event) -> None:
        try:
            listener(event)
        except Exception as exc:  # noqa: BLE001 — a broken listener must not kill a run
            print(f"      ⚠️  progress listener failed: {exc}")

    return emit


@contextmanager
def _stage(emit: Listener, stage: str, **payload):
    """Announce a stage, run it, announce how it ended."""
    step = STAGE_ORDER.index(stage) + 1
    label = STAGE_LABELS[stage]
    emit(Event(stage, "start", label, step=step, payload=payload))
    try:
        yield
    except Exception as exc:  # noqa: BLE001 — report, then let it propagate
        emit(Event(stage, "failed", label, detail=f"{type(exc).__name__}: {exc}", step=step))
        raise
    emit(Event(stage, "done", label, step=step))


def _limit_index(stop_after: str | None) -> int:
    """Index of the last stage to run. `None` means run everything."""
    stop = STOP_ALIASES.get(stop_after, stop_after) if stop_after is not None else None
    if stop is None:
        return len(STAGE_ORDER) - 1
    if stop not in STAGE_ORDER:
        raise ValueError(
            f"Unknown stage {stop_after!r}. Expected one of: {', '.join(STAGE_ORDER)}"
        )
    return STAGE_ORDER.index(stop)


# ─────────────────────────────────────────────────────────────────────────────
#  Production settings on a resumed run
# ─────────────────────────────────────────────────────────────────────────────
# Settings that describe *how* a film is produced rather than what it is.
# Changing one of these is a decision about the current run, so a resume takes
# it from the environment; everything else — topic, runtime, style, the shot
# list itself — belongs to the project and stays put.
PRODUCTION_SETTINGS = (
    "voice_id", "tts_backend",
    "image_backend", "image_model", "patch_image_model", "imagen_model",
    "writer_model", "whisper_model",
    "sfx", "sfx_volume", "ambience_volume", "music", "music_volume",
    "image_workers", "tts_workers",
)


def refresh_production_settings(cfg: Config) -> list[str]:
    """
    Re-read production settings from the environment on a resumed run.

    Without this, a project remembers the voice it was created with and every
    later resume quietly uses it — you change ELEVENLABS_VOICE_ID, the run
    re-records the whole narration, and it comes back in the old voice with no
    indication why.

    The reference is a fresh config *of the same kind*. Comparing a Short
    against a documentary's defaults is how its music bed silently dropped from
    14% to 6% on every resume: `music_volume` is a production setting for a
    documentary and a format decision for a Short, and only one of those should
    be re-read from a global environment variable.

    Returns a list of human-readable "field: old → new" lines.
    """
    fresh = Config.short("") if cfg.is_short else Config()
    changed = []

    for name in PRODUCTION_SETTINGS:
        old, new = getattr(cfg, name), getattr(fresh, name)
        if old != new:
            setattr(cfg, name, new)
            changed.append(f"{name}: {old} → {new}")

    return changed


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1 — the script
# ─────────────────────────────────────────────────────────────────────────────
def plan(cfg: Config, *, on_event: Listener | None = None) -> tuple[Any, dict]:
    """
    Write the treatment and create the project folder.

    Which writer runs is the one thing `cfg.mode` decides here: a Short gets
    `shorts_writer`, which is a different format rather than a shorter film.
    Both return the same blueprint shape, so everything downstream is identical.

    The writer checkpoints as it goes, so a failure late in a call sequence
    never costs what was already written. The project is on disk before this
    returns, which is what lets a caller stop here, hand the script to a human,
    and come back later with `open_project`.
    """
    from modules import script_writer, shorts_writer
    from modules.project import Project

    emit = _emitter(on_event)
    holder: dict[str, Project] = {}

    def checkpoint(partial: dict) -> None:
        if "project" not in holder:
            holder["project"] = Project.create(partial["title"], cfg.to_dict())
        proj = holder["project"]
        proj.set_blueprint(partial)
        proj.set_scenes(partial["scenes"])

    write = shorts_writer.write_short if cfg.is_short else script_writer.write_documentary

    # A supplied brief always wins — it is the producer's own reading, and
    # replacing it with a search summary would be the wrong way round.
    if cfg.research and not cfg.brief.strip():
        from modules import verify

        try:
            found = verify.research(cfg.topic, cfg)
            if found:
                cfg.brief = found
        except Exception as exc:  # noqa: BLE001
            print(f"   ⚠️  research skipped: {exc}")

    with _stage(emit, "script", topic=cfg.topic, mode=cfg.mode):
        blueprint = write(cfg, checkpoint=checkpoint)

        # The writer chooses the tone from the subject, and that choice has to
        # get back into the config before anything is recorded — it decides the
        # model, the audio tag and the delivery settings. The word budget was
        # already spent under the default rate, so a tone that reads slower
        # will run slightly long; the runtime check catches it.
        chosen = blueprint.get("tone")
        if chosen and chosen != cfg.tone:
            print(f"  🎚  Tone: {cfg.tone} → {chosen} "
                  f"({cfg.voice_tone.wpm:.0f} → {TONES[chosen].wpm:.0f} wpm)")
            cfg.tone = chosen
        project = holder.get("project") or Project.create(blueprint["title"], cfg.to_dict())
        project.state["config"] = cfg.to_dict()      # tone may have just changed
        project.set_blueprint(blueprint)
        project.set_scenes(blueprint["scenes"])
        (project.root / "script.md").write_text(
            script_writer.to_markdown(blueprint), encoding="utf-8"
        )

    print(f"  📄 Treatment: {project.root / 'script.md'}")

    # Deliberately here and not at the end. A disputed date is worth knowing
    # before fifteen images and fifteen voice lines are paid for, not after.
    if cfg.fact_check:
        from modules import verify

        try:
            findings = verify.check(blueprint, cfg)
            disputed = verify.report(findings, project.root / "facts.json")
            if disputed:
                print(f"\n  ⚠️  {disputed} claim(s) disputed — read facts.json "
                      f"before rendering")
        except Exception as exc:  # noqa: BLE001 — never lose a script to a check
            print(f"   ⚠️  fact check skipped: {exc}")

    return project, blueprint


def open_project(
    path: str | Path,
    *,
    refresh: bool = True,
    overrides: dict | None = None,
) -> tuple[Any, Config, dict]:
    """
    Load an existing project folder and rebuild its Config.

    `overrides` is applied last, so a caller (a CLI flag, a form field) always
    wins over both the stored config and the environment.
    """
    from modules.project import Project

    project = Project.load(path)
    cfg = Config.from_dict(project.state["config"])

    # A look's restrictions are re-applied on every open, because the stored
    # config is a snapshot of what the style believed when the project was
    # created — and a style can be corrected afterwards.
    #
    # That is not hypothetical. Two flat looks shipped with parallax switched
    # on, which tears the picture as the camera moves; fixing the style fixed
    # new projects and left every existing one warping, because `from_dict`
    # faithfully restored `parallax: true` from the file. The only way to see
    # the fix was to remember `--no-parallax` on every resume forever.
    #
    # This can only ever turn things OFF — `apply_style` is written the same
    # way — so re-running it can never override a deliberate choice to disable
    # something, and an explicit CLI override still comes after it.
    before = (cfg.parallax, cfg.micro_animation)
    cfg.apply_style(cfg.style_preset)
    lost = [name for name, was, now in
            (("parallax", before[0], cfg.parallax),
             ("micro-animation", before[1], cfg.micro_animation))
            if was and not now]
    if lost:
        print(f"   ⚙️  {cfg.style_preset} does not support "
              f"{' or '.join(lost)} — switched off")

    if refresh:
        for line in refresh_production_settings(cfg):
            print(f"   ⚙️  {line}")

    for name, value in (overrides or {}).items():
        if value is None or not hasattr(cfg, name):
            continue
        setattr(cfg, name, value)

    return project, cfg, project.blueprint


def save_script(project: Any, blueprint: dict) -> None:
    """
    Persist an edited blueprint back to the project.

    The app's script editor is the only caller that needs this: it changes
    narration text after `plan` and before `produce`, and both project.json and
    script.md have to agree afterwards or the treatment on disk becomes a lie.
    """
    from modules import script_writer

    project.set_blueprint(blueprint)
    project.set_scenes(blueprint["scenes"])
    (project.root / "script.md").write_text(
        script_writer.to_markdown(blueprint), encoding="utf-8"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Stages 2-8 — everything that costs money or CPU
# ─────────────────────────────────────────────────────────────────────────────
def produce(
    project: Any,
    cfg: Config,
    blueprint: dict,
    *,
    stop_after: str | None = None,
    on_event: Listener | None = None,
) -> Result:
    """
    Run the production stages against a project whose script already exists.

    Every stage caches its own output on disk, so calling this twice on the
    same project is cheap: the second run reuses the stills, the voice and the
    depth maps and goes straight to whatever is missing.
    """
    from modules import image_generator, liveliness, script_writer, sfx, transcriber, video_editor
    from modules.audio_generator import build_narration_track, narrate_scenes

    from modules import usage

    usage.reset()
    emit = _emitter(on_event)
    limit = _limit_index(stop_after)
    result = Result(project=project, cfg=cfg, blueprint=blueprint)

    def wanted(stage: str) -> bool:
        return STAGE_ORDER.index(stage) <= limit

    if not wanted("images"):
        result.stopped_after = STAGE_ORDER[limit]
        return result

    with _stage(emit, "images", shots=len(blueprint["scenes"])):
        # Footage first, deliberately. Every beat a licensed clip covers is a
        # beat nobody has to draw — so searching before generating turns a
        # feature into a saving instead of an extra cost.
        result.footage = fetch_footage(project, cfg, blueprint)

        sheets = image_generator.generate_character_sheets(blueprint, project, cfg)
        result.image_paths = image_generator.generate_scene_images(
            blueprint, project, cfg, sheets, skip=set(result.footage)
        )

    if not wanted("narration"):
        result.stopped_after = "images"
        return result

    with _stage(emit, "narration"):
        result.timing = narrate_scenes(blueprint, project, cfg)
        project.state["timing"] = result.timing
        project.save()

    if not wanted("captions"):
        result.stopped_after = "narration"
        return result

    with _stage(emit, "captions"):
        result.words = transcriber.word_timings(blueprint, result.timing, cfg)

    motions: dict = {}
    if wanted("liveliness"):
        with _stage(emit, "liveliness"):
            motions = liveliness.prepare_motions(blueprint, project, cfg)
    else:
        result.stopped_after = "captions"
        return result

    sounds: dict = {}
    if wanted("sfx"):
        with _stage(emit, "sfx"):
            sounds = sfx.prepare_sfx(blueprint, result.timing, project, cfg)
    else:
        result.stopped_after = "liveliness"
        return result

    if not wanted("deliverables"):
        result.stopped_after = "sfx"
        return result

    with _stage(emit, "deliverables"):
        (project.root / "script.md").write_text(
            script_writer.to_markdown(blueprint, result.timing), encoding="utf-8"
        )
        video_editor.write_srt(result.words, project.srt_path)
        video_editor.write_metadata(blueprint, result.timing, project.metadata_path, cfg)
        _make_thumbnail(project, cfg, blueprint, sheets, result.footage)

    if not wanted("render"):
        result.stopped_after = "deliverables"
        return result

    with _stage(emit, "render"):
        total = result.timing[-1]["end"] + cfg.pacing.tail
        result.total_seconds = total

        # A supplied track always wins; this only fills the gap when there is
        # none, which until now meant every Short went out silent underneath.
        if not cfg.music:
            from modules import music as music_module

            bed = music_module.generate(blueprint, project, cfg, total)
            if bed:
                cfg.music = str(bed)

        audio = build_narration_track(result.timing, project, total, cfg, sounds=sounds)
        result.video = video_editor.build_video(
            blueprint, result.timing, result.words, result.image_paths, audio,
            project.video_path, cfg, motions=motions, footage=result.footage,
        )

    result.checks = check(project, cfg, blueprint, result.timing, result.words,
                          result.video)

    from modules import usage

    usage.report()
    return result


def _free_media(project: Any, cfg: Config, blueprint: dict) -> dict[int, Path]:
    """
    Cover every beat from the free stock libraries. Nothing is generated.

    Video first, because a moving shot is worth more than a still on a phone;
    a stock photograph when no clip fits; and only if both come up empty does a
    beat fall through to being drawn. On most subjects nothing falls through,
    and the run's entire image cost is zero.

    `footage=False` drops the video pass and sources stills only. Stock clips
    carry their own camera move, their own grade and their own frame rate, so a
    film cut half from clips and half from stills reads as two films; asking for
    stills throughout is a legitimate way to keep one look.

    The search term is the writer's `footage_query` where it gave one, and the
    subject of the shot where it did not — a stock library is indexed by plain
    nouns, and the shot's own description is full of them.
    """
    from modules import footage as footage_module

    scenes = blueprint.get("scenes", [])
    vertical = cfg.orientation == "vertical"
    print(f"\n🆓  Free media — sourcing all {len(scenes)} beat(s) from stock\n")

    out_dir = project.root / "footage"
    found: dict[int, Path] = {}
    credits: list[str] = []
    videos = stills = 0

    passes = [("image", footage_module.find_image)]
    if cfg.footage:
        passes.insert(0, ("video", footage_module.find))
    else:
        print("      · stills only — video pass off\n")

    # A writer returning to a motif — a skull, a loaf of bread — asks for it in
    # near-identical words each time, and a stock search answers with the same
    # clip each time. On a twenty-one shot film that put one skull on screen
    # four times. Generated stills never had this problem because every one of
    # them was new. Remembering what has been used is the whole fix.
    seen: set[str] = set()

    for scene in scenes:
        index = scene["index"]
        query = (scene.get("footage_query") or "").strip()
        if not query:
            # Fall back to the shot's own subject, trimmed to the sort of
            # plain phrase a stock library is actually indexed by.
            query = " ".join(
                (scene.get("visual") or scene.get("raw_prompt", "")).split()[:6]
            )

        picked = None
        for kind, search in passes:
            fresh = [c for c in search(query, want_vertical=vertical)
                     if c.url not in seen]
            for clip in fresh[:3]:
                path = footage_module.download(clip, out_dir)
                if path:
                    picked = (kind, clip, path)
                    seen.add(clip.url)
                    break
            if picked:
                break

        if not picked:
            print(f"      – shot {index:02d} “{query[:34]}” — nothing found, will draw it")
            continue

        kind, clip, path = picked
        found[index] = path
        credits.append(f"shot {index:02d}: {clip.attribution()}")
        videos += kind == "video"
        stills += kind == "image"
        print(f"      ✅ shot {index:02d} {kind:5} {clip.source:8} "
              f"{clip.width}×{clip.height}  “{query[:30]}”")

    if credits:
        (project.root / "credits.txt").write_text("\n".join(credits), encoding="utf-8")
        blueprint["footage_credits"] = credits

    drawn = len(scenes) - len(found)
    print(f"\n  ✅ {videos} clip(s) + {stills} still(s) from stock, "
          f"{drawn} left to draw — image spend so far: $0")
    return found


def fetch_footage(project: Any, cfg: Config, blueprint: dict) -> dict[int, Path]:
    """
    Find and download real footage for the beats that asked for it.

    Costs nothing — both sources are free — and saves whatever the images it
    replaces would have cost. Every failure is a beat that gets drawn instead,
    which is what would have happened anyway.
    """
    if cfg.free_media:
        return _free_media(project, cfg, blueprint)

    if not cfg.footage or not cfg.style.photographic:
        return {}

    wanted = [(s["index"], s.get("footage_query", "").strip())
              for s in blueprint.get("scenes", [])]
    wanted = [(i, q) for i, q in wanted if q]
    if not wanted:
        return {}

    from modules import footage as footage_module

    print(f"\n🎞  Looking for real footage on {len(wanted)} beat(s)\n")
    out_dir = project.root / "footage"
    found: dict[int, Path] = {}
    credits: list[str] = []
    seen: set[str] = set()

    for index, query in wanted:
        clips = [c for c in footage_module.find(
            query, want_vertical=cfg.orientation == "vertical") if c.url not in seen]
        if not clips:
            print(f"      – shot {index:02d} “{query}” — nothing usable, will draw it")
            continue

        for clip in clips[:3]:
            path = footage_module.download(clip, out_dir)
            if path:
                found[index] = path
                seen.add(clip.url)
                credits.append(f"shot {index:02d}: {clip.attribution()}")
                print(f"      ✅ shot {index:02d} “{query}” — {clip.source}, "
                      f"{clip.width}×{clip.height}, {clip.licence}")
                break
        else:
            print(f"      – shot {index:02d} “{query}” — could not fetch, will draw it")

    if credits:
        (project.root / "credits.txt").write_text("\n".join(credits), encoding="utf-8")
        blueprint["footage_credits"] = credits
        print(f"\n  ✅ {len(found)}/{len(wanted)} beat(s) covered by real footage "
              f"— {len(found)} image(s) not generated")

    return found


def _make_thumbnail(project: Any, cfg: Config, blueprint: dict,
                    sheets: dict, footage: dict) -> None:
    """
    A cover image, without breaking the mode's promise.

    In free mode this used to be the one thing that still cost money — the
    scene images were all sourced, the log said "image spend so far: $0", and
    then a 2K thumbnail was generated anyway. It is the single most obvious
    place for a leak and the last place anyone looks.
    """
    from modules import image_generator

    if not cfg.free_media:
        image_generator.generate_thumbnail(blueprint, project, cfg, sheets)
        return

    path = project.root / "thumbnail.png"
    if project.is_cached(path):
        return

    from modules import footage as footage_module

    prompt = blueprint.get("metadata", {}).get("thumbnail_prompt", "")
    query = " ".join((prompt or blueprint.get("title", "")).split()[:6])

    for clip in footage_module.find_image(
        query, want_vertical=cfg.orientation == "vertical"
    )[:3]:
        got = footage_module.download(clip, project.root / "footage")
        if got:
            from PIL import Image

            with Image.open(got) as img:
                img.convert("RGB").save(path, "PNG")
            print(f"   🖼  cover from stock — {clip.source}, {clip.licence}")
            return

    # No cover rather than a paid one: the mode said free, and a thumbnail is
    # the least important thing in the folder.
    first = next(iter(footage.values()), None)
    if first and not str(first).lower().endswith((".webm", ".mp4", ".mov")):
        from PIL import Image

        with Image.open(first) as img:
            img.convert("RGB").save(path, "PNG")
        print("   🖼  cover taken from the first sourced still")
    else:
        print("   🖼  no stock cover found — skipping it rather than generating one")


def check(
    project: Any,
    cfg: Config,
    blueprint: dict,
    timing: list[dict],
    words: list[dict],
    video: Path | None,
) -> list:
    """
    Inspect what was just produced and write the findings next to it.

    Deliberately outside the render stage: a failed check is information about
    a finished video, not a reason to have not produced one.
    """
    from modules import qa

    try:
        checks = qa.run(blueprint, timing, words, cfg, video, project=project)
        qa.report(checks, project.root / "qa.json")
        return checks
    except Exception as exc:  # noqa: BLE001 — never fail a finished render
        print(f"   ⚠️  checks could not run: {exc}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
#  Shorts cut from a finished film
# ─────────────────────────────────────────────────────────────────────────────
def cut_short(
    project: Any,
    cfg: Config,
    indices: list[int],
    *,
    out_name: str = "short.mp4",
) -> Path:
    """Re-cut a vertical Short from shots that already exist. Costs nothing."""
    from modules import shorts

    return shorts.build(project, cfg, indices, out_name=out_name)
