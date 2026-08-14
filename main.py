#!/usr/bin/env python3
"""
Documentary Agent — say the subject, get the video
==================================================

    python main.py                                  # interactive
    python main.py --topic "…" --minutes 5
    python main.py --topic "…" --brief notes.md     # your research/treatment
    python main.py --topic "…" --draft              # fast 720p look-see
    python main.py --resume output/the-rogue-agents # continue a run

Pipeline
    1  Gemini writes the treatment: acts, narration, locked character sheets,
       shot list with motion and transitions, YouTube package
    2  Gemini renders the character sheets, then every shot still, using those
       sheets as reference images so faces stay consistent
    3  ElevenLabs narrates each shot separately — real audio durations become
       the edit's timeline
    4  Whisper aligns every word for captions
    5  MoviePy cuts it: directed Ken Burns, comic-noir finishing, title card,
       lower thirds, speech bubbles, captions

Outputs land in output/<slug>/: video.mp4, captions.srt, script.md,
youtube.txt, thumbnail.png, plus every intermediate asset for re-runs.

This file is the command line and nothing else. The stages themselves live in
modules/pipeline.py, so the app can run the same production line without
shelling out to a terminal.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import (
    IMAGE_MODELS,
    RANDOM_STYLE,
    SHORTS_DEFAULT_SECONDS,
    SHORTS_MAX_SECONDS,
    STYLES,
    Config,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a narrated documentary video from a topic.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--topic", "-t", default="", help="What the documentary is about")
    p.add_argument("--brief", "-b", default="",
                   help="File or text with research notes, facts, or a full treatment to follow")
    p.add_argument("--minutes", "-m", type=float, default=5.0, help="Target runtime (default 5)")
    p.add_argument("--language", default="English", help="Narration language")

    p.add_argument("--shorts", action="store_true",
                   help="Write a native vertical Short instead of a documentary — "
                        "its own writer, its own pacing, hook-first structure")
    p.add_argument("--seconds", "-s", type=float, default=0.0,
                   help=f"Short runtime in seconds (default {SHORTS_DEFAULT_SECONDS:.0f}, "
                        f"max {SHORTS_MAX_SECONDS:.0f})")

    p.add_argument("--draft", action="store_true", help="Fast 720p preview render")
    p.add_argument("--final", action="store_true",
                   help="Force the full-quality render (use with --resume after a draft)")
    p.add_argument("--high", action="store_true",
                   help="Render at 1440x2560 (or 2560x1440) and 60fps — nearer the "
                        "resolution the stills were drawn at. Slower to encode; no "
                        "extra API cost. Little benefit on a cut made from footage")
    p.add_argument("--vertical", action="store_true", help="9:16 for Shorts instead of 16:9")
    p.add_argument("--style", default="",
                   help=f"{' | '.join(STYLES)} | {RANDOM_STYLE}")
    p.add_argument("--list-styles", action="store_true",
                   help="Print every look with its blurb, then exit")
    p.add_argument("--list-models", action="store_true",
                   help="Print every image model with its id, then exit")
    p.add_argument("--captions", default="", help="documentary | shorts | none")
    p.add_argument("--motion", default="", help="subtle | medium | strong | kinetic | frantic")
    p.add_argument("--no-bubbles", action="store_true", help="Disable comic speech bubbles")
    p.add_argument("--no-grain", action="store_true", help="Disable grain/halftone finishing")
    depth = p.add_mutually_exclusive_group()
    depth.add_argument("--parallax", action="store_true",
                       help="Enable optional depth-based 2.5D motion")
    depth.add_argument("--no-parallax", action="store_true",
                       help="Force flat Ken Burns motion (the default; kept for compatibility)")
    p.add_argument("--layers", type=int, default=0,
                   help="Depth layers per still (default 4; more = smoother, slower)")
    effects = p.add_mutually_exclusive_group()
    effects.add_argument("--fx", action="store_true",
                         help="Enable optional micro-animation patches")
    effects.add_argument("--no-fx", action="store_true",
                         help="Force camera-only motion (the default; kept for compatibility)")
    p.add_argument("--no-sfx", action="store_true",
                   help="Narration only — no diegetic sound effects or room tone")

    p.add_argument("--voice", default="", help="ElevenLabs voice id")
    p.add_argument("--tts", default="", help="elevenlabs | gemini")
    p.add_argument("--music", default="", help="Path to a background music bed")
    p.add_argument("--image-backend", default="", help="gemini | imagen | pollinations")
    p.add_argument("--image-model", default="",
                   help="Model id — the backend is picked to match. --list-models")

    p.add_argument("--resume", default="", help="Path to an existing output/<slug> folder")
    p.add_argument("--redo", default="",
                   help="Shot numbers to regenerate, e.g. 2,4,13 — clears their "
                        "still, depth map and animations so only those are re-made")
    p.add_argument("--redo-motion", default="",
                   help="Shot numbers whose animation to rebuild, keeping the "
                        "existing still — far cheaper than --redo")
    p.add_argument("--short", default="",
                   help="Cut a vertical Short from shots of an existing project, "
                        'e.g. --short "19,20,21,24,25". Costs nothing: every asset '
                        "is reused from the long version")
    p.add_argument("--script-only", action="store_true", help="Write the treatment, then stop")
    p.add_argument("--no-render", action="store_true", help="Everything except the final encode")
    p.add_argument("--stop-after", default="",
                   help="Stop once this stage is done: script | images | narration | "
                        "captions | liveliness | sfx | deliverables")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    brief = args.brief
    if brief and Path(brief).expanduser().exists():
        brief = Path(brief).expanduser().read_text(encoding="utf-8")

    # A Short is its own preset, not a flag on the documentary: vertical frame,
    # word-pop captions, no title card, no bubbles, and the Shorts pacing table.
    if args.shorts or args.seconds:
        cfg = Config.short(
            topic=args.topic.strip(),
            seconds=args.seconds or None,
            brief=brief,
            language=args.language,
            profile="draft" if args.draft else "final",
        )
    else:
        cfg = Config(
            topic=args.topic.strip(),
            brief=brief,
            minutes=args.minutes,
            language=args.language,
            profile="draft" if args.draft else "final",
            orientation="vertical" if args.vertical else "landscape",
        )

    # A style carries its own finishing: halftone belongs to a comic and not to
    # a watercolour, and depth parallax cannot be estimated from flat art.
    if args.style:
        cfg.apply_style(args.style)
    if args.captions:
        cfg.caption_style = args.captions
    elif args.vertical:
        cfg.caption_style = "shorts"
    if args.motion:
        cfg.motion_intensity = args.motion
    if args.no_bubbles:
        cfg.bubbles = False
    if args.no_grain:
        cfg.grain = cfg.halftone = cfg.chromatic = False
    if args.parallax:
        cfg.parallax = True
    elif args.no_parallax:
        cfg.parallax = False
    if args.layers:
        cfg.parallax_layers = max(2, args.layers)
    if args.fx:
        cfg.micro_animation = cfg.blinks = True
    elif args.no_fx:
        cfg.micro_animation = False
        cfg.blinks = False
    if args.no_sfx:
        cfg.sfx = False
    if args.voice:
        cfg.voice_id = args.voice
    if args.tts:
        cfg.tts_backend = args.tts
    if args.music:
        cfg.music = args.music
    if args.image_model:
        # The model decides the backend. Naming Imagen while the backend still
        # says `gemini` fails in a way that reads as a quota problem.
        entry = next((m for m in IMAGE_MODELS if m["id"] == args.image_model), None)
        if entry:
            cfg.image_backend = entry["backend"]
            if entry["backend"] == "imagen":
                cfg.imagen_model = entry["id"]
            else:
                cfg.image_model = entry["id"]
        else:
            cfg.image_model = args.image_model
    if args.image_backend:
        cfg.image_backend = args.image_backend

    return cfg


def list_styles() -> None:
    print(f"\n  {RANDOM_STYLE:14} a different look on every video\n")
    for name, style in STYLES.items():
        finish = ", ".join(
            n for n, on in (("halftone", style.halftone), ("chromatic", style.chromatic),
                            ("grain", style.grain), ("parallax", style.parallax)) if on
        ) or "clean"
        print(f"  {name:14} {style.label:16} {style.blurb}")
        print(f"  {'':14} {'':16} finishing: {finish}")
    print()


def list_models() -> None:
    print()
    for model in IMAGE_MODELS:
        print(f"  {model['label']:22} {model['id'] or '—':32} {model['blurb']}")
    print()


def resume_overrides(args: argparse.Namespace) -> dict:
    """
    Which stored settings a resumed run is allowed to change.

    A resume keeps the project's own settings unless told otherwise — including
    the render profile, so a draft run has to be able to say "now give me the
    real thing". Only flags actually passed appear here; `None` means untouched.
    """
    overrides: dict = {}
    if args.draft:
        overrides["profile"] = "draft"
    if args.final:
        overrides["profile"] = "final"
    if args.high:
        overrides["profile"] = "high"
    if args.parallax:
        overrides["parallax"] = True
    elif args.no_parallax:
        overrides["parallax"] = False
    if args.layers:
        overrides["parallax_layers"] = max(2, args.layers)
    if args.fx:
        overrides["micro_animation"] = True
        overrides["blinks"] = True
    elif args.no_fx:
        overrides["micro_animation"] = False
        overrides["blinks"] = False
    if args.no_sfx:
        overrides["sfx"] = False
    if args.music:
        overrides["music"] = args.music
    if args.captions:
        overrides["caption_style"] = args.captions
    return overrides


def stop_stage(args: argparse.Namespace) -> str | None:
    if args.stop_after:
        return args.stop_after
    if args.script_only:
        return "script"
    if args.no_render:
        return "deliverables"
    return None


def banner(cfg: Config) -> None:
    print("=" * 68)
    print(f"  {'📱  Shorts Agent' if cfg.is_short else '🎬  Documentary Agent'}")
    print("=" * 68)
    print(f"  Topic     {cfg.topic[:52]}")
    runtime = (f"{cfg.target_seconds:.0f}s" if cfg.is_short
               else f"{cfg.minutes:.0f} min")
    print(f"  Runtime   {runtime}  ·  ~{cfg.target_words} words  "
          f"·  ~{cfg.target_scenes} shots  ·  "
          f"{cfg.pacing.seconds_per_scene:.1f}s each")
    print(f"  Frame     {cfg.render.width}×{cfg.render.height} @ {cfg.render.fps}fps "
          f"({cfg.profile})")
    print(f"  Look      {cfg.style_preset}  ·  captions: {cfg.caption_style}")
    print(f"  Motion    {cfg.motion_intensity}  ·  "
          f"{f'{cfg.parallax_layers}-layer depth parallax' if cfg.parallax else 'flat Ken Burns'}")
    print(f"  Images    {cfg.image_backend} ({cfg.image_model})")
    print(f"  Voice     {cfg.tts_backend} ({cfg.voice_id})")
    print("=" * 68)


def main() -> None:
    args = parse_args()
    started = time.time()

    if args.list_styles:
        list_styles()
        return
    if args.list_models:
        list_models()
        return

    from modules import pipeline

    # ── Load or plan ─────────────────────────────────────────────────────
    if args.resume:
        project, cfg, blueprint = pipeline.open_project(
            args.resume, overrides=resume_overrides(args)
        )
        print(f"↩️  Resuming “{blueprint['title']}” from {project.root}")

        if args.redo:
            wanted = [int(n) for n in args.redo.replace(" ", "").split(",") if n]
            print(f"   ♻️  Redoing shot(s) {', '.join(map(str, wanted))}")
            for index in wanted:
                for name in project.redo_shot(index):
                    print(f"      – cleared {name}")

        if args.redo_motion:
            wanted = [int(n) for n in args.redo_motion.replace(" ", "").split(",") if n]
            print(f"   ♻️  Rebuilding animation on shot(s) {', '.join(map(str, wanted))}")
            for index in wanted:
                for name in project.redo_motion(index):
                    print(f"      – cleared {name}")

        if not blueprint.get("complete", True):
            print("   ⚠️  This script was only checkpointed part-way through — "
                  "it is missing acts and the YouTube package.")
            print("      Delete the folder and re-run without --resume to write it again.")
        banner(cfg)
    else:
        cfg = build_config(args)
        if not cfg.topic:
            subject = "Short" if cfg.is_short else "documentary"
            try:
                cfg.topic = input(f"\nWhat should the {subject} be about?\n> ").strip()
            except EOFError:
                sys.exit(0)
        if not cfg.topic:
            print("Nothing to make. Exiting.")
            sys.exit(1)

        banner(cfg)
        project, blueprint = pipeline.plan(cfg)

    # ── A vertical re-cut needs nothing else ─────────────────────────────
    if args.short:
        indices = [int(n) for n in args.short.replace(" ", "").split(",") if n]
        print(f"\n📱  {pipeline.cut_short(project, cfg, indices)}")
        return

    stop = stop_stage(args)
    if stop == "script":
        print(f"\n✅ Script written to {project.root}")
        return

    result = pipeline.produce(project, cfg, blueprint, stop_after=stop)

    if result.video is None:
        print(f"\n✅ Assets ready in {project.root} "
              f"(stopped after {result.stopped_after})")
        return

    total = result.duration
    elapsed = time.time() - started
    print("\n" + "=" * 68)
    print(f"  🎉  “{blueprint['title']}”")
    print(f"  🎬  {result.video}")
    print(f"  ⏱   {int(total // 60)}:{int(total % 60):02d} runtime  ·  "
          f"built in {elapsed / 60:.1f} min")
    print(f"  📁  {project.root}")
    print(f"      script.md · captions.srt · youtube.txt · thumbnail.png")
    print("=" * 68)


if __name__ == "__main__":
    main()
