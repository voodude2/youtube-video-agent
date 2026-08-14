"""
QA
==
The checks worth running on a finished cut before it goes anywhere.

Every one of these is something that has actually gone wrong, is invisible in
the logs, and is only noticed after upload — a Short that runs 63 seconds and
gets treated as a normal video, a caption sitting behind the title bar on a
phone but not in QuickTime, a mix eight decibels quiet next to the clip before
it in the feed, a shot so brief the eye never resolves what was in it.

Nothing here blocks a render. It runs after, reads what was produced, and says
plainly what is wrong with it. A `fail` means the upload will be worse for it;
a `warn` means look at it and decide.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from config import SHORTS_MAX_SECONDS, Config

# A shot shorter than this registers as a flicker rather than as a picture —
# the viewer sees that something changed without ever seeing what.
MIN_SHOT_SECONDS = 1.1

# How far from -14 LUFS still counts as on target.
LUFS_TOLERANCE = 1.5

# Room for the encode and the container to disagree with the timeline.
DURATION_SLACK = 0.5


@dataclass
class Check:
    name: str
    status: str          # pass | warn | fail | skip
    detail: str

    @property
    def icon(self) -> str:
        return {"pass": "✅", "warn": "⚠️ ", "fail": "❌", "skip": "⏭ "}[self.status]


def _duration(video: Path) -> float | None:
    """Container duration, which is what YouTube will read — not our timeline."""
    from modules.loudness import _ffmpeg
    import subprocess

    ffmpeg = _ffmpeg()
    if not ffmpeg or not video.exists():
        return None

    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            try:
                h, m, s = stamp.split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            except ValueError:
                return None
    return None


def _caption_bounds(words: list[dict], cfg: Config) -> tuple[int, int, int, int] | None:
    """
    The rectangle the caption clips actually paint into.

    Built by rendering them, not by re-deriving the maths — a check that
    recomputes what it is checking passes whenever both are wrong the same way.
    """
    import numpy as np

    from modules import video_editor as ve

    clips = ve._caption_clips(words, cfg)
    if not clips:
        return None

    left = top = 10**9
    right = bottom = -1
    for clip in clips:
        mask = clip.mask
        if mask is None:
            continue
        alpha = np.asarray(mask.get_frame(0))
        ys, xs = np.nonzero(alpha > 0.06)
        if not len(xs):
            continue
        pos = clip.pos(0) if callable(clip.pos) else clip.pos
        px, py = int(pos[0]), int(pos[1])
        left, top = min(left, px + int(xs.min())), min(top, py + int(ys.min()))
        right, bottom = max(right, px + int(xs.max())), max(bottom, py + int(ys.max()))

    return (left, top, right, bottom) if right >= 0 else None


def run(
    blueprint: dict,
    timing: list[dict],
    words: list[dict],
    cfg: Config,
    video: Path | None = None,
    project=None,
) -> list[Check]:
    """Check a finished cut. Never raises — a broken check reports itself."""
    checks: list[Check] = []
    scenes = blueprint.get("scenes", [])
    timeline = timing[-1]["end"] + cfg.pacing.tail if timing else 0.0

    # ── Runtime ──────────────────────────────────────────────────────────
    actual = _duration(video) if video else None
    length = actual if actual is not None else timeline
    source = "encoded file" if actual is not None else "timeline"

    if cfg.is_short:
        if length > SHORTS_MAX_SECONDS:
            checks.append(Check(
                "runtime", "fail",
                f"{length:.1f}s ({source}) is over the {SHORTS_MAX_SECONDS:.0f}s "
                f"ceiling — cut {length - SHORTS_MAX_SECONDS:.1f}s of narration",
            ))
        elif length > SHORTS_MAX_SECONDS - 4:
            checks.append(Check(
                "runtime", "warn",
                f"{length:.1f}s leaves no margin under {SHORTS_MAX_SECONDS:.0f}s",
            ))
        else:
            checks.append(Check("runtime", "pass", f"{length:.1f}s ({source})"))
    else:
        checks.append(Check("runtime", "pass",
                            f"{int(length // 60)}:{int(length % 60):02d} ({source})"))

    if actual is not None and abs(actual - timeline) > DURATION_SLACK:
        checks.append(Check(
            "timeline", "warn",
            f"encoded {actual:.1f}s but the edit was cut to {timeline:.1f}s",
        ))

    # ── Shot lengths ─────────────────────────────────────────────────────
    brief = [t for t in timing if t["duration"] < MIN_SHOT_SECONDS]
    if brief:
        checks.append(Check(
            "shot length", "warn",
            f"{len(brief)} shot(s) under {MIN_SHOT_SECONDS}s: "
            + ", ".join(f"#{t['index']} ({t['duration']:.2f}s)" for t in brief[:6]),
        ))
    else:
        shortest = min((t["duration"] for t in timing), default=0.0)
        checks.append(Check("shot length", "pass", f"shortest is {shortest:.2f}s"))

    # ── Captions inside the safe area ────────────────────────────────────
    if cfg.caption_style == "none" or not words:
        checks.append(Check("caption safe area", "skip", "no captions in this cut"))
    else:
        try:
            from modules import video_editor as ve

            box = ve._safe(cfg)
            bounds = _caption_bounds(words, cfg)
            if bounds is None:
                checks.append(Check("caption safe area", "skip", "captions drew nothing"))
            else:
                x0, y0, x1, y1 = bounds
                over = []
                if x0 < box.left:
                    over.append(f"{box.left - x0}px past the left inset")
                if x1 > box.right:
                    over.append(f"{x1 - box.right}px into the button rail")
                if y1 > box.bottom:
                    over.append(f"{y1 - box.bottom}px behind the title bar")
                if y0 < box.top:
                    over.append(f"{box.top - y0}px above the top inset")
                checks.append(Check(
                    "caption safe area",
                    "fail" if over else "pass",
                    "; ".join(over) if over
                    else f"x {x0}–{x1}, y {y0}–{y1} inside {box.left}–{box.right}, "
                         f"{box.top}–{box.bottom}",
                ))
        except Exception as exc:  # noqa: BLE001 — a check must not fail a run
            checks.append(Check("caption safe area", "skip", f"could not measure: {exc}"))

    # ── Loudness ─────────────────────────────────────────────────────────
    if video and video.exists() and cfg.loudness:
        try:
            from modules import loudness

            stats = loudness.measure(video)
            if not stats:
                checks.append(Check("loudness", "skip", "could not measure"))
            else:
                lufs = float(stats["input_i"])
                off = abs(lufs - loudness.TARGET_LUFS)
                checks.append(Check(
                    "loudness",
                    "pass" if off <= LUFS_TOLERANCE else "warn",
                    f"{lufs:.1f} LUFS, true peak {float(stats['input_tp']):.1f} dBTP"
                    + ("" if off <= LUFS_TOLERANCE
                       else f" — {off:.1f} dB off {loudness.TARGET_LUFS:.0f}"),
                ))
        except Exception as exc:  # noqa: BLE001
            checks.append(Check("loudness", "skip", f"could not measure: {exc}"))
    else:
        checks.append(Check("loudness", "skip", "normalisation disabled or no file"))

    # ── Stills drawn by a fallback backend ───────────────────────────────
    # The one failure in this pipeline you can only find by eye. Gemini refuses
    # a shot, the run falls through to the free endpoint, and that endpoint
    # takes no reference image and ignores the style grammar — so the film
    # comes back with two frames in a different style and nothing says so.
    try:
        from modules import image_generator

        strays = []
        if project is not None:
            for scene in scenes:
                drew = image_generator.drawn_by(project.image_path(scene["index"]))
                if drew and drew != cfg.image_backend:
                    strays.append((scene["index"], drew))

        drawn = sum(
            1 for scene in scenes
            if image_generator.drawn_by(project.image_path(scene["index"]))
        ) if project is not None else 0

        if project is None:
            checks.append(Check("style consistency", "skip", "no project to inspect"))
        elif not drawn:
            # "every still was drawn by gemini" is trivially true of no stills,
            # and it said exactly that on a run where all thirteen beats came
            # from stock video. A check that cannot fail is not a check.
            checks.append(Check(
                "style consistency", "skip",
                "no stills were generated — every beat came from sourced media",
            ))
        elif strays:
            checks.append(Check(
                "style consistency", "warn",
                f"{len(strays)} shot(s) drawn by a fallback and will not match: "
                + ", ".join(f"#{i} ({b})" for i, b in strays)
                + " — redraw them from the project page",
            ))
        else:
            sourced = len(scenes) - drawn
            made = f"{drawn} drawn by {cfg.image_backend}"
            if sourced:
                made += f", {sourced} sourced"
            checks.append(Check("style consistency", "pass", made))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("style consistency", "skip", f"could not check: {exc}"))

    # ── Everything below is Shorts-only ──────────────────────────────────
    if not cfg.is_short:
        return checks

    if cfg.orientation != "vertical" or cfg.render.width >= cfg.render.height:
        checks.append(Check("frame", "fail",
                            f"{cfg.render.width}×{cfg.render.height} is not 9:16"))
    else:
        checks.append(Check("frame", "pass", f"{cfg.render.width}×{cfg.render.height}"))

    hook = blueprint.get("hook_text", "").strip()
    checks.append(Check(
        "hook", "pass" if hook else "warn",
        f"“{hook}”" if hook else "no on-screen hook — the first shot carries nothing",
    ))

    opener = scenes[0]["narration"] if scenes else ""
    checks.append(Check(
        "opening line", "pass" if opener else "fail",
        f"“{opener}”" if opener else "the clip opens on silence",
    ))

    meta = blueprint.get("metadata", {})
    title = meta.get("youtube_title", "")
    from modules.video_editor import SHORTS_TITLE_LIMIT

    if not title:
        checks.append(Check("title", "warn", "no title written"))
    elif len(title) > SHORTS_TITLE_LIMIT:
        checks.append(Check("title", "warn",
                            f"{len(title)} chars — trimmed to {SHORTS_TITLE_LIMIT} on upload"))
    else:
        checks.append(Check("title", "pass", f"{len(title)}/{SHORTS_TITLE_LIMIT} chars"))

    tags = meta.get("hashtags", [])
    checks.append(Check(
        "#Shorts", "pass" if any(t.lower() == "#shorts" for t in tags) else "warn",
        " ".join(tags) if tags else "no hashtags",
    ))

    checks.append(Check(
        "loop", "pass" if blueprint.get("loop_note") else "warn",
        blueprint.get("loop_note", "")[:90] or "the last shot does not rhyme with the first",
    ))

    return checks


def report(checks: list[Check], path: Path | None = None) -> bool:
    """Print the checks, optionally save them, and say whether anything failed."""
    if not checks:
        return True

    print("\n🔍  Checks")
    for check in checks:
        print(f"   {check.icon} {check.name:<20} {check.detail}")

    failed = [c for c in checks if c.status == "fail"]
    warned = [c for c in checks if c.status == "warn"]
    if failed:
        print(f"\n   ❌ {len(failed)} problem(s) worth fixing before uploading")
    elif warned:
        print(f"\n   ⚠️  {len(warned)} thing(s) to look at")

    if path:
        path.write_text(
            json.dumps([asdict(c) for c in checks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return not failed
