"""
Shorts
======
A vertical cut assembled entirely from a film that already exists.

Nothing here calls an API. The stills, the depth maps, the animations and the
narration were all paid for when the long version was made; this picks a
handful of shots, turns them on their side and re-cuts them. A new channel
gets found through Shorts far more readily than through five-minute
documentaries, and this makes that second bite free.

The only real problem is the crop. Going from 16:9 to 9:16 throws away about
two thirds of the width, and a blind centre crop cuts subjects in half — so
the depth map already on disk is used to find where the subject actually is.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from PIL import Image

from config import Config


def subject_focus(depth_path: Path) -> float:
    """
    Where the nearest thing sits horizontally, as a fraction of the width.

    The depth map is already cached, so this costs nothing. Weighting by the
    square of nearness keeps a bright foreground subject from being dragged
    towards the middle by a large, evenly distant background.
    """
    if not depth_path.exists():
        return 0.5

    depth = np.asarray(Image.open(depth_path).convert("L")).astype(np.float32) / 255.0
    weight = np.clip(depth - 0.55, 0.0, 1.0) ** 2
    total = weight.sum()
    if total < 1e-3:
        return 0.5

    columns = weight.sum(axis=0)
    centre = float((columns * np.arange(len(columns))).sum() / max(columns.sum(), 1e-6))
    return centre / max(len(columns) - 1, 1)


def _sub_timing(project, indices: list[int], cfg: Config) -> list[dict]:
    """
    Lay the chosen shots out back to back on a fresh timeline.

    The gaps come from the Short's own pacing, not the film's. The narration
    was recorded for a documentary and cannot be re-timed without paying for it
    again, but the silence between the lines is free to remove — and removing
    it is most of what turns a documentary excerpt into a Short.
    """
    from moviepy import AudioFileClip

    pacing = cfg.pacing
    timing, cursor = [], 0.0
    for index in indices:
        audio = project.scene_audio_path(index)
        if audio.exists() and audio.stat().st_size > 1024:
            with AudioFileClip(str(audio)) as clip:
                speech = float(clip.duration)
            path = str(audio)
        else:
            speech, path = pacing.silent_beat, ""

        lead_in = pacing.lead_in if path else 0.0
        timing.append({
            "index": index,
            "start": cursor,
            "audio_start": cursor + lead_in,
            "end": cursor + lead_in + speech + pacing.scene_gap,
            "duration": lead_in + speech + pacing.scene_gap,
            "speech": speech,
            "audio": path,
        })
        cursor += lead_in + speech + pacing.scene_gap

    return timing


def build(project, cfg: Config, indices: list[int], out_name: str = "short.mp4") -> Path:
    """Cut a vertical short from shots that already exist in the project."""
    from modules import transcriber, video_editor
    from modules.audio_generator import build_narration_track
    from modules.liveliness import prepare_motions

    short_cfg = copy.deepcopy(cfg)
    short_cfg.mode = "short"               # tight gaps, no tail, no fade-up
    short_cfg.orientation = "vertical"
    # Word pop reads better on a phone than the long form's calm phrases — but
    # only if the film this is cut from wanted captions at all. Forcing them on
    # here put them on a Short whose parent had deliberately switched them off.
    if short_cfg.caption_style != "none":
        short_cfg.caption_style = "shorts"
    short_cfg.bubbles = False
    short_cfg.title_card = False   # a Short opens on the content itself

    blueprint = copy.deepcopy(project.blueprint)
    chosen = [s for s in blueprint["scenes"] if s["index"] in indices]
    chosen.sort(key=lambda s: indices.index(s["index"]))
    blueprint["scenes"] = chosen
    blueprint["acts"] = [{
        "id": "short", "title": blueprint["title"],
        "first_shot": chosen[0]["index"], "last_shot": chosen[-1]["index"],
    }]

    total_words = sum(len(s["narration"].split()) for s in chosen)
    print(f"\n📱  Vertical cut — shots {', '.join(str(i) for i in indices)}, "
          f"{total_words} words\n")

    timing = _sub_timing(project, [s["index"] for s in chosen], short_cfg)
    words = transcriber.word_timings(blueprint, timing, short_cfg)
    motions = prepare_motions(blueprint, project, short_cfg)

    # Every still keeps its own subject in frame through the severe crop.
    focus = {
        s["index"]: subject_focus(project.root / "depth" / f"scene_{s['index']:02d}.png")
        for s in chosen
    }
    for index, value in focus.items():
        print(f"      shot {index:02d} crop centred at {value:.2f}")

    total = timing[-1]["end"] + short_cfg.pacing.tail
    audio = build_narration_track(timing, project, total, short_cfg)
    return video_editor.build_video(
        blueprint, timing, words,
        [project.image_path(s["index"]) for s in chosen],
        audio, project.root / out_name, short_cfg,
        motions=motions, focus=focus,
    )
