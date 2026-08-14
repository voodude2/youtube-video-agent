#!/usr/bin/env python3
"""Rebuild the simulation-theory Short from the 18 generated video clips."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import render_simulation_theory_short as base


OUT = ROOT / "output" / "simulation-theory-short"
MEDIA = OUT / "images"
FINAL = OUT / "simulation-theory-video-clips-captioned-vertical-24fps.mp4"
FFMPEG = base.FFMPEG
TRANSITION = 0.0


# Each generated clip is used exactly once. The source offsets avoid static
# opening frames and place the strongest moment under its matching narration.
VIDEO_SCENES = [
    # Exact replacements for original still scenes 01 through 18. These
    # matches were verified against all frames, not inferred from filenames.
    ("Man_watching_digital_cubes_ripple_*.mp4", "What if you are not real", 0.000),
    ("Man_watching_glowing_cubes_float_*.mp4", "and your entire life", 0.000),
    ("Wireframe_cars_driving_down_street_*.mp4", "computer", 0.000),
    ("Futuristic_animation_of_head_*.mp4", "But your brain has never", 0.000),
    ("Glowing_brain_and_walking_figure_*.mp4", "Your eyes send electrical", 1.125),
    ("Wooden_table_dissolving_into_blocks_*.mp4", "If a computer sent", 0.000),
    ("Energy_sphere_pulses_in_laboratory_*.mp4", "Now imagine future humans", 0.000),
    ("Person_standing_on_elevated_plat*.mp4", "If simulated people", 0.000),
    ("Person_in_yellow_jacket_stands_*.mp4", "the odds say", 0.000),
    ("Man_walks_with_bicycle_*.mp4", "Before you panic", 0.000),
    ("Man_illuminates_holographic_cube_*.mp4", "and there is zero", 0.125),
    ("Observer_watching_cosmic_animati*.mp4", "But physics does behave", 0.125),
    ("Boy_holding_hand_out_voxel_*.mp4", "Energy comes in", 0.000),
    ("Observer_watching_cosmic_ocean_w*.mp4", "Mathematics controls", 0.750),
    ("Animation_comparing_nature_and_t*.mp4", "Maybe that is just", 0.250),
    ("Cosmic_animation_inside_glass_sp*.mp4", "Or maybe", 0.375),
    ("Figure_watching_swirling_galaxy_*.mp4", "someone just paused", 0.125),
    ("Holographic_head_and_rotating_coin_*.mp4", "What would you do", 0.000),
]


def resolve(pattern: str) -> Path:
    matches = sorted(MEDIA.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one match for {pattern!r}, found {len(matches)}")
    return matches[0]


def render() -> None:
    base.make_voice()
    source_words = base.align_words()
    words = [
        {**word, "start": float(word["start"]) / base.PACE, "end": float(word["end"]) / base.PACE}
        for word in source_words
    ]
    voice_duration = base.probe_duration(base.VOICE) / base.PACE
    total = voice_duration + 0.40

    starts = [base.phrase_start(words, phrase) for _, phrase, _ in VIDEO_SCENES]
    starts[0] = 0.0
    ranges = [
        (start, starts[i + 1] if i + 1 < len(starts) else total)
        for i, start in enumerate(starts)
    ]
    base.write_captions(words)

    work = OUT / "render-work"
    work.mkdir(parents=True, exist_ok=True)
    sfx = work / "local-sfx.wav"
    base.make_sfx(total, sfx, ranges)

    inputs: list[str] = []
    filters: list[str] = []
    resolved: list[Path] = []
    intended_durations: list[float] = []

    for i, ((pattern, _, source_start), (start, end)) in enumerate(zip(VIDEO_SCENES, ranges)):
        path = resolve(pattern)
        resolved.append(path)
        intended = end - start
        intended_durations.append(intended)
        clip_duration = intended
        inputs += ["-ss", f"{source_start:.5f}", "-t", f"{clip_duration:.5f}", "-i", str(path)]
        filters.append(
            f"[{i}:v]scale=1080:1920:flags=lanczos,"
            f"setsar=1,fps=24,settb=AVTB,trim=duration={clip_duration:.5f},"
            f"setpts=PTS-STARTPTS[s{i}]"
        )

    # Clean editorial cuts fit this fast narration better than adding camera
    # motion or forcing synthetic morphs between already animated clips.
    filters.append(
        "".join(f"[s{i}]" for i in range(len(VIDEO_SCENES)))
        + f"concat=n={len(VIDEO_SCENES)}:v=1:a=0[base]"
    )

    caption_path = base.CAPTIONS.relative_to(ROOT).as_posix()
    filters.append(f"[base]ass={caption_path}[video]")

    inputs += [
        "-i", str(base.VOICE),
        "-stream_loop", "-1", "-i", str(base.MUSIC),
        "-i", str(sfx),
    ]
    vi = len(VIDEO_SCENES)
    mi = vi + 1
    si = vi + 2
    filters.append(
        f"[{vi}:a]atempo={base.PACE:.5f},volume=1.06,afade=t=in:st=0:d=0.03,"
        f"afade=t=out:st={voice_duration - .12:.3f}:d=0.12[voice]"
    )
    filters.append(
        f"[{mi}:a]atrim=0:{total:.5f},volume=0.10,afade=t=in:st=0:d=0.5,"
        f"afade=t=out:st={total - .8:.3f}:d=0.8[music]"
    )
    filters.append(f"[{si}:a]atrim=0:{total:.5f},volume=0.48[sfx]")
    filters.append(
        "[voice][music][sfx]amix=inputs=3:duration=longest:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=9[audio]"
    )

    cmd = [
        str(FFMPEG), "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[video]", "-map", "[audio]", "-t", f"{total:.5f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-r", "24",
        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(FINAL),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)

    manifest = {
        "video": str(FINAL),
        "duration": total,
        "fps": 24,
        "source_fps": 24,
        "pace": base.PACE,
        "captions": "forced-aligned word highlight",
        "source_type": "generated video clips",
        "camera_effects_added": False,
        "depth": False,
        "parallax": False,
        "transition": "clean hard cuts aligned to original scene timing",
        "scene_order": "exact original 18-scene order restored by still-to-video frame matching",
        "scenes": [
            {
                "file": path.name,
                "phrase": phrase,
                "source_start": source_start,
                "timeline_start": ranges[i][0],
                "timeline_end": ranges[i][1],
            }
            for i, ((_, phrase, source_start), path) in enumerate(zip(VIDEO_SCENES, resolved))
        ],
    }
    (OUT / "render-manifest-video-clips.json").write_text(json.dumps(manifest, indent=2))
    print(FINAL)


if __name__ == "__main__":
    render()
