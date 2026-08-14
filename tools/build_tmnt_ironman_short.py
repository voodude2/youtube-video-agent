#!/usr/bin/env python3
"""Build the controlled still set and local edit for the TMNT/Iron Man Short.

Gemini is used only by ``generate``: exactly three 4K image calls, with no
fallback and no retry loop.  ``render`` is entirely local except for a single
ElevenLabs narration request when the cached voice track does not exist.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from modules import usage
from modules.image_generator import _gemini_image


OUT = ROOT / "output" / "tmnt-vs-iron-man-roast"
IMAGES = OUT / "images"

SCRIPT = (
    "Who wins: a billionaire in a flying toaster, or four pizza-addicted sewer reptiles? "
    "Tony Stark has enough money to buy Earth, yet fights crime in the world's most expensive "
    "Halloween costume. Lasers? Sure. But the second things get serious, that suit becomes an old "
    "iPhone: one percent battery, JARVIS has left the chat. Then we've got four radioactive teenagers "
    "named after Renaissance painters. Their anti-missile defense? A stick, two forks, and aggressive "
    "nunchuck choreography. Tony can launch weapons from orbit. Mikey can launch... pepperoni. "
    "The fight lasts five seconds. Tony hovers fifty feet up—breaking news: turtles can't fly—then "
    "repulsor-blasts their favorite pizzeria. Nobody dies. It's worse: the pizza does. Winner: Iron Man. "
    "The turtles crawl home to process their emotional damage. Like if Master Splinter would've done "
    "better—and comment who gets roasted next."
)

STYLE = (
    "A premium vertical comic-book roast illustration, cinematic superhero key art with clean bold ink "
    "lines, soft cel shading, vivid neon rim light, rich saturated color, expressive exaggerated comedy, "
    "crisp detailed characters, dynamic perspective, polished modern animation concept art, consistent "
    "character designs across all panels. Full-bleed 9:16 composition inside every panel. No captions, "
    "no speech bubbles, no words, no letters, no logos, no watermark, no border around the whole sheet."
)

SHOTS = [
    "Vertical split-screen comedy: left, Iron Man in red-and-gold armor strikes an absurdly epic pose above a city; right, all four Teenage Mutant Ninja Turtles sit in a grimy sewer devouring pizza messily, direct eye contact, instantly readable versus setup.",
    "Close comedic hero portrait of Iron Man flying toward camera like a luxurious red-and-gold toaster, overconfident body language, glamorous harmless sparks and city lights, deliberately excessive billionaire swagger.",
    "Iron Man awkwardly trips during a landing, one knee buckling while harmless sparks pop from a shoulder joint, glowing eye slits conveying embarrassed panic, slapstick comedy with no injury.",
    "Inside Iron Man's helmet interface, an almost-empty power gauge glows red while the holographic interface glitches; Iron Man freezes in awkward concern, visual battery icon shape only, no written text, comedic technology failure.",
    "All four Teenage Mutant Ninja Turtles leap toward camera from a neon sewer tunnel in heroic formation: Leonardo with twin swords, Raphael with twin sai, Donatello with bo staff, Michelangelo with nunchucks; a pizza box tumbles behind them, energetic but playful.",
    "The Teenage Mutant Ninja Turtles proudly present their hilariously low-tech arsenal in a sewer: wooden staff, two small sai, nunchucks and a floppy slice of pepperoni pizza; a distant futuristic aircraft passes harmlessly overhead, bewildered expressions.",
    "Michelangelo winds up with enormous dramatic confidence, then throws only one floppy pepperoni pizza slice toward the sky; Leonardo, Raphael and Donatello stare in disbelief, bold comic speed lines, harmless slapstick.",
    "Iron Man hovers very high above a city street with repulsors glowing; far below, all four Teenage Mutant Ninja Turtles crane their necks upward helplessly, extreme vertical scale makes the flying advantage instantly funny.",
    "Iron Man casually aims one glowing palm toward an empty pizzeria sign while the Teenage Mutant Ninja Turtles suddenly realize their pizza is in danger, dramatic but playful anticipation, nobody is attacked.",
    "A bright repulsor flash knocks down only an empty pizzeria sign in an exaggerated harmless comic burst, pizza slices fly through colorful smoke, all four Teenage Mutant Ninja Turtles remain untouched but react with absolute emotional horror.",
    "In a dark sewer, the Teenage Mutant Ninja Turtles mourn around an empty crushed pizza box as though at a tragic funeral; Michelangelo kneels melodramatically under one spotlight, absurd emotional damage.",
    "Iron Man stands victorious on a rooftop in a triumphant pose with glowing palm; far in the background the Teenage Mutant Ninja Turtles retreat into a sewer carrying their broken pizza box, strong negative space at upper center for a winner graphic."
]


def sheet_prompt(batch: list[str]) -> str:
    corners = ["TOP LEFT", "TOP RIGHT", "BOTTOM LEFT", "BOTTOM RIGHT"]
    panels = "\n\n".join(f"{corners[i]} PANEL: {shot}" for i, shot in enumerate(batch))
    return (
        "Create one 2x2 contact sheet containing exactly four separate tall 9:16 illustrations. "
        "Use thin pure-white gutters that clearly divide equal panels. Every character must remain fully "
        "inside its own panel; nothing may cross a gutter. The four panels are different shots, not a single "
        "wide scene.\n\n" + panels + "\n\n" + STYLE
    )


def slice_sheet(path: Path, first_index: int) -> None:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    panel_w, panel_h = width // 2, height // 2
    # Remove generous gutter margins; still leaves more than 1080x1920 detail.
    inset_x, inset_y = int(panel_w * 0.045), int(panel_h * 0.035)
    for offset in range(4):
        col, row = offset % 2, offset // 2
        panel = image.crop((
            col * panel_w + inset_x,
            row * panel_h + inset_y,
            (col + 1) * panel_w - inset_x,
            (row + 1) * panel_h - inset_y,
        ))
        panel.save(IMAGES / f"scene_{first_index + offset:02d}.png", quality=96)


def generate(limit: int = 3) -> None:
    load_dotenv(ROOT / ".env")
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    cfg = Config.short(
        topic="Teenage Mutant Ninja Turtles versus Iron Man roast",
        seconds=45,
        image_model="gemini-3.1-flash-image",
        image_backend="gemini",
        image_fallback=False,
        parallax=False,
        micro_animation=False,
        blinks=False,
        caption_style="none",
        character_sheets=False,
        style_anchor=False,
        image_grid=True,
        footage=False,
        profile="high",
    )
    usage.reset()
    for sheet_no in range(min(3, limit)):
        sheet = OUT / f"sheet_{sheet_no + 1}.png"
        if sheet.exists() and sheet.stat().st_size > 10_000:
            print(f"sheet {sheet_no + 1}/3 cached")
        else:
            print(f"generating sheet {sheet_no + 1}/3 — one Gemini call, no retry")
            data = _gemini_image(
                sheet_prompt(SHOTS[sheet_no * 4:(sheet_no + 1) * 4]),
                cfg,
                aspect="9:16",
                size="4K",
            )
            sheet.write_bytes(data)
        slice_sheet(sheet, sheet_no * 4 + 1)
    usage.report()
    (OUT / "script.txt").write_text(SCRIPT + "\n")
    (OUT / "generation-plan.json").write_text(json.dumps({
        "model": cfg.image_model,
        "gemini_calls": 3,
        "resolution": "4K contact sheets",
        "depth": False,
        "micro_animation": False,
        "scenes": SHOTS,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate",))
    parser.add_argument("--sheets", type=int, default=3)
    args = parser.parse_args()
    if args.command == "generate":
        generate(max(1, min(3, args.sheets)))


if __name__ == "__main__":
    main()
