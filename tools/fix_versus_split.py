#!/usr/bin/env python3
"""Straighten the curved VS seam while preserving the original generated art."""

from pathlib import Path
import argparse

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tmnt-vs-iron-man-roast" / "images-gpt" / "scene_01_v3.png"


def detect_seam(rgb: np.ndarray) -> np.ndarray:
    """Follow the bright cyan/white divider from top to bottom."""
    h, w, _ = rgb.shape
    # The generated seam runs roughly from 61% width at the top to 28% at the
    # bottom. Search locally around that path for its cyan-white highlight.
    expected = np.linspace(w * 0.61, w * 0.28, h)
    seam = np.empty(h, dtype=np.float64)
    for y in range(h):
        center = int(expected[y])
        lo, hi = max(2, center - 70), min(w - 2, center + 70)
        row = rgb[y, lo:hi].astype(np.float32)
        # Divider is simultaneously bright, blue/cyan, and low in red-vs-blue
        # imbalance. This avoids choosing city windows and turtle highlights.
        bright = row.mean(axis=1)
        cyan = (row[:, 1] + row[:, 2]) * 0.5 - row[:, 0] * 0.30
        score = bright + cyan
        seam[y] = lo + int(np.argmax(score))

    # Smooth away local neon-window distractions while retaining the original
    # gentle curve. Large window because the true seam has no sharp bends.
    radius = 35
    padded = np.pad(seam, radius, mode="edge")
    kernel = np.ones(radius * 2 + 1) / (radius * 2 + 1)
    return np.convolve(padded, kernel, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the generated versus artwork")
    parser.add_argument("--output", type=Path, default=OUT, help="Destination PNG")
    args = parser.parse_args()

    source = Image.open(args.source).convert("RGB")
    arr = np.asarray(source)
    h, w, _ = arr.shape
    seam = detect_seam(arr)
    half = w // 2
    fixed = Image.new("RGB", (w, h))

    # Rectify every scanline independently: pixels left of the old seam fill
    # exactly the left half, pixels right of it fill exactly the right half.
    # No content from one world can leak into the other.
    for y in range(h):
        cut = int(np.clip(round(seam[y]), 32, w - 32))
        left = source.crop((0, y, cut, y + 1)).resize((half, 1), Image.Resampling.BICUBIC)
        right = source.crop((cut, y, w, y + 1)).resize((w - half, 1), Image.Resampling.BICUBIC)
        fixed.paste(left, (0, y))
        fixed.paste(right, (half, y))

    draw = ImageDraw.Draw(fixed)
    draw.rectangle((half - 5, 0, half + 4, h), fill=(6, 13, 32))
    draw.rectangle((half - 2, 0, half + 1, h), fill=(86, 229, 255))
    draw.line((half, 0, half, h), fill=(239, 254, 255), width=1)

    # Deliver at the exact Shorts canvas, without changing the 9:16 geometry.
    fixed = fixed.resize((1080, 1920), Image.Resampling.LANCZOS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fixed.save(args.output, "PNG", optimize=True)
    print(args.output)


if __name__ == "__main__":
    main()
