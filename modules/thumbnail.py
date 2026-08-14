"""
Thumbnails
==========
The thumbnail decides whether anything else in the film ever gets seen, so it
is built rather than hoped for:

  · the picture comes from the image model, in the film's own style
  · the words are drawn locally

That split matters. Image models still letter badly — a thumbnail whose text is
subtly misspelled looks like spam at the exact moment a viewer is deciding
whether to trust you. Typography we can set ourselves is crisp at any size.

Sized 1280×720, which is what YouTube asks for.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from config import Config
from modules.font_manager import get_font_path

WIDTH, HEIGHT = 1280, 720


def _fitted_font(draw, text: str, max_width: int, start: int):
    """Largest heading size that still fits the width."""
    from PIL import ImageFont

    path = get_font_path("heading")
    size = start
    while size > 24:
        try:
            font = ImageFont.truetype(path, size)
        except Exception:  # noqa: BLE001
            return ImageFont.load_default()
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= max_width:
            return font
        size -= 4
    return ImageFont.truetype(path, 24)


def compose(image_path: Path, text: str, out_path: Path, accent=(255, 214, 10)) -> Path:
    """Crop the still to 16:9 at thumbnail size and letter it."""
    with Image.open(image_path) as src:
        img = src.convert("RGB")

    scale = max(WIDTH / img.width, HEIGHT / img.height)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    left = (img.width - WIDTH) // 2
    top = (img.height - HEIGHT) // 2
    img = img.crop((left, top, left + WIDTH, top + HEIGHT))

    if not text.strip():
        img.save(out_path, "PNG")
        return out_path.resolve()

    draw = ImageDraw.Draw(img)
    words = text.upper().split()
    # Two lines read better than one long one at phone size.
    if len(words) > 3:
        half = (len(words) + 1) // 2
        lines = [" ".join(words[:half]), " ".join(words[half:])]
    else:
        lines = [" ".join(words)]

    font = _fitted_font(draw, max(lines, key=len), int(WIDTH * 0.86), 128)
    line_h = int(font.size * 1.12)
    block_h = line_h * len(lines)
    top_y = HEIGHT - block_h - int(HEIGHT * 0.07)

    # A gradient scrim keeps the words readable over whatever is behind them.
    import numpy as np

    band_top = max(0, top_y - int(line_h * 0.7))
    band = np.zeros((HEIGHT - band_top, WIDTH, 4), dtype=np.uint8)
    band[..., 3] = np.linspace(0, 205, HEIGHT - band_top, dtype=np.uint8)[:, None]
    img.paste(Image.fromarray(band), (0, band_top), Image.fromarray(band))

    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        box = draw.textbbox((0, 0), line, font=font)
        x = (WIDTH - (box[2] - box[0])) // 2
        y = top_y + i * line_h
        draw.text((x, y), line, font=font, fill=(255, 255, 255),
                  stroke_width=max(4, font.size // 14), stroke_fill=(12, 12, 16))

    # A short accent rule under the words — the same red bar as the lower thirds.
    rule_w = int(WIDTH * 0.09)
    rule_y = top_y + block_h + int(HEIGHT * 0.018)
    draw.rectangle([WIDTH // 2 - rule_w, rule_y, WIDTH // 2 + rule_w, rule_y + 6],
                   fill=accent)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    return out_path.resolve()


def build(project, cfg: Config, text: str = "", source_shot: int | None = None) -> Path | None:
    """
    Make the film's thumbnail.

    `source_shot` reuses a still that is already paid for — usually the right
    call, since the strongest frame in the film is generally the strongest
    thumbnail too. Without it, a fresh image is generated from the writer's
    thumbnail prompt.
    """
    out_path = project.root / "thumbnail.png"

    if source_shot is not None:
        still = project.image_path(source_shot)
        if still.exists():
            print(f"   🖼  Thumbnail from shot {source_shot:02d}")
            return compose(still, text, out_path)

    from modules.image_generator import generate_image

    prompt = project.blueprint.get("metadata", {}).get("thumbnail_prompt", "")
    if not prompt:
        return None

    raw = project.root / "thumbnail_raw.png"
    try:
        generate_image(
            f"{prompt}. {cfg.base_style}. Single bold subject, high contrast, "
            "strong silhouette, readable as a small image, no text.",
            raw, cfg, aspect="16:9", label="thumbnail",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  Thumbnail image failed: {exc}")
        return None

    return compose(raw, text, out_path)
