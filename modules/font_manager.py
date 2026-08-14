"""
Fonts
=====
Downloads (once) and hands back the typefaces the edit needs:

    body     — captions: readable at small sizes, not shouty
    heading  — title card and lower thirds
    comic    — speech bubbles

Everything is cached under assets/fonts/ and falls back gracefully if a
download fails, so a render never dies over a typeface.
"""

from pathlib import Path

import requests

FONTS_DIR = Path("assets/fonts")

FONTS: dict[str, tuple[str, str]] = {
    "body": (
        "Montserrat-SemiBold.ttf",
        "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-SemiBold.ttf",
    ),
    "heading": (
        "Montserrat-Black.ttf",
        "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-Black.ttf",
    ),
    "comic": (
        "Bangers-Regular.ttf",
        "https://github.com/google/fonts/raw/main/ofl/bangers/Bangers-Regular.ttf",
    ),
}

_MISSING: set[str] = set()


def get_font_path(role: str = "body") -> str:
    """Absolute path to the requested typeface, downloading it on first use."""
    name, url = FONTS.get(role, FONTS["body"])
    path = FONTS_DIR / name

    if path.exists():
        return str(path.resolve())

    if role not in _MISSING:
        try:
            print(f"   ⬇️  Fetching font {name}…")
            FONTS_DIR.mkdir(parents=True, exist_ok=True)
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            path.write_bytes(response.content)
            return str(path.resolve())
        except Exception as exc:  # noqa: BLE001
            print(f"   ⚠️  Could not fetch {name} ({exc}) — using a fallback")
            _MISSING.add(role)

    # Fall back to any font we already have, then to Pillow's default.
    for candidate in FONTS_DIR.glob("*.ttf"):
        return str(candidate.resolve())
    return ""
