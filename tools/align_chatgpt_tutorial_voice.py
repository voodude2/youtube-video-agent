#!/usr/bin/env python3
"""Force-align the tutorial narration for word-synchronous captions."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config
from modules import transcriber


OUT = ROOT / "output" / "chatgpt-youtube-tutorial"
VOICE = OUT / "narration-elevenlabs.mp3"
SCRIPT = OUT / "narration.txt"
WORDS = OUT / "word-timings.json"


def main() -> None:
    text = " ".join(SCRIPT.read_text().split())
    cfg = Config(language="English", whisper_model="base")
    model = transcriber._load(cfg)
    aligned = transcriber._align(
        model,
        transcriber._decode(str(VOICE)),
        text,
        cfg,
    )
    if not aligned:
        raise RuntimeError("Forced alignment returned no words")
    WORDS.write_text(json.dumps(aligned, indent=2))
    print(f"{len(aligned)} words -> {WORDS}")


if __name__ == "__main__":
    main()
