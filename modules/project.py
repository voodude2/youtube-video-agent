"""
Project state
=============
Every video gets its own folder under `output/`:

    output/dea-agent-who-worked-for-the-cartel/
        project.json          ← the whole blueprint + timing, resumable
        images/scene_01.png
        audio/scene_01.mp3
        narration.wav
        video.mp4
        captions.srt
        youtube.txt

Because each expensive artefact is written to disk before the next step runs,
a crashed or interrupted run can be resumed with `--resume` without paying for
the same images or voiceover twice.
"""

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from config import PROJECTS_DIR


def slugify(text: str, max_len: int = 60) -> str:
    """URL/folder friendly slug. Falls back to a timestamp for non-Latin titles."""
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    text = re.sub(r"[\s_-]+", "-", text)
    text = text[:max_len].strip("-")
    return text or f"video-{int(time.time())}"


@dataclass
class Project:
    root: Path
    state: dict

    # ── Lifecycle ────────────────────────────────────────────────────────
    @classmethod
    def create(cls, title: str, config: dict) -> "Project":
        root = PROJECTS_DIR / slugify(title)
        root.mkdir(parents=True, exist_ok=True)
        (root / "images").mkdir(exist_ok=True)
        (root / "audio").mkdir(exist_ok=True)
        state = {
            "created_at": time.time(),
            "title": title,
            "config": config,
            "blueprint": {},
            "scenes": [],
            "timing": {},
        }
        proj = cls(root, state)
        proj.save()
        return proj

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        root = Path(path).resolve()
        state_file = root / "project.json"
        if not state_file.exists():
            raise FileNotFoundError(f"No project.json in {root}")
        return cls(root, json.loads(state_file.read_text()))

    def save(self) -> None:
        (self.root / "project.json").write_text(
            json.dumps(self.state, indent=2, ensure_ascii=False)
        )

    # ── Paths ────────────────────────────────────────────────────────────
    def image_path(self, index: int) -> Path:
        return self.root / "images" / f"scene_{index:02d}.png"

    def scene_audio_path(self, index: int) -> Path:
        return self.root / "audio" / f"scene_{index:02d}.mp3"

    @property
    def narration_path(self) -> Path:
        return self.root / "narration.wav"

    @property
    def video_path(self) -> Path:
        return self.root / "video.mp4"

    @property
    def srt_path(self) -> Path:
        return self.root / "captions.srt"

    @property
    def metadata_path(self) -> Path:
        return self.root / "youtube.txt"

    # ── Convenience ──────────────────────────────────────────────────────
    @property
    def scenes(self) -> list[dict]:
        return self.state["scenes"]

    @property
    def blueprint(self) -> dict:
        return self.state["blueprint"]

    def set_scenes(self, scenes: list[dict]) -> None:
        self.state["scenes"] = scenes
        self.save()

    def set_blueprint(self, blueprint: dict) -> None:
        self.state["blueprint"] = blueprint
        self.save()

    def is_cached(self, path: Path, min_bytes: int = 2048) -> bool:
        """A cached asset counts only if it is on disk and not a truncated stub."""
        return path.exists() and path.stat().st_size >= min_bytes

    def redo_motion(self, index: int) -> list[str]:
        """
        Throw away only a shot's animations, keeping the still and its depth.

        Changing how something moves does not require redrawing the picture it
        moves in — and the picture is the expensive part.
        """
        removed = []
        motion_dir = self.root / "motion"
        if motion_dir.exists():
            for path in motion_dir.glob(f"scene_{index:02d}_*"):
                path.unlink()
                removed.append(f"motion/{path.name}")
        return removed

    def redo_shot(self, index: int) -> list[str]:
        """
        Throw away everything derived from one shot's still.

        Deleting just the image is a trap: the depth map and the animation
        twins were computed from the *old* picture, and they are cached by
        shot number, not by content. Leave them and the new still gets the old
        parallax and an eyelid patch from a face that is no longer there.
        """
        removed = []

        for path in (
            self.image_path(index),
            self.root / "depth" / f"scene_{index:02d}.png",
        ):
            if path.exists():
                path.unlink()
                removed.append(path.name)

        motion_dir = self.root / "motion"
        if motion_dir.exists():
            for path in motion_dir.glob(f"scene_{index:02d}_*"):
                path.unlink()
                removed.append(f"motion/{path.name}")

        return removed
