#!/usr/bin/env python3
"""Fail a release when private files or credential-shaped values are tracked."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED = {
    ".env.example",
    "Install.bat",
    "Install.command",
    "Start.bat",
    "Start.command",
    "install.sh",
    "installation.txt",
    "installer.py",
    "start.sh",
}

PRIVATE_NAMES = {
    ".env",
    ".env.local",
    ".env.backup",
    "credentials.json",
    "service-account.json",
}

PRIVATE_PREFIXES = (
    ".claude/",
    ".codex/",
    ".venv/",
    "output/",
    "secrets/",
)

PRIVATE_SUFFIXES = (
    ".avi",
    ".key",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".onnx",
    ".p12",
    ".pem",
    ".pfx",
    ".pth",
    ".safetensors",
    ".wav",
    ".webm",
)

SECRET_PATTERNS = {
    "Google API key": re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
    "GitHub token": re.compile(rb"gh[pousr]_[0-9A-Za-z]{20,}"),
    "OpenAI-style key": re.compile(rb"sk-[0-9A-Za-z_-]{20,}"),
    "AWS access key": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "private key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "personal macOS path": re.compile(rb"/Users/(?!example(?:/|$))[0-9A-Za-z._-]+/"),
    "personal Windows path": re.compile(
        rb"[A-Za-z]:\\Users\\(?!example(?:\\|$))[0-9A-Za-z._ -]+\\"
    ),
    "configured provider key": re.compile(
        rb"^(?!\s*#)\s*(?:GEMINI|ELEVENLABS|PEXELS|PIXABAY)_API_KEY\s*=\s*"
        rb"(?!your_|example|placeholder)[^\s#'\"]{12,}\s*(?:#.*)?$",
        re.IGNORECASE | re.MULTILINE,
    ),
}


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    )
    return [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]


def main() -> int:
    tracked = tracked_files()
    tracked_set = set(tracked)
    errors: list[str] = []

    missing = sorted(REQUIRED - tracked_set)
    if missing:
        errors.append("required release files are not tracked: " + ", ".join(missing))

    for name in tracked:
        lowered = name.lower()
        if (
            name in PRIVATE_NAMES
            or lowered.startswith(PRIVATE_PREFIXES)
            or lowered.endswith(PRIVATE_SUFFIXES)
        ):
            errors.append(f"private or generated file is tracked: {name}")
            continue

        path = ROOT / name
        if not path.is_file() or path.stat().st_size > 5_000_000:
            continue
        data = path.read_bytes()
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(data):
                errors.append(f"{label} pattern found in tracked file: {name}")

    if errors:
        print("RELEASE CHECK FAILED")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(f"RELEASE CHECK PASSED — {len(tracked)} tracked files, no secret patterns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
