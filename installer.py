#!/usr/bin/env python3
"""One-command installer for the local AI video application."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DEFAULT_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"


def run(*command: str, dry_run: bool = False) -> None:
    print("  >", " ".join(command))
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def supported_python() -> bool:
    return (3, 10) <= sys.version_info[:2] < (3, 14)


def has_nvidia_gpu() -> bool:
    """Return true when an NVIDIA driver exposes a local GPU."""
    command = shutil.which("nvidia-smi")
    if not command:
        return False
    result = subprocess.run(
        [command, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def describe_acceleration() -> str:
    """Read the acceleration backend from the newly installed environment."""
    code = (
        "import torch; "
        "print('CUDA / NVIDIA GPU' if torch.cuda.is_available() else "
        "'Metal / Apple GPU' if getattr(torch.backends, 'mps', None) "
        "and torch.backends.mps.is_available() else 'CPU')"
    )
    result = subprocess.run(
        [str(PYTHON), "-c", code], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "CPU"


def main() -> int:
    parser = argparse.ArgumentParser(description="Install AI Video Agent locally.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what the installer would do without changing anything.",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Do not install an NVIDIA CUDA PyTorch wheel even if a GPU is detected.",
    )
    parser.add_argument(
        "--cuda-index-url",
        default=os.getenv("PYTORCH_CUDA_INDEX_URL", DEFAULT_CUDA_INDEX),
        help="Official PyTorch CUDA wheel index used on NVIDIA systems.",
    )
    args = parser.parse_args()

    print("\nAI Video Agent — guided installer")
    print("=" * 40)
    print(f"Project: {ROOT}")
    print(f"Python:  {sys.version.split()[0]}")

    if not supported_python():
        print("\nPython 3.10 through 3.13 is required; Python 3.12 is recommended.")
        print("Newer Python releases may not yet have PyTorch/Whisper wheels.")
        print("Download Python 3.12 from https://www.python.org/downloads/ and retry.")
        return 2
    if sys.version_info >= (3, 13):
        print("\nNote: Python 3.12 has the broadest PyTorch compatibility. If a")
        print("dependency has no wheel for this Python version, install 3.12 and retry.")

    for required in (ROOT / "requirements.txt", ROOT / ".env.example", ROOT / "app.py"):
        if not required.exists():
            print(f"\nRequired project file is missing: {required.name}")
            print("Extract the complete GitHub ZIP before running the installer.")
            return 3

    nvidia = has_nvidia_gpu() and not args.no_cuda

    if not VENV.exists():
        print("\n1/5 Creating an isolated Python environment…")
        run(sys.executable, "-m", "venv", str(VENV), dry_run=args.dry_run)
    else:
        print("\n1/5 Python environment already exists — keeping it.")

    print("\n2/5 Updating the package installer…")
    run(str(PYTHON), "-m", "pip", "install", "--upgrade", "pip", dry_run=args.dry_run)

    if nvidia:
        print("\n3/5 NVIDIA GPU detected — installing the official CUDA PyTorch wheel…")
        run(
            str(PYTHON), "-m", "pip", "install", "--upgrade", "torch",
            "--index-url", args.cuda_index_url, dry_run=args.dry_run,
        )
    else:
        reason = "disabled by --no-cuda" if args.no_cuda else "no NVIDIA GPU detected"
        print(f"\n3/5 CUDA wheel skipped ({reason}).")

    print("\n4/5 Installing the application and its local AI tools…")
    run(str(PYTHON), "-m", "pip", "install", "-r", "requirements.txt", dry_run=args.dry_run)

    env_file = ROOT / ".env"
    example = ROOT / ".env.example"
    if env_file.exists():
        print("\n5/5 .env already exists — preserving your settings and private keys.")
    else:
        print("\n5/5 Creating the private settings file from safe defaults…")
        if not args.dry_run:
            shutil.copyfile(example, env_file)

    print("\nInstallation complete.")
    if args.dry_run:
        print("This was a dry run; no files or packages were changed.")
    else:
        acceleration = describe_acceleration()
        print(f"Local AI acceleration: {acceleration}")
        if nvidia and acceleration != "CUDA / NVIDIA GPU":
            print("WARNING: NVIDIA was detected, but PyTorch cannot use CUDA.")
            print("Update the NVIDIA driver, then use the official selector at:")
            print("https://pytorch.org/get-started/locally/")
        print("Open Start.command on macOS, Start.bat on Windows, or run ./start.sh on Linux.")
        print("Add an ElevenLabs API key in Settings for natural narration.")
        print("Gemini is optional for the ChatGPT/Codex workflow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
