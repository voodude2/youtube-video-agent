#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    exec "$candidate" installer.py
  fi
done
echo "Python 3.10-3.13 is required; Python 3.12 is recommended." >&2
exit 2
