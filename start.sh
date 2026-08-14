#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  ./install.sh
fi
exec .venv/bin/python app.py
