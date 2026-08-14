#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  echo "The app is not installed yet. Running the installer first…"
  for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      "$candidate" installer.py || exit $?
      break
    fi
  done
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "Installation did not create .venv. Install Python 3.12 and try again."
  read -r
  exit 2
fi
exec .venv/bin/python app.py
