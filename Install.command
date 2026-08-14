#!/bin/zsh
cd "${0:A:h}" || exit 1
python_cmd=""
for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    python_cmd="$candidate"
    break
  fi
done
if [[ -z "$python_cmd" ]]; then
  echo "Python is not installed. Install Python 3.12 from python.org first."
  read -r
  exit 2
fi
"$python_cmd" installer.py
status=$?
echo
if (( status == 0 )); then
  echo "Installation finished. Double-click Start.command to open the app."
else
  echo "Installation stopped with error code $status. See installation.txt for help."
fi
echo "Press Return to close this window."
read -r
exit $status
