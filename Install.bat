@echo off
cd /d "%~dp0"
set "PY_CMD="
for %%V in (3.12 3.13 3.11 3.10) do (
  if not defined PY_CMD (
    py -%%V -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=py -%%V"
  )
)
if not defined PY_CMD (
  python -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,14)" >nul 2>nul
  if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
  echo Python 3.10-3.13 is required. Python 3.12 is recommended.
  echo Download it from https://www.python.org/downloads/
  pause
  exit /b 2
)
%PY_CMD% installer.py
if errorlevel 1 (
  echo.
  echo Installation failed. See installation.txt for help.
  pause
  exit /b 1
)
echo.
echo Installation finished. Double-click Start.bat to open the app.
pause
