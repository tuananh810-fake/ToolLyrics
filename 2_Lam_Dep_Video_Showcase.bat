@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "tools\showcase_studio.py" %*
) else (
    python "tools\showcase_studio.py" %*
)
if errorlevel 1 pause
