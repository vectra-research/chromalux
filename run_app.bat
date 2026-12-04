@echo off
title ChromaLux Web UI
cd /d "%~dp0"
echo Starting ChromaLux Web UI Server...

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m webapp.app
) else (
    python -m webapp.app
)
pause
