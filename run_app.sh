#!/usr/bin/env bash
cd "$(dirname "$0")"

echo "Starting ChromaLux Web UI Server..."
if [ -f ".venv/bin/python" ]; then
    .venv/bin/python -m webapp.app
else
    python3 -m webapp.app
fi
