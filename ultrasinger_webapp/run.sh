#!/usr/bin/env bash
# Start UltraSinger Studio on http://127.0.0.1:8000
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"

# Use the UltraSinger virtualenv (torch/whisperx/demucs live there)
export US_PYTHON="${US_PYTHON:-${VIRTUAL_ENV:-$REPO/.venv}/bin/python}"
if [[ ! -x "$US_PYTHON" ]]; then
    echo "Set US_PYTHON to the Python executable in your UltraSinger environment. See ultrasinger_webapp/README.md." >&2
    exit 1
fi
cd "$HERE"

exec "$US_PYTHON" -m uvicorn app.main:app --host "${US_HOST:-127.0.0.1}" --port "${US_PORT:-8000}" "$@"
