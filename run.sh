#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Virtual environment not found at $DIR/.venv" >&2
    echo "Create it with:" >&2
    echo "  /opt/homebrew/bin/python3.12 -m venv \"$DIR/.venv\"" >&2
    echo "  \"$DIR/.venv/bin/pip\" install -r \"$DIR/requirements.txt\"" >&2
    exit 1
fi

exec "$PYTHON" "$DIR/main.py" "$@"
