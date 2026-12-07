#!/usr/bin/env bash
# Build the standard Python source distribution.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! python -c "import build" >/dev/null 2>&1; then
    echo "error: the Python 'build' package is required." >&2
    echo "Install it with: python -m pip install build" >&2
    exit 1
fi

python -m build --sdist

if python -c "import twine" >/dev/null 2>&1; then
    python -m twine check dist/*.tar.gz
fi
