"""Shared benchmark harness for warp-finufft Phase 7."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the source checkout importable when running from the repository root.
_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

__all__ = []
