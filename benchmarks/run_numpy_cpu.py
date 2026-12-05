#!/usr/bin/env python3
"""NumPy CPU runner (also the direct-DFT oracle)."""

from benchlib.providers import NumpyProvider
from benchlib.runner import run_provider

if __name__ == "__main__":
    # Keep the direct-DFT runner usable for small/medium cases by default.
    raise SystemExit(run_provider(NumpyProvider(), default_max_ops=20_000_000))
