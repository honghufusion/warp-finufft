#!/usr/bin/env python3
"""warp-finufft CPU runner."""

from benchlib.providers import WarpProvider
from benchlib.runner import run_provider

if __name__ == "__main__":
    raise SystemExit(run_provider(WarpProvider("cpu", threads=1)))
