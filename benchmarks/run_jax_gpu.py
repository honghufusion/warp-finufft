#!/usr/bin/env python3
"""JAX GPU runner. Run this with the GPU JAX environment."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")

from benchlib.providers import JaxProvider
from benchlib.runner import run_provider

if __name__ == "__main__":
    raise SystemExit(run_provider(JaxProvider("gpu")))
