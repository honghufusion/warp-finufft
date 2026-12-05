#!/usr/bin/env python3
"""JAX CPU runner. Run this with an environment that has JAX/jax-finufft."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from benchlib.providers import JaxProvider
from benchlib.runner import run_provider

if __name__ == "__main__":
    raise SystemExit(run_provider(JaxProvider("cpu"), default_max_ops=20_000_000))
