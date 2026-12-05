#!/usr/bin/env python3
"""warp-finufft CUDA runner (default device 5 on this host)."""

import argparse
from benchlib.providers import WarpProvider
from benchlib.runner import run_provider


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", type=int, default=5,
                        help="CUDA device ordinal (default: 5)")
    known, _ = parser.parse_known_args()
    return run_provider(WarpProvider("gpu", device=known.device), default_max_ops=0)


if __name__ == "__main__":
    raise SystemExit(main())
