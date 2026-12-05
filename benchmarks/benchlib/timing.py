"""Timing statistics shared by all providers."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any, Callable, Sequence


def p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


def measure(fn: Callable[[], Any], sync: Callable[[], None], warmup: int,
            batches: int, reps: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        samples.append((time.perf_counter() - start) / reps)
    return {
        "median_ms": statistics.median(samples) * 1e3,
        "p95_ms": p95(samples) * 1e3,
        "min_ms": min(samples) * 1e3,
        "max_ms": max(samples) * 1e3,
        "std_ms": statistics.pstdev(samples) * 1e3 if len(samples) > 1 else 0.0,
        "batches": batches,
        "reps": reps,
        "warmup": warmup,
    }
