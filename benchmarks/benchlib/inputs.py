"""Deterministic benchmark inputs shared by all providers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cases import Case


@dataclass(frozen=True)
class Inputs:
    source: np.ndarray
    points: tuple[np.ndarray, ...]
    targets: tuple[np.ndarray, ...]


def make_inputs(case: Case, seed: int = 123) -> Inputs:
    rng = np.random.default_rng(seed)
    lead = (case.ntrans,) if case.ntrans > 1 else ()
    if case.nufft_type in (1, 3):
        source = (rng.normal(size=lead + (case.n_points,))
                  + 1j * rng.normal(size=lead + (case.n_points,)))
        points = tuple(rng.uniform(0.0, 2.0 * np.pi, size=case.n_points)
                       for _ in range(case.dim))
        targets = ()
        if case.nufft_type == 3:
            targets = tuple(rng.uniform(-np.pi, np.pi, size=case.n_target)
                            for _ in range(case.dim))
        return Inputs(source.astype(case.complex_dtype), points, targets)
    source = (rng.normal(size=lead + case.n_modes)
              + 1j * rng.normal(size=lead + case.n_modes))
    points = tuple(rng.uniform(0.0, 2.0 * np.pi, size=case.n_points)
                   for _ in range(case.dim))
    return Inputs(source.astype(case.complex_dtype), points, ())


def interleaved(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.stack((values.real, values.imag), axis=-1))


def from_interleaved(raw: np.ndarray) -> np.ndarray:
    return raw[..., 0] + 1j * raw[..., 1]
