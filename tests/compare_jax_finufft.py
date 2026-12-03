"""Manual parity check against jax-finufft 1.3.1.

Run this in an environment that has jax-finufft installed but does not
necessarily have Warp:

    PYTHONPATH=src python tests/compare_jax_finufft.py

The test suite itself uses the direct-DFT oracle so it can run with Warp only;
this script is the optional upstream cross-check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax_finufft as jf  # noqa: E402

from warp_finufft import _reference  # noqa: E402

jax.config.update("jax_enable_x64", True)


def main() -> int:
    rng = np.random.default_rng(123)
    worst = 0.0
    for ndim in (1, 2, 3):
        modes = tuple((5, 4, 3)[:ndim])
        lead = (3,)
        n_j = 11
        n_k = 7
        source = rng.normal(size=lead + (n_j,)) + 1j * rng.normal(
            size=lead + (n_j,)
        )
        points = [
            rng.uniform(0, 2 * np.pi, size=lead + (n_j,))
            for _ in range(ndim)
        ]
        targets = [
            rng.uniform(-2, 2, size=lead + (n_k,))
            for _ in range(ndim)
        ]

        cases = [
            (
                "type1",
                _reference.nufft1(modes, source, *points, iflag=1),
                np.asarray(
                    jf.nufft1(
                        modes,
                        jnp.asarray(source),
                        *[jnp.asarray(p) for p in points],
                        iflag=1,
                        eps=1e-10,
                    )
                ),
            ),
        ]
        source2 = rng.normal(size=lead + modes) + 1j * rng.normal(
            size=lead + modes
        )
        cases.append(
            (
                "type2",
                _reference.nufft2(source2, *points, iflag=-1),
                np.asarray(
                    jf.nufft2(
                        jnp.asarray(source2),
                        *[jnp.asarray(p) for p in points],
                        iflag=-1,
                        eps=1e-10,
                    )
                ),
            )
        )
        cases.append(
            (
                "type3",
                _reference.nufft3(source, *points, *targets, iflag=-1),
                np.asarray(
                    jf.nufft3(
                        jnp.asarray(source),
                        *[jnp.asarray(p) for p in points],
                        *[jnp.asarray(t) for t in targets],
                        iflag=-1,
                        eps=1e-10,
                    )
                ),
            )
        )
        for name, expected, got in cases:
            error = float(np.max(np.abs(got - expected)))
            worst = max(worst, error)
            print(f"{name} {ndim}D max abs error: {error:.3e}")
    print(f"worst: {worst:.3e}")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
