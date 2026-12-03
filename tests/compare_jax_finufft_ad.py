"""Optional JVP parity check against jax-finufft 1.3.1.

Run in an environment with both Warp and JAX:

    PYTHONPATH=<warp-site-packages>:src python tests/compare_jax_finufft_ad.py

The same interpreter must be able to import the compiled warp_finufft
extension.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax_finufft as jf  # noqa: E402
import warp as wp  # noqa: E402

import warp_finufft as wf  # noqa: E402

jax.config.update("jax_enable_x64", True)
wp.init()


def _ca(values):
    interleaved = np.ascontiguousarray(
        np.stack((np.asarray(values).real, np.asarray(values).imag), axis=-1)
    )
    return wp.array(interleaved, dtype=wp.vec2d, device="cuda:0")


def _ra(values):
    return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.float64,
                    device="cuda:0")


def _cn(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def main() -> int:
    rng = np.random.default_rng(77)
    worst = 0.0
    for ndim in (1, 2, 3):
        modes = tuple((4, 3, 5)[:ndim])
        n_j = 7
        n_k = 5
        source = rng.normal(size=n_j) + 1j * rng.normal(size=n_j)
        dsource = rng.normal(size=n_j) + 1j * rng.normal(size=n_j)
        points = [rng.uniform(0, 2 * np.pi, size=n_j) for _ in range(ndim)]
        dpoints = [rng.normal(size=n_j) for _ in range(ndim)]
        targets = [rng.uniform(-2, 2, size=n_k) for _ in range(ndim)]
        dtargets = [rng.normal(size=n_k) for _ in range(ndim)]

        wp_jvp1 = wf.jvp1(
            modes, _ca(source), *[_ra(p) for p in points],
            tangents=(_ca(dsource), *[_ra(p) for p in dpoints]),
            iflag=1, eps=1e-12,
        )
        jax_jvp1 = jax.jvp(
            lambda s, *p: jf.nufft1(modes, s, *p, iflag=1, eps=1e-12),
            (jnp.asarray(source), *[jnp.asarray(p) for p in points]),
            (jnp.asarray(dsource), *[jnp.asarray(p) for p in dpoints]),
        )[1]
        err1 = float(np.max(np.abs(_cn(wp_jvp1) - np.asarray(jax_jvp1))))
        print(f"jvp1 {ndim}D: {err1:.3e}")

        source2 = rng.normal(size=modes) + 1j * rng.normal(size=modes)
        dsource2 = rng.normal(size=modes) + 1j * rng.normal(size=modes)
        wp_jvp2 = wf.jvp2(
            _ca(source2), *[_ra(p) for p in points],
            tangents=(_ca(dsource2), *[_ra(p) for p in dpoints]),
            iflag=-1, eps=1e-12,
        )
        jax_jvp2 = jax.jvp(
            lambda s, *p: jf.nufft2(s, *p, iflag=-1, eps=1e-12),
            (jnp.asarray(source2), *[jnp.asarray(p) for p in points]),
            (jnp.asarray(dsource2), *[jnp.asarray(p) for p in dpoints]),
        )[1]
        err2 = float(np.max(np.abs(_cn(wp_jvp2) - np.asarray(jax_jvp2))))
        print(f"jvp2 {ndim}D: {err2:.3e}")

        wp_jvp3 = wf.jvp3(
            _ca(source), *[_ra(p) for p in points], *[_ra(t) for t in targets],
            tangents=(_ca(dsource), *[_ra(p) for p in dpoints],
                      *[_ra(t) for t in dtargets]),
            iflag=-1, eps=1e-12,
        )
        jax_jvp3 = jax.jvp(
            lambda s, *args: jf.nufft3(s, *args, iflag=-1, eps=1e-12),
            (jnp.asarray(source), *[jnp.asarray(p) for p in points],
             *[jnp.asarray(t) for t in targets]),
            (jnp.asarray(dsource), *[jnp.asarray(p) for p in dpoints],
             *[jnp.asarray(t) for t in dtargets]),
        )[1]
        err3 = float(np.max(np.abs(_cn(wp_jvp3) - np.asarray(jax_jvp3))))
        print(f"jvp3 {ndim}D: {err3:.3e}")
        worst = max(worst, err1, err2, err3)
    print(f"worst: {worst:.3e}")
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
