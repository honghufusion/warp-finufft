"""Evaluate a warpdesc-style surface Fourier series with warp_finufft.

warpdesc's ``Bounce2D`` stores ``|B|``/``B^zeta`` as 2-D Fourier coefficients
and evaluates them along field lines.  This example shows the equivalent
``nufft2`` call for an already-prepared coefficient array:

    coeff[..., n_zeta, n_theta]

The point arrays are the physical ``zeta`` and ``theta`` coordinates.  The
coefficient array is assumed to be in this package's CMCL mode order; convert
a raw warpdesc ``rfft`` layout first.  This module does not import warpdesc; it
documents the adapter shape.
"""

import numpy as np
import warp as wp
import warp_finufft as wf


def evaluate_surface(coeff, zeta, theta, nfp=1, device="cuda:0"):
    """Evaluate ``sum coeff[nz, nt] exp(i(nz*nfp*zeta + nt*theta))``."""
    coeff = np.asarray(coeff, dtype=np.complex128)
    source = wp.array(
        np.ascontiguousarray(np.stack((coeff.real, coeff.imag), axis=-1)),
        dtype=wp.vec2d,
        device=device,
    )
    pz = wp.array(np.asarray(zeta, dtype=np.float64), dtype=wp.float64,
                  device=device)
    pt = wp.array(np.asarray(theta, dtype=np.float64), dtype=wp.float64,
                  device=device)
    # warpdesc uses iflag=-1 and its coefficients are one-sided in theta.
    out = wf.nufft2(source, pz, pt, iflag=-1, eps=1e-10)
    raw = out.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def main():
    rng = np.random.default_rng(0)
    nz, nt, n = 5, 7, 32
    coeff = rng.normal(size=(nz, nt)) + 1j * rng.normal(size=(nz, nt))
    zeta = rng.uniform(0, 2 * np.pi, size=n)
    theta = rng.uniform(0, 2 * np.pi, size=n)
    print(evaluate_surface(coeff, zeta, theta).shape)


if __name__ == "__main__":
    main()
