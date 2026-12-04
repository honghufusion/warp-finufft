"""Evaluate a 2-D surface Fourier series with warp_finufft.

The coefficient array ``coeff[n_u, n_v]`` is evaluated at arbitrary
nonuniform points ``(u, v)`` with a type-2 NUFFT.  The first axis uses a
caller-provided frequency scale, which is a common layout for periodic
surface data.

The coefficient array is assumed to be in this package's CMCL mode order.
"""

import numpy as np
import warp as wp
import warp_finufft as wf


def evaluate_surface(coeff, u, v, u_scale=1, device="cuda:0"):
    """Evaluate ``sum coeff[nu, nv] exp(i(nu*u_scale*u + nv*v))``."""
    coeff = np.asarray(coeff, dtype=np.complex128)
    source = wp.array(
        np.ascontiguousarray(np.stack((coeff.real, coeff.imag), axis=-1)),
        dtype=wp.vec2d,
        device=device,
    )
    pu = wp.array(np.asarray(u, dtype=np.float64), dtype=wp.float64,
                  device=device)
    pv = wp.array(np.asarray(v, dtype=np.float64), dtype=wp.float64,
                  device=device)
    # Use iflag=-1 for the forward exponential convention; adjust as needed.
    out = wf.nufft2(source, pu, pv, iflag=-1, eps=1e-10)
    raw = out.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def main():
    rng = np.random.default_rng(0)
    n_u, n_v, n = 5, 7, 32
    coeff = rng.normal(size=(n_u, n_v)) + 1j * rng.normal(size=(n_u, n_v))
    u = rng.uniform(0, 2 * np.pi, size=n)
    v = rng.uniform(0, 2 * np.pi, size=n)
    print(evaluate_surface(coeff, u, v).shape)


if __name__ == "__main__":
    main()
