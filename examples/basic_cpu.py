"""Minimal CPU type-2 example: FINUFFT CPU or direct-DFT fallback."""

import numpy as np
import warp as wp
import warp_finufft as wf


def main():
    rng = np.random.default_rng(0)
    coeff = rng.normal(size=(12, 9)) + 1j * rng.normal(size=(12, 9))
    x = rng.uniform(0, 2 * np.pi, size=200)
    y = rng.uniform(0, 2 * np.pi, size=200)

    source = wp.array(
        np.stack((coeff.real, coeff.imag), axis=-1),
        dtype=wp.vec2d,
        device="cpu",
    )
    px = wp.array(x, dtype=wp.float64, device="cpu")
    py = wp.array(y, dtype=wp.float64, device="cpu")
    out = wf.nufft2(source, px, py, eps=1e-9)
    print(f"backend: {wf.backend_info()}")
    print(f"cpu native: {wf.backend_info().get('cpu', False)}")
    print(f"output shape: {out.shape}, dtype: {out.dtype}")


if __name__ == "__main__":
    main()
