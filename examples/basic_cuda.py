"""Minimal CUDA type-2 example."""

import numpy as np
import warp as wp
import warp_finufft as wf


def main():
    if not wf.backend_info().get("cuda"):
        raise SystemExit("This example needs a CUDA build of warp-finufft")

    rng = np.random.default_rng(0)
    coeff = rng.normal(size=(16, 12)) + 1j * rng.normal(size=(16, 12))
    x = rng.uniform(0, 2 * np.pi, size=500)
    y = rng.uniform(0, 2 * np.pi, size=500)

    source = wp.array(
        np.stack((coeff.real, coeff.imag), axis=-1),
        dtype=wp.vec2d,
        device="cuda:0",
    )
    px = wp.array(x, dtype=wp.float64, device="cuda:0")
    py = wp.array(y, dtype=wp.float64, device="cuda:0")
    out = wf.nufft2(source, px, py, eps=1e-9)
    print(f"backend: {wf.backend_info()}")
    print(f"output shape: {out.shape}, dtype: {out.dtype}")


if __name__ == "__main__":
    main()
