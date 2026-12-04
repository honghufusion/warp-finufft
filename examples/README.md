# Examples

All examples use only the public API.  Run them from the repository root
with the package import path (or after installing the package):

```bash
PYTHONPATH=src python examples/basic_cuda.py
PYTHONPATH=src python examples/basic_cpu.py
```

`basic_cuda.py` requires a CUDA build and `cuda:0`.  `basic_cpu.py` uses the
CPU FINUFFT backend if present, otherwise the exact direct-DFT fallback.
`surface_nufft2.py` shows a self-contained 2-D surface Fourier example with a
caller-provided frequency scale on the first axis.
