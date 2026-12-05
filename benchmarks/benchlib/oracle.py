"""Direct-DFT oracle used for correctness checks."""

from __future__ import annotations

from warp_finufft import _reference

from .cases import Case
from .inputs import Inputs


def call_reference(case: Case, inputs: Inputs):
    if case.nufft_type == 1:
        return _reference.nufft1(case.n_modes, inputs.source, *inputs.points,
                                 iflag=1)
    if case.nufft_type == 2:
        return _reference.nufft2(inputs.source, *inputs.points, iflag=-1)
    return _reference.nufft3(inputs.source, *inputs.points, *inputs.targets,
                             iflag=-1)


def relative_error(got, ref) -> float:
    import numpy as np
    got = np.asarray(got)
    ref = np.asarray(ref)
    return float(np.max(np.abs(got - ref)) / max(1.0, float(np.max(np.abs(ref)))))
