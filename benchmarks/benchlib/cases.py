"""Provider-independent benchmark cases and suites.

Case ids follow ``<suite>_t<type>_<dim>d_<size>``. The trailing size marker is
total modes (K), not the number of points (Q); for example ``cmp_t2_2d_65k``
is the compare suite, type 2, 2D, with K=65536. Some cases use K=Q=65536, so
always read the explicit ``k`` and ``n_points`` fields instead of inferring Q
from the id.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Case:
    case_id: str
    suite: str
    nufft_type: int
    dim: int
    dtype: str
    n_modes: tuple[int, ...] = ()
    n_target: int = 0
    n_points: int = 0
    ntrans: int = 1
    eps: float = 1e-6
    points: str = "shared"

    @property
    def k(self) -> int:
        if self.nufft_type == 3:
            return int(self.n_target)
        return int(prod(self.n_modes))

    @property
    def pair_ops(self) -> int:
        return self.k * self.n_points * self.ntrans

    @property
    def complex_dtype(self) -> str:
        return "complex64" if self.dtype == "single" else "complex128"

    @property
    def point_dtype(self) -> str:
        return "float32" if self.dtype == "single" else "float64"


def _c(case_id, suite, nufft_type, dim, dtype, n_modes=(), n_target=0,
       n_points=0, ntrans=1, eps=1e-6):
    if dtype == "single" and eps < 1e-3:
        # FINUFFT CPU can reject single-precision tolerances below this range.
        eps = 1e-3
    return Case(case_id, suite, nufft_type, dim, dtype, tuple(n_modes),
                n_target, n_points, ntrans, eps)


def _t2(case_id, suite, dim, dtype, n_modes, n_points, ntrans=1, eps=1e-6):
    return _c(case_id, suite, 2, dim, dtype, n_modes=n_modes,
              n_points=n_points, ntrans=ntrans, eps=eps)


def _t1(case_id, suite, dim, dtype, n_modes, n_points, ntrans=1, eps=1e-6):
    return _c(case_id, suite, 1, dim, dtype, n_modes=n_modes,
              n_points=n_points, ntrans=ntrans, eps=eps)


def _t3(case_id, suite, dim, dtype, n_target, n_points, ntrans=1, eps=1e-6):
    return _c(case_id, suite, 3, dim, dtype, n_target=n_target,
              n_points=n_points, ntrans=ntrans, eps=eps)


SMOKE = [
    _t2("smoke_t2_2d_double", "smoke", 2, "double", (32, 32), 4096),
    _t2("smoke_t2_2d_single", "smoke", 2, "single", (32, 32), 4096),
    _t2("smoke_t2_2d_double_b4", "smoke", 2, "double", (32, 32), 4096,
        ntrans=4),
    _t1("smoke_t1_2d_double", "smoke", 2, "double", (32, 32), 4096),
    _t3("smoke_t3_2d_double", "smoke", 2, "double", 4096, 4096),
]

CORRECT = []
for _t in (1, 2, 3):
    for _d in (1, 2, 3):
        for _dt in ("double", "single"):
            if _t == 3:
                CORRECT.append(_t3(f"correct_t3_{_d}d_{_dt}", "correct", _d,
                                   _dt, 512, 512))
            elif _t == 1:
                CORRECT.append(_t1(f"correct_t1_{_d}d_{_dt}", "correct", _d,
                                   _dt, (16,) * _d, 512))
            else:
                CORRECT.append(_t2(f"correct_t2_{_d}d_{_dt}", "correct", _d,
                                   _dt, (16,) * _d, 512))

CORE = [
    _t2("core_t2_1d_double_16k", "core", 1, "double", (16384,), 16384),
    _t2("core_t2_1d_single_16k", "core", 1, "single", (16384,), 16384),
    _t2("core_t2_1d_double_1m", "core", 1, "double", (1048576,), 65536),
    _t2("core_t2_2d_double_16k", "core", 2, "double", (128, 128), 16384),
    _t2("core_t2_2d_single_16k", "core", 2, "single", (128, 128), 16384),
    _t2("core_t2_2d_double_65k", "core", 2, "double", (256, 256), 65536),
    _t2("core_t2_2d_double_65k_b4", "core", 2, "double", (256, 256), 65536,
        ntrans=4),
    _t2("core_t2_3d_double_32k", "core", 3, "double", (32, 32, 32), 32768),
    _t2("core_t2_3d_single_32k", "core", 3, "single", (32, 32, 32), 32768),
    _t2("core_t2_3d_double_262k", "core", 3, "double", (64, 64, 64), 65536),
    _t1("core_t1_1d_double_16k", "core", 1, "double", (16384,), 16384),
    _t1("core_t1_1d_single_16k", "core", 1, "single", (16384,), 16384),
    _t1("core_t1_2d_double_16k", "core", 2, "double", (128, 128), 16384),
    _t1("core_t1_2d_single_16k", "core", 2, "single", (128, 128), 16384),
    _t1("core_t1_3d_double_32k", "core", 3, "double", (32, 32, 32), 32768),
    _t1("core_t1_3d_single_32k", "core", 3, "single", (32, 32, 32), 32768),
    _t3("core_t3_1d_double_16k", "core", 1, "double", 16384, 16384),
    _t3("core_t3_1d_single_16k", "core", 1, "single", 16384, 16384),
    _t3("core_t3_2d_double_16k", "core", 2, "double", 16384, 16384),
    _t3("core_t3_2d_single_16k", "core", 2, "single", 16384, 16384),
    _t3("core_t3_3d_double_32k", "core", 3, "double", 32768, 32768),
    _t3("core_t3_3d_single_32k", "core", 3, "single", 32768, 32768),
    _t2("core_t2_2d_eps_1e-3", "core", 2, "double", (256, 256), 65536,
        eps=1e-3),
    _t2("core_t2_2d_eps_1e-6", "core", 2, "double", (256, 256), 65536,
        eps=1e-6),
    _t2("core_t2_2d_eps_1e-9", "core", 2, "double", (256, 256), 65536,
        eps=1e-9),
    _t2("core_t2_2d_eps_1e-12", "core", 2, "double", (256, 256), 65536,
        eps=1e-12),
]

SCALING = [
    _t2("scale_k_256", "scaling", 2, "double", (16, 16), 65536),
    _t2("scale_k_4096", "scaling", 2, "double", (64, 64), 65536),
    _t2("scale_k_16384", "scaling", 2, "double", (128, 128), 65536),
    _t2("scale_k_65536", "scaling", 2, "double", (256, 256), 65536),
    _t2("scale_k_262144", "scaling", 2, "double", (512, 512), 65536),
    _t2("scale_k_1048576", "scaling", 2, "double", (1024, 1024), 65536),
    _t2("scale_q_1024", "scaling", 2, "double", (256, 256), 1024),
    _t2("scale_q_4096", "scaling", 2, "double", (256, 256), 4096),
    _t2("scale_q_16384", "scaling", 2, "double", (256, 256), 16384),
    _t2("scale_q_65536", "scaling", 2, "double", (256, 256), 65536),
    _t2("scale_q_262144", "scaling", 2, "double", (256, 256), 262144),
    _t2("scale_q_1048576", "scaling", 2, "double", (256, 256), 1048576),
    _t2("scale_b_1", "scaling", 2, "double", (128, 128), 16384, ntrans=1),
    _t2("scale_b_2", "scaling", 2, "double", (128, 128), 16384, ntrans=2),
    _t2("scale_b_4", "scaling", 2, "double", (128, 128), 16384, ntrans=4),
    _t2("scale_b_8", "scaling", 2, "double", (128, 128), 16384, ntrans=8),
    _t2("scale_b_16", "scaling", 2, "double", (128, 128), 16384, ntrans=16),
    _t2("scale_b_32", "scaling", 2, "double", (128, 128), 16384, ntrans=32),
    _t2("scale_b_64", "scaling", 2, "double", (128, 128), 16384, ntrans=64),
]

STRESS = [
    _t2("stress_t2_1d_16m", "stress", 1, "double", (16777216,), 1_000_000),
    _t2("stress_t2_2d_1m", "stress", 2, "double", (1024, 1024), 1_000_000),
    _t2("stress_t2_2d_1m_single", "stress", 2, "single", (1024, 1024),
        1_000_000, eps=1e-4),
    _t2("stress_t2_2d_4m", "stress", 2, "double", (2048, 2048), 1_000_000),
    _t2("stress_t2_3d_2m", "stress", 3, "double", (128, 128, 128), 1_000_000),
    _t2("stress_t2_3d_16m", "stress", 3, "double", (256, 256, 256), 100_000),
    _t2("stress_t2_2d_16m", "stress", 2, "double", (4096, 4096), 100_000),
    _t2("stress_t2_2d_1m_b64", "stress", 2, "double", (1024, 1024),
        1_000_000, ntrans=64),
]

COMPARE = [
    _t2("cmp_t2_2d_1k", "compare", 2, "double", (32, 32), 1024),
    _t2("cmp_t2_2d_4k", "compare", 2, "double", (64, 64), 4096),
    _t2("cmp_t2_2d_16k", "compare", 2, "double", (128, 128), 16384),
    _t2("cmp_t2_2d_65k", "compare", 2, "double", (256, 256), 65536),
    _t2("cmp_t2_3d_32k", "compare", 3, "double", (32, 32, 32), 32768),
    _t2("cmp_t2_1d_16k", "compare", 1, "double", (16384,), 16384),
    _t1("cmp_t1_2d_4k", "compare", 2, "double", (64, 64), 4096),
    _t3("cmp_t3_2d_4k", "compare", 2, "double", 4096, 4096),
]

SUITES = {
    "smoke": SMOKE,
    "correct": CORRECT,
    "core": CORE,
    "scaling": SCALING,
    "stress": STRESS,
    "compare": COMPARE,
    "all": SMOKE + CORRECT + CORE + SCALING + STRESS + COMPARE,
}


def select_cases(suite: str, case_ids: list[str] | None = None) -> list[Case]:
    if case_ids:
        by_id = {case.case_id: case for case in SUITES["all"]}
        missing = [cid for cid in case_ids if cid not in by_id]
        if missing:
            raise SystemExit(f"unknown case(s): {', '.join(missing)}")
        return [by_id[cid] for cid in case_ids]
    if suite not in SUITES:
        raise SystemExit(f"unknown suite: {suite}")
    return list(SUITES[suite])
