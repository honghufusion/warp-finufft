"""Phase 6 acceptance tests: hardening and lifecycle edge cases."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")

import warp_finufft as wf  # noqa: E402
from warp_finufft import _backend, _reference  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _cuda():
    return bool(wf.backend_info().get("cuda"))


def _ca(values, device="cuda:0"):
    interleaved = np.ascontiguousarray(
        np.stack((np.asarray(values).real, np.asarray(values).imag), axis=-1)
    )
    return wp.array(interleaved, dtype=wp.vec2d, device=device)


def _ra(values, device="cuda:0"):
    return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.float64,
                    device=device)


def _cn(array):
    raw = array.numpy()
    return raw[..., 0] + 1j * raw[..., 1]


def test_repeated_setpts_reuse_plan():
    if not _cuda():
        pytest.skip("CUDA backend not built")
    rng = np.random.default_rng(1)
    source = rng.normal(size=(6, 5)) + 1j * rng.normal(size=(6, 5))
    src = _ca(source)
    before = len(_backend._PLANS)
    for _ in range(20):
        points = [rng.uniform(0, 2 * np.pi, size=13) for _ in range(2)]
        got = wf.nufft2(src, *[_ra(p) for p in points], eps=1e-9)
        expected = _reference.nufft2(source, *points, iflag=-1)
        assert np.allclose(_cn(got), expected, rtol=1e-7, atol=1e-8)
    assert len(_backend._PLANS) == before + 1


def test_large_3d_double():
    if not _cuda():
        pytest.skip("CUDA backend not built")
    rng = np.random.default_rng(2)
    modes = (16, 16, 16)
    source = rng.normal(size=modes) + 1j * rng.normal(size=modes)
    points = [rng.uniform(0, 2 * np.pi, size=2048) for _ in range(3)]
    got = wf.nufft2(
        _ca(source), *[_ra(p) for p in points], eps=1e-8
    )
    expected = _reference.nufft2(source, *points, iflag=-1)
    assert np.allclose(_cn(got), expected, rtol=1e-6, atol=1e-6)


def test_extreme_eps_and_negative_iflag():
    if not _cuda():
        pytest.skip("CUDA backend not built")
    rng = np.random.default_rng(3)
    source = rng.normal(size=10) + 1j * rng.normal(size=10)
    points = rng.uniform(0, 2 * np.pi, size=17)
    src = _ca(source)
    x = _ra(points)
    # FINUFFT clamps an unreasonably small eps to machine precision and emits
    # a warning code; the wrapper accepts the warning.
    got = wf.nufft2(src, x, iflag=-1, eps=1e-20)
    expected = _reference.nufft2(source, points, iflag=-1)
    assert np.allclose(_cn(got), expected, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        wf.nufft2(src, x, iflag=0)


def test_nonfinite_points_propagate_nan():
    if not _cuda():
        pytest.skip("CUDA backend not built")
    source = np.ones(8, dtype=np.complex128)
    points = np.linspace(0, 2 * np.pi, 12)
    points[3] = np.nan
    out = wf.nufft2(_ca(source), _ra(points), eps=1e-9)
    assert np.isnan(_cn(out)).any()


def test_plan_cache_is_bounded_and_clearable():
    cache = {i: i for i in range(_backend._MAX_PLANS)}
    _backend._store_plan(cache, 999, 999)
    assert len(cache) == _backend._MAX_PLANS
    assert 0 not in cache
    assert 999 in cache
    wf.clear_plan_cache()
    assert not _backend._PLANS
    assert not _backend._CPU_PLANS


def test_error_path_does_not_cache(monkeypatch):
    if not _cuda():
        pytest.skip("CUDA backend not built")
    source = np.ones(6, dtype=np.complex128)
    points = np.linspace(0, 2 * np.pi, 9)
    before = len(_backend._PLANS)

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic makeplan failure")

    monkeypatch.setattr(_backend._native, "Plan", fail)
    with pytest.raises(RuntimeError, match="synthetic"):
        wf.nufft2(_ca(source), _ra(points), eps=1.234e-7)
    assert len(_backend._PLANS) == before


def test_fork_guard_rejects_inherited_plan_cache(monkeypatch):
    if not _cuda():
        pytest.skip("CUDA backend not built")
    source = np.ones(6, dtype=np.complex128)
    points = np.linspace(0, 2 * np.pi, 9)
    wf.nufft2(_ca(source), _ra(points), eps=1e-9)
    monkeypatch.setattr(os, "getpid", lambda: 999999)
    with pytest.raises(RuntimeError, match="fork"):
        wf.nufft2(_ca(source), _ra(points), eps=1e-9)


def test_compatibility_version():
    info = wf.backend_info()
    if info.get("cuda"):
        assert info["cufinufft_version"].startswith("2.6.")
    if info.get("cpu"):
        assert info["finufft_version"].startswith("2.6.")


def test_cpu_multiprocess_import_and_call():
    if not wf.backend_info().get("cpu"):
        pytest.skip("CPU FINUFFT backend not built")
    script = f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
import numpy as np
import warp as wp
import warp_finufft as wf
s = np.ones(6) + 0j
x = np.linspace(0, 2 * np.pi, 9)
src = wp.array(np.stack((s.real, s.imag), axis=-1), dtype=wp.vec2d, device="cpu")
pt = wp.array(x, dtype=wp.float64, device="cpu")
out = wf.nufft2(src, pt, eps=1e-8)
assert out.shape == (9,)
print("OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
