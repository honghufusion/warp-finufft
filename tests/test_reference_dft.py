import numpy as np

from reference_dft import nufft1, nufft2, nufft3


def test_nufft1_dc_mode():
    out = nufft1((1,), np.array([2.0 + 0.0j]), np.array([0.37]), iflag=1)
    assert out.shape == (1,)
    assert np.allclose(out, 2.0)


def test_nufft2_dc_mode():
    out = nufft2(np.array([2.0 + 0.0j]), np.array([0.37]), iflag=-1)
    assert out.shape == (1,)
    assert np.allclose(out, 2.0)


def test_nufft2_modeord_zero_uses_centered_frequencies():
    # modeord=0, n=2 -> k = [-1, 0]; only the k=0 mode contributes.
    out = nufft2(np.array([0.0j, 1.0 + 0.0j]), np.array([0.37]), iflag=-1)
    assert np.allclose(out, 1.0)


def test_nufft3_matches_closed_form():
    c = np.array([3.0 - 1.0j])
    x = np.array([0.2])
    s = np.array([0.4])
    out = nufft3(c, x, s, iflag=-1)
    expected = c * np.exp(-1j * s * x)
    assert np.allclose(out, expected)
