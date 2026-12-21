"""Empirical zeta / xi (allesfast/star/broadening.py): literature values inside each
calibration, continuity everywhere, zeta monotonic in Teff for dwarfs."""
import numpy as np
import pytest

from allesfast.star.broadening import estimate_vmac, estimate_vmic


def test_zeta_reference_points():
    assert estimate_vmac(5777, 4.44) == pytest.approx(3.21, abs=1e-9)                # Doyle, Sun
    d5200 = 3.21 + 2.33e-3*(5200 - 5777) + 2e-6*(5200 - 5777)**2
    assert estimate_vmac(4500, 4.44) == pytest.approx(d5200 + (4500 - 5200) / 650)  # VF05 slope
    assert estimate_vmac(4500, 2.5) == pytest.approx(-0.80*2.5 + 7.33)              # Carney Eq. 5
    assert estimate_vmac(3500, 4.8) == 0.0


def test_xi_reference_points():
    assert estimate_vmic(5700, 4.4) == pytest.approx(1.01, abs=1e-9)                 # Bruntt (core)
    t, g = 4500.0, 4.6
    assert estimate_vmic(t, g) == pytest.approx(9.185 - 3.161e-3*t + 3.436e-7*t**2 - 0.316*g)  # Adibekyan
    assert estimate_vmic(4800, 2.5) == pytest.approx(2.478 - 0.325*2.5)              # Holtzman


@pytest.mark.parametrize("f", [estimate_vmac, estimate_vmic])
def test_continuous(f):
    T = np.arange(3500, 7001, 5.0)
    G = np.arange(2.0, 5.001, 0.005)
    for g in (2.5, 3.4, 3.6, 3.9, 4.0, 4.44, 4.7):
        assert np.max(np.abs(np.diff([f(t, g) for t in T]))) < 0.05
    for t in (4000, 4900, 5500, 6200, 6600):
        assert np.max(np.abs(np.diff([f(t, g) for g in G]))) < 0.05


def test_zeta_monotonic_in_teff_for_dwarfs():
    T = np.arange(3500, 7001, 1.0)
    for g in (4.0, 4.44, 4.7):
        assert np.all(np.diff([estimate_vmac(t, g) for t in T]) >= -1e-9)
