"""estimate_vmac (dwarfs): Doyle2014 in 5200-6400 K, VF05 slope anchored to Doyle outside;
continuous and monotonic in Teff; giants keep GES."""
import numpy as np
import pytest

from allesfast.star.broadening import estimate_vmac, _vmac_ges


def test_reference_points():
    assert estimate_vmac(5777, 4.44, 0.0) == pytest.approx(3.21, abs=1e-9)          # Doyle at the Sun
    d5200 = 3.21 + 2.33e-3*(5200 - 5777) + 2e-6*(5200 - 5777)**2
    assert estimate_vmac(4500, 4.44, 0.0) == pytest.approx(d5200 + (4500 - 5200) / 650)
    # Doyle+2014 Sect. 4.1.2: VF05 re-zeroed to the 3.21 km/s Sun agrees with Doyle below 5800 K
    assert abs(estimate_vmac(4500, 4.44, 0.0) - (3.21 + (4500 - 5770) / 650)) < 0.37  # Doyle rms
    assert estimate_vmac(3500, 4.8, 0.0) == 0.0                                      # clipped at 0


def test_continuous_in_teff_and_logg():
    T = np.arange(3500, 7001, 1.0)
    for g in (4.0, 4.44, 4.7):
        v = np.array([estimate_vmac(t, g, 0.0) for t in T])
        assert np.max(np.abs(np.diff(v))) < 0.02          # no jumps (step 1 K)
        assert np.all(np.diff(v) >= -1e-9)                 # never decreases with Teff
    a, b = estimate_vmac(5800, 4.6, 0.0), estimate_vmac(5800, 4.61, 0.0)
    assert abs(a - b) < 1e-9                              # logg clipped, no switch at 4.6


def test_giants_unchanged():
    assert estimate_vmac(4800, 2.5, 0.0) == pytest.approx(max(_vmac_ges(4800, 2.5, 0.0), 0.0))
