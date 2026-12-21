"""
Empirical micro- (xi) and macroturbulence (zeta) from Teff [K] and log g [cgs], in km/s,
for the Hirano+2011 RM model (zeta = radial-tangential macroturbulence; xi in the
b^2 = 2kT/m + xi^2 convention). No Gaia-ESO relations are used (removed 2026-12-20).

zeta (macroturbulence)
  log g >= 4.0 : Doyle et al. (2014) Eq. 8 inside 5200-6400 K (log g clipped to 4.0-4.6);
                 outside, Doyle at the nearest Teff edge + the Valenti & Fischer (2005)
                 slope (Teff - edge)/650. Cool side = VF05 re-zeroed to Doyle, which
                 Doyle+2014 Sect. 4.1.2 show agrees with Eq. 8 below 5800 K; hot side is
                 an extrapolation.
  log g <  3.5 : Carney et al. (2008) Eq. 5, zeta_RT = -0.80 log g + 7.33 (disk + halo
                 giants with Teff <= 5000 K; hotter giants are an extrapolation).
  3.5 - 4.0    : linear in log g between Carney(3.5) and the dwarf value at log g = 4.0.

xi (microturbulence)
  log g >= 4.2, 5250-6250 K : Bruntt et al. (2010), as in Knudstrup et al. (2024)
                              (Bruntt's own range: log g > 4.0, 5000-6500 K).
  other dwarfs/subgiants    : Adibekyan et al. (2012, A&A 547, A36) Eq. 1, Teff clipped
                              to its 4500-6500 K calibration (log g 3-5).
  log g <= 3.0              : Holtzman et al. (2015, APOGEE DR12) Eq. 1,
                              xi = 2.478 - 0.325 log g (fit to log g < 3.8, [M/H] > -1).
  blends (linear)           : Bruntt <-> Adibekyan over 5000-5250 K, 6250-6500 K and
                              log g 4.0-4.2; Holtzman <-> dwarf relation over log g 3.0-3.8.
                              Every blend lies inside both calibrations, so Bruntt is
                              never extrapolated.
"""

import numpy as np


def _clip(x, lo, hi):
    return min(max(x, lo), hi)


def _ramp(x, x0, x1):
    """0 at x <= x0, 1 at x >= x1, linear in between."""
    return _clip((x - x0) / (x1 - x0), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Macroturbulence (vmac / zeta)
# ---------------------------------------------------------------------------

VF05_SLOPE = 1.0 / 650.0   # km/s per K, Valenti & Fischer (2005): vmac = 3.98 + (Teff-5770)/650


def _vmac_doyle2014(teff, logg):
    """Doyle et al. (2014) Eq. 8, log g clipped to its 4.0-4.6 calibration."""
    t0, g0 = 5777, 4.44
    g = _clip(logg, 4.0, 4.6)
    return 3.21 + 2.33e-3*(teff - t0) + 2e-6*(teff - t0)**2 - 2*(g - g0)


def _vmac_dwarf(teff, logg):
    """Doyle inside 5200-6400 K, VF05 slope from the nearest Doyle edge outside."""
    edge = _clip(teff, 5200.0, 6400.0)
    return _vmac_doyle2014(edge, logg) + VF05_SLOPE * (teff - edge)


def _vmac_carney2008(logg):
    """Carney et al. (2008) Eq. 5, radial-tangential, giants."""
    return -0.80 * logg + 7.33


def estimate_vmac(teff, logg, feh=0.0):
    """Macroturbulence zeta (km/s). feh is accepted for API compatibility and unused."""
    if logg >= 4.0:
        v = _vmac_dwarf(teff, logg)
    elif logg < 3.5:
        v = _vmac_carney2008(logg)
    else:
        w = _ramp(logg, 3.5, 4.0)
        v = (1.0 - w) * _vmac_carney2008(3.5) + w * _vmac_dwarf(teff, 4.0)
    return max(float(v), 0.0)


# ---------------------------------------------------------------------------
# Microturbulence (vmic / xi)
# ---------------------------------------------------------------------------

def _vmic_bruntt2010(teff):
    """Bruntt et al. (2010); valid for log g > 4, 5000 < Teff < 6500 K."""
    t0 = 5700
    return 1.01 + 4.561e-4*(teff - t0) + 2.75e-7*(teff - t0)**2


def _vmic_adibekyan2012(teff, logg):
    """Adibekyan et al. (2012) Eq. 1 (HARPS FGK dwarfs, Teff 4500-6500 K, log g 3-5);
    Teff clipped to that range (the quadratic has its minimum near 4600 K)."""
    t = _clip(teff, 4500.0, 6500.0)
    return 9.185 - 3.161e-3*t + 3.436e-7*t**2 - 0.316*logg


def _vmic_holtzman2015(logg):
    """Holtzman et al. (2015) Eq. 1, APOGEE DR12 (log g < 3.8, [M/H] > -1)."""
    return 2.478 - 0.325 * logg


def _vmic_dwarf(teff, logg):
    """Bruntt inside its box, Adibekyan outside, joined by linear blends."""
    # blends lie where BOTH relations are inside their calibrations (Bruntt never extrapolated)
    w = (_ramp(teff, 5000.0, 5250.0) * (1.0 - _ramp(teff, 6250.0, 6500.0))
         * _ramp(logg, 4.0, 4.2))
    return w * _vmic_bruntt2010(teff) + (1.0 - w) * _vmic_adibekyan2012(teff, logg)


def estimate_vmic(teff, logg, feh=0.0):
    """Microturbulence xi (km/s). feh is accepted for API compatibility and unused."""
    w = _ramp(logg, 3.0, 3.8)
    v = (1.0 - w) * _vmic_holtzman2015(logg) + w * _vmic_dwarf(teff, logg)
    return max(float(v), 0.0)
