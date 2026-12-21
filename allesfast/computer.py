#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  5 00:41:29 2018

@author:
Dr. Maximilian N. Günther
European Space Agency (ESA)
European Space Research and Technology Centre (ESTEC)
Keplerlaan 1, 2201 AZ Noordwijk, The Netherlands
Email: maximilian.guenther@esa.int
GitHub: mnguenther
Twitter: m_n_guenther
Web: www.mnguenther.com
"""

from __future__ import print_function, division, absolute_import

#::: plotting settings
import seaborn as sns
sns.set(context='paper', style='ticks', palette='deep', font='sans-serif', font_scale=1.5, color_codes=True)
sns.set_style({"xtick.direction": "in","ytick.direction": "in"})
sns.set_context(rc={'lines.markeredgewidth': 1})

#::: modules
import numpy as np
import os
#import ellc

from scipy.optimize import minimize
from scipy.interpolate import UnivariateSpline
import numpy.polynomial.polynomial as poly
import warnings
# warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning) 
# warnings.filterwarnings('ignore', category=np.RankWarning) 
# warnings.filterwarnings('ignore', category=RuntimeWarning) 

#::: for now, only use the original celerite
try:
    import celerite
    from celerite import terms
    celerite_version = 1
except ImportError:
    warnings.warn("Cannot import package 'celerite', thus GP baseline models will not be supported.")

#TODO: handling two celerite versions
# celerite_version = 0 #global. nice.
# try:
#     import celerite2
#     from celerite2 import terms
#     celerite_version = 2
# except ImportError:
#     warnings.warn("Cannot import package 'celerite2', importing package 'celerite' instead.")
#     try:
#         import celerite
#         from celerite import terms
#         celerite_version = 1
#     except ImportError:
#         warnings.warn("Cannot import package 'celerite2' nor 'celerite', thus GP baseline models will not be supported.")

#allesfast modules
from . import config
# from .limb_darkening import LDC3
from .flares.aflare import aflare1
# from .exoworlds_rdx.lightcurves.lightcurve_tools import calc_phase
from .lightcurves import translate_limb_darkening_from_q_to_u as q_to_u
# from .lightcurves import translate_limb_darkening_from_u_to_q as u_to_q
from .star import StellarInputs, mist_chi2, sed_chi2, torres_constraints
from .star.broadening import estimate_vmic, estimate_vmac




'''
README

for dilution:
    our definition of dilution is D_0 = 1 - F_source / (F_source + F_blend)
    ellc's original definition of third light is light_3 = F_blend / F_source
    therefore we can relate them as light_3 = D_0 / (1 - D_0)
    
    on another note, the TESS SPOC lightcurve parameter CROWDSAP = F_source / (F_source + F_blend) d
    hence D_0 = 1 - CROWDSAP
'''


import numpy as np
from pytransit import QuadraticModel ### Xian-Yu added, 2014-01-14
from pytransit import RoadRunnerModel
from pytransit import EclipseModel

# Per-instrument transit models with data pre-loaded at initialisation.
# set_data() is expensive; calling it once avoids repeating it on every likelihood eval.
_tm_models = {}   # inst -> RoadRunnerModel with set_data already called
_ecl_models = {}  # inst -> EclipseModel (secondary eclipse), set_data already called
_tm_ttv_transit_idx = {}  # inst -> ndarray of global transit indices this inst covers (fit_ttvs mode)

from radvel.kepler import rv_drive
from radvel.orbit import timetrans_to_timeperi
from .rm_models import hirano2011_rm

# Physical constants for computing thermal Gaussian broadening β_thermal.
_kB_SI   = 1.380649e-23          # Boltzmann constant, J/K
_m_Fe_kg = 56 * 1.66054e-27      # Iron atom mass, kg (dominant lines in RV analyses)
_c_kms   = 2.998e5               # Speed of light, km/s (for β_IP from resolution R)

# Instrumental profile Gaussian width β_IP for common RV spectrographs (km/s).
# β_IP = c / (R * 2*sqrt(ln2))  where R is the spectral resolving power.
# Hirano+2011 Eq. 14 writes the Gaussian as exp(-v^2/beta^2): beta is the 1/e HALF-WIDTH
# (= sqrt(2) sigma), the same convention as beta_thermal = sqrt(2kT/m) and xi. So the
# instrumental FWHM c/R is divided by 2 sqrt(ln2) = 1.665, not by 2 sqrt(2 ln2) = 2.355
# (the latter is sigma and understated beta_IP by sqrt(2); fixed 2026-12-20).
# Used to compute the full Gaussian broadening for the Hirano RM model:
#   β = sqrt(β_thermal² + ξ² + β_IP²)   [Hirano+2011 Eq. 20]
_BETA_IP_KMS = {
    'Keck':     3.60,   # R ≈  50000, Keck/HIRES
    'HARPS':    1.57,   # R ≈ 115000
    'HARPS-N':  1.57,   # R ≈ 115000, TNG/HARPS-N
    'FIES':     2.69,   # R ≈  67000, NOT/FIES (high-res mode)
    'CORALIE':  3.60,   # R ≈  50000
    'HDS':      4.00,   # R ≈  45000, Subaru/HDS
    'NEID':     1.64,   # R ≈ 110000, WIYN/NEID
    'KPF':      1.84,   # R ≈  98000, Keck/KPF
    'MAROON-X': 2.12,   # R ≈  85000, Gemini/MAROON-X
    'ESPRESSO': 1.29,   # R ≈ 140000, VLT/ESPRESSO (1-UT mode)
    'CARMENES': 1.90,   # R ≈  94600, CAHA/CARMENES VIS
}
_DEFAULT_BETA_IP_KMS = 3.60  # unlisted instruments: R ~ 50000 (was 2.5 = sigma at R~50000)


###############################################################################
#::: Pre-initialise PyTransit models (call once after BASEMENT is loaded)
###############################################################################
def setup_transit_models(basement=None):
    """
    Create one RoadRunnerModel per photometric instrument and call set_data()
    once with that instrument's fixed time array and supersampling from settings.

    After this, likelihood evaluations only need tm.evaluate() — no more
    repeated set_data() calls inside the hot loop.

    When ``fit_ttvs`` is enabled, each observed transit gets its own PyTransit
    light-curve id so the whole instrument's data can be modelled in a single
    evaluate() call with a vector t0 = [epoch + ttv_transit_1, ...].  This
    eliminates the per-transit RoadRunnerModel instantiation and set_data()
    overhead inside flux_fct_piecewise.

    Parameters
    ----------
    basement : Basement, optional
        Pass the Basement instance directly when calling during __init__
        (before config.BASEMENT is set).  Falls back to config.BASEMENT.
    """
    global _tm_models, _tm_ttv_transit_idx
    if basement is None:
        basement = config.BASEMENT
    _tm_models = {}
    _tm_ttv_transit_idx = {}   # inst -> array of global transit indices present in this inst

    _fit_ttvs = basement.settings.get('fit_ttvs', False)
    _ttv_companions = basement.settings.get('companions_phot', []) if _fit_ttvs else []

    for inst in basement.settings['inst_phot']:
        xx    = basement.data[inst]['time']
        t_exp = basement.settings['t_exp_'+inst]
        n_int = basement.settings['t_exp_n_int_'+inst]

        tm_inst = RoadRunnerModel('quadratic')

        if _ttv_companions:
            # TTV mode: assign each data point to its nearest observed transit.
            # lcids must be contiguous [0..nlc-1] within this instrument — so
            # we map each transit globally covered by this instrument to a
            # local lc index.  At evaluate() time we rebuild t0 in the same
            # order using _tm_ttv_transit_idx[inst].
            companion = _ttv_companions[0]
            tmids = basement.data.get(companion + '_tmid_observed_transits', [])
            window = basement.settings['fast_fit_width']
            # first pass: find which global transit indices are covered here
            covered = []
            for i_global, t_mid in enumerate(tmids):
                in_tr = (xx >= t_mid - window / 2.) & (xx <= t_mid + window / 2.)
                if np.any(in_tr):
                    covered.append(i_global)
            _tm_ttv_transit_idx[inst] = np.asarray(covered, dtype=int)
            nlc = max(len(covered), 1)

            # second pass: build contiguous local lcids
            lcids = np.zeros(len(xx), dtype=int)
            for i_local, i_global in enumerate(covered):
                t_mid = tmids[i_global]
                in_tr = (xx >= t_mid - window / 2.) & (xx <= t_mid + window / 2.)
                lcids[in_tr] = i_local

            nsamples = [int(n_int) if (n_int is not None and n_int > 1) else 1] * nlc
            exptimes = [float(t_exp) if (t_exp is not None and t_exp > 0) else 0.0] * nlc
            if len(covered) == 0:
                # no transits covered — degenerate, but keep a valid model
                tm_inst.set_data(xx)
            else:
                # epids must map each lc to a unique epoch so evaluate() picks
                # the right t0[iep] entry. Without this, all lcs default to
                # epids=0 → every transit uses the same t0 (bug!).
                epids = np.arange(nlc, dtype=int)
                tm_inst.set_data(xx, lcids=lcids, nsamples=nsamples,
                                 exptimes=exptimes, epids=epids)
        elif n_int is not None and n_int > 1 and t_exp is not None and t_exp > 0:
            _lcids = np.zeros(len(xx), dtype=int)
            tm_inst.set_data(xx, lcids=_lcids, nsamples=[n_int], exptimes=[t_exp])
        else:
            tm_inst.set_data(xx)

        _tm_models[inst] = tm_inst


def get_rm_hirano2011(time, rr, ar, period, t0, inc, ecc, omega, lambda_r, vsini, xi, zeta, u1, u2,
                      teff=5500.0, inst=None, resolution=None):
    """
    teff       : float  Stellar effective temperature in K (A_teff).  Used to
                        compute thermal Gaussian broadening β_thermal.
    inst       : str    RV instrument name.  Supports dot-notation sub-datasets,
                        e.g. 'HARPS.jiang0' resolves to 'HARPS' for β_IP lookup.
                        Unknown base names fall back to _DEFAULT_BETA_IP_KMS.
    resolution : float  Spectral resolving power R.  When provided, β_IP is
                        computed as c/(R·2√ln2) (Hirano 1/e half-width) and overrides the inst lookup.
                        Corresponds to settings.csv: 'b_flux_weighted_inst,85000'.

    Full Gaussian broadening (Hirano+2011 Eq. 20):
        β = sqrt(β_thermal² + ξ² + β_IP²)
    """
    omega_deg = omega % 360.0
    omega_rad = np.deg2rad(omega_deg)
    inc_rad = np.deg2rad(inc)
    lambda_rad = np.deg2rad(lambda_r)

    # Compute full Gaussian broadening β (Hirano+2011 Eq. 20)
    beta_thermal_kms = np.sqrt(2.0 * _kB_SI * teff / _m_Fe_kg) / 1e3
    if resolution is not None:
        # Explicit resolving power R given: compute β_IP directly
        beta_ip_kms = _c_kms / (float(resolution) * 2.0 * np.sqrt(np.log(2.0)))   # FWHM c/R -> Hirano 1/e half-width
    elif inst:
        # Try full name first; fall back to base name (before first dot)
        base_inst = inst.split('.')[0]
        beta_ip_kms = _BETA_IP_KMS.get(inst, _BETA_IP_KMS.get(base_inst, _DEFAULT_BETA_IP_KMS))
    else:
        beta_ip_kms = _DEFAULT_BETA_IP_KMS
    beta_total_kms = np.sqrt(beta_thermal_kms**2 + xi**2 + beta_ip_kms**2)

    # Convert conjunction time to periastron time for the Hirano model.
    if (ecc > 0.0) or (omega_deg != 90.0):
        f = 0.5 * np.pi - omega_rad
        e_anom = 2.0 * np.arctan(np.tan(0.5 * f) * np.sqrt((1.0 - ecc) / (1.0 + ecc)))
        tp = t0 - period / (2.0 * np.pi) * (e_anom - ecc * np.sin(e_anom))
    else:
        tp = t0

    rm_ms = hirano2011_rm(
        bjd=time,
        tp=tp,
        period=period,
        e=ecc,
        omega=omega_rad,
        inc=inc_rad,
        ar=ar,
        p=rr,
        u1=u1,
        u2=u2,
        vsini=vsini * 1e3,
        lam=lambda_rad,
        vgamma=1000.0,
        vzeta=zeta * 1e3,
        vbeta=beta_total_kms * 1e3,
    )
    return rm_ms / 1e3


###############################################################################
#::: possible functions
###############################################################################  
GPs = ['sample_GP_real', 'sample_GP_complex', 'sample_GP_Matern32', 'sample_GP_SHO', 'sample_GP_custom']
FCTs = ['none', 'offset', 'linear', 'hybrid_offset', 'hybrid_poly_0', 'hybrid_poly_1', 'hybrid_poly_2', 'hybrid_poly_3', 'hybrid_poly_4', 'hybrid_poly_5', 'hybrid_poly_6', 'hybrid_spline', 'hybrid_spline_s', 'sample_offset', 'sample_linear', 'sample_quad']



###############################################################################
#::: divider that catches 'None' types
###############################################################################  
def divide(a,b):
    if a is not None:
        return 1.*a/b
    else:
        return None
    
    

###############################################################################
#::: convert input params into ellc params
###############################################################################  
def update_params(theta):
    
    params = config.BASEMENT.params.copy()
    
    
    #=========================================================================
    #::: first, sync over from theta
    #=========================================================================
    for i, key in enumerate(config.BASEMENT.fitkeys):
        params[key] = theta[i]   
    
    
    #=========================================================================
    #::: second, deal with coupled params before updates
    #=========================================================================
    for i, key in enumerate(config.BASEMENT.allkeys):
        if isinstance(config.BASEMENT.coupled_with[i], str) and (len(config.BASEMENT.coupled_with[i])>0) and config.BASEMENT.coupled_tolerance[i] == 0:
            params[key] = params[config.BASEMENT.coupled_with[i]]


    #=========================================================================
    #::: inclination, per companion
    #::: (chord → cosi conversion is deferred until after rsuma and ecc
    #:::  are known; see below)
    #=========================================================================
    for companion in config.BASEMENT.settings['companions_all']:
        if params.get(companion+'_chord') is None:
            # Standard path: cosi is a direct parameter
            try:
                params[companion+'_incl'] = np.arccos( params[companion+'_cosi'] )/np.pi*180.
            except:
                params[companion+'_incl'] = None
        
       
    #=========================================================================
    #::: sv-parameterization: svsinicoslambda / svsinisinlambda → A_vsini / lambda
    #::: mirrors EXOFASTv2: sv_c = sqrt(vsini)*cos(lam), sv_s = sqrt(vsini)*sin(lam)
    #::: → vsini = sv_c² + sv_s²   (always ≥ 0)
    #::: → lambda = atan2(sv_s, sv_c)  (well-defined for vsini > 0)
    #::: Supports per-companion (e.g. b_svsinicoslambda) with fallback to A_svsinicoslambda
    #=========================================================================
    # Global (legacy) sv-parameterization: A_svsinicoslambda → A_vsini / A_lambda
    if params.get('A_svsinicoslambda') is not None:
        _sc = params['A_svsinicoslambda']
        _ss = params['A_svsinisinlambda']
        params['A_vsini']  = _sc**2 + _ss**2
        params['A_lambda'] = np.degrees(np.arctan2(_ss, _sc))
    # Per-companion sv-parameterization: b_svsinicoslambda → A_vsini / b_lambda
    for companion in config.BASEMENT.settings['companions_all']:
        _comp_sc_key = companion + '_svsinicoslambda'
        _comp_ss_key = companion + '_svsinisinlambda'
        if params.get(_comp_sc_key) is not None:
            _sc = params[_comp_sc_key]
            _ss = params[_comp_ss_key]
            params['A_vsini']  = _sc**2 + _ss**2
            params[companion + '_lambda'] = np.degrees(np.arctan2(_ss, _sc))

    #=========================================================================
    #::: logmstar → mstar (EXOFASTv2 style)
    #::: A_logmstar is the fitted param; A_mstar is derived for output/downstream use
    #=========================================================================
    for _ltr in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        _logm_key = f'{_ltr}_logmstar'
        _m_key    = f'{_ltr}_mstar'
        if params.get(_logm_key) is not None:
            params[_m_key] = 10.0 ** float(params[_logm_key])

    #=========================================================================
    #::: MIST-derived age: age = f(eep, mstar, initfeh)
    #=========================================================================
    if config.BASEMENT.settings.get('use_mist_prior', False):
        from .star.massradius_mist import get_mistage
        _vvcrit = config.BASEMENT.settings.get('mist_vvcrit', 0.0)
        _alpha  = config.BASEMENT.settings.get('mist_alpha', 0.0)
        for _ltr in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            _eep     = params.get(f'{_ltr}_eep')
            _mstar   = params.get(f'{_ltr}_mstar')
            _initfeh = params.get(f'{_ltr}_initfeh', params.get(f'{_ltr}_feh'))
            if _eep is not None and _mstar is not None and _initfeh is not None:
                params[f'{_ltr}_age'] = get_mistage(
                    float(_eep), float(_mstar), float(_initfeh),
                    vvcrit=_vvcrit, alpha=_alpha,
                )

    #=========================================================================
    #::: rsuma from Kepler's third law (always derived, never a free parameter)
    #::: a^3 = G M_star P^2 / (4 pi^2)
    #::: rsuma = R_star * (1 + rr) / a
    #=========================================================================
    _G_SI    = 6.674e-11   # m^3 kg^-1 s^-2
    _Msun_kg = 1.989e30    # kg
    _Rsun_m  = 6.957e8     # m
    _day_s   = 86400.0     # s/day

    for companion in config.BASEMENT.settings['companions_all']:
        try:
            if 'A_mstar' in params:
                M_kg = params['A_mstar'] * _Msun_kg
            else:
                M_kg = 10.0 ** params['A_logmstar'] * _Msun_kg
            R_m  = params['A_rstar'] * _Rsun_m
            P_s  = params[companion+'_period'] * _day_s
            a_m  = (_G_SI * M_kg * P_s**2 / (4. * np.pi**2))**(1./3.)
            params[companion+'_rsuma'] = R_m * (1. + params[companion+'_rr']) / a_m
        except Exception:
            pass


    #=========================================================================
    #::: radii, per companion
    #::: R_1/a and R_2/a --> dependent on each companion's orbit
    #=========================================================================
    for companion in config.BASEMENT.settings['companions_all']:
        try:
            params[companion+'_radius_1'] = params[companion+'_rsuma'] / (1. + params[companion+'_rr'])
            params[companion+'_radius_2'] = params[companion+'_radius_1'] * params[companion+'_rr']
        except:
            params[companion+'_radius_1'] = None
            params[companion+'_radius_2'] = None
                
                
    #=========================================================================
    #::: limb darkening, per instrument
    #=========================================================================
    for inst in config.BASEMENT.settings['inst_all']:
        for obj in ['A']+config.BASEMENT.settings['companions_all']:
        
            
            #::: if we sampled in q-space, convert the params to u-space for ellc
            if config.BASEMENT.settings[obj+'_ld_space_'+inst] == 'q': 
                
                if config.BASEMENT.settings[obj+'_ld_law_'+inst] is None:
                    params[obj+'_ldc_'+inst] = None
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] == 'lin':
                    params[obj+'_ldc_'+inst] = params[obj+'_ldc_q1_'+inst]
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] == 'quad':
                    if params[obj+'_ldc_q1_'+inst] is not None and params[obj+'_ldc_q2_'+inst] is not None:
                        params[obj+'_ldc_'+inst] = q_to_u([params[obj+'_ldc_q1_'+inst],
                                                           params[obj+'_ldc_q2_'+inst]],
                                                          law='quad')
                    else:
                        params[obj+'_ldc_'+inst] = None
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] == 'sing':
                    params[obj+'_ldc_'+inst] = q_to_u([params[obj+'_ldc_q1_'+inst], 
                                                       params[obj+'_ldc_q2_'+inst], 
                                                       params[obj+'_ldc_q3_'+inst]],
                                                      law='sing')
        
                else:
                    raise ValueError("You are sampling the limb darkening in q-space,"+\
                                     "where only the options 'none', 'lin', 'quad' and 'sing'"+\
                                     "are supported. However, your input was:"+\
                                     config.BASEMENT.settings[obj+'_ld_law_'+inst]+".")
    
    
            #::: if we sampled in u-space, just stack them into a list for ellc
            elif config.BASEMENT.settings[obj+'_ld_space_'+inst] == 'u':
                
                if config.BASEMENT.settings[obj+'_ld_law_'+inst] is None:
                    params[obj+'_ldc_'+inst] = None
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] == 'lin':
                    params[obj+'_ldc_'+inst] = params[obj+'_ldc_u1_'+inst]
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] in ('quad','sqrt','exp','log'):
                    params[obj+'_ldc_'+inst] = [ params[obj+'_ldc_u1_'+inst], 
                                                 params[obj+'_ldc_u2_'+inst] ]
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] == 'sing':
                    params[obj+'_ldc_'+inst] = [ params[obj+'_ldc_u1_'+inst], 
                                                 params[obj+'_ldc_u2_'+inst], 
                                                 params[obj+'_ldc_u3_'+inst] ]
                    
                elif config.BASEMENT.settings[obj+'_ld_law_'+inst] == 'claret':
                    params[obj+'_ldc_'+inst] = [ params[obj+'_ldc_u1_'+inst], 
                                                 params[obj+'_ldc_u2_'+inst], 
                                                 params[obj+'_ldc_u3_'+inst], 
                                                 params[obj+'_ldc_u4_'+inst] ]
        
                else:
                    raise ValueError("Only 'none', 'lin', 'quad', 'sqrt', 'exp',"+\
                                     "'log', 'sing', and 'claret' limb darkening "+\
                                     "laws are supported. However, your input was:"+\
                                     config.BASEMENT.settings[obj+'_ld_law_'+inst]+".")
    
                
    
    #=========================================================================
    #::: photometric errors, per instrument
    #::: new EXOFASTv2-style: variance_flux (additive variance, can be negative)
    #::: legacy:               ln_err_flux  (log of noise floor, always positive)
    #=========================================================================
    for inst in config.BASEMENT.settings['inst_phot']:
        key='flux'
        if params.get('variance_'+key+'_'+inst) is not None:
            pass  # kept as-is; calculate_yerr_w reads variance_flux directly
        else:
            params['err_'+key+'_'+inst] = np.exp( params['ln_err_'+key+'_'+inst] )

    #=========================================================================
    #::: RV jitter, per instrument
    #::: new EXOFASTv2-style: jittervar_rv (additive variance in km²/s², can be negative)
    #::: legacy:               ln_jitter_rv (log of jitter in km/s, always positive)
    #=========================================================================
    for inst in config.BASEMENT.settings['inst_rv']:
        key='rv'
        if params.get('jittervar_'+key+'_'+inst) is not None:
            pass  # kept as-is; calculate_yerr_w reads jittervar_rv directly
        else:
            params['jitter_'+key+'_'+inst] = np.exp( params['ln_jitter_'+key+'_'+inst] )

    for inst in config.BASEMENT.settings['inst_rv2']:
        key='rv2'
        if params.get('jittervar_'+key+'_'+inst) is not None:
            pass
        else:
            params['jitter_'+key+'_'+inst] = np.exp( params['ln_jitter_'+key+'_'+inst] )
        
        
    #=========================================================================
    #::: VeVc → e, ω → f_c, f_s  (transit-only parameterization)
    #=========================================================================
    for companion in config.BASEMENT.settings['companions_all']:
        if params.get(companion+'_vcve') is not None:
            vcve  = params[companion+'_vcve']
            lsinw = params.get(companion+'_lsinw', 0.0)
            lcosw = params.get(companion+'_lcosw', 1.0)
            omega = np.arctan2(lsinw, lcosw)              # radians

            # Solve quadratic:  a·e² + b·e + c = 0
            sinw = np.sin(omega)
            a_qe = vcve**2 * sinw**2 + 1.0
            b_qe = 2.0 * vcve**2 * sinw
            c_qe = vcve**2 - 1.0
            disc = b_qe**2 - 4.0*a_qe*c_qe
            if disc < 0:
                disc = 0.0
            epos = (-b_qe + np.sqrt(disc)) / (2.0*a_qe)
            eneg = (-b_qe - np.sqrt(disc)) / (2.0*a_qe)

            # Pick solution using L = lsinw² + lcosw² (EXOFASTv2 convention)
            L = lsinw**2 + lcosw**2
            ecc = eneg if L >= 0.5 else epos
            if not (0 <= ecc < 1):
                ecc = epos if 0 <= epos < 1 else 0.0

            params[companion+'_f_c'] = np.sqrt(ecc) * np.cos(omega)
            params[companion+'_f_s'] = np.sqrt(ecc) * np.sin(omega)

    #=========================================================================
    #::: chord → cosi → incl (transit-only parameterization)
    #::: Deferred from above because it needs rsuma (Kepler 3rd law) and ecc
    #::: chord = sqrt((1+rr)² - b²), b = a/Rs * cosi * (1-e²)/(1+e·sinω)
    #=========================================================================
    for companion in config.BASEMENT.settings['companions_all']:
        if params.get(companion+'_chord') is not None:
            chord = params[companion+'_chord']
            rr = params[companion+'_rr']
            ecc = params[companion+'_f_s']**2 + params[companion+'_f_c']**2
            esinw = params[companion+'_f_s'] * np.sqrt(ecc) if ecc > 0 else 0.0
            # Actually esinw = f_s * sqrt(f_s²+f_c²) / sqrt(f_s²+f_c²) = f_s... no.
            # esinw = e * sin(omega) = (f_s² + f_c²) * sin(atan2(f_s, f_c))
            # But simpler: esinw = sqrt(e) * sin(w) * sqrt(e) = e*sinw
            # and f_s = sqrt(e)*sin(w), so esinw = f_s * sqrt(f_s²+f_c²) ... no
            # esinw = e*sin(w), and f_s = sqrt(e)*sin(w), so esinw = f_s² + f_s*f_c*...
            # Actually: e*sin(w) = (sqrt(e)*sin(w)) * sqrt(e) = f_s * sqrt(ecc)
            esinw = params[companion+'_f_s'] * np.sqrt(ecc) if ecc > 0 else 0.0

            b_sq = (1.0 + rr)**2 - chord**2
            if b_sq < 0:
                b_sq = 0.0
            b_imp = np.sqrt(b_sq)

            # cosi = b / (a/Rs * (1-e²)/(1+e·sinω))
            rsuma = params.get(companion+'_rsuma')
            if rsuma is not None and rsuma > 0:
                ar = (1.0 + rr) / rsuma
                ecc_factor = (1.0 - ecc**2) / (1.0 + esinw) if ecc < 1 else 1.0
                cosi = b_imp / (ar * ecc_factor)
                params[companion+'_cosi'] = np.clip(cosi, 0.0, 1.0)
                params[companion+'_incl'] = np.arccos(params[companion+'_cosi']) / np.pi * 180.0

    #=========================================================================
    #::: semi-major axes, per companion
    #=========================================================================
    for companion in config.BASEMENT.settings['companions_all']:
        params[companion+'_ecc'] = params[companion+'_f_s']**2 + params[companion+'_f_c']**2
        try:
            a_1 = 0.019771142 * params[companion+'_K'] * params[companion+'_period'] * np.sqrt(1. - params[companion+'_ecc']**2)/np.sin(params[companion+'_incl']*np.pi/180.)
            params[companion+'_a'] = (1.+1./params[companion+'_q'])*a_1
        except:
            params[companion+'_a'] = None
        if params[companion+'_a'] == 0.:
            params[companion+'_a'] = None
               
                
    #=========================================================================
    #::: stellar spots, per companion and instrument
    #=========================================================================
    for companion in config.BASEMENT.settings['companions_all']:
        for inst in config.BASEMENT.settings['inst_all']:
            
            #---------------------------------------------------------------------
            #::: host spots
            #---------------------------------------------------------------------
            if config.BASEMENT.settings['A_N_spots_'+inst] > 0:
                params['A_spots_'+inst] = [
                                     [params['A_spot_'+str(i)+'_long_'+inst] for i in range(1,config.BASEMENT.settings['A_N_spots_'+inst]+1) ],
                                     [params['A_spot_'+str(i)+'_lat_'+inst] for i in range(1,config.BASEMENT.settings['A_N_spots_'+inst]+1) ],
                                     [params['A_spot_'+str(i)+'_size_'+inst] for i in range(1,config.BASEMENT.settings['A_N_spots_'+inst]+1) ],
                                     [params['A_spot_'+str(i)+'_brightness_'+inst] for i in range(1,config.BASEMENT.settings['A_N_spots_'+inst]+1) ]
                                    ]
        
            #---------------------------------------------------------------------
            #::: companion spots
            #---------------------------------------------------------------------
            if config.BASEMENT.settings[companion+'_N_spots_'+inst] > 0:
                params[companion+'_spots_'+inst] = [
                                     [params[companion+'_spot_'+str(i)+'_long_'+inst] for i in range(1,config.BASEMENT.settings[companion+'_N_spots_'+inst]+1) ],
                                     [params[companion+'_spot_'+str(i)+'_lat_'+inst] for i in range(1,config.BASEMENT.settings[companion+'_N_spots_'+inst]+1) ],
                                     [params[companion+'_spot_'+str(i)+'_size_'+inst] for i in range(1,config.BASEMENT.settings[companion+'_N_spots_'+inst]+1) ],
                                     [params[companion+'_spot_'+str(i)+'_brightness_'+inst] for i in range(1,config.BASEMENT.settings[companion+'_N_spots_'+inst]+1) ]
                                    ]
        
        
    #=========================================================================
    #::: lastly, deal with coupled params again after updates
    #=========================================================================
    for i, key in enumerate(config.BASEMENT.allkeys):
        if isinstance(config.BASEMENT.coupled_with[i], str) and (len(config.BASEMENT.coupled_with[i])>0) and config.BASEMENT.coupled_tolerance[i] == 0:
            params[key] = params[config.BASEMENT.coupled_with[i]]


    return params




###############################################################################
#::: flux fct
###############################################################################
    
#==============================================================================
#::: flux fct: main
#==============================================================================
def flux_fct(params, inst, companion, xx=None, settings=None):
    '''
    ! params must be updated via update_params() before calling this function !
    '''
    
    if settings is None: 
        settings = config.BASEMENT.settings
    
    if settings['fit_ttvs']==False:
        return flux_fct_full(params, inst, companion, xx=xx, settings=settings)
    else:
        return flux_fct_piecewise(params, inst, companion, xx=xx, settings=settings)



#==============================================================================
#::: flux fct: full curve (no TTVs)
#==============================================================================
def flux_fct_full(params, inst, companion, xx=None, settings=None):
    '''
    ! params must be updated via update_params() before calling this function !
    '''
    
    #-------------------------------------------------------------------------- 
    #::: defaults
    #-------------------------------------------------------------------------- 
    if settings is None: 
        settings = config.BASEMENT.settings
        
    if xx is None:
        xx = config.BASEMENT.data[inst]['time']
    t_exp = settings['t_exp_'+inst]
    n_int = settings['t_exp_n_int_'+inst]


    #--------------------------------------------------------------------------
    #::: flux sub-fct: ellc lightcurve
    # for eclipses, transits, occultations,
    # spots, rotation,
    # and physical phase curve models; but no phase shift and no thermal vs reflected
    #--------------------------------------------------------------------------
    model_flux, model_flux1, model_flux2 = flux_subfct_ellc(params, inst, companion, xx=xx, settings=settings, t_exp=t_exp, n_int=n_int, return_fluxes=True)
        
        
    #-------------------------------------------------------------------------- 
    #::: flux sub-fct: ellc hacked phase curves
    # allowing phase shifts and thermal vs reflected
    #-------------------------------------------------------------------------- 
    '''
    if (companion+'_thermal_emission_amplitude_'+inst in params) and (params[companion+'_thermal_emission_amplitude_'+inst]>0):
        model_flux += calc_thermal_curve(params, inst, companion, xx, t_exp, n_int)
    '''
    
    
    #-------------------------------------------------------------------------- 
    #::: flux sub-fct: sinusoidal phase curves
    # allowing phase shifts and thermal vs reflected
    #-------------------------------------------------------------------------- 
    if settings['phase_curve_style'] in ['sine_series', 'sine_physical']:
        model_flux += flux_subfct_sinusoidal_phase_curves(params, inst, companion, model_flux2, xx=xx, settings=settings) - 1.
    
        
    #-------------------------------------------------------------------------- 
    #::: flux sub-fct: flare models
    #-------------------------------------------------------------------------- 
    if settings['N_flares'] > 0:
        model_flux += flux_subfct_flares(params, inst, companion, xx=xx, settings=settings) - 1.
    
    
    #-------------------------------------------------------------------------- 
    #::: return
    #-------------------------------------------------------------------------- 
    return model_flux



#==============================================================================
#::: flux sub-fct: ellc lightcurve
# for transits, occultations, eclipses, 
# and physical phase curve models (no phase shift; no thermal vs reflected)
#==============================================================================
def flux_subfct_ellc(params, inst, companion, xx=None, settings=None, t_exp=None, n_int=None, return_fluxes=False):
    '''
    ! params must be updated via update_params() before calling this function !
    '''
    
    #-------------------------------------------------------------------------- 
    #::: defaults
    #-------------------------------------------------------------------------- 
    if settings is None: 
        settings = config.BASEMENT.settings
        
    if xx is None: 
        xx = config.BASEMENT.data[inst]['time']
        t_exp = settings['t_exp_'+inst]
        n_int = settings['t_exp_n_int_'+inst]
    # else:
    #     t_exp = None
    #     n_int = None
    

    #-------------------------------------------------------------------------- 
    #::: index transits and occultations
    #-------------------------------------------------------------------------- 
    # ind_ecl1, ind_ecl2, ind_out = index_eclipses_smart(xx, params[companion+'_epoch'], params[companion+'_period'], params[companion+'_rr'], params[companion+'_rsuma'], params[companion+'_cosi'], params[companion+'_f_s'], params[companion+'_f_c'], extra_factor=1.5)
    #TODO: possible future speed improvement
        
    #--------------------------------------------------------------------------
    #::: if: planet and EB lightcurve model
    #--------------------------------------------------------------------------
    if (params[companion+'_rr'] is not None) and (params[companion+'_rr'] > 0):
        k = params[companion+'_rr']
        ldc = params['A_ldc_'+inst]
        p = params[companion+'_period']
        t0 = params[companion+'_epoch']
        rr = params[companion+'_rr']
        rsuma = params[companion+'_rsuma']
        # Guard against invalid geometry that crashes PyTransit internally
        # (ZeroDivisionError in rr_simple when rsuma<=0 or period<=0).  Return
        # a flat lightcurve so the likelihood evaluates to -inf via the
        # usual NaN/Inf check downstream.
        if (rsuma is None) or (not np.isfinite(rsuma)) or rsuma <= 0 \
                or p is None or (not np.isfinite(p)) or p <= 0:
            base_xx = xx if xx is not None else config.BASEMENT.data[inst]['time']
            _nan = np.full_like(base_xx, np.nan, dtype=float)
            if return_fluxes:
                return _nan, _nan, np.zeros_like(base_xx)
            return _nan
        ar = (1 + rr) / rsuma
        a = ar
        i = params[companion+'_incl']/180*np.pi
        secosw = params[companion+'_f_c']
        sesinw = params[companion+'_f_s']

        e = secosw**2+sesinw**2
        w = np.mod( np.arctan2(sesinw, secosw), 2*np.pi)

        if e >= 1.0:
            base_xx = xx if xx is not None else config.BASEMENT.data[inst]['time']
            _nan = np.full_like(base_xx, np.nan, dtype=float)
            if return_fluxes:
                return _nan, _nan, np.zeros_like(base_xx)
            return _nan

        # Use the pre-initialised model when xx matches the stored data (MCMC hot loop).
        # Fall back to a temporary model for custom time grids (e.g. plotting).
        _data_xx = config.BASEMENT.data[inst]['time']
        if inst in _tm_models and len(xx) == len(_data_xx) and xx is _data_xx:
            _tm = _tm_models[inst]
        else:
            # Build a temporary model for custom time grids (e.g. plotting).
            # Use t_exp / n_int from settings only (not custom_series).
            _tm = RoadRunnerModel('quadratic')
            if t_exp is not None and n_int is not None and n_int > 1:
                _lcids = np.zeros(len(xx), dtype=int)
                _tm.set_data(xx, lcids=_lcids, nsamples=[n_int], exptimes=[t_exp])
            else:
                _tm.set_data(xx)

        model_flux1 = _tm.evaluate(k, ldc, t0, p, a, i, e, w)

        #::: secondary eclipse via PyTransit EclipseModel (planet flux Fp = J*k^2;
        #    multiplicative=True returns the visible fraction of the planet disk)
        _J = params.get(companion+'_sbratio_'+inst, 0.) or 0.
        if settings.get('secondary_eclipse', False) and (_J > 0):
            if (inst in _ecl_models) and len(xx) == len(_data_xx) and (xx is _data_xx):
                _em = _ecl_models[inst]
            else:
                _em = EclipseModel()
                if t_exp is not None and n_int is not None and n_int > 1:
                    _em.set_data(xx, lcids=np.zeros(len(xx), dtype=int),
                                 nsamples=[n_int], exptimes=[t_exp])
                else:
                    _em.set_data(xx)
                if len(xx) == len(_data_xx) and (xx is _data_xx):
                    _ecl_models[inst] = _em
            _Fp = _J * k**2
            model_flux2 = _Fp * _em.evaluate(k, t0, p, a, i, e, w, multiplicative=True)
            _total = (model_flux1 + model_flux2) / (1. + _Fp)
        else:
            model_flux2 = np.zeros_like(xx)
            _total = model_flux1
        model_flux = 1. + ( (_total-1.) * (1.-params['dil_'+inst]) )
    #-------------------------------------------------------------------------- 
    #::: else: constant 1
    #-------------------------------------------------------------------------- 
    else:
        model_flux1 = np.ones_like(xx)
        model_flux2 = np.zeros_like(xx)
        model_flux = np.ones_like(xx)

        
    #-------------------------------------------------------------------------- 
    #::: return
    #-------------------------------------------------------------------------- 
    if not return_fluxes:
        return model_flux
    else:
        return model_flux, model_flux1, model_flux2

        
    #-------------------------------------------------------------------------- 
    #::: return
    #-------------------------------------------------------------------------- 
    if not return_fluxes:
        return model_flux
    else:
        return model_flux, model_flux1, model_flux2
    
    

#==============================================================================
#::: flux sub-fct: sinusoidal phase curves, allowing phase shifts
#==============================================================================
def flux_subfct_sinusoidal_phase_curves(params, inst, companion, model_flux2, xx=None, settings=None):    
    '''
    ! params must be updated via update_params() before calling this function !
    '''
    
    #-------------------------------------------------------------------------- 
    #::: defaults
    #-------------------------------------------------------------------------- 
    if settings is None:
        settings = config.BASEMENT.settings
        
    if xx is None:
        xx = config.BASEMENT.data[inst]['time']
        
    model_flux = np.ones_like(xx)
        
        
    #-------------------------------------------------------------------------- 
    #::: derive normalized curve for fractional loss of "atmospheric light" 
    # during occultation / secondary eclipse 
    #-------------------------------------------------------------------------- 
    if all(model_flux2==0.): flux2_norm = 1.
    else: flux2_norm = model_flux2/np.nanmax(model_flux2)
    
    
    #-------------------------------------------------------------------------- 
    #::: sine/cosine phase curve model
    # A1 (beaming)
    # B1 (atmospheric), can be split in thermal and reflected
    # B2 (ellipsoidal)
    # B3 (ellipsoidal 2nd order)
    #-------------------------------------------------------------------------- 
    
    #- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #::: the standard sine/cosine definition, e.g. used by Shporer and Wong
    #- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    if settings['phase_curve_style'] == 'sine_series':
        
        if (params[companion+'_phase_curve_A1_'+inst] is not None): #A1 (beaming)
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_A1_'+inst] * np.sin(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch']))
            
        if (params[companion+'_phase_curve_B1_'+inst] is not None): #B1 (atmospheric)
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B1_'+inst] * (flux2_norm * (np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_B1_shift_'+inst])) - 1) + 1 )

        if (params[companion+'_phase_curve_B1t_'+inst] is not None): #B1 (atmospheric) thermal part
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B1t_'+inst] * (flux2_norm * (np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_B1t_shift_'+inst])) - 1) + 1 )

        if (params[companion+'_phase_curve_B1r_'+inst] is not None): #B1 (atmospheric) reflected part
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B1r_'+inst] * (flux2_norm * (np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_B1r_shift_'+inst])) - 1) + 1 )

        if (params[companion+'_phase_curve_B2_'+inst] is not None): #B2 (ellipsoidal)
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B2_'+inst] * np.cos(2. * 2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch']))

        if (params[companion+'_phase_curve_B3_'+inst] is not None): #B3 (ellipsoidal)
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B3_'+inst] * np.cos(3. * 2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch']))

        #::: for debugging:
            
        # if (params[companion+'_phase_curve_A1_'+inst] is not None): #A1 (beaming)
        #     flux_A1 = (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_A1_'+inst] * np.sin(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch']))
            
        # if (params[companion+'_phase_curve_B1_'+inst] is not None): #B1 (atmospheric)
        #     flux_B1 = (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B1_'+inst] * (flux2_norm * (np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_B1_shift_'+inst])) - 1) + 1 )

        # if (params[companion+'_phase_curve_B2_'+inst] is not None): #B2 (ellipsoidal)
        #     flux_B2 = (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_B2_'+inst] * np.cos(2. * 2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch']))

        # import matplotlib.pyplot as plt
        
        # plt.figure()
        # plt.plot(xx, flux2_norm, label='flux2_norm')
        # plt.legend()
        
        # plt.figure()
        # plt.plot(xx, flux_A1, label='A1')
        # plt.plot(xx, flux_B1, label='B1')
        # plt.plot(xx, flux_B2, label='B2')
        # plt.ylim([0.999-1,1.001-1])
        # plt.legend()
        

    #- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #::: the additive sine/cosine definition, e.g. used by Daylan
    #- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    elif settings['phase_curve_style'] == 'sine_physical':
        
        if (params[companion+'_phase_curve_beaming_'+inst] is not None): #A1, rescaled
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_beaming_'+inst] * np.sin(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch']))
            
        if (params[companion+'_phase_curve_atmospheric_'+inst] is not None): #B1, rescaled
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_atmospheric_'+inst] * flux2_norm * 0.5 * (1. - np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_atmospheric_shift_'+inst])))
    
        if (params[companion+'_phase_curve_atmospheric_thermal_'+inst] is not None): #B1 thermal part, rescaled
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_atmospheric_thermal_'+inst] * flux2_norm * 0.5 * (1. - np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_atmospheric_thermal_shift_'+inst])))
    
        if (params[companion+'_phase_curve_atmospheric_reflected_'+inst] is not None): #B1 reflected part, rescaled
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_atmospheric_reflected_'+inst] * flux2_norm * 0.5 * (1. - np.cos(2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'] + params[companion+'_phase_curve_atmospheric_reflected_shift_'+inst])))
    
        if (params[companion+'_phase_curve_ellipsoidal_'+inst] is not None): #B2, rescaled
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_ellipsoidal_'+inst] * 0.5 * (1. - np.cos(2. * 2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'])))
   
        if (params[companion+'_phase_curve_ellipsoidal_2nd_'+inst] is not None): #B3, rescaled
            model_flux += (1.-params['dil_'+inst]) * 1e-3*params[companion+'_phase_curve_ellipsoidal_2nd_'+inst] * 0.5 * (1. - np.cos(3. * 2.*np.pi/params[companion+'_period'] * (xx - params[companion+'_epoch'])))
   
        
    # err
    #-------------------------------------------------------------------------- 
    #::: return
    #-------------------------------------------------------------------------- 
    return model_flux
    


#==============================================================================
#::: flux sub-fct: flare models
#==============================================================================
def flux_subfct_flares(params, inst, companion, xx=None, settings=None, return_fluxes=False):
    
    #-------------------------------------------------------------------------- 
    #::: defaults
    #-------------------------------------------------------------------------- 
    if settings is None:
        settings = config.BASEMENT.settings
        
    if xx is None:
        xx = config.BASEMENT.data[inst]['time']
        
    model_flux = np.ones_like(xx)
    
    
    #-------------------------------------------------------------------------- 
    #::: flares
    #-------------------------------------------------------------------------- 
    if settings['N_flares'] > 0:
        for i in range(1,settings['N_flares']+1):
            model_flux += (1.-params['dil_'+inst]) * aflare1(xx, params['flare_tpeak_'+str(i)], params['flare_fwhm_'+str(i)], params['flare_ampl_'+str(i)], upsample=True, uptime=10)
    
    
    #-------------------------------------------------------------------------- 
    #::: return
    #-------------------------------------------------------------------------- 
    return model_flux
    


#==============================================================================
#::: flux sub-fct: piecewise lightcurves (for TTVs; PyTransit)
#==============================================================================
def flux_fct_piecewise(params, inst, companion, xx=None, settings=None):
    '''
    Evaluate transit model across all observed transits with individual TTV offsets.

    Fast path (xx is None, i.e. the MCMC hot loop): uses a pre-built
    RoadRunnerModel cached in ``_tm_models[inst]`` with per-transit lcids.
    A single ``evaluate()`` call with a vector ``t0 = epoch + [ttv_1,...]``
    produces the full model at once — no loop, no per-step set_data().

    Slow path (xx passed, e.g. plotting): falls back to the old per-transit
    loop with on-the-fly RoadRunnerModel instantiation.  Only used outside
    the MCMC hot loop so its overhead is irrelevant.
    '''

    if settings is None:
        settings = config.BASEMENT.settings

    if (params[companion+'_rr'] is None) or (params[companion+'_rr'] <= 0):
        base_xx = xx if xx is not None else config.BASEMENT.data[inst]['time']
        return np.ones_like(base_xx)

    tmids = config.BASEMENT.data[companion+'_tmid_observed_transits']
    k    = params[companion+'_rr']
    ldc  = params['A_ldc_'+inst]
    p    = params[companion+'_period']
    rsuma = params[companion+'_rsuma']
    a    = (1. + k) / rsuma
    i    = params[companion+'_incl'] / 180. * np.pi
    secosw = params[companion+'_f_c']
    sesinw = params[companion+'_f_s']
    e    = secosw**2 + sesinw**2
    w    = np.mod(np.arctan2(sesinw, secosw), 2 * np.pi)

    epoch = params[companion+'_epoch']

    # --- fast path: MCMC hot loop uses pre-built model with vector t0 ---
    if xx is None:
        tm = _tm_models.get(inst)
        covered = _tm_ttv_transit_idx.get(inst)
        if tm is not None and covered is not None and len(covered) > 0:
            t0_local = np.array(
                [epoch + params[companion+'_ttv_transit_'+str(i_global+1)]
                 for i_global in covered],
                dtype=float,
            )
            model_flux = tm.evaluate(k, ldc, t0_local, p, a, i, e, w)
            return 1. + (model_flux - 1.) * (1. - params['dil_'+inst])

    # for the slow path we still need a full-range t0 vector (one per global transit)
    t0_vec = np.array(
        [epoch + params[companion+'_ttv_transit_'+str(n+1)] for n in range(len(tmids))],
        dtype=float,
    )

    # --- slow path: custom xx (plotting) or cache miss ---
    base_xx = xx if xx is not None else config.BASEMENT.data[inst]['time']
    model_flux = np.ones_like(base_xx)
    t_exp = settings['t_exp_'+inst]
    n_int = settings['t_exp_n_int_'+inst]
    width = settings['fast_fit_width']

    for n_transit, tmid in enumerate(tmids):
        if xx is None:
            ind = config.BASEMENT.data[inst][companion+'_ind_time_transit_'+str(n_transit+1)]
            xx_piecewise = config.BASEMENT.data[inst][companion+'_time_transit_'+str(n_transit+1)]
        else:
            ind = np.where((xx >= (tmid - width/2.)) & (xx <= (tmid + width/2.)))[0]
            xx_piecewise = xx[ind]

        if len(xx_piecewise) == 0:
            continue

        _tm = RoadRunnerModel('quadratic')
        if t_exp is not None and n_int is not None and n_int > 1:
            _lcids = np.zeros(len(xx_piecewise), dtype=int)
            _tm.set_data(xx_piecewise, lcids=_lcids, nsamples=[n_int], exptimes=[t_exp])
        else:
            _tm.set_data(xx_piecewise)

        model_flux_piecewise = _tm.evaluate(k, ldc, float(t0_vec[n_transit]),
                                            p, a, i, e, w)
        model_flux_piecewise = 1. + (model_flux_piecewise - 1.) * (1. - params['dil_'+inst])
        model_flux[ind] = model_flux_piecewise

    return model_flux




'''
#==============================================================================
#::: flux sub-fct: ellc phase curve hack 
#==============================================================================
#::: and here comes an ugly hack around ellc, for those who want to fit reflected light (i.e. geometric albedo) and thermal emission separately
def flux_subfct_ellc_phase_curve_hack(params, inst, companion, xx, t_exp, n_int):

    #::: a shift in the phase curve
    if (companion+'_thermal_emission_timeshift_'+inst in params):
        xx_shifted = xx - params[companion+'_thermal_emission_timeshift_'+inst]
    
    
    #::: the thermal curve evaluated at the requested time values (arbitrary scaling)
    occultation = ellc.lc( 
                      t_obs =       xx, 
                      radius_1 =    params[companion+'_radius_1'], 
                      radius_2 =    params[companion+'_radius_2'], 
                      sbratio =     1e12, #a hack to get the flux drop to 0 during occulation
                      incl =        params[companion+'_incl'], 
                      light_3 =     params['dil_'+inst] / (1.-params['dil_'+inst]),
                      t_zero =      params[companion+'_epoch'],
                      period =      params[companion+'_period'],
                      a =           params[companion+'_a'],
                      q =           params[companion+'_q'],
                      f_c =         params[companion+'_f_c'],
                      f_s =         params[companion+'_f_s'],
                      ldc_1 =       params['A_ldc_'+inst],
                      ldc_2 =       params[companion+'_ldc_'+inst],
                      gdc_1 =       0,
                      gdc_2 =       0,
                      didt =        params['didt_'+inst], 
                      domdt =       params['domdt_'+inst], 
                      rotfac_1 =    params['A_rotfac_'+inst], 
                      rotfac_2 =    params[companion+'_rotfac_'+inst], 
                      hf_1 =        params['A_hf_'+inst], #1.5, 
                      hf_2 =        params[companion+'_hf_'+inst], #1.5,
                      bfac_1 =      0,
                      bfac_2 =      0, 
                      heat_1 =      0,
                      heat_2 =      0,
                      lambda_1 =    params.get(companion+'_lambda') if params.get(companion+'_lambda') is not None else params['A_lambda'], 
                      lambda_2 =    params[companion+'_lambda'], 
                      vsini_1 =     params['A_vsini'],
                      vsini_2 =     params[companion+'_vsini'], 
                      t_exp =       t_exp,
                      n_int =       n_int,
                      grid_1 =      config.BASEMENT.settings['A_grid_'+inst],
                      grid_2 =      config.BASEMENT.settings[companion+'_grid_'+inst],
                      ld_1 =        config.BASEMENT.settings['A_ld_law_'+inst],
                      ld_2 =        config.BASEMENT.settings[companion+'_ld_law_'+inst],
                      shape_1 =     'sphere',
                      shape_2 =     'sphere',
                      spots_1 =     None, 
                      spots_2 =     None, 
                      exact_grav =  config.BASEMENT.settings['exact_grav'],
                      verbose =     False
                      )
    
    #::: the thermal curve evaluated at the requested time values (arbitrary scaling)
    thermal_curve = ellc.lc( 
                      t_obs =       xx_shifted, 
                      radius_1 =    params[companion+'_radius_1'], 
                      radius_2 =    params[companion+'_radius_2'], 
                      sbratio =     0, 
                      incl =        params[companion+'_incl'], 
                      light_3 =     params['dil_'+inst] / (1.-params['dil_'+inst]),
                      t_zero =      params[companion+'_epoch'],
                      period =      params[companion+'_period'],
                      a =           params[companion+'_a'],
                      q =           params[companion+'_q'],
                      f_c =         params[companion+'_f_c'],
                      f_s =         params[companion+'_f_s'],
                      ldc_1 =       params['A_ldc_'+inst],
                      ldc_2 =       params[companion+'_ldc_'+inst],
                      gdc_1 =       0,
                      gdc_2 =       0,
                      didt =        params['didt_'+inst], 
                      domdt =       params['domdt_'+inst], 
                      rotfac_1 =    params['A_rotfac_'+inst], 
                      rotfac_2 =    params[companion+'_rotfac_'+inst], 
                      hf_1 =        params['A_hf_'+inst], #1.5, 
                      hf_2 =        params[companion+'_hf_'+inst], #1.5,
                      bfac_1 =      0,
                      bfac_2 =      0, 
                      heat_1 =      0,
                      heat_2 =      0.1,
                      lambda_1 =    params.get(companion+'_lambda') if params.get(companion+'_lambda') is not None else params['A_lambda'], 
                      lambda_2 =    params[companion+'_lambda'], 
                      vsini_1 =     params['A_vsini'],
                      vsini_2 =     params[companion+'_vsini'], 
                      t_exp =       t_exp,
                      n_int =       n_int,
                      grid_1 =      config.BASEMENT.settings['A_grid_'+inst],
                      grid_2 =      config.BASEMENT.settings[companion+'_grid_'+inst],
                      ld_1 =        config.BASEMENT.settings['A_ld_law_'+inst],
                      ld_2 =        config.BASEMENT.settings[companion+'_ld_law_'+inst],
                      shape_1 =     'sphere',
                      shape_2 =     'sphere',
                      spots_1 =     None, 
                      spots_2 =     None, 
                      exact_grav =  config.BASEMENT.ssettings['exact_grav'],
                      verbose =     False
                      )
    
    #::: a finely sampled thermal curve (arbitray scaling; fine sampling to get the maximum)
    thermal_curve_fine = ellc.lc(
                      t_obs =       np.linspace(params[companion+'_epoch'], params[companion+'_epoch']+params[companion+'_period'], 1000), 
                      radius_1 =    params[companion+'_radius_1'], 
                      radius_2 =    params[companion+'_radius_2'], 
                      sbratio =     0,
                      incl =        params[companion+'_incl'], 
                      light_3 =     params['dil_'+inst] / (1.-params['dil_'+inst]),
                      t_zero =      params[companion+'_epoch'],
                      period =      params[companion+'_period'],
                      a =           params[companion+'_a'],
                      q =           params[companion+'_q'],
                      f_c =         params[companion+'_f_c'],
                      f_s =         params[companion+'_f_s'],
                      ldc_1 =       params['A_ldc_'+inst],
                      ldc_2 =       params[companion+'_ldc_'+inst],
                      gdc_1 =       0,
                      gdc_2 =       0,
                      didt =        params['didt_'+inst], 
                      domdt =       params['domdt_'+inst], 
                      rotfac_1 =    params['A_rotfac_'+inst], 
                      rotfac_2 =    params[companion+'_rotfac_'+inst], 
                      hf_1 =        params['A_hf_'+inst], #1.5, 
                      hf_2 =        params[companion+'_hf_'+inst], #1.5,
                      bfac_1 =      0,
                      bfac_2 =      0, 
                      heat_1 =      0,
                      heat_2 =      0.1,
                      lambda_1 =    params.get(companion+'_lambda') if params.get(companion+'_lambda') is not None else params['A_lambda'], 
                      lambda_2 =    params[companion+'_lambda'], 
                      vsini_1 =     params['A_vsini'],
                      vsini_2 =     params[companion+'_vsini'], 
                      t_exp =       t_exp,
                      n_int =       n_int,
                      grid_1 =      config.BASEMENT.settings['A_grid_'+inst],
                      grid_2 =      config.BASEMENT.settings[companion+'_grid_'+inst],
                      ld_1 =        config.BASEMENT.settings['A_ld_law_'+inst],
                      ld_2 =        config.BASEMENT.settings[companion+'_ld_law_'+inst],
                      shape_1 =     'sphere',
                      shape_2 =     'sphere',
                      spots_1 =     None, 
                      spots_2 =     None, 
                      exact_grav =  config.BASEMENT.settings['exact_grav'],
                      verbose =     False
                      )
    
#    import matplotlib.pyplot as plt
#    
#    plt.figure()
#    plt.plot(xx_shifted, occultation)
#    
#    plt.figure()
#    plt.plot(xx_shifted, thermal_curve)
    
    #::: now scale the thermal curve
    thermal_curve[ thermal_curve<1. ] = 1.
    thermal_curve -= 1.
    thermal_curve *= occultation #a hack, he occultation time series is constant 0 in the occultation and constant 1 everywhere else
    thermal_curve /= np.max(thermal_curve_fine-1) #scaled from 0 to 1
    thermal_curve *= params[companion+'_thermal_emission_amplitude_'+inst]
    
    #::: cosine approximation
#            phi = calc_phase(xx_shifted, params[companion+'_period'], params[companion+'_epoch'])
#            thermal_curve += params[companion+'_thermal_emission_'+inst] * (0.5-0.5*np.cos(phi*2*np.pi))
    
    return thermal_curve
'''

    

###############################################################################
#::: rv fct
###############################################################################
def rv_fct(params, inst, companion, xx=None, settings=None):
    '''
    ! params must be updated via update_params() before calling this function !
    '''
    if xx is None:
        xx    = config.BASEMENT.data[inst]['time']
    t_exp = config.BASEMENT.settings['t_exp_'+inst]
    n_int = config.BASEMENT.settings['t_exp_n_int_'+inst]
    
    if (params[companion+'_K'] is not None) and (params[companion+'_K'] > 0):
        # print(inst,'RV com')
        per1    = params[companion+'_period']
        tc1     = params[companion+'_epoch']
        secosw1 = params[companion+'_f_c']
        sesinw1 = params[companion+'_f_s']
        e = secosw1**2 + sesinw1**2
        w = np.arctan2(sesinw1, secosw1)   # radians; arctan2 handles e==0 cleanly

        # calculate the duration of the transit (in DAYS; transit_mask compares against time in days)
        try:
            R_star_over_a = params[companion+'_rsuma'] / (1. + params[companion+'_rr'])
            eccentricity_correction_T_tra = ( np.sqrt(1. - e**2) / ( 1. + e*np.sin(w) ) )
            b_tra = params[companion+'_cosi'] / R_star_over_a * (1. - e**2) / (1. + e*np.sin(w))
            T_tra_tot = params[companion+'_period'] / np.pi \
                        * np.arcsin( R_star_over_a \
                                    * np.sqrt( (1. + params[companion+'_rr'])**2 - b_tra**2 ) \
                                    / np.sin( np.arccos(params[companion+'_cosi'])) ) \
                        * eccentricity_correction_T_tra #in days
            T_tra_tot = 1.2 * T_tra_tot   # safety margin; RM model is ~0 off-disk anyway
        except Exception:
            # if the calculation of the duration of the transit fails, use a generous 1-day window
            T_tra_tot = 1.0

        K1 = params[companion+'_K'] * 1e3   # km/s → m/s
        tp1 = timetrans_to_timeperi(tc1, per1, e, w)
        model_rv1 = rv_drive(xx, np.array([per1, tp1, e, w, K1])) / 1e3
        model_rv2 = np.zeros_like(model_rv1)

        def transit_mask(time, period, duration, T0):
            half_period = 0.5 * period
            with np.errstate(invalid='ignore'):  # ignore NaN values
                return np.abs((time - T0 + half_period) % period - half_period) < 0.5 * duration

        # Per-RM-dataset TTV offset: user-defined <companion>_ttv_rm_<inst>
        # absorbs TTV on RM nights without simultaneous photometric coverage.
        # Backward compatible: defaults to 0 (linear ephemeris).
        _ttv_rm = params.get(companion + '_ttv_rm_' + inst)
        _ttv_rm = 0.0 if _ttv_rm is None else float(_ttv_rm)

        in_transit_mask = transit_mask(xx, per1, T_tra_tot, tc1 + _ttv_rm)
        rm = np.zeros_like(xx)
        _fw = config.BASEMENT.settings[companion+'_flux_weighted_'+inst]
        _rm_resolution = _fw if isinstance(_fw, float) and _fw > 1.0 else None
        if _fw:
            # Per-companion lambda with fallback to global A_lambda (backward compat)
            lambda_r = params.get(companion+'_lambda')
            if lambda_r is None:
                lambda_r = params.get('A_lambda')
            # Validate: RM requires lambda and transit geometry params.
            if lambda_r is None:
                raise ValueError(
                    f"RM enabled for companion '{companion}' on instrument "
                    f"'{inst}' (flux_weighted={_fw}), but no spin-orbit angle "
                    f"found. Define '{companion}_svsinicoslambda' and "
                    f"'{companion}_svsinisinlambda' (or 'A_svsinicoslambda' "
                    f"for a global angle) in params.csv."
                )
            _missing_rm = [k for k in ('_rr', '_cosi', '_rsuma')
                           if params.get(companion + k) is None]
            if _missing_rm:
                missing_names = ', '.join(companion + k for k in _missing_rm)
                raise ValueError(
                    f"RM enabled for companion '{companion}' on instrument "
                    f"'{inst}' (flux_weighted={_fw}), but transit geometry "
                    f"parameters are missing: {missing_names}. "
                    f"Add these to params.csv or move flux_weighted to the "
                    f"correct companion."
                )
            time = xx[in_transit_mask]
            rr = params[companion+'_rr']
            ar = (1+rr) / params[companion+'_rsuma']
            period = params[companion+'_period']
            t0 = params[companion+'_epoch'] + _ttv_rm
            inc = params[companion+'_incl']
            vsini = params['A_vsini']
            # xi (vmic) and zeta (vmac): use fitted value if present in params,
            # otherwise derive from empirical relations (Bruntt2010/GES, Doyle2014/GES)
            # and optionally rescale via A_vxi_scale / A_vzeta_scale (free params,
            # uniform 0.5 2.0 recommended) to account for empirical-relation uncertainty.
            _teff_rm = float(params.get('A_teff', 5500.0))
            _mstar_rm = float(params.get('A_mstar', 1.0))
            _rstar_rm = float(params.get('A_rstar', 1.0))
            _feh_rm = float(params.get('A_feh', 0.0))
            _logg_rm = float(np.log10(27420.011 * _mstar_rm / _rstar_rm**2))
            if 'A_xi' in params:
                zi = params['A_xi']
            else:
                zi = estimate_vmic(_teff_rm, _logg_rm, _feh_rm) * float(params.get('A_vxi_scale', 1.0))
            if 'A_zeta' in params:
                zeta = params['A_zeta']
            else:
                zeta = estimate_vmac(_teff_rm, _logg_rm, _feh_rm) * float(params.get('A_vzeta_scale', 1.0))
            ecc = params[companion+'_ecc']
            omega = np.rad2deg(np.mod( np.arctan2(params[companion+'_f_s'], params[companion+'_f_c']), 2*np.pi))
            u1, u2 = params['A_ldc_'+inst]   # already in u-space: update_params() converts q -> u for every instrument (fixed 2026-12-17; was converted twice)
            teff_val = _teff_rm
            if len(time) == 0:
                pass  # no data inside transit window, rm stays zero
            elif np.isnan(rr*ar*period*t0*inc*lambda_r*vsini*zi*zeta*ecc*omega*u1*u2):
                rm[in_transit_mask] = np.nan
            else:
                if t_exp != None:
                    bjdtime = time
                    ninterp = n_int
                    exptime = t_exp*24*60
                    npoints = len(bjdtime)
                    time_offsets = (np.arange(ninterp) / ninterp - (ninterp - 1.0) / (2.0 * ninterp)) / 1440.0 * exptime
                    transitbjd = bjdtime[:, None] + time_offsets
                    all_rm = get_rm_hirano2011(transitbjd.ravel(), rr, ar, period, t0, inc, ecc, omega, lambda_r, vsini, zi, zeta, u1, u2, teff=teff_val, inst=inst, resolution=_rm_resolution)
                    rm[in_transit_mask] = all_rm.reshape(npoints, ninterp).mean(axis=1)
                else:
                    rm[in_transit_mask] = get_rm_hirano2011(time, rr, ar, period, t0, inc, ecc, omega, lambda_r, vsini, zi, zeta, u1, u2, teff=teff_val, inst=inst, resolution=_rm_resolution)
            if np.isnan(np.mean(rm)):
                rm = np.zeros_like(rm)
            model_rv1 = model_rv1+rm
    else:
        model_rv1 = np.zeros_like(xx)
        model_rv2 = np.zeros_like(xx)
    
    return model_rv1, model_rv2




###############################################################################
#::: calculate external priors (e.g. stellar density and eccentricity cutoff)
###############################################################################  
def calculate_external_priors(params, debug=False):
    '''
    ! params must be updated via update_params() before calling this function !

    bounds has to be list of len(theta), containing tuples of form
    ('none'), ('uniform', lower bound, upper bound), or ('normal', mean, std)
    '''
    lnp = 0.

    #::: soft-link penalty: Gaussian prior on (param - coupled_ref) / tolerance
    for i, key in enumerate(config.BASEMENT.allkeys):
        tol = config.BASEMENT.coupled_tolerance[i]
        ref_key = config.BASEMENT.coupled_with[i]
        if isinstance(ref_key, str) and len(ref_key) > 0 and tol > 0:
            val = params.get(key)
            ref = params.get(ref_key)
            if val is not None and ref is not None and np.isfinite(float(val)) and np.isfinite(float(ref)):
                lnp -= 0.5 * ((float(val) - float(ref)) / tol) ** 2

    #::: priors on derived parameters (age, vsini, etc.)
    #    Defined in params.csv with fit=1 + normal/trunc_normal bounds;
    #    basement detects derived params and stores priors in derived_priors.
    for _dp_key, _dp_val in config.BASEMENT.derived_priors.items():
        _dp_x = params.get(_dp_key)
        if _dp_x is not None and np.isfinite(float(_dp_x)):
            if _dp_val[0] == 'normal':
                _mu, _sigma = _dp_val[1], _dp_val[2]
                lnp -= 0.5 * ((float(_dp_x) - _mu) / _sigma) ** 2
            elif _dp_val[0] == 'trunc_normal':
                _mu, _sigma, _lo, _hi = _dp_val[1], _dp_val[2], _dp_val[3], _dp_val[4]
                if _lo <= float(_dp_x) <= _hi:
                    lnp -= 0.5 * ((float(_dp_x) - _mu) / _sigma) ** 2
                else:
                    return -np.inf

    #::: midtimes linear-ephemeris prior
    if config.BASEMENT.settings.get('midtimes_file') is not None:
        for _comp, (_T_obs, _sigma) in config.BASEMENT.midtimes_data.items():
            _tc = params.get(_comp + '_epoch')
            _P  = params.get(_comp + '_period')
            if _tc is None or _P is None or _P <= 0:
                if debug: print(f'[DEBUG lnprob] -inf from midtimes prior: {_comp} epoch={_tc}, period={_P}')
                return -np.inf
            _N      = np.round((_T_obs - _tc) / _P)
            _T_pred = _tc + _N * _P
            lnp    += -0.5 * np.sum((_T_obs - _T_pred) ** 2 / _sigma ** 2)

    #::: build stellar inputs — star A (always)
    _distance = params.get('A_distance', None)
    if _distance is None:
        _parallax = params.get('A_parallax', None)
        if _parallax is not None and _parallax > 0:
            _distance = 1000.0 / _parallax   # mas → pc
    # logmstar support (EXOFASTv2 style): if A_logmstar is a free param, derive mstar from it
    # and store back into params so downstream code (density, RM, etc.) picks it up.
    _logmstar_A = params.get('A_logmstar', None)
    if _logmstar_A is not None:
        params['A_mstar'] = 10.0 ** float(_logmstar_A)
    star_A = StellarInputs(
        teff=params.get('A_teff', None),
        logg=params.get('A_logg', None),
        feh=params.get('A_feh', None),
        initfeh=params.get('A_initfeh', None),   # initial metallicity for MIST track (EXOFASTv2 style)
        rstar=params.get('A_rstar', None),
        teffsed=params.get('A_teffsed', None),   # SED-specific Teff (EXOFASTv2 style)
        rstarsed=params.get('A_rstarsed', None), # SED-specific Rstar (EXOFASTv2 style)

        mstar=params.get('A_mstar', None),
        eep=params.get('A_eep', None),     # primary MIST parameter (replaces age)
        age=params.get('A_age', None),     # legacy / non-MIST use only
        av=params.get('A_av', None),
        distance=_distance,
    )
    stars = [star_A]

    #::: build additional stars (B, C, D, ...) if present
    for _letter in 'BCDEFGHIJKLMNOPQRSTUVWXYZ':
        if params.get(f'{_letter}_rstar') is None:
            break
        # logmstar support for companion stars
        _logmstar_x = params.get(f'{_letter}_logmstar', None)
        if _logmstar_x is not None:
            params[f'{_letter}_mstar'] = 10.0 ** float(_logmstar_x)
        # Resolve per-star distance; fall back to star A's distance if not set.
        # Coupling (e.g. B_parallax coupled_with A_parallax) is already resolved
        # in params, so params.get('B_parallax') returns the A value when coupled.
        _x_distance = params.get(f'{_letter}_distance', None)
        if _x_distance is None:
            _x_parallax = params.get(f'{_letter}_parallax', None)
            if _x_parallax is not None and _x_parallax > 0:
                _x_distance = 1000.0 / _x_parallax
            else:
                _x_distance = _distance  # fall back to star A
        stars.append(StellarInputs(
            teff=params.get(f'{_letter}_teff', None),
            rstar=params.get(f'{_letter}_rstar', None),
            teffsed=params.get(f'{_letter}_teffsed', None),
            rstarsed=params.get(f'{_letter}_rstarsed', None),

            mstar=params.get(f'{_letter}_mstar', None),
            eep=params.get(f'{_letter}_eep', None),
            age=params.get(f'{_letter}_age', None),
            feh=params.get(f'{_letter}_feh', None),
            initfeh=params.get(f'{_letter}_initfeh', None),
            av=params.get(f'{_letter}_av', None),
            distance=_x_distance,
        ))

    if config.BASEMENT.settings.get('use_mist_prior', False):
        chi2, ln_ageweight = mist_chi2(
            stars,
            config={
                'mist_root': config.BASEMENT.settings.get('mist_root', None),
                'vvcrit': config.BASEMENT.settings.get('mist_vvcrit', 0.0),
                'alpha': config.BASEMENT.settings.get('mist_alpha', 0.0),
                'allowold': config.BASEMENT.settings.get('mist_allowold', False),
            },
        )
        if np.isfinite(chi2):
            lnp += -0.5 * chi2
            # Jacobian correction: transform uniform EEP prior → uniform Age prior.
            # ageweight = d(EEP)/d(Age).  EXOFASTv2 uses acceptance ratio
            # C = olddet/newdet * exp(...), so π ∝ 1/det = 1/ageweight.
            # In log-posterior: subtract ln(ageweight) to down-weight regions
            # where many EEP steps map to little age (e.g. pre-main-sequence).
            lnp -= ln_ageweight
        else:
            if debug: print(f'[DEBUG lnprob] -inf from MIST prior: chi2={chi2}')
            return -np.inf

        #::: multi-star age coupling (coevality constraint)
        #    Penalises |age_B - age_A|, |age_C - age_A|, etc.
        #    Default tolerance: 0.1 Gyr.
        _age_tol = float(config.BASEMENT.settings.get('age_couple_tolerance', 0.1))
        if _age_tol > 0 and config.BASEMENT.nstars >= 2:
            _ref_age = params.get('A_age')
            if _ref_age is not None and np.isfinite(float(_ref_age)):
                for _ltr in 'BCDEFGHIJKLMNOPQRSTUVWXYZ':
                    _comp_age = params.get(f'{_ltr}_age')
                    if _comp_age is None:
                        break
                    if np.isfinite(float(_comp_age)):
                        lnp -= 0.5 * ((float(_comp_age) - float(_ref_age)) / _age_tol) ** 2

    #::: teffsed / rstarsed soft coupling (EXOFASTv2 style)
    # Penalise SED-specific params departing from their spectroscopic counterparts.
    # teffsedfloor (default 0.02 = 2%) for Teff; fbolsedfloor (default 0.024 = 2.4%)
    # for luminosity coupling of Rstar.  All defaults match EXOFASTv2.
    # NOTE: fehsed has been permanently disabled; SED uses feh directly.
    _teffsedfloor = float(config.BASEMENT.settings.get('teffsedfloor', 0.02))
    _fbolsedfloor = float(config.BASEMENT.settings.get('fbolsedfloor', 0.024))
    for _s, _ltr in zip(stars, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        _teffsed  = params.get(f'{_ltr}_teffsed',  None)
        _teff     = params.get(f'{_ltr}_teff',     None)
        _rstarsed = params.get(f'{_ltr}_rstarsed', None)
        _rstar    = params.get(f'{_ltr}_rstar',    None)
        # Teff penalty: fractional floor (EXOFASTv2 exofast_chi2v2.pro line 888)
        if _teffsed is not None and _teff is not None and _teffsedfloor > 0:
            lnp -= 0.5 * ((_teff - _teffsed) / (_teffsedfloor * _teffsed)) ** 2
        # Luminosity penalty: L ∝ R²T⁴, fractional floor (EXOFASTv2 line 906)
        if _rstarsed is not None and _rstar is not None and _fbolsedfloor > 0:
            _teffsed_val = _teffsed if _teffsed is not None else _teff
            if _teffsed_val is not None:
                _Lstar_sed = _rstarsed**2 * _teffsed_val**4  # in solar-like units
                _Lstar     = _rstar**2    * _teff**4
                lnp -= 0.5 * ((_Lstar_sed - _Lstar) / (_fbolsedfloor * _Lstar_sed)) ** 2

    if config.BASEMENT.settings.get('use_sed_prior', False):
        sed_file = config.BASEMENT.settings.get('sed_file', None)
        if sed_file is not None and not os.path.isabs(sed_file):
            sed_file = os.path.join(config.BASEMENT.datadir, sed_file)
        # Per-star errscale: A_sed_errscale for star A, B_sed_errscale for
        # star B, etc.  Falls back to the global sed_errscale setting (default
        # 1.0) for any star without an explicit param entry.
        # For blended bands, star[0]'s errscale is used (EXOFASTv2 convention).
        _default_errscale = float(config.BASEMENT.settings.get('sed_errscale', 1.0))
        _star_letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        _errscale = np.array([
            params.get(f'{_star_letters[j]}_sed_errscale', _default_errscale)
            for j in range(len(stars))
        ])
        chi2 = sed_chi2(
            stars,
            sed_file=sed_file,
            sed_data=config.BASEMENT.sed_data,
            config={'errscale': _errscale},
        )
        if np.isfinite(chi2):
            lnp += -0.5 * chi2
        else:
            if debug: print(f'[DEBUG lnprob] -inf from SED prior: chi2={chi2}')
            return -np.inf

    if config.BASEMENT.settings.get('use_torres_prior', False):
        try:
            out = torres_constraints(star_A)
            if np.isfinite(out.chi2):
                lnp += -0.5 * out.chi2
            else:
                if debug: print(f'[DEBUG lnprob] -inf from Torres prior: chi2={out.chi2}')
                return -np.inf
        except NotImplementedError:
            if debug: print('[DEBUG lnprob] -inf from Torres prior: NotImplementedError')
            return -np.inf
    
    
    #::: constrain eccentricities to avoid ellc crashes
    for companion in config.BASEMENT.settings['companions_all']:
        '''
        The EXOFASTv2 paper (https://arxiv.org/abs/1907.09480; page 37) introduces these constrains from collisions:
        ecc < 1 - (a+R2)/R1
        and from tidal limits (optional):
        ecc < 1 - 3a/R1
        '''
        #::: avoid runaway eccentricities
        if not (params[companion+'_ecc'] < 1.):
            if debug: print(f'[DEBUG lnprob] -inf from ecc >= 1: {companion}_ecc={params[companion+"_ecc"]}')
            lnp = -np.inf

        #::: avoid collisions
        if (params.get(companion+'_rsuma') is not None) \
            and not ((params[companion+'_ecc'] < (1. - params[companion+'_rsuma']))):
            if debug: print(f'[DEBUG lnprob] -inf from collision check: {companion}_ecc={params[companion+"_ecc"]}, {companion}_rsuma={params[companion+"_rsuma"]}')
            lnp = -np.inf

        # ::: avoid tidal circularizaion
        if (params[companion+'_radius_1'] is not None) \
            and (config.BASEMENT.settings['use_tidal_eccentricity_prior'] is True) \
            and not (params[companion+'_ecc'] < (1. - 3*params[companion+'_radius_1'])):
            if debug: print(f'[DEBUG lnprob] -inf from tidal ecc check: {companion}_ecc={params[companion+"_ecc"]}, {companion}_radius_1={params[companion+"_radius_1"]}')
            lnp = -np.inf
            
            
    #::: VeVc Jacobian correction (transit-only eccentricity parameterization)
    # Corrects uniform (vcve, omega) prior to uniform (e, omega) prior.
    # |d(vcve)/de| = |(-sinω - e) / (sqrt(1-e²) · (1+e·sinω)²)|
    # Following EXOFASTv2: determinant *= |d(vcve)/de|
    # In log-posterior: lnp -= ln|d(vcve)/de|
    for companion in config.BASEMENT.settings['companions_all']:
        if params.get(companion+'_vcve') is not None:
            ecc = params[companion+'_ecc']
            omega = np.arctan2(params[companion+'_f_s'], params[companion+'_f_c'])
            if 0 < ecc < 1:
                dvcve_de = abs((-np.sin(omega) - ecc) /
                               (np.sqrt(1.0 - ecc**2) * (1.0 + ecc*np.sin(omega))**2))
                if dvcve_de > 0:
                    lnp -= np.log(dvcve_de)

    #::: Chord Jacobian correction (transit-only inclination parameterization)
    # Corrects uniform chord prior to uniform cosi prior.
    # |d(chord)/d(cosi)| = b² / (cosi · chord)
    # Following EXOFASTv2: determinant *= |d(chord)/d(cosi)|
    # In log-posterior: lnp -= ln|d(chord)/d(cosi)|
    for companion in config.BASEMENT.settings['companions_all']:
        if params.get(companion+'_chord') is not None:
            cosi = params.get(companion+'_cosi', 0.0)
            chord = params[companion+'_chord']
            rr = params[companion+'_rr']
            b_sq = (1.0 + rr)**2 - chord**2
            if b_sq > 0 and cosi > 0 and chord > 0:
                b_imp = np.sqrt(b_sq)
                dchord_dcosi = b_imp**2 / (cosi * chord)
                if dchord_dcosi > 0:
                    lnp -= np.log(dchord_dcosi)

    #::: constrain dilution to avoid ellc crashes
    for inst in config.BASEMENT.settings['inst_all']:
        if (params['dil_'+inst] > 0.999):
            if debug: print(f'[DEBUG lnprob] -inf from dilution check: dil_{inst}={params["dil_"+inst]}')
            lnp = -np.inf

    if debug and not np.isfinite(lnp):
        print(f'[DEBUG lnprob] external priors returned lnp={lnp}')
    return lnp




###############################################################################
#::: calculate lnlike
###############################################################################  

#==============================================================================
#::: Subfunction A: calculate lnlike for a detached binary
#==============================================================================
# def calculate_lnlike_detached_binary(params, inst):
#     """
#     This only works right now for the following conditions:
#         - it's a detached binary, consisting of 'A' and 'B'
#         - there are no other companions
#         - can't use hybrid baseline, hybrid errors, nor GPs for RVs
#     """  
    
#     lnlike_total = 0
    
#     #--------------------------------------------------------------------------  
#     #::: first, check and add external priors
#     #--------------------------------------------------------------------------  
#     lnprior_external = calculate_external_priors(params)   
#     lnlike_total += lnprior_external       
    
            
#     #--------------------------------------------------------------------------  
#     #::: directly catch any issues
#     #--------------------------------------------------------------------------  
#     if np.isnan(lnlike_total) or np.isinf(lnlike_total):
#         return -np.inf
    
    
#     #--------------------------------------------------------------------------  
#     #::: for all photometry instruments
#     #--------------------------------------------------------------------------   
#     key, key2 = 'flux', 'inst_phot'
    
#     for inst in config.BASEMENT.settings[key2]:
#         #::: calculate the model; if there are any NaN, return -np.inf
#         model = calculate_model(params, inst, key)
#         if any(np.isnan(model)) or any(np.isinf(model)): 
#             return -np.inf
        
#         #::: calculate errors, baseline and stellar variability
#         yerr_w = calculate_yerr_w(params, inst, key)
#         baseline = calculate_baseline(params, inst, key, model=model, yerr_w=yerr_w)
#         stellar_var = calculate_stellar_var(params, inst, key, model=model, baseline=baseline, yerr_w=yerr_w)
        
#         #::: calculate residuals and inv_simga2
#         residuals = config.BASEMENT.data[inst][key] - model - baseline - stellar_var
#         if any(np.isnan(residuals)): 
#             return -np.inf
#         inv_sigma2_w = 1./yerr_w**2
        
#         #::: calculate lnlike
#         lnlike_total += -0.5*(np.sum((residuals)**2 * inv_sigma2_w - np.log(inv_sigma2_w/2./np.pi))) #use np.sum to catch any nan and then set lnlike to nan
    
    
#     #--------------------------------------------------------------------------  
#     #::: for all RV instruments
#     #--------------------------------------------------------------------------   
#     for inst in config.BASEMENT.settings['inst_rv']:
#         key = 'rv12'
        
#         #::: calculate the models; if there are any NaN, return -np.inf
#         model_rv1, model_rv2 = calculate_model(params, inst, 'rv12')
#         if any(np.isnan(model_rv1*model_rv2)) or any(np.isinf(model_rv1*model_rv2)): 
#             return -np.inf
        
#         #::: calculate errors, baseline and stellar variability
#         yerr_w = calculate_yerr_w(params, inst, key)
#         baseline = calculate_baseline(params, inst, key, model=model, yerr_w=yerr_w)
#         stellar_var = calculate_stellar_var(params, inst, key, model=model, baseline=baseline, yerr_w=yerr_w)
        
#         #::: calculate residuals and inv_simga2
#         residuals = config.BASEMENT.data[inst][key] - model - baseline - stellar_var
#         if any(np.isnan(residuals)): 
#             return -np.inf
#         inv_sigma2_w = 1./yerr_w**2
        
#         #::: calculate lnlike
#         lnlike_total += -0.5*(np.sum((residuals)**2 * inv_sigma2_w - np.log(inv_sigma2_w/2./np.pi))) #use np.sum to catch any nan and then set lnlike to nan
    


#==============================================================================
#::: calculate all instruments linked (for stellar variability)
#==============================================================================
def calculate_lnlike_total(params, debug=False):

    lnlike_total = 0

    #--------------------------------------------------------------------------
    #::: first, check and add external priors
    #--------------------------------------------------------------------------
    lnprior_external = calculate_external_priors(params, debug=debug)
    lnlike_total += lnprior_external


    #--------------------------------------------------------------------------
    #::: directly catch any issues
    #--------------------------------------------------------------------------
    if np.isnan(lnlike_total) or np.isinf(lnlike_total):
        if debug: print(f'[DEBUG lnprob] -inf after external priors (lnprior={lnprior_external})')
        return -np.inf
    
    
    #--------------------------------------------------------------------------
    #::: SED-only mode: skip transit/RV likelihood
    #--------------------------------------------------------------------------
    if config.BASEMENT.settings.get('fit_sed_only', False):
        return lnlike_total

    #--------------------------------------------------------------------------
    #::: for all instruments
    #--------------------------------------------------------------------------
    for key, key2 in zip(['flux', 'rv', 'rv2'], ['inst_phot', 'inst_rv', 'inst_rv2']):      
        """
        Fitting detached binaries (with rv2 and inst_rv2) only works under the following conditions:
            - it's a detached binary, consisting of only 'A' and 'B'
            - the host's RV signal is given in the inst_rv file
            - the companion's RV signal is given in the inst_rv2 file
            - there are no other companions
            - can't use hybrid baseline, hybrid errors, nor GPs for RVs
            - the sample baseline and sample errors for RVs should be coupled
        """  
        
        #--------------------------------------------------------------------------       
        #::: CASE 1)
        #::: flux/rv stellar variability in FCTs --> can be calculated per inst (only GP needs to know about all other instruments) 
        #::: all flux/rv baselines in FCTs
        # TODO Qué?! An offset or a hybrid spline or polynomial also needs to know all other instruments!
        #-------------------------------------------------------------------------- 
        if ( config.BASEMENT.settings['stellar_var_'+key] in FCTs ) and all( [config.BASEMENT.settings['baseline_'+key+'_'+inst] in FCTs for inst in config.BASEMENT.settings[key2]] ):
#            print('CASE 1')
            for inst in config.BASEMENT.settings[key2]:
                
                #::: calculate the model; if there are any NaN, return -np.inf
                model = calculate_model(params, inst, key)
                if any(np.isnan(model)) or any(np.isinf(model)):
                    if debug: print(f'[DEBUG lnprob] -inf from NaN/Inf in model: inst={inst}, key={key}')
                    return -np.inf

                #::: calculate errors, baseline and stellar variability
                yerr_w = calculate_yerr_w(params, inst, key)
                if np.any(yerr_w <= 0.):  # σ_total² ≤ 0 (invalid jittervar/variance)
                    if debug: print(f'[DEBUG lnprob] -inf from yerr_w <= 0: inst={inst}, key={key}, min(yerr_w)={np.min(yerr_w)}')
                    return -np.inf
                baseline = calculate_baseline(params, inst, key, model=model, yerr_w=yerr_w)
                stellar_var = calculate_stellar_var(params, inst, key, model=model, baseline=baseline, yerr_w=yerr_w)

                #::: calculate residuals and inv_simga2
                residuals = config.BASEMENT.data[inst][key] - model - baseline - stellar_var
                if any(np.isnan(residuals)):
                    if debug: print(f'[DEBUG lnprob] -inf from NaN in residuals: inst={inst}, key={key}')
                    return -np.inf
                inv_sigma2_w = 1./yerr_w**2
                
                #::: calculate lnlike
                lnlike_total += -0.5*(np.sum((residuals)**2 * inv_sigma2_w - np.log(inv_sigma2_w/2./np.pi))) #use np.sum to catch any nan and then set lnlike to nan
            
                
                
        #--------------------------------------------------------------------------  
        #::: CASES 2a) and 2b)
        #::: stellar variability in FCTs --> can be calculated per inst (only GP needs to know about all other instruments) 
        #::: baseline in FCTs or in GPs
        #::: then DO NOT calculate the residuals via flux - gp.predict
        #::: but use gp.log_likelihood instead
        #--------------------------------------------------------------------------  
        elif ( config.BASEMENT.settings['stellar_var_'+key] in FCTs ) and any( [config.BASEMENT.settings['baseline_'+key+'_'+inst] in GPs for inst in config.BASEMENT.settings[key2]] ):
#            print('CASE 2')
            for inst in config.BASEMENT.settings[key2]:
                
                #::: calculate the model; if there are any NaN, return -np.inf
                model = calculate_model(params, inst, key)
                if any(np.isnan(model)) or any(np.isinf(model)):
                    if debug: print(f'[DEBUG lnprob] -inf from NaN/Inf in model (case 2): inst={inst}, key={key}')
                    return -np.inf


                #::: if that baseline is in FCTs
                if ( config.BASEMENT.settings['baseline_'+key+'_'+inst] in FCTs ):
#                    print('CASE 2a')
                    
                    #::: calculate errors, baseline and stellar variability
                    yerr_w = calculate_yerr_w(params, inst, key)
                    baseline = calculate_baseline(params, inst, key, model=model, yerr_w=yerr_w)
                    stellar_var = calculate_stellar_var(params, inst, key, model=model, baseline=baseline, yerr_w=yerr_w)
                    
                    #::: calculate residuals and inv_simga2
                    residuals = config.BASEMENT.data[inst][key] - model - baseline - stellar_var
                    if any(np.isnan(residuals)): raise ValueError('There are NaN in the residuals. Something horrible happened.')
                    inv_sigma2_w = 1./yerr_w**2
                    
                    #::: calculate lnlike
                    lnlike_total += -0.5*(np.sum((residuals)**2 * inv_sigma2_w - np.log(inv_sigma2_w/2./np.pi))) #use np.sum to catch any nan and then set lnlike to nan


                #::: if that baseline is in GPs
                elif ( config.BASEMENT.settings['baseline_'+key+'_'+inst] in GPs ):
#                    print('CASE 2b')
                
                    #::: calculate the errors and stellar variability (assuming baseline=0.)
                    yerr_w = calculate_yerr_w(params, inst, key)
                    stellar_var = calculate_stellar_var(params, inst, key, model=model, baseline=0., yerr_w=yerr_w)
                
                    #::: calculate the baseline's gp.log_likelihood (instead of evaluating the gp)
                    x = config.BASEMENT.data[inst]['time'] #pointer!
                    y = config.BASEMENT.data[inst][key] - model - stellar_var
                    gp = baseline_get_gp(params, inst, key)
                    try:
                        gp.compute(x, yerr=yerr_w)
                        lnlike_total += gp.log_likelihood(y)
                    except Exception as _e:
                        if debug: print(f'[DEBUG lnprob] -inf from GP baseline failure: inst={inst}, key={key}, error={_e}')
                        return -np.inf
                    
                    
                else:
                    raise ValueError('Kaput.')
                    
                    
                
        #--------------------------------------------------------------------------       
        #::: CASE 3) 
        #::: stellar variability in GPs
        #::: baseline in FCTs
        #::: do stuff
        #-------------------------------------------------------------------------- 
        elif ( config.BASEMENT.settings['stellar_var_'+key] in GPs ):
#            print('CASE 3')
            y, yerr_w = [], []
            for inst in config.BASEMENT.settings[key2]:
                
                #::: calculate the model. if there are any NaN, return -np.inf
                model_i = calculate_model(params, inst, key)
                if any(np.isnan(model_i)) or any(np.isinf(model_i)):
                    if debug: print(f'[DEBUG lnprob] -inf from NaN/Inf in model (case 3): inst={inst}, key={key}')
                    return -np.inf
                               
                #::: calculate the errors and baseline
                yerr_w_i = calculate_yerr_w(params, inst, key)
                baseline_i = calculate_baseline(params, inst, key, model=model_i, yerr_w=yerr_w_i)
                residuals_i = config.BASEMENT.data[inst][key] - model_i - baseline_i

                y += list(residuals_i)
                yerr_w += list(yerr_w_i)
                
            #::: sort in time
            ind_sort = config.BASEMENT.data[key2]['ind_sort']
            x = 1.*config.BASEMENT.data[key2]['time']
            y = np.array(y)[ind_sort]
            yerr = np.array(yerr_w)[ind_sort]  
            
            #::: calculate the stellar variability's gp.log_likelihood (instead of evaluating the gp)
            gp = stellar_var_get_gp(params, key)
            try:
                gp.compute(x, yerr=yerr)
                lnlike_total += gp.log_likelihood(y)
            except Exception as _e:
                if debug: print(f'[DEBUG lnprob] -inf from stellar var GP failure: key={key}, error={_e}')
                return -np.inf
            
            
                
        #--------------------------------------------------------------------------       
        #::: CASE 4) 
        #::: stellar variability in GPs
        #::: baseline in GPs
        #::: raise an error
        #--------------------------------------------------------------------------  
        elif ( config.BASEMENT.settings['stellar_var_'+key] in GPs )\
           and any( [config.BASEMENT.settings['baseline_'+key+'_'+inst] in GPs for inst in config.BASEMENT.settings[key2]] ):
            raise KeyError('Currently you cannot use a GP for stellar variability and a GP for the baseline at the same time.')

                    
            
    #--------------------------------------------------------------------------
    #::: Doppler Tomography (DT)
    #::: for each DT instrument compute Beatty2015/Eastman2017 chi^2
    #--------------------------------------------------------------------------
    _dt_insts = config.BASEMENT.settings.get('inst_dt', [])
    if _dt_insts:
        from .dt.core import dopptom_chi2
        from .utils.quadld import quadld
        # Use the first photometric companion as the planet (single-planet DT
        # is the only supported mode at the moment).
        if not config.BASEMENT.settings['companions_phot']:
            if debug: print('[DEBUG lnprob] -inf: inst_dt set but companions_phot empty')
            return -np.inf
        companion = config.BASEMENT.settings['companions_phot'][0]

        # Derive stellar logg in cgs from A_mstar, A_rstar
        _Msun_kg = 1.989e30; _Rsun_m = 6.957e8; _G_si = 6.674e-11
        try:
            _mstar = float(params['A_mstar'])
            _rstar = float(params['A_rstar'])
            g_cgs = _G_si * _mstar * _Msun_kg / (_rstar * _Rsun_m) ** 2 * 100.0
            logg_dt = float(np.log10(g_cgs))
        except Exception:
            if debug: print('[DEBUG lnprob] -inf from DT logg derivation')
            return -np.inf
        teff_dt = float(params.get('A_teff', np.nan))
        feh_dt  = float(params.get('A_feh',  0.0))

        # Geometric quantities
        rsuma_b = params.get(companion + '_rsuma')
        if rsuma_b is None or not np.isfinite(rsuma_b) or rsuma_b <= 0:
            if debug: print('[DEBUG lnprob] -inf from DT: invalid rsuma')
            return -np.inf
        rr_b = float(params[companion + '_rr'])
        ar_b = (1.0 + rr_b) / float(rsuma_b)
        cosi_b = float(params[companion + '_cosi'])
        # ecc/omega from sqrt(e)cos w, sqrt(e)sin w
        _fc = float(params[companion + '_f_c'])
        _fs = float(params[companion + '_f_s'])
        e_b = _fc * _fc + _fs * _fs
        w_b = float(np.mod(np.arctan2(_fs, _fc), 2 * np.pi))
        tc_b = float(params[companion + '_epoch'])
        per_b = float(params[companion + '_period'])
        # Spin–orbit angle.  allesfast convention stores lambda in DEGREES
        # (both companion_lambda and A_lambda, derived from svsini params
        # in update_params); dopptom_chi2 expects RADIANS.
        _lam_deg = params.get(companion + '_lambda')
        if _lam_deg is None:
            _lam_deg = params.get('A_lambda')
        if _lam_deg is None:
            _lam_deg = 0.0
        lam_b = float(_lam_deg) * np.pi / 180.0

        # vsini in km/s (allesfast stores in km/s already)
        vsini_kms = float(params.get('A_vsini', 0.0))

        for inst in _dt_insts:
            band = config.BASEMENT.settings.get(f'dt_ld_band_{inst}', 'V')
            u1, u2 = quadld(logg_dt, teff_dt, feh_dt, band)
            if not (np.isfinite(u1) and np.isfinite(u2)):
                if debug: print(f'[DEBUG lnprob] -inf from DT LD nan: inst={inst}')
                return -np.inf
            vline = float(params.get(f'A_vline_{inst}', np.nan))
            errs  = float(params.get(f'A_dt_errscale_{inst}', 1.0))
            dt_chi2 = dopptom_chi2(
                config.BASEMENT.dt_data[inst],
                tc=tc_b, period=per_b, e=e_b, omega=w_b,
                cosi=cosi_b, k=rr_b, ar=ar_b, lam=lam_b,
                u1=float(u1), u2=float(u2),
                vsini=vsini_kms, vline=vline, errscale=errs,
            )
            if not np.isfinite(dt_chi2):
                if debug: print(f'[DEBUG lnprob] -inf from DT chi2: inst={inst}')
                return -np.inf
            lnlike_total += -0.5 * dt_chi2

    #--------------------------------------------------------------------------
    #::: again, catch any issues
    #--------------------------------------------------------------------------
    if np.isnan(lnlike_total) or np.isinf(lnlike_total):
        if debug: print(f'[DEBUG lnprob] -inf at final check: lnlike_total={lnlike_total}')
        return -np.inf


    return lnlike_total


    
#==============================================================================
#::: calculate all instruments separately 
#::: (only possible if no stellar variability GP is involved)
#==============================================================================
#def calculate_lnlike(params, inst, key):
#        
#    #::: calculate the model. if there are any NaN, return -np.inf
#    model = calculate_model(params, inst, key)
#    if any(np.isnan(model)) or any(np.isinf(model)):
#        return -np.inf
#            
#    #--------------------------------------------------------------------------       
#    #::: CASE 3) 
#    #::: if no stellar variability GP and
#    #::: no baseline GP,
#    #::: then calculate lnlike manually
#    #--------------------------------------------------------------------------  
#    elif ( config.BASEMENT.settings['stellar_var_'+key] not in GPs ) \
#        and (config.BASEMENT.settings['baseline_'+key+'_'+inst] not in GPs ):
#        
#        yerr_w = calculate_yerr_w(params, inst, key)
#        baseline = calculate_baseline(params, inst, key, model=model, yerr_w=yerr_w)
#        
#        residuals = config.BASEMENT.data[inst][key] - model - baseline
#        inv_sigma2_w = 1./yerr_w**2
#        
#        lnlike = -0.5*(np.sum((residuals)**2 * inv_sigma2_w - np.log(inv_sigma2_w/2./np.pi))) #use np.sum to catch any nan and then set lnlike to nan
#    
#        if any(np.isnan(residuals)):
#            raise ValueError('There are NaN in the residuals. Something horrible happened.')
#    
#    
#    #--------------------------------------------------------------------------  
#    #::: CASE 4)
#    #::: if no stellar variability GP and
#    #::: baseline GP, 
#    #::: then DO NOT calculate the residuals via flux - gp.predict
#    #::: but use gp.log_likelihood instead
#    #--------------------------------------------------------------------------  
#    else:
#        x = config.BASEMENT.data[inst]['time']
#        y = config.BASEMENT.data[inst][key] - model
#        yerr_w = calculate_yerr_w(params, inst, key)
#        gp = baseline_get_gp(params, inst, key)
#        try:
#            gp.compute(x, yerr=yerr_w)
#            lnlike = gp.log_likelihood(y)
#        except:
#            lnlike = -np.inf
#        
#        
#    return lnlike
    
    
    

###############################################################################
#::: calculate yerr
############################################################################### 
def calculate_yerr_w(params, inst, key):
    '''
    Returns:
    --------
    yerr_w : array of float
        the weighted yerr
    '''
    if inst in config.BASEMENT.settings['inst_phot']:
        if params.get('variance_'+key+'_'+inst) is not None:
            # EXOFASTv2-style: σ_total² = σ_measured² + variance  (variance can be negative)
            # invalid if any point has σ_total² ≤ 0 → return zeros → caller returns -inf
            var = params['variance_'+key+'_'+inst]
            sigma2 = config.BASEMENT.data[inst]['white_noise_'+key]**2 + var
            if np.any(sigma2 <= 0.):
                return np.zeros(len(sigma2))
            yerr_w = np.sqrt(sigma2)
        else:
            # legacy: multiplicative error-scaling model
            yerr_w = config.BASEMENT.data[inst]['err_scales_'+key] * params['err_'+key+'_'+inst]
    elif (inst in config.BASEMENT.settings['inst_rv']) or (inst in config.BASEMENT.settings['inst_rv2']):
        if params.get('jittervar_'+key+'_'+inst) is not None:
            # EXOFASTv2-style: σ_total² = σ_w² + jittervar  (jittervar can be negative)
            # invalid if any point has σ_total² ≤ 0 → return zeros → caller returns -inf
            jittervar = params['jittervar_'+key+'_'+inst]
            sigma2 = config.BASEMENT.data[inst]['white_noise_'+key]**2 + jittervar
            if np.any(sigma2 <= 0.):
                return np.zeros(len(sigma2))
            yerr_w = np.sqrt(sigma2)
        else:
            # legacy: additive jitter (always positive)
            yerr_w = np.sqrt( config.BASEMENT.data[inst]['white_noise_'+key]**2 + params['jitter_'+key+'_'+inst]**2 )
    return yerr_w


        

###############################################################################
#::: calculate residuals
# TODO DEPRECATED
###############################################################################  
# def calculate_residuals(params, inst, key):
#     '''
#     Note:
#     -----
#     No 'xx' here, because residuals can only be calculated on given data
#     (not on an arbitrary xx grid)
#     '''       
#     model = calculate_model(params, inst, key)
#     baseline = calculate_baseline(params, inst, key, model=model)
#     residuals = config.BASEMENT.data[inst][key] - model - baseline
#     return residuals


    

###############################################################################
#::: calculate model
###############################################################################      
def calculate_model(params, inst, key, xx=None, settings=None):

    if settings is None:
        settings = config.BASEMENT.settings

    if key=='flux':
        depth = 0.
        for companion in settings['companions_phot']:
            depth += ( 1. - flux_fct(params, inst, companion, xx=xx, settings=settings) )
        model_flux = 1. - depth
        return model_flux
    
    elif key=='rv':
        model_rv = 0.
        for companion in settings['companions_rv']:
            model_rv += rv_fct(params, inst, companion, xx=xx, settings=settings)[0]
            # RV signal measured from the host/primary (caused by a specific companion's gravity)
        # Global long-term RV trend (shared across instruments; EXOFASTv2-style)
        _slope = params.get('A_rv_slope', None)
        _quad  = params.get('A_rv_quad',  None)
        if _slope is not None or _quad is not None:
            _xx = xx if xx is not None else config.BASEMENT.data[inst]['time']
            _dt = _xx - config.BASEMENT.rv_t0
            if _slope is not None:
                model_rv += _slope * _dt
            if _quad is not None:
                model_rv += _quad * _dt**2
        return model_rv
    
    elif key=='rv2':
        model_rv2 = 0.
        for companion in settings['companions_rv']:
            model_rv2 += rv_fct(params, inst, companion, xx=xx, settings=settings)[1] 
            # RV_2 signal measured from the companion/secondary (caused by the host's gravity)
        return model_rv2
    
    elif key=='rv12':
        model_rv = 0.
        model_rv2 = 0.
        for companion in settings['companions_rv']:
            model_rv_temp, model_rv2_temp = rv_fct(params, inst, companion, xx=xx, settings=settings) 
            model_rv += model_rv_temp
            model_rv2 += model_rv2_temp
            # RV signal measured from the host/primary (caused by a sepcific companion's gravity)
            # RV_2 signal measured from the companion/secondary (caused by the host's gravity)
        return model_rv, model_rv2
    
    elif (key=='centdx') | (key=='centdy'):
        raise ValueError("Fitting for 'centdx' and 'centdy' not yet implemented.")
        #TODO
        
    else:
        raise ValueError("Variable 'key' has to be 'flux', 'rv', 'centdx', or 'centdy'.")




###############################################################################
#::: calculate baseline
############################################################################### 
        
#==============================================================================
#::: calculate baseline: main
#==============================================================================
def calculate_baseline(params, inst, key, model=None, yerr_w=None, xx=None):

    '''
    Inputs:
    -------
    params : dict
        ...
    inst : str
        ...
    key : str
        ...
    model = array of float (optional; default=None)
        ...
    xx : array of float (optional; default=None)
        if given, evaluate the baseline fit on the xx values 
        (e.g. a finer time grid for plotting)
        else, it's the same as data[inst]['time'] or data[inst]['custom_series']
        
    Returns: 
    --------
    baseline : array of float
        the baseline evaluate on the grid x (or xx, if xx!=None)
    '''
    
    if model is None: 
        model = calculate_model(params, inst, key, xx=None) #the model has to be evaluated on the time grid

    if yerr_w is None: 
        yerr_w = calculate_yerr_w(params, inst, key)
        
    if config.BASEMENT.settings['baseline_'+key+'_'+inst+'_against'] == 'time':
        x = config.BASEMENT.data[inst]['time']
    elif config.BASEMENT.settings['baseline_'+key+'_'+inst+'_against'] == 'custom_series':
        x = config.BASEMENT.data[inst]['custom_series']
    else:
        raise KeyError("The setting 'baseline_'+key+'_'+inst+'_against must be one of ['time','custom_series'].")
        
    y = config.BASEMENT.data[inst][key] - model
    
    if xx is None:  
        xx = 1.*x
    '''
    x : array of float
        time stamps of the data
    y : array of float
        y = data_y - model_y
        i.e., the values that you want to constrain the baseline on
    yerr_w : array of float
        the weighted yerr
    yerr_weights : array of float
        normalized error weights on y
    '''
    
    baseline_method = config.BASEMENT.settings['baseline_'+key+'_'+inst]
    
    return baseline_switch[baseline_method](x, y, yerr_w, xx, params, inst, key)



#==============================================================================
#::: calculate baseline: hybrid_offset (like Gillon+2012, but only remove mean offset)
#==============================================================================
def baseline_hybrid_offset(*args):
    x, y, yerr_w, xx, params, inst, key = args
    yerr_weights = yerr_w/np.nanmean(yerr_w)
    weights = 1./yerr_weights
    ind = np.isfinite(y) #np.average can't handle NaN
    return np.average(y[ind], weights=weights[ind]) * np.ones_like(xx)
 

    
#==============================================================================
#::: calculate baseline: hybrid_poly (like Gillon+2012)
#==============================================================================   
def baseline_hybrid_poly(*args):
    x, y, yerr_w, xx, params, inst, key = args
    polyorder = int(config.BASEMENT.settings['baseline_'+key+'_'+inst][-1])
    xx = (xx - x[0])/x[-1] #polyfit needs the xx-axis scaled to [0,1], otherwise it goes nuts
    x = (x - x[0])/x[-1] #polyfit needs the x-axis scaled to [0,1], otherwise it goes nuts
    if polyorder>=0:
        yerr_weights = yerr_w/np.nanmean(yerr_w)
        weights = 1./yerr_weights
        ind = np.isfinite(y) #polyfit can't handle NaN
        params_poly = poly.polyfit(x[ind],y[ind],polyorder,w=weights[ind]) #WARNING: returns params in reverse order than np.polyfit!!!
        baseline = poly.polyval(xx, params_poly) #evaluate on xx (!)
    else:
        raise ValueError("'polyorder' has to be > 0.")
        
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots()
    # ax.plot(x,y,'b.')
    # ax.plot(xx,baseline,'r-', lw=2)
    # ax.set(xlim=[np.min(xx), 2.458332e6])
    # plt.show()
    # input('press enter to continue')
    return baseline    



#==============================================================================
#::: calculate baseline: hybrid_spline (like Gillon+2012, but with a cubic spline)
#==============================================================================
def baseline_hybrid_spline(*args):
    x, y, yerr_w, xx, params, inst, key = args
    yerr_weights = yerr_w/np.nanmean(yerr_w)
    weights = 1./yerr_weights
    ind = np.isfinite(y) #mask NaN
    spl = UnivariateSpline(x[ind],y[ind],w=weights[ind],s=np.sum(weights[ind]))
    baseline = spl(xx) #evaluate on xx (!)
    
#    if any(np.isnan(baseline)):
    # import matplotlib.pyplot as plt
    # print('x:\n', x[0:5], '\n in range:', np.min(x), np.median(x), np.max(x), '\n Nall=', len(x), ' Nvalid=', len(np.isfinite(x)))
    # print('xx:\n', xx[0:5], '\n in range:', np.min(xx), np.median(xx), np.max(xx), '\n Nall=', len(xx), ' Nvalid=', len(np.isfinite(xx)))
    # print('y:\n', y[0:5], '\n in range:', np.min(y), np.median(y), np.max(y), '\n Nall=', len(y), ' Nvalid=', len(np.isfinite(y)))
    # print('weights:\n', weights[0:5], '\n in range:', np.min(weights), np.median(weights), np.max(weights), '\n Nall=', len(weights), ' Nvalid=', len(np.isfinite(weights)))
    # print('baseline:\n', baseline[0:5], '\n in range:', np.min(baseline), np.median(baseline), np.max(baseline), '\n Nall=', len(baseline), ' Nvalid=', len(np.isfinite(baseline)))
    # fig, ax = plt.subplots()
    # ax.plot(x,y,'b.')
    # ax.plot(xx,baseline,'r-', lw=2)
    # ax.set(xlim=[np.min(xx), 2.458332e6])
    # plt.show()
    # input('press enter to continue')
    
    return baseline   



#==============================================================================
#::: calculate baseline: hybrid_spline 
#::: (like Gillon+2012, but with a cubic spline, here with a manually given s value)
#==============================================================================
def baseline_hybrid_spline_s(*args):
    x, y, yerr_w, xx, params, inst, key = args
    yerr_weights = yerr_w/np.nanmean(yerr_w)
    weights = 1./yerr_weights
    ind = np.isfinite(y) #mask NaN
    spl = UnivariateSpline(x[ind],y[ind],w=weights[ind],
                           s=float(config.BASEMENT.settings['baseline_'+key+'_'+inst+'_args']))
    baseline = spl(xx) #evaluate on xx (!)
    
    return baseline   

class CustomTerm(terms.Term):
    parameter_names = ("log_B", "log_C", "log_L", "log_P")
    # parameter_names = ("log_a", "log_b", "log_c", "log_P")

    def get_real_coefficients(self, params):
        log_B, log_C, log_L, log_P = params
        log_a = log_B
        log_b = log_C
        log_c = -log_L

        b = np.exp(log_b)
        return (
            np.exp(log_a) * (1.0 + b) / (2.0 + b), np.exp(log_c),
        )

    def get_complex_coefficients(self, params):
        log_B, log_C, log_L, log_P = params
        log_a = log_B
        log_b = log_C
        log_c = -log_L
        b = np.exp(log_b)
        return (
            np.exp(log_a) / (2.0 + b), 0.0,
            np.exp(log_c), 2*np.pi*np.exp(-log_P),
        )
    
#==============================================================================
#::: calculate baseline: hybrid_GP (like Gillon+2012, but with a GP)
#==============================================================================           
def baseline_hybrid_GP(*args):
    x, y, yerr_w, xx, params, inst, key = args
    
    if celerite_version == 2:
        kernel = terms.Matern32Term(log_sigma=1., log_rho=1.)
        gp = celerite.GP(kernel, mean=np.nanmean(y)) 
    elif celerite_version == 1:
        kernel = terms.Matern32Term(log_sigma=1., log_rho=1.)
        gp = celerite.GP(kernel, mean=np.nanmean(y)) 
    else:
        raise ImportError('You have come too far; you need celerite or celerite2 to do what you want to do.')
    gp.compute(x, yerr=yerr_w) #constrain on x/y/yerr
     
    def neg_log_like(gp_params, y, gp): #TODO: this is not yet suited for celerite2
        gp.set_parameter_vector(gp_params)
        return -gp.log_likelihood(y)
    
    def grad_neg_log_like(gp_params, y, gp): #TODO: this is not yet suited for celerite2
        gp.set_parameter_vector(gp_params)
        return -gp.grad_log_likelihood(y)[1]
    
    initial_params = gp.get_parameter_vector()
    bounds = gp.get_parameter_bounds()
    soln = minimize(neg_log_like, initial_params, jac=grad_neg_log_like,
                    method="L-BFGS-B", bounds=bounds, args=(y, gp))
    gp.set_parameter_vector(soln.x)
    
    baseline = gp_predict_in_chunks(gp, y, xx)[0]
#    baseline = gp.predict(y, xx)[0] #constrain on x/y/yerr, evaluate on xx (!)
    return baseline 



#==============================================================================
#::: calculate baseline: sample_offset
########################################################################### 
def baseline_sample_offset(*args):
    x, y, yerr_w, xx, params, inst, key = args
    return params['baseline_offset_'+key+'_'+inst] * np.ones_like(xx)
        


#==============================================================================
#::: calculate baseline: sample_linear
#============================================================================== 
def baseline_sample_linear(*args):
    x, y, yerr_w, xx, params, inst, key = args
    xx_norm = (xx-x[0]) / (x[-1]-x[0])
    return params['baseline_slope_'+key+'_'+inst] * xx_norm + params['baseline_offset_'+key+'_'+inst]
        
#==============================================================================
#::: calculate baseline: sample_quad
#============================================================================== 
def baseline_sample_quad(*args):
    x, y, yerr_w, xx, params, inst, key = args
    xx_norm = (xx-x[0]) / (x[-1]-x[0])
    return params['baseline_quad_'+key+'_'+inst] * xx_norm**2 + params['baseline_slope_'+key+'_'+inst] * xx_norm + params['baseline_offset_'+key+'_'+inst]
    
#==============================================================================
#::: calculate baseline: sample_GP
#============================================================================== 
def baseline_sample_GP(*args):
    x, y, yerr_w, xx, params, inst, key = args
    gp = baseline_get_gp(params, inst, key)
    gp.compute(x, yerr=yerr_w)
    baseline = gp_predict_in_chunks(gp, y, xx)[0]
#    baseline = gp.predict(y, xx)[0]
    
#    baseline2 = gp.predict(y, x)[0]
#    plt.figure()
#    plt.plot(x,y,'k.', color='grey')
#    plt.plot(xx,baseline,'r-', lw=2)
#    plt.plot(x,baseline2,'ro', lw=2)
#    plt.title(inst+' '+key+' '+str(gp.get_parameter_vector()))
#    plt.show()
#    raw_input('press enter to continue')
    
    return baseline



#==============================================================================
#::: calculate baseline: get GP kernel
#============================================================================== 
def baseline_get_gp(params, inst, key):
    
    #::: kernel
    if config.BASEMENT.settings['baseline_'+key+'_'+inst] == 'sample_GP_real':
        kernel = terms.RealTerm(log_a=params['baseline_gp_real_lna_'+key+'_'+inst], 
                                log_c=params['baseline_gp_real_lnc_'+key+'_'+inst])
        
    elif config.BASEMENT.settings['baseline_'+key+'_'+inst] == 'sample_GP_complex':
        kernel = terms.ComplexTerm(log_a=params['baseline_gp_complex_lna_'+key+'_'+inst], 
                                log_b=params['baseline_gp_complex_lnb_'+key+'_'+inst], 
                                log_c=params['baseline_gp_complex_lnc_'+key+'_'+inst], 
                                log_d=params['baseline_gp_complex_lnd_'+key+'_'+inst])
                  
    elif config.BASEMENT.settings['baseline_'+key+'_'+inst] == 'sample_GP_Matern32':
        kernel = terms.Matern32Term(log_sigma=params['baseline_gp_matern32_lnsigma_'+key+'_'+inst], 
                                    log_rho=params['baseline_gp_matern32_lnrho_'+key+'_'+inst])
        
    elif config.BASEMENT.settings['baseline_'+key+'_'+inst] == 'sample_GP_SHO':
        kernel = terms.SHOTerm(log_S0=params['baseline_gp_sho_lnS0_'+key+'_'+inst], 
                               log_Q=params['baseline_gp_sho_lnQ_'+key+'_'+inst],
                               log_omega0=params['baseline_gp_sho_lnomega0_'+key+'_'+inst])   

    elif config.BASEMENT.settings['baseline_'+key+'_'+inst] =='sample_GP_custom':
        kernel = CustomTerm(log_B=params['baseline_gp_custom_lnB_'+key+'_'+inst],
                            log_C=params['baseline_gp_custom_lnC_'+key+'_'+inst],
                            log_L=params['baseline_gp_custom_lnL_'+key+'_'+inst],
                            log_P=params['baseline_gp_custom_lnP_'+key+'_'+inst])
    else: 
        KeyError('GP settings and params do not match.')
    
    #::: GP and mean (simple offset)  
    if 'baseline_gp_offset_'+key+'_'+inst in params:
        gp = celerite.GP(kernel, mean=params['baseline_gp_offset_'+key+'_'+inst], fit_mean=True)
    else:
        gp = celerite.GP(kernel, mean=0.) #mean=0. because it is the mean of the residuals, as the GP is applied to the residuals
        
    return gp



#==============================================================================
#::: calculate baseline: none
#============================================================================== 
def baseline_none(*args):
    x, y, yerr_w, xx, params, inst, key = args
    return np.zeros_like(xx)



#==============================================================================
#::: calculate baseline: raise error
#==============================================================================
def baseline_raise_error(*args):
    x, y, yerr_w, xx, params, inst, key = args
    raise ValueError('Setting '+'baseline_'+key+'_'+inst+' has to be sample_offset / sample_linear / sample_GP / hybrid_offset / hybrid_poly_1 / hybrid_poly_2 / hybrid_poly_3 / hybrid_pol_4 / hybrid_spline / hybrid_GP, '+\
                     "\nbut is:"+config.BASEMENT.settings['baseline_'+key+'_'+inst])



#==============================================================================
#::: calculate baseline: baseline_switch
#==============================================================================    
baseline_switch = \
    {
    'hybrid_offset' : baseline_hybrid_offset,
    'hybrid_poly_0' : baseline_hybrid_poly,
    'hybrid_poly_1' : baseline_hybrid_poly,
    'hybrid_poly_2' : baseline_hybrid_poly,
    'hybrid_poly_3' : baseline_hybrid_poly,
    'hybrid_poly_4' : baseline_hybrid_poly,
    'hybrid_poly_5' : baseline_hybrid_poly,
    'hybrid_poly_6' : baseline_hybrid_poly,
    'hybrid_spline' : baseline_hybrid_spline,
    'hybrid_spline_s' : baseline_hybrid_spline_s, #hybrid spline but with a manually given s-value (to avoid any slow if/else in the function)
    'hybrid_GP'     : baseline_hybrid_GP,
    'sample_offset' : baseline_sample_offset,
    'sample_linear' : baseline_sample_linear,
    'sample_quad' : baseline_sample_quad,
    'sample_GP_custom' : baseline_sample_GP,
    'sample_GP_real'         : baseline_sample_GP, #only for plotting
    'sample_GP_complex'      : baseline_sample_GP, #only for plotting   
    'sample_GP_Matern32'     : baseline_sample_GP, #only for plotting
    'sample_GP_SHO'          : baseline_sample_GP, #only for plotting         
    'none'          : baseline_none #only for plotting    
    }
    

    
    
###########################################################################
#::: GP predict in chunks (to avoid memory crashes)
########################################################################### 
def gp_predict_in_chunks(gp, y, x, chunk_size=5000):
    mu = []
    var = []
    for i in range( int(1.*len(x)/chunk_size)+1 ):
        m, v = gp.predict(y, x[i*chunk_size:(i+1)*chunk_size], return_var=True)
        mu += list(m)
        var += list(v)
    return np.array(mu), np.array(var)




###############################################################################
#::: Stellar Variability
############################################################################### 
            
#==============================================================================
#::: Stellar Variability: main
#==============================================================================
def calculate_stellar_var(params, inst, key, model=None, baseline=None, yerr_w=None, xx=None):

    #--------------------------------------------------------------------------
    #::: over all instruments (needed for GP)
    #--------------------------------------------------------------------------
    stellar_var_method = config.BASEMENT.settings['stellar_var_'+key]   
    
    if stellar_var_method not in ['none']:
        if key=='flux': key2 = 'inst_phot'
        elif key=='rv': key2 = 'inst_rv'
        else: KeyError('Kaput.')
        
        if inst=='all': insts = config.BASEMENT.settings[key2]
        else: insts = [inst]
        
        y_list,yerr_w_list = [],[]
        for inst in insts:
            if model is None: 
                model_i = calculate_model(params, inst, key)
            else:
                model_i = model
            if baseline is None: 
                baseline_i = calculate_baseline(params, inst, key, model=model)
            else:
                baseline_i = baseline
            residuals = config.BASEMENT.data[inst][key] - model_i - baseline_i
            y_list += list(residuals)
            
            if yerr_w is None: 
                yerr_w_list += list(calculate_yerr_w(params, inst, key))
            else: 
                yerr_w_list += list(yerr_w)
              
        if inst=='all': ind_sort = config.BASEMENT.data[key2]['ind_sort']
        else: ind_sort = slice(None)
        
        x = 1.*config.BASEMENT.data[key2]['time']
        y = np.array(y_list)[ind_sort]
        yerr_w = np.array(yerr_w_list)[ind_sort]  
        if xx is None: xx = 1.*x
    
        return stellar_var_switch[stellar_var_method](x, y, yerr_w, xx, params, key)
    
    else:
        return 0.
    


#==============================================================================
#::: Stellar Variability: get GP kernel
#============================================================================== 
def stellar_var_get_gp(params, key):
    
    #::: kernel
    if config.BASEMENT.settings['stellar_var_'+key] == 'sample_GP_real':
        kernel = terms.RealTerm(log_a=params['stellar_var_gp_real_lna_'+key], 
                                log_c=params['stellar_var_gp_real_lnc_'+key])
        
    elif config.BASEMENT.settings['stellar_var_'+key] == 'sample_GP_complex':
        kernel = terms.ComplexTerm(log_a=params['stellar_var_gp_complex_lna_'+key], 
                                log_b=params['stellar_var_gp_complex_lnb_'+key], 
                                log_c=params['stellar_var_gp_complex_lnc_'+key], 
                                log_d=params['stellar_var_gp_complex_lnd_'+key])
                  
    elif config.BASEMENT.settings['stellar_var_'+key] == 'sample_GP_Matern32':
        kernel = terms.Matern32Term(log_sigma=params['stellar_var_gp_matern32_lnsigma_'+key], 
                                    log_rho=params['stellar_var_gp_matern32_lnrho_'+key])
        
    elif config.BASEMENT.settings['stellar_var_'+key] == 'sample_GP_SHO':
        kernel = terms.SHOTerm(log_S0=params['stellar_var_gp_sho_lnS0_'+key], 
                               log_Q=params['stellar_var_gp_sho_lnQ_'+key],
                               log_omega0=params['stellar_var_gp_sho_lnomega0_'+key])                               
    elif config.BASEMENT.settings['stellar_var_'+key] == 'sample_GP_custom':
        kernel = CustomTerm(log_B=params['stellar_var_gp_custom_lnB_'+key],
                            log_C=params['stellar_var_gp_custom_lnC_'+key],
                            log_L=params['stellar_var_gp_custom_lnL_'+key],
                            log_P=params['stellar_var_gp_custom_lnP_'+key])
    else: 
        KeyError('GP settings and params do not match.')
    
    #::: GP and mean (simple offset)  
    if 'stellar_var_gp_offset_'+key in params:
        gp = celerite.GP(kernel, mean=params['stellar_var_gp_offset_'+key], fit_mean=True)
    else:
        gp = celerite.GP(kernel, mean=0.) #mean=0. because it is the mean of the residuals, as the GP is applied to the residuals
        
        
    return gp



#==============================================================================
#::: Stellar Variability: sample_GP
#============================================================================== 
def stellar_var_sample_GP(*args):
    x, y, yerr_w, xx, params, key = args
    gp = stellar_var_get_gp(params, key)
    gp.compute(x, yerr=yerr_w)
    stellar_var = gp_predict_in_chunks(gp, y, xx)[0]
    return stellar_var



#==============================================================================
#::: Stellar Variability: sample_linear
#============================================================================== 
def stellar_var_sample_linear(*args):
    x, y, yerr_w, xx, params, key = args
    if key=='flux': key2 = 'inst_phot'
    elif key=='rv': key2 = 'inst_rv'
    x_all = 1.*config.BASEMENT.data[key2]['time']
    xx_norm = (xx-x_all[0]) / (x_all[-1]-x_all[0])
#    xx_norm = (xx - config.BASEMENT.settings['mid_epoch'])
#    xx_norm = (xx - 2457000.) / 1000.
    return params['stellar_var_slope_'+key] * xx_norm + params['stellar_var_offset_'+key]
        
    

#==============================================================================
#::: Stellar Variability: none
#============================================================================== 
def stellar_var_none(*args):
    x, y, yerr_w, xx, params, key = args
    return np.zeros_like(xx)



#==============================================================================
#::: Stellar Variability: stellar_var_switch
#==============================================================================    
stellar_var_switch = \
    {
    'sample_linear'          : stellar_var_sample_linear,
    'sample_GP_custom'       : stellar_var_sample_GP,
    'sample_GP_real'         : stellar_var_sample_GP, #only for plotting
    'sample_GP_complex'      : stellar_var_sample_GP, #only for plotting   
    'sample_GP_Matern32'     : stellar_var_sample_GP, #only for plotting
    'sample_GP_SHO'          : stellar_var_sample_GP, #only for plotting           
    'none'                   : stellar_var_none #only for plotting    
    }
    


    
################################################################################
##::: def calculate inv_sigma2
################################################################################  
#def calculate_inv_sigma2_w(params, inst, key, residuals=None):
#    '''
#    _w means "weighted", a.k.a. multiplied by data[inst]['err_scales_'+key]**(-2)
#    '''
#    
#    #::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::    
#    #::: traditional (sampling in MCMC)
#    #::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::  
#    if config.BASEMENT.settings['error_'+key+'_'+inst].lower() == 'sample':
#        yerr_w = calculate_yerr_w(params, inst, key)
#        inv_sigma2_w = 1./yerr_w**2
#        return inv_sigma2_w
#    
#     
#    #:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::: 
#    #::: 'hybrid_inv_sigma2'
#    #:::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::: 
#    elif config.BASEMENT.settings['error_'+key+'_'+inst].lower() == 'hybrid': 
#        raise ValueError('Currently no longer implemented.')
##        if residuals is None:
##            residuals = calculate_residuals(params, inst, key)
##        
##        #::: neg log like
##        def neg_log_like(inv_sigma2, inst, key, residuals):
###            inv_sigma2_w = config.BASEMENT.data[inst]['err_scales_'+key]**(-2) * inv_sigma2
##            inv_sigma2_w = calculate_inv_sigma2_w_1(inv_sigma2, inst, key)                
##            return + 0.5*(np.nansum((residuals)**2 * inv_sigma2_w - np.log(inv_sigma2_w)))
##            
##        
##        #::: grad neg log like
##        def grad_neg_log_like(inv_sigma2, inst, key, residuals):
###            inv_sigma2_w = config.BASEMENT.data[inst]['err_scales_'+key]**(-2) * inv_sigma2
##            inv_sigma2_w = calculate_inv_sigma2_w_1(inv_sigma2, inst, key)                
##            return np.array( + 0.5*(np.nansum((residuals)**2 - 1./inv_sigma2_w)) )
##        
##        
###        guess = params['inv_sigma2_'+key+'_'+inst]
##        guess = 1./np.std(residuals)**2 #Warning: this relies on a good initial guess for the model, otherwise std(residuals) will be nuts
##
##        #::: MLE (gradient based)
##        soln_MLE = minimize(neg_log_like, guess,
##                        method = 'L-BFGS-B', jac=grad_neg_log_like,
##                        bounds=[(1e-16,1e+16)], args=(inst, key, residuals))
##        
##        #::: Diff. Evol.
###        bounds = [(0.001*guess,1000.*guess)]
###        soln_DE = differential_evolution(neg_log_like, bounds, args=(inst, key, residuals))
##
##        inv_sigma2 = soln_MLE.x[0]      
##        inv_sigma2_w = calculate_inv_sigma2_w_1(inv_sigma2, inst, key)                
##
###        print inst, key
###        print '\tguess:', int(guess), 'lnlike:', neg_log_like(guess, inst, key, residuals)
###        print '\tMLE:', int(soln_MLE.x[0]), 'lnlike:', neg_log_like(soln_MLE.x[0], inst, key, residuals) 
###        print '\tDE:', int(soln_DE.x[0]), 'lnlike:', neg_log_like(soln_DE.x[0], inst, key, residuals)
##        
##        return inv_sigma2_w
#    
#
#    else:
#        raise ValueError('Setting '+'error_'+key+'_'+inst+' has to be sample / hybrid, '+\
#                         "\nbut is:"+params['error_'+key+'_'+inst])
