"""Derived planet parameters must use the fitted stellar posterior, not the initial guess."""
import numpy as np
import pytest
from allesfast import config, deriver

R_SUN_IN_RJUP = 695700. / 71492.


def test_derive_uses_fitted_star(tmp_path, monkeypatch):
    (tmp_path / 'settings.csv').write_text(
        '#name,value\nmultiprocess,False\ncompanions_phot,\ncompanions_rv,b\n'
        'inst_phot,\ninst_rv,RV\nbaseline_rv_RV,none\nmcmc_nwalkers,10\nmcmc_total_steps,100\n')
    (tmp_path / 'RV.csv').write_text(
        '#time,rv,rv_err\n' + ''.join(f'{t},0.0,0.01\n' for t in range(5)))
    (tmp_path / 'params.csv').write_text(
        '#name,value,fit,bounds,label,unit\n'
        'b_rr,0.1,1,uniform 0 1,$rr$,\n'
        'b_cosi,0.0,0,,$cosi$,\n'
        'b_epoch,0.0,0,,$T_0$,d\n'
        'b_period,3.0,0,,$P$,d\n'
        'b_K,0.1,1,uniform 0 1,$K$,km/s\n'
        'b_f_c,0.0,0,,$f_c$,\n'
        'b_f_s,0.0,0,,$f_s$,\n'
        'A_rstar,1.1,1,uniform 0.1 10,$R_A$,Rsun\n'
        'A_logmstar,0.0,1,uniform -1 1,$logM_A$,\n'
        'A_teff,5000,1,uniform 4000 7000,$T_A$,K\n')
    config.init(str(tmp_path), quiet=True)

    rng = np.random.default_rng(0)
    truth = {'b_rr': (0.1, 1e-3), 'b_K': (0.1, 1e-3), 'A_rstar': (1.9, 0.05),
             'A_logmstar': (0.19, 0.01), 'A_teff': (6600., 50.)}
    fitkeys = list(config.BASEMENT.fitkeys)
    s = np.column_stack([rng.normal(*truth[k], size=500) for k in fitkeys])
    col = {k: s[:, i] for i, k in enumerate(fitkeys)}

    # stop once every physical quantity is derived; the output tables are not under test
    class Done(Exception):
        pass

    def stop(*args, **kwargs):
        raise Done
    monkeypatch.setattr(deriver.pickle, 'dump', stop)
    with pytest.raises(Done):
        deriver.derive(s, 'mcmc')
    d = deriver.derived_samples

    np.testing.assert_allclose(d['b_R_companion_(R_jup)'],
                               col['A_rstar'] * col['b_rr'] * R_SUN_IN_RJUP, rtol=1e-3)
    mstar = 10 ** col['A_logmstar']
    a_au = (mstar * (3.0 / 365.25) ** 2) ** (1 / 3)
    np.testing.assert_allclose(d['b_a_(AU)'], a_au, rtol=1e-3)
    m_jup = col['b_K'] * 1e3 / 28.4329 * mstar ** (2 / 3) * (3.0 / 365.25) ** (1 / 3)
    np.testing.assert_allclose(d['b_M_companion_(M_jup)'], m_jup, rtol=5e-3)


def test_unfitted_star_is_left_alone():
    assert deriver.fitted_stellar_samples(np.zeros((5, 1)), np.array(['b_K'])) == {}
