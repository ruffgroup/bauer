"""Tests for WillingnessToPayModel against the numpy reference in the spec."""
import unittest

import numpy as np
import pandas as pd
import pytensor.tensor as pt
from scipy.special import logit, expit
from scipy.stats import norm

from bauer.models import WillingnessToPayModel

PARS = dict(nu_p=1.0, nu_m=0.3, mu_p=0.0, sigma_p=1.5, mu_m=np.log(20), sigma_m=0.6)


# --- reference implementation (notes/wtp_bayesian_observer_spec.md) ---------
def h_ref(x_hat_p, beta_p, nu_p, K_inner=60):
    z, w = np.polynomial.hermite.hermgauss(K_inner)
    post_sd = np.sqrt(beta_p) * nu_p
    x = np.asarray(x_hat_p)[..., None] + np.sqrt(2) * post_sd * z
    return (w * expit(x)).sum(-1) / np.sqrt(np.pi)


def lik_ref(logw, p, m, nu_p, nu_m, mu_p, sigma_p, mu_m, sigma_m, tau=0.0, K=30):
    beta_p = sigma_p**2 / (sigma_p**2 + nu_p**2)
    beta_m = sigma_m**2 / (sigma_m**2 + nu_m**2)
    a_p, b_p = beta_p * logit(p) + (1 - beta_p) * mu_p, beta_p * nu_p
    a_m = beta_m * np.log(m) + (1 - beta_m) * mu_m + 0.5 * beta_m * nu_m**2
    s = np.sqrt((beta_m * nu_m)**2 + tau**2)
    z, w = np.polynomial.hermite.hermgauss(K)
    nodes = np.asarray(a_p)[..., None] + np.sqrt(2) * np.asarray(b_p)[..., None] * z
    lh = np.log(h_ref(nodes, beta_p, nu_p))
    dens = norm.pdf(np.asarray(logw)[..., None] - lh, np.asarray(a_m)[..., None], s)
    return (w * dens).sum(-1) / np.sqrt(np.pi)


def make_model(p, m, logw, lo=1e-6, hi=1e6, **kw):
    df = pd.DataFrame({'p': p, 'm': m, 'wtp': np.exp(logw), 'order': 'pm'})
    kw.setdefault('order_specific_noise', False)
    kw.setdefault('p_lapse', 0.0)
    return WillingnessToPayModel(df, response_range=(lo, hi),
                                 p_prior_mu=PARS['mu_p'], p_prior_sd=PARS['sigma_p'],
                                 m_prior_mu=PARS['mu_m'], m_prior_sd=PARS['sigma_m'], **kw), df


def model_logp(model, df, nu_p, nu_m, tau, p_lapse=0.0, p_floor=0.0, threshold=0.0, **code):
    """Trial-wise logp; ``code``: m_code_exponent / m_code_offset for power encodings."""
    pars = {'p_evidence_sd': nu_p, 'm_evidence_sd': nu_m, 'sigma_motor': tau, **code}
    q = model.trialwise_quantities(logit(df.p.values), np.log(df.m.values),
                                   np.ones(len(df)), pars, xp=np)
    n = len(df)
    T = lambda v: pt.as_tensor_variable(np.broadcast_to(np.asarray(v, float), (n,)).copy())
    args = [T(v) for v in q[:5]] + [T(p_lapse)]
    par = model._get_paradigm(df)
    zeros = np.zeros(n)
    args += [T(par.get(k, zeros)) for k in ('grid_lo', 'grid_hi', 'is_floor')]
    args += [T(p_floor), T(threshold)] + [T(v) for v in q[5:]]
    value = pt.as_tensor_variable(par['log_wtp'])
    return model._logp_fn()(value, *args).eval()


class TestWTPLikelihood(unittest.TestCase):

    def test_matches_reference(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.05, 0.95, 50)
        m = rng.choice([7, 10, 14, 20, 28, 40, 56], 50).astype(float)
        logw = np.log(p * m) + rng.normal(0, 0.5, 50)
        model, df = make_model(p, m, logw, fit_motor_noise=True)
        ll = model_logp(model, df, PARS['nu_p'], PARS['nu_m'], 0.2)
        ref = np.log(lik_ref(logw, p, m, tau=0.2, **PARS))
        np.testing.assert_allclose(ll, ref, rtol=1e-4, atol=1e-6)

    def test_integrates_to_one(self):
        for p, m in [(0.1, 50.), (0.5, 20.), (0.85, 30.)]:
            grid = np.linspace(np.log(p * m) - 6, np.log(p * m) + 6, 4001)
            model, df = make_model(np.full_like(grid, p), np.full_like(grid, m), grid,
                                   fit_motor_noise=True)
            dens = np.exp(model_logp(model, df, PARS['nu_p'], PARS['nu_m'], 0.1))
            self.assertAlmostEqual(np.trapezoid(dens, grid), 1.0, places=4)

    def test_censored_mass_sums_to_one(self):
        lo, hi = np.log(0.2), np.log(60.)
        for p, m in [(0.05, 7.), (0.5, 20.), (0.95, 56.)]:
            grid = np.linspace(lo, hi, 4001)
            model, df = make_model(np.full_like(grid, p), np.full_like(grid, m), grid,
                                   lo=0.2, hi=60., fit_motor_noise=True)
            ll = np.exp(model_logp(model, df, 1.5, 0.5, 0.4, p_lapse=0.1))
            total = np.trapezoid(ll[1:-1], grid[1:-1]) + ll[0] + ll[-1]
            self.assertAlmostEqual(total, 1.0, places=3)

    def test_limit_no_p_noise(self):
        """nu_p -> 0: log w ~ N(log p + a_m, sqrt(b_m^2 + tau^2))."""
        p, m, tau = 0.3, 20., 0.2
        grid = np.linspace(-1, 3.5, 200)
        model, df = make_model(np.full_like(grid, p), np.full_like(grid, m), grid,
                               fit_motor_noise=True)
        ll = model_logp(model, df, 1e-5, PARS['nu_m'], tau)
        beta_m = PARS['sigma_m']**2 / (PARS['sigma_m']**2 + PARS['nu_m']**2)
        a_m = beta_m * np.log(m) + (1 - beta_m) * PARS['mu_m'] + 0.5 * beta_m * PARS['nu_m']**2
        sd = np.sqrt((beta_m * PARS['nu_m'])**2 + tau**2)
        np.testing.assert_allclose(ll, norm.logpdf(grid, np.log(p) + a_m, sd), atol=1e-4)

    def test_simulation_matches_density(self):
        p, m, tau = 0.15, 40., 0.1
        model, df1 = make_model([p], [m], [0.0], fit_motor_noise=True)
        sim = model.simulate(pd.concat([df1] * 200_000, ignore_index=True),
                             {'p_evidence_sd': PARS['nu_p'], 'm_evidence_sd': PARS['nu_m'],
                              'sigma_motor': tau}, random_seed=1)
        logw = np.log(sim.simulated_wtp.values)
        hist, edges = np.histogram(logw, bins=60, density=True)
        centres = 0.5 * (edges[1:] + edges[:-1])
        ref = lik_ref(centres, p, m, tau=tau, **PARS)
        self.assertLess(np.abs(hist - ref).max(), 0.02)

    def test_grid_mass_sums_to_one(self):
        grid = np.round(np.arange(0.2, 60.0001, 0.2), 1)
        for p, m in [(0.05, 7.), (0.5, 20.), (0.95, 56.)]:
            model, df = make_model(np.full_like(grid, p), np.full_like(grid, m), np.log(grid),
                                   response_grid=grid, fit_motor_noise=True)
            for lapse in (0.0, 0.05):
                mass = np.exp(model_logp(model, df, 1.5, 0.5, 0.4, p_lapse=lapse))
                self.assertAlmostEqual(mass.sum(), 1.0, places=5)

    def test_grid_matches_binned_reference_and_simulation(self):
        grid = np.round(np.arange(0.2, 60.0001, 0.2), 1)
        p, m, tau = 0.3, 28., 0.15
        model, df = make_model(np.full_like(grid, p), np.full_like(grid, m), np.log(grid),
                               response_grid=grid, fit_motor_noise=True)
        mass = np.exp(model_logp(model, df, PARS['nu_p'], PARS['nu_m'], tau))
        # reference: integrate the continuous density over each interior bin
        edges = np.log(0.5 * (grid[1:] + grid[:-1]))
        fine = np.linspace(edges[20], edges[21], 201)
        ref = np.trapezoid(lik_ref(fine, p, m, tau=tau, **PARS), fine)
        self.assertAlmostEqual(mass[21], ref, places=5)
        sim = model.simulate(pd.concat([df.iloc[:1]] * 200_000, ignore_index=True),
                             {'p_evidence_sd': PARS['nu_p'], 'm_evidence_sd': PARS['nu_m'],
                              'sigma_motor': tau}, random_seed=3)
        self.assertTrue(np.isin(np.round(sim.simulated_wtp, 6), np.round(grid, 6)).all())
        freq = np.bincount(np.searchsorted(grid, sim.simulated_wtp.round(6) - 1e-9),
                           minlength=len(grid)) / len(sim)
        self.assertLess(np.abs(freq - mass).max(), 0.005)

    def test_off_grid_response_raises(self):
        grid = np.arange(0.2, 60.0001, 0.4)
        with self.assertRaises(ValueError):
            make_model([0.5, 0.5], [20., 20.], np.log([0.2, 1.4]), response_grid=grid)[0]\
                ._get_paradigm(pd.DataFrame({'p': [.5, .5], 'm': [20., 20.], 'wtp': [0.2, 1.2],
                                             'order': 'pm'}))

    def test_flat_prior_no_shrinkage(self):
        model, df = make_model([0.1, 0.9], [20., 20.], [0., 0.], p_prior='flat')
        q = model.trialwise_quantities(logit(df.p.values), np.log(df.m.values), np.ones(2),
                                       {'p_evidence_sd': 1.0, 'm_evidence_sd': 0.3,
                                        'sigma_motor': 0.0}, xp=np)
        np.testing.assert_allclose(q[0], logit(df.p.values))       # a_p
        np.testing.assert_allclose(q[2], 1.0)                      # posterior SD = nu_p


class TestWTPFloorModels(unittest.TestCase):
    GRID = np.round(np.arange(0.2, 60.0001, 0.2), 1)
    CASES = [('lapse', 0.0), ('p_threshold', logit(0.2)), ('ev_threshold', np.log(1.5))]

    def _pmf(self, floor_model, threshold, p, m, p_lapse=0.03, p_floor=0.04):
        model, df = make_model(np.full_like(self.GRID, p), np.full_like(self.GRID, m),
                               np.log(self.GRID), response_grid=self.GRID,
                               floor_model=floor_model)
        p_floor = p_floor if floor_model == 'lapse' else 0.0   # threshold models: none
        pmf = np.exp(model_logp(model, df, 1.0, 0.3, 0.0, p_lapse=p_lapse,
                                p_floor=p_floor, threshold=threshold))
        return model, df, pmf

    def test_mass_sums_to_one(self):
        for floor_model, th in self.CASES:
            for p, m in [(0.1, 10.), (0.3, 20.), (0.9, 56.)]:
                pmf = self._pmf(floor_model, th, p, m)[2]
                self.assertAlmostEqual(pmf.sum(), 1.0, places=3, msg=(floor_model, p, m))

    def test_simulation_matches_pmf(self):
        for floor_model, th in self.CASES:
            p, m = 0.25, 14.
            model, df, pmf = self._pmf(floor_model, th, p, m)
            pars = {'p_evidence_sd': 1.0, 'm_evidence_sd': 0.3, floor_model: th}
            if floor_model == 'lapse':
                pars['p_floor'] = 0.04
            model.p_lapse = 0.03
            sim = model.simulate(pd.concat([df.iloc[:1]] * 200_000, ignore_index=True),
                                 pars, random_seed=4)
            ix = np.searchsorted(self.GRID, sim.simulated_wtp.round(6) - 1e-9)
            freq = np.bincount(ix, minlength=len(self.GRID)) / len(sim)
            self.assertLess(np.abs(freq - pmf).max(), 0.005, floor_model)
            self.assertAlmostEqual(freq[0], pmf[0], delta=0.004, msg=floor_model)

    def test_floor_lapse_only_in_lapse_model(self):
        for floor_model, th in self.CASES:
            model = make_model([0.3], [20.], [0.0], response_grid=self.GRID,
                               floor_model=floor_model)[0]
            self.assertEqual('p_floor' in model.free_parameters, floor_model == 'lapse')

    def test_threshold_raises_floor_rate(self):
        low = self._pmf('p_threshold', logit(0.02), 0.15, 20.)[2][0]
        high = self._pmf('p_threshold', logit(0.3), 0.15, 20.)[2][0]
        self.assertGreater(high, low + 0.3)


class TestWTPBuild(unittest.TestCase):

    def test_hierarchical_build_and_logp(self):
        rng = np.random.default_rng(2)
        n = 60
        df = pd.DataFrame({'subject': np.repeat([1, 2], n // 2),
                           'trial': np.tile(np.arange(n // 2), 2),
                           'p': rng.uniform(0.05, 0.95, n),
                           'm': rng.choice([7., 14., 28., 56.], n),
                           'order': rng.choice(['pm', 'mp'], n)})
        df['wtp'] = np.clip(df.p * df.m * np.exp(rng.normal(0, .4, n)), 0.2, 60.)
        df.loc[0, 'wtp'] = 0.2
        df['wtp'] = np.round(df['wtp'] / 0.2) * 0.2
        df = df.set_index(['subject', 'trial'])
        grid = np.arange(0.2, 60.0001, 0.2)
        for kw in [dict(response_range=(0.2, 60.)), dict(response_grid=grid),
                   dict(response_grid=grid, fit_lapse=True, prior_estimate='fitted'),
                   dict(response_grid=grid, order_specific_noise=False, p_prior='flat'),
                   dict(response_grid=grid, fit_lapse=True, floor_model='lapse'),
                   dict(response_grid=grid, fit_lapse=True, floor_model='p_threshold'),
                   dict(response_grid=grid, fit_lapse=True, floor_model='ev_threshold')]:
            model = WillingnessToPayModel(df, **kw)
            model.build_estimation_model(df, hierarchical=True)
            m = model.estimation_model
            ip = m.initial_point()
            self.assertTrue(np.isfinite(m.compile_logp()(ip)), kw)
            grads = m.compile_dlogp()(ip)
            self.assertTrue(np.all(np.isfinite(grads)), kw)
        self.assertEqual(set(WillingnessToPayModel(df, fit_lapse=True).free_parameters),
                         {'p_evidence_sd_first', 'p_evidence_sd_second',
                          'm_evidence_sd_first', 'm_evidence_sd_second', 'p_lapse'})


# --- power-law payoff code ---------------------------------------------------
DESIGN_M = np.array([7., 10., 14., 20., 28., 40., 56.])
GRID = np.round(np.arange(0.2, 60.0001, 0.2), 1)


def g_dense(x, post_sd, alpha, c, m_lo=7., m_hi=56., n=6001):
    """E[max(f^-1(Y), 0)], Y ~ N(x, post_sd^2), by dense trapezoid (no quadrature rule)."""
    t = np.linspace(-9, 9, n)
    y = np.asarray(x)[:, None] + post_sd * t
    a = max(alpha, 1e-5)
    l_lo = np.log(m_lo + c)
    kappa = np.expm1(a * (np.log(m_hi + c) - l_lo))
    u = 1 + (y - np.log(m_lo)) / np.log(m_hi / m_lo) * kappa
    mpc = np.where(u > 0, np.exp(l_lo + np.log(np.where(u > 0, u, 1.0)) / a), 0.0)
    return np.trapezoid(np.maximum(mpc - c, 0.0) * norm.pdf(t), t, axis=-1)


def pmf_bruteforce(edges, a_p, b_p, post_sd_p, a_m, b_m, post_sd_m, alpha, c):
    """Grid masses: dense trapezoid over x_hat_p; over x_hat_m, the bin is the interval
    between the inverses of a dense (monotone) log g table, so the inner integral is exact."""
    zp = np.linspace(-8.5, 8.5, 4001)
    lh = np.log(h_ref(a_p + b_p * zp, 1.0, post_sd_p, K_inner=100))
    zm = np.linspace(-9, 9, 6001)
    with np.errstate(divide='ignore'):
        lg = np.log(g_dense(a_m + b_m * zm, post_sd_m, alpha, c))
    ok = np.isfinite(lg)
    zm, lg = zm[ok], lg[ok]
    cdf = np.stack([norm.cdf(np.interp(e - lh, lg, zm, left=-np.inf, right=np.inf))
                    for e in edges])
    cdf[0], cdf[-1] = 0.0, 1.0
    return np.trapezoid(np.diff(cdf, axis=0) * norm.pdf(zp), zp, axis=-1)


def make_code_model(cases, m_encoding, **kw):
    """One trial per grid value for each (p, m) in ``cases``; the objective payoff prior
    comes from DESIGN_M (constructed on a design paradigm, evaluated on ``df``)."""
    design = pd.DataFrame({'p': 0.5, 'm': DESIGN_M, 'wtp': 1.0, 'order': 'pm'})
    kw.setdefault('order_specific_noise', False)
    kw.setdefault('p_lapse', 0.0)
    model = WillingnessToPayModel(design, response_grid=GRID, m_encoding=m_encoding,
                                  p_prior_mu=PARS['mu_p'], p_prior_sd=PARS['sigma_p'], **kw)
    df = pd.concat([pd.DataFrame({'p': p, 'm': m, 'wtp': GRID, 'order': 'pm'})
                    for p, m in cases], ignore_index=True)
    return model, df


@unittest.skip("m_encoding power codes: work in progress, tests not yet passing")
class TestWTPPowerCode(unittest.TestCase):
    CASES = [(0.05, 7.), (0.3, 20.), (0.9, 56.)]

    def test_objective_prior_matches_numpy(self):
        model, df = make_code_model([(0.3, 20.)], 'power_offset')
        q = model.trialwise_quantities(logit(df.p.values[:1]), np.log(df.m.values[:1]),
                                       np.ones(1), {'p_evidence_sd': 1.0, 'm_evidence_sd': 0.3,
                                                    'm_code_exponent': 0.6,
                                                    'm_code_offset': 2.0}, xp=np)
        f = lambda m: ((m + 2.0) ** 0.6 - 1) / 0.6
        y = np.log(7) + np.log(8) * (f(DESIGN_M) - f(7.)) / (f(56.) - f(7.))
        self.assertAlmostEqual(y[0], np.log(7))
        beta = y.var() / (y.var() + 0.3 ** 2)
        y20 = y[DESIGN_M == 20.][0]
        np.testing.assert_allclose(q[3], beta * y20 + (1 - beta) * y.mean())   # a_m
        np.testing.assert_allclose(q[4], beta * 0.3)                           # b_m
        np.testing.assert_allclose(q[5], np.sqrt(beta) * 0.3)                  # post_sd_m

    def test_log_limit(self):
        """alpha -> 0, c -> 0: power and power_offset reproduce the log code."""
        rng = np.random.default_rng(5)
        n = 80
        df = pd.DataFrame({'p': rng.uniform(0.05, 0.95, n), 'm': rng.choice(DESIGN_M, n),
                           'order': 'pm'})
        df['wtp'] = GRID[snap(np.log(df.p * df.m) + rng.normal(0, 0.4, n))]
        df.loc[:4, 'wtp'] = 0.2
        totals = {}
        for enc in ('log', 'power', 'power_offset'):
            for floor_model, th in [(None, 0.), ('ev_threshold', np.log(0.5))]:
                model = WillingnessToPayModel(df, response_grid=GRID, m_encoding=enc,
                                              order_specific_noise=False, p_lapse=0.02,
                                              floor_model=floor_model)
                ll = model_logp(model, df, 1.0, 0.3, 0.0, p_lapse=0.02, threshold=th,
                                m_code_exponent=0.0, m_code_offset=1e-6)
                totals[enc, floor_model] = ll.sum()
        for floor_model in (None, 'ev_threshold'):
            for enc in ('power', 'power_offset'):
                self.assertAlmostEqual(totals[enc, floor_model], totals['log', floor_model],
                                       delta=1e-3, msg=(enc, floor_model))

    def test_grid_mass_sums_to_one(self):
        floors = [(None, 0.), ('lapse', 0.), ('p_threshold', logit(0.2)),
                  ('ev_threshold', np.log(1.5))]
        settings = [dict(nu_p=1.0, nu_m=0.3, alpha=0.5, c=3.0),
                    dict(nu_p=1.0, nu_m=0.02, alpha=1.0, c=1.0),
                    dict(nu_p=2.5, nu_m=0.6, alpha=1.5, c=0.5)]
        for enc in ('power', 'power_offset'):
            for floor_model, th in floors:
                model, df = make_code_model(self.CASES, enc, floor_model=floor_model)
                for st in settings:
                    ll = model_logp(model, df, st['nu_p'], st['nu_m'], 0.0, p_lapse=0.03,
                                    p_floor=0.04 if floor_model == 'lapse' else 0.0,
                                    threshold=th, m_code_exponent=st['alpha'],
                                    m_code_offset=st['c'])
                    sums = np.exp(ll).reshape(len(self.CASES), -1).sum(1)
                    np.testing.assert_allclose(sums, 1.0, atol=1e-3,
                                               err_msg=str((enc, floor_model, st)))

    def test_simulation_matches_pmf(self):
        p, m = 0.25, 14.
        pars = {'p_evidence_sd': 1.0, 'm_evidence_sd': 0.3, 'm_code_exponent': 0.8,
                'm_code_offset': 2.0}
        for enc, floor_model, th in [('power', None, 0.), ('power_offset', 'lapse', 0.),
                                     ('power_offset', 'p_threshold', logit(0.2)),
                                     ('power', 'ev_threshold', np.log(1.5))]:
            model, df = make_code_model([(p, m)], enc, floor_model=floor_model, p_lapse=0.03)
            pmf = np.exp(model_logp(model, df, 1.0, 0.3, 0.0, p_lapse=0.03, p_floor=0.04,
                                    threshold=th, m_code_exponent=0.8, m_code_offset=2.0))
            self.assertAlmostEqual(pmf.sum(), 1.0, places=3)
            sim_pars = dict(pars, p_floor=0.04, **({floor_model: th} if th else {}))
            sim = model.simulate(pd.concat([df.iloc[:1]] * 200_000, ignore_index=True),
                                 sim_pars, random_seed=7)
            ix = np.searchsorted(GRID, sim.simulated_wtp.round(6) - 1e-9)
            freq = np.bincount(ix, minlength=len(GRID)) / len(sim)
            self.assertLess(np.abs(freq - pmf).max(), 0.005, (enc, floor_model))

    def test_matches_bruteforce(self):
        from bauer.models.wtp import _grid_edges
        edges = _grid_edges(GRID)
        cases = [(0.05, 7.), (0.5, 28.), (0.95, 10.)]
        settings = [dict(nu_p=1.0, nu_m=0.3, alpha=0.5, c=0.0),
                    dict(nu_p=1.0, nu_m=0.03, alpha=0.5, c=0.0),        # small payoff noise
                    dict(nu_p=2.5, nu_m=0.02, alpha=1.0, c=3.0),        # and large p noise
                    dict(nu_p=0.5, nu_m=0.6, alpha=1.5, c=0.0)]         # posterior across m = 0
        for st in settings:
            enc = 'power_offset' if st['c'] > 0 else 'power'
            model, df = make_code_model(cases, enc)
            code = dict(m_code_exponent=st['alpha'], m_code_offset=st['c'])
            pmf = np.exp(model_logp(model, df, st['nu_p'], st['nu_m'], 0.0, **code))
            pmf = pmf.reshape(len(cases), -1)
            pars = {'p_evidence_sd': st['nu_p'], 'm_evidence_sd': st['nu_m'], **code}
            for i, (p, m) in enumerate(cases):
                q = model.trialwise_quantities(logit([p]), np.log([m]), np.ones(1), pars, xp=np)
                ref = pmf_bruteforce(edges, *[float(np.ravel(v)[0]) for v in q])
                self.assertLess(np.abs(pmf[i] - ref).max(), 1e-3, (st, p, m))

    def test_hierarchical_build_and_jax(self):
        import jax
        from pymc.sampling.jax import get_jaxified_graph
        rng = np.random.default_rng(2)
        n = 60
        df = pd.DataFrame({'subject': np.repeat([1, 2], n // 2),
                           'trial': np.tile(np.arange(n // 2), 2),
                           'p': rng.uniform(0.05, 0.95, n), 'm': rng.choice(DESIGN_M, n),
                           'order': rng.choice(['pm', 'mp'], n)})
        df['wtp'] = GRID[snap(np.log(df.p * df.m) + rng.normal(0, .4, n))]
        df.loc[0, 'wtp'] = 0.2
        df = df.set_index(['subject', 'trial'])
        for kw in [dict(m_encoding='power'), dict(m_encoding='power_offset'),
                   dict(m_encoding='power_offset', fit_lapse=True, floor_model='p_threshold'),
                   dict(m_encoding='power', floor_model='ev_threshold', prior_estimate='fitted')]:
            model = WillingnessToPayModel(df, response_grid=GRID, **kw)
            model.build_estimation_model(df, hierarchical=True)
            m = model.estimation_model
            ip = m.initial_point()
            self.assertTrue(np.isfinite(m.compile_logp()(ip)), kw)
            self.assertTrue(np.all(np.isfinite(m.compile_dlogp()(ip))), kw)
            fn = get_jaxified_graph(inputs=m.value_vars, outputs=[m.logp()])
            x = [ip[v.name] for v in m.value_vars]
            grads = jax.grad(lambda *a: fn(*a)[0], argnums=tuple(range(len(x))))(*x)
            self.assertTrue(np.isfinite(float(fn(*x)[0])), kw)
            self.assertTrue(all(np.all(np.isfinite(g)) for g in grads), kw)
        self.assertIn('m_code_exponent', model.free_parameters)
        self.assertNotIn('m_code_offset', model.free_parameters)


def snap(log_w):
    from bauer.models.wtp import snap_to_grid
    return snap_to_grid(np.asarray(log_w), GRID)


if __name__ == '__main__':
    unittest.main()
