"""Bayesian observer for willingness-to-pay (WTP) reports on lotteries.

A lottery has probability ``p`` and payoff ``m``. The observer reports the
posterior mean of its expected value ``p * m`` (L2 loss, no risk preference).
Probability distortions and payoff effects arise only from noisy coding plus
regression to the prior (Khaw, Li & Woodford 2022; Vieider 2024).

Generative model (``N(x; mu, sd)`` takes an SD; every scale parameter is an SD)
------------------------------------------------------------------------------
1. Noisy measurements, independent channels::

       r_p ~ N(logit p, nu_p)          nu_p = p_evidence_sd
       r_m ~ N(log m,   nu_m)          nu_m = m_evidence_sd

   With ``order_specific_noise=True`` each channel has a separate SD for the
   cloud shown first and the cloud shown second (``*_evidence_sd_first`` /
   ``*_evidence_sd_second``), selected per trial by the ``order`` column
   (``'pm'``: probability first; ``'mp'``: payoff first).

2. Gaussian priors ``logit p ~ N(mu_p, sigma_p)``, ``log m ~ N(mu_m, sigma_m)``.
   By default (``prior_estimate='objective'``) these are the mean and SD of
   ``logit p`` and ``log m`` in the paradigm, not fitted. ``p_prior='flat'``
   uses an improper flat prior on ``logit p`` (no shrinkage of ``p``).

3. Conjugate posterior::

       beta_p = sigma_p^2 / (sigma_p^2 + nu_p^2)       (1 if p_prior='flat')
       x_hat_p = beta_p r_p + (1 - beta_p) mu_p        posterior var beta_p nu_p^2
       (same for m)

4. Report ``w = E[p | r_p] E[m | r_m]``::

       log w = log h(x_hat_p) + x_hat_m + beta_m nu_m^2 / 2 + motor noise
       h(x) = E[expit(X)],  X ~ N(x, beta_p nu_p^2)   (Gauss-Hermite)

   plus optional log-space motor noise ``sigma_motor`` (off by default).

5. Response scale. With ``response_grid=None`` responses are continuous and
   bounded to ``response_range = (w_min, w_max)``; reports at a bound are
   censored (likelihood ``P(log w <= log w_min)`` or ``P(log w >= log w_max)``).
   With a ``response_grid`` (e.g. ``np.arange(0.2, 60.01, 0.2)``) the latent
   report is rounded to the nearest grid value: the likelihood of grid value k
   is the mass of ``log w`` between the midpoints to its neighbours, and the
   outermost bins extend to +-infinity (so censoring is built in).
6. Floor responses (``floor_model``, grid only). The lowest grid value
   (0.2 in the pilot) doubles as "I don't want this lottery":

   - ``'lapse'``: with probability ``p_floor`` the report is the floor.
   - ``'p_threshold'``: the observer opts out (reports the floor) when its
     posterior mean of logit p falls below ``p_threshold``. Soft threshold:
     ``P(opt in | x_hat_p) = Phi((x_hat_p - p_threshold) / threshold_sd)``,
     ``threshold_sd`` fixed (default 0.25 logit units). Plus the floor lapse.
   - ``'ev_threshold'``: the observer opts out when its posterior-mean EV
     ``w`` is below ``exp(ev_threshold)`` (hard threshold on the latent log w;
     opted-out mass goes to the floor). Plus the floor lapse.

   Mixture: ``p_lapse * uniform + (1 - p_lapse) * (p_floor * [floor] + (1 - p_floor) * model)``.
7. Lapses: with probability ``p_lapse`` (fixed at 0.05 by default; fitted with
   ``fit_lapse=True``) the report is uniform over the response scale (each
   grid value equally likely, or uniform on ``(log w_min, log w_max)``).

Likelihood
----------
Across trials ``x_hat_p | p ~ N(a_p, b_p)`` with ``a_p = beta_p logit p +
(1 - beta_p) mu_p`` and ``b_p = beta_p nu_p``. Given ``x_hat_p``, ``log w`` is
Gaussian with mean ``log h(x_hat_p) + a_m`` and SD ``sqrt((beta_m nu_m)^2 +
sigma_motor^2)``, where ``a_m = beta_m log m + (1 - beta_m) mu_m + beta_m
nu_m^2 / 2``. ``x_hat_p`` is integrated out with an outer Gauss-Hermite rule;
``h`` uses an inner one. Note the two variances: ``beta nu^2`` is the
observer's posterior variance on one trial, ``(beta nu)^2`` the across-trial
variance of its estimate.

What the data identify (with objective priors): the slope of the mean report
towards the prior gives ``beta`` and hence ``nu``; the spread ``beta nu``
beyond that is ``sigma_motor``. With fitted priors, ``mu``/``sigma``/``nu`` are
identified only through the link between slope and spread, and trade off with
``sigma_motor``; run parameter recovery before trusting them.

Data columns: ``p`` (0 < p < 1), ``m`` (> 0), ``wtp`` (> 0) and ``order``
(``'pm'``/``'mp'``, case-insensitive; only needed with
``order_specific_noise``), with ``subject`` in the index for hierarchical fits.
"""
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor.gradient import zero_grad
from scipy.special import logsumexp as _logsumexp_np

from ..core import BaseModel, RegressionModel
from ..utils.math import inverse_softplus_np, logit_np

_LOG_SQRT_PI = 0.5 * np.log(np.pi)


def _log_h_pt(x_hat, post_sd, z_inner, logw_inner):
    """log E[expit(X)], X ~ N(x_hat, post_sd^2); trailing axis = inner nodes."""
    x = x_hat[..., None] + np.sqrt(2.0) * post_sd[..., None] * z_inner
    log_expit = -pt.softplus(-x)
    return pm.math.logsumexp(logw_inner + log_expit, axis=-1) - _LOG_SQRT_PI


def _log_h_and_slope_pt(x, post_sd, z_inner, logw_inner):
    """log h(x) and d log h / dx, with h(x) = E[expit(X)], X ~ N(x, post_sd^2)."""
    xx = x[..., None] + np.sqrt(2.0) * post_sd[..., None] * z_inner
    log_expit = -pt.softplus(-xx)
    lh = pm.math.logsumexp(logw_inner + log_expit, axis=-1) - _LOG_SQRT_PI
    ld = pm.math.logsumexp(logw_inner + log_expit - pt.softplus(xx), axis=-1) - _LOG_SQRT_PI
    return lh, pt.exp(ld - lh)


def _rotated_log_mass(a_p, b_p, post_sd, a_m, sd, lo, hi, is_bottom, is_top,
                      z_rot, logw_rot, z_inner, logw_inner, n_newton=1, x_threshold=None):
    """log P(lo < log w < hi), log w = log h(x_hat) + a_m + sd * eps.

    (x_hat - a_p) / b_p and eps are independent standard normals. Rotate that
    plane so that axis u runs along the bin boundary (linearised with the
    probit approximation of h) and v across it; Gauss-Hermite over u, and for
    each u solve exactly (Newton) for the boundaries v_lo, v_hi, so that the
    mass is Phi(v_hi) - Phi(v_lo). The integrand in u is then nearly flat
    whatever the ratio of sd to b_p, unlike a GH rule over x_hat (which needs
    many nodes when sd is small). log h is concave, so Newton is monotone.
    Node placement carries no gradient; the last Newton step gives the
    implicit-function gradient of the boundaries.

    ``x_threshold``: only count the part of the bin where ``x_hat >= x_threshold``
    (a hard opt-in threshold on the posterior mean of logit p). With
    ``x_hat = a_p + b_p (c v - s u)`` and ``c > 0`` that is ``v >= v_th(u)``, so the
    mass per node is ``Phi(v_hi) - Phi(max(v_lo, v_th))``.
    """
    k = 1.0 / pt.sqrt(1.0 + np.pi * post_sd ** 2 / 8.0)
    e_mid = pt.switch(is_bottom, hi, pt.switch(is_top, lo, 0.5 * (lo + hi)))
    t0 = pt.minimum(e_mid - a_m, -1e-6)
    x0 = (t0 - pt.log(-pt.expm1(t0))) / k              # probit inverse of log h
    g0 = k * -pt.expm1(t0)                               # and its slope
    A = g0 * b_p
    r = pt.sqrt(A ** 2 + sd ** 2)
    c, s = zero_grad(A / r), zero_grad(sd / r)
    v_lin = zero_grad((-a_m - t0 - g0 * (a_p - x0)) / r)
    u = np.sqrt(2.0) * z_rot

    def boundary(e):
        def F(v):
            x = a_p[:, None] + b_p[:, None] * (c[:, None] * v - s[:, None] * u)
            lh, g = _log_h_and_slope_pt(x, post_sd[:, None], z_inner, logw_inner)
            val = lh + a_m[:, None] + sd[:, None] * (s[:, None] * v + c[:, None] * u) - e[:, None]
            return val, g * b_p[:, None] * c[:, None] + sd[:, None] * s[:, None]
        v = zero_grad(v_lin + e / r)[:, None] + 0.0 * u
        for _ in range(n_newton):
            val, dF = F(v)
            v = zero_grad(v - val / dF)
        val, dF = F(v)
        return v - val / zero_grad(dF)

    v_hi = boundary(pt.switch(is_top, 0.0, hi))
    v_lo = boundary(pt.switch(is_bottom, 0.0, lo))
    # open-ended outer bins: put the missing edge 50 SD beyond the other one
    v_hi = pt.switch(is_top[:, None], pt.maximum(50.0, v_lo + 50.0), v_hi)
    v_lo = pt.switch(is_bottom[:, None], pt.minimum(-50.0, v_hi - 50.0), v_lo)
    if x_threshold is not None:
        v_th = ((x_threshold - a_p) / b_p)[:, None] / c[:, None] + (s / c)[:, None] * u
        # bins fully below the threshold keep a negligible sliver (finite logs/gradients)
        v_lo = pt.minimum(pt.maximum(v_lo, v_th), v_hi - 1e-8)
    return pm.math.logsumexp(logw_rot + _log_std_normal_mass(v_lo, v_hi), axis=-1) - _LOG_SQRT_PI


def _log_h_np(x_hat, post_sd, n_nodes=40):
    z, w = np.polynomial.hermite.hermgauss(n_nodes)
    x = np.asarray(x_hat)[..., None] + np.sqrt(2.0) * np.asarray(post_sd)[..., None] * z
    log_expit = -np.logaddexp(0.0, -x)
    return _logsumexp_np(np.log(w) + log_expit, axis=-1) - _LOG_SQRT_PI


def wtp_observer_quantities(logit_p, log_m, p_evidence_sd, m_evidence_sd,
                            p_prior_mu, p_prior_sd, m_prior_mu, m_prior_sd,
                            sigma_motor, flat_p_prior=False, xp=np):
    """Trial-wise sufficient quantities of the WTP likelihood.

    Returns ``a_p, b_p, post_sd_p, a_m, sd_logw`` (see module docstring).
    ``xp`` is ``np`` or ``pytensor.tensor``.
    """
    if flat_p_prior:
        beta_p = 1.0
        a_p = logit_p + 0.0 * p_evidence_sd
    else:
        beta_p = p_prior_sd ** 2 / (p_prior_sd ** 2 + p_evidence_sd ** 2)
        a_p = beta_p * logit_p + (1 - beta_p) * p_prior_mu
    b_p = beta_p * p_evidence_sd
    post_sd_p = xp.sqrt(beta_p) * p_evidence_sd
    beta_m = m_prior_sd ** 2 / (m_prior_sd ** 2 + m_evidence_sd ** 2)
    a_m = beta_m * log_m + (1 - beta_m) * m_prior_mu + 0.5 * beta_m * m_evidence_sd ** 2
    sd_logw = xp.sqrt((beta_m * m_evidence_sd) ** 2 + sigma_motor ** 2)
    return a_p, b_p, post_sd_p, a_m, sd_logw


def simulate_log_wtp(a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, log_lo, log_hi,
                     rng=None, size=None):
    """Draw censored log-WTP reports from the trial-wise quantities (numpy)."""
    rng = np.random.default_rng(rng)
    a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse = np.broadcast_arrays(
        *[np.asarray(v, dtype=float) for v in (a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse)])
    shape = a_p.shape if size is None else tuple(np.atleast_1d(size))
    x_hat_p = rng.normal(np.broadcast_to(a_p, shape), np.broadcast_to(b_p, shape))
    log_h = _log_h_np(x_hat_p, np.broadcast_to(post_sd_p, shape))
    logw = log_h + rng.normal(np.broadcast_to(a_m, shape), np.broadcast_to(sd_logw, shape))
    if np.any(p_lapse > 0):
        lapse = rng.uniform(size=shape) < np.broadcast_to(p_lapse, shape)
        logw = np.where(lapse, log_lo + (log_hi - log_lo) * rng.uniform(size=shape), logw)
    return np.clip(logw, log_lo, log_hi)


def _ndtr_np(z):
    from scipy.special import ndtr
    return ndtr(z)


def _grid_edges(grid):
    """Log-space bin edges (midpoints in natural units) of a response grid.

    The outer edges are placed far outside the grid (``+-30`` in log units)
    so the outermost bins absorb the tails (censoring)."""
    grid = np.asarray(grid, dtype=float)
    mid = np.log(0.5 * (grid[1:] + grid[:-1]))
    log_grid = np.log(grid)
    return np.concatenate([[log_grid[0] - 30.0], mid, [log_grid[-1] + 30.0]])


def snap_to_grid(log_w, grid):
    """Index of the grid bin that each log-WTP value falls into."""
    edges = _grid_edges(grid)
    return np.clip(np.searchsorted(edges, log_w, side='right') - 1, 0, len(grid) - 1)


def log_ndtr(z):
    """log Phi(z) built from ops that have JAX implementations.

    (pymc's ``normal_lcdf`` uses ``erfcx``, which pytensor cannot lower to JAX
    without tfp, so numpyro sampling fails.) For z > -8 this is
    ``log(erfc(-z/sqrt 2)/2)``; below, the asymptotic series (rel. error < 1e-6).
    Both branches get clamped inputs so neither produces NaN gradients.
    """
    z_hi = pt.maximum(z, -8.0)
    direct = pt.log(0.5 * pt.erfc(-z_hi / np.sqrt(2.0)))
    z_lo = pt.minimum(z, -8.0)
    r = 1.0 / z_lo ** 2
    series = (-0.5 * z_lo ** 2 - pt.log(-z_lo) - 0.5 * np.log(2 * np.pi)
              + pt.log(1 - r + 3 * r ** 2 - 15 * r ** 3 + 105 * r ** 4))
    return pt.switch(z > -8.0, direct, series)


def _log_std_normal_mass(z_lo, z_hi):
    """log(Phi(z_hi) - Phi(z_lo)), stable in both tails (single branch)."""
    flip = (z_lo + z_hi) > 0.0
    lo = pt.where(flip, -z_hi, z_lo)
    hi = pt.where(flip, -z_lo, z_hi)
    return pm.math.logdiffexp(log_ndtr(hi), log_ndtr(lo))


class WillingnessToPayModel(BaseModel):
    """Bayesian observer reporting the posterior-mean EV of a lottery.

    Parameters
    ----------
    paradigm : pd.DataFrame
        Columns ``p``, ``m``, ``wtp`` (and ``order``).
    response_range : (float, float), optional
        Bounds of the WTP response scale (natural units). Reports within
        ``censor_tol`` (relative) of a bound are treated as censored.
        Default: observed min and max of ``wtp``.
    order_specific_noise : bool
        Separate evidence SDs for the first and the second cloud (default
        True). False: one SD per channel, whatever the order.
    p_prior : {'gaussian', 'flat'}
        Observer prior on ``logit p``. 'flat' = improper flat prior: no
        shrinkage of ``p`` (but ``E[p | r]`` still averages over the posterior).
    prior_estimate : {'objective', 'fitted'}
        'objective' (default): prior means/SDs are the mean/SD of ``logit p``
        and ``log m`` in ``paradigm``, not fitted. 'fitted': per-subject prior
        parameters (shared across orders), centred on the objective values.
        Weakly identified; check with parameter recovery.
    p_prior_mu, p_prior_sd, m_prior_mu, m_prior_sd : float, optional
        Override the objective prior values.
    response_grid : array-like or None
        Discrete response values (natural units, increasing), e.g.
        ``np.arange(0.2, 60.01, 0.2)``. None (default): continuous responses
        with censoring at ``response_range``. Observed responses are snapped to
        the grid (an error if any response is not a grid value).
    fit_motor_noise : bool
        Fit log-space motor noise ``sigma_motor`` (default False: it trades off
        with ``m_evidence_sd``; response noise is absorbed by the lapse instead).
    p_lapse : float
        Lapse rate when not fitted (default 0.05). 0 disables lapses.
    fit_lapse : bool
        Fit ``p_lapse`` per subject instead (default False).
    floor_model : {None, 'lapse', 'p_threshold', 'ev_threshold'}
        How responses at the lowest grid value are generated (see module
        docstring). Requires ``response_grid``. Default None.
    threshold_sd : float
        Softness of the ``'p_threshold'`` opt-out, in logit-p units (fixed).
        0 (default) = hard threshold, needs ``quadrature='rotated'``; the plain
        GH rule needs a soft threshold (e.g. 0.25).
    quadrature : {'rotated', 'gh'}
        Integration over ``x_hat_p`` and the log-w noise for grid responses.
        'rotated' (default): GH along the bin boundary with an exact Newton
        solve across it (``n_nodes_rot`` nodes, ``n_newton`` steps); accurate
        also when ``beta_m * m_evidence_sd`` is small. 'gh': plain GH over
        ``x_hat_p`` (``n_nodes_outer``), used anyway for continuous responses
        and ``floor_model='p_threshold'``.
    n_nodes_outer, n_nodes_inner : int
        Gauss-Hermite nodes for ``x_hat_p`` (quadrature='gh') and for ``h``.
    n_nodes_rot, n_newton : int
        Nodes and Newton steps of the rotated rule.
    """

    paradigm_keys = []

    def __init__(self, paradigm, response_range=None, order_specific_noise=True,
                 p_prior='gaussian', prior_estimate='objective',
                 p_prior_mu=None, p_prior_sd=None, m_prior_mu=None, m_prior_sd=None,
                 response_grid=None, fit_motor_noise=False, p_lapse=0.05,
                 fit_lapse=False, floor_model=None, threshold_sd=0.0, censor_tol=1e-6,
                 quadrature='rotated', n_nodes_outer=30, n_nodes_inner=8,
                 n_nodes_rot=8, n_newton=1,
                 p_col='p', m_col='m', response_col='wtp', order_col='order'):
        if p_prior not in ('gaussian', 'flat'):
            raise ValueError("p_prior must be 'gaussian' or 'flat'")
        if prior_estimate not in ('objective', 'fitted'):
            raise ValueError("prior_estimate must be 'objective' or 'fitted'")
        self.p_col, self.m_col = p_col, m_col
        self.response_col, self.order_col = response_col, order_col
        self.order_specific_noise = order_specific_noise
        self.flat_p_prior = p_prior == 'flat'
        self.prior_estimate = prior_estimate
        self.fit_motor_noise = fit_motor_noise
        self.fit_lapse = fit_lapse
        self.p_lapse = float(p_lapse)
        if floor_model not in (None, 'lapse', 'p_threshold', 'ev_threshold'):
            raise ValueError("floor_model must be None, 'lapse', 'p_threshold' or 'ev_threshold'")
        if floor_model is not None and response_grid is None:
            raise NotImplementedError('floor_model requires a response_grid')
        self.floor_model = floor_model
        self.threshold_sd = float(threshold_sd)
        if floor_model == 'p_threshold' and quadrature == 'gh' and self.threshold_sd <= 0:
            raise ValueError("quadrature='gh' needs a soft p-threshold (threshold_sd > 0)")
        self.censor_tol = censor_tol
        self.response_grid = None if response_grid is None else np.asarray(response_grid, float)
        if self.response_grid is not None:
            if np.any(np.diff(self.response_grid) <= 0) or self.response_grid[0] <= 0:
                raise ValueError('response_grid must be positive and strictly increasing')
            self.log_grid = np.log(self.response_grid)
            self.grid_edges = _grid_edges(self.response_grid)

        p = paradigm[p_col].values.astype(float)
        if np.any((p <= 0) | (p >= 1)):
            raise ValueError('p must lie strictly between 0 and 1 (logit coding).')
        logit_p = logit_np(p)
        log_m = np.log(paradigm[m_col].values.astype(float))
        self.p_prior_mu = float(logit_p.mean()) if p_prior_mu is None else float(p_prior_mu)
        self.p_prior_sd = float(logit_p.std()) if p_prior_sd is None else float(p_prior_sd)
        self.m_prior_mu = float(log_m.mean()) if m_prior_mu is None else float(m_prior_mu)
        self.m_prior_sd = float(log_m.std()) if m_prior_sd is None else float(m_prior_sd)

        if response_range is None and self.response_grid is not None:
            response_range = (self.response_grid[0], self.response_grid[-1])
        if response_range is None:
            r = paradigm[response_col].values.astype(float)
            response_range = (r.min(), r.max())
        self.response_range = tuple(float(v) for v in response_range)
        self.log_response_range = tuple(np.log(self.response_range))

        if quadrature not in ('rotated', 'gh'):
            raise ValueError("quadrature must be 'rotated' or 'gh'")
        self.quadrature = quadrature
        self.n_nodes_outer, self.n_nodes_inner = n_nodes_outer, n_nodes_inner
        self.n_nodes_rot, self.n_newton = n_nodes_rot, n_newton
        super().__init__(paradigm)

    # ------------------------------------------------------------------ setup
    @property
    def evidence_sd_names(self):
        if self.order_specific_noise:
            return ['p_evidence_sd_first', 'p_evidence_sd_second',
                    'm_evidence_sd_first', 'm_evidence_sd_second']
        return ['p_evidence_sd', 'm_evidence_sd']

    def get_free_parameters(self):
        pars = {}
        for name in self.evidence_sd_names:
            centre = 1.0 if name.startswith('p_') else 0.3
            pars[name] = {'mu_intercept': inverse_softplus_np(centre), 'sigma_intercept': 0.5,
                          'transform': 'softplus'}
        if self.prior_estimate == 'fitted':
            if not self.flat_p_prior:
                pars['p_prior_mu'] = {'mu_intercept': self.p_prior_mu, 'sigma_intercept': 0.5,
                                      'transform': 'identity'}
                pars['p_prior_sd'] = {'mu_intercept': inverse_softplus_np(self.p_prior_sd),
                                      'sigma_intercept': 0.5, 'transform': 'softplus'}
            pars['m_prior_mu'] = {'mu_intercept': self.m_prior_mu, 'sigma_intercept': 0.5,
                                  'transform': 'identity'}
            pars['m_prior_sd'] = {'mu_intercept': inverse_softplus_np(self.m_prior_sd),
                                  'sigma_intercept': 0.5, 'transform': 'softplus'}
        if self.fit_motor_noise:
            pars['sigma_motor'] = {'mu_intercept': inverse_softplus_np(0.2), 'sigma_intercept': 0.5,
                                   'transform': 'softplus'}
        if self.fit_lapse:
            pars['p_lapse'] = {'mu_intercept': logit_np(0.05), 'sigma_intercept': 1.0,
                               'cauchy_sigma_intercept': 1.0, 'transform': 'logistic'}
        if self.floor_model is not None:
            pars['p_floor'] = {'mu_intercept': logit_np(0.02), 'sigma_intercept': 1.0,
                               'cauchy_sigma_intercept': 1.0, 'transform': 'logistic'}
        if self.floor_model == 'p_threshold':
            # logit-p units; prior centre p = 0.05, below most of the design
            pars['p_threshold'] = {'mu_intercept': logit_np(0.05), 'sigma_intercept': 1.0,
                                   'cauchy_sigma_intercept': 1.0, 'transform': 'identity'}
        if self.floor_model == 'ev_threshold':
            # log-WTP units; prior centre w = 0.3
            pars['ev_threshold'] = {'mu_intercept': np.log(0.3), 'sigma_intercept': 1.0,
                                    'cauchy_sigma_intercept': 1.0, 'transform': 'identity'}
        return pars

    def _p_first(self, paradigm):
        if not self.order_specific_noise:
            return np.ones(len(paradigm), dtype=bool)
        order = paradigm[self.order_col].astype(str).str.lower()
        if not order.isin(['pm', 'mp']).all():
            raise ValueError(f"'{self.order_col}' must be 'pm' or 'mp'")
        return (order == 'pm').values

    def _get_paradigm(self, paradigm=None, subject_mapping=None):
        if paradigm is None:
            paradigm = self.paradigm
        out = super()._get_paradigm(paradigm, subject_mapping=subject_mapping)
        out['logit_p'] = logit_np(paradigm[self.p_col].values.astype(float))
        out['log_m'] = np.log(paradigm[self.m_col].values.astype(float))
        out['p_first'] = self._p_first(paradigm).astype(float)
        if self.response_col in paradigm.columns:
            log_wtp = np.log(paradigm[self.response_col].values.astype(float))
            if self.response_grid is not None:
                ix = snap_to_grid(log_wtp, self.response_grid)
                tol = 1e-3 * np.diff(self.response_grid).min()
                w = paradigm[self.response_col].values.astype(float)
                off = np.abs(w - self.response_grid[ix]) > tol
                if np.any(off):
                    raise ValueError(f'{off.sum()} responses are not on response_grid '
                                     f'(e.g. {w[off][:5]}). Check the grid step.')
                log_wtp = self.log_grid[ix]
                out['grid_lo'] = self.grid_edges[ix]
                out['grid_hi'] = self.grid_edges[ix + 1]
                out['is_floor'] = (ix == 0).astype(float)
            out['log_wtp'] = log_wtp
        return out

    def get_model_inputs(self, parameters):
        return parameters

    # ------------------------------------------------------------- likelihood
    def _trialwise_evidence_sds(self, parameters, p_first, xp=pt):
        if not self.order_specific_noise:
            return parameters['p_evidence_sd'], parameters['m_evidence_sd']
        nu_p = xp.where(p_first > 0.5, parameters['p_evidence_sd_first'],
                        parameters['p_evidence_sd_second'])
        nu_m = xp.where(p_first > 0.5, parameters['m_evidence_sd_second'],
                        parameters['m_evidence_sd_first'])
        return nu_p, nu_m

    def _prior_values(self, parameters):
        if self.prior_estimate == 'fitted':
            mp = parameters.get('p_prior_mu', self.p_prior_mu)
            sp = parameters.get('p_prior_sd', self.p_prior_sd)
            return mp, sp, parameters['m_prior_mu'], parameters['m_prior_sd']
        return self.p_prior_mu, self.p_prior_sd, self.m_prior_mu, self.m_prior_sd

    def trialwise_quantities(self, logit_p, log_m, p_first, parameters, xp=pt):
        nu_p, nu_m = self._trialwise_evidence_sds(parameters, p_first, xp=xp)
        p_mu, p_sd, m_mu, m_sd = self._prior_values(parameters)
        sigma_motor = parameters['sigma_motor'] if self.fit_motor_noise else 0.0
        return wtp_observer_quantities(logit_p, log_m, nu_p, nu_m, p_mu, p_sd, m_mu, m_sd,
                                       sigma_motor, flat_p_prior=self.flat_p_prior, xp=xp)

    def _logp_fn(self):
        z_o, w_o = np.polynomial.hermite.hermgauss(self.n_nodes_outer)
        z_i, w_i = np.polynomial.hermite.hermgauss(self.n_nodes_inner)
        logw_o, logw_i = np.log(w_o), np.log(w_i)
        log_lo, log_hi = self.log_response_range
        tol = self.censor_tol
        grid = self.response_grid is not None
        log_lapse_density = (-np.log(len(self.response_grid)) if grid
                             else -np.log(log_hi - log_lo))

        def mix(t):
            # Gauss-Hermite average over the outer nodes (last axis)
            return pm.math.logsumexp(logw_o + t, axis=-1) - _LOG_SQRT_PI

        def model_terms(a_p, b_p, post_sd_p, a_m, sd_logw):
            x_hat = a_p[:, None] + np.sqrt(2.0) * b_p[:, None] * z_o          # (N, K)
            log_h = _log_h_pt(x_hat, post_sd_p[:, None], z_i, logw_i)
            return log_h + a_m[:, None], sd_logw[:, None]

        def with_lapse(ll_model, p_lapse):
            return pt.logaddexp(pt.log1p(-p_lapse) + ll_model, pt.log(p_lapse) + log_lapse_density)

        if grid:
            floor_model, kappa = self.floor_model, self.threshold_sd
            floor_hi = float(self.grid_edges[1])
            rotated = self.quadrature == 'rotated'
            z_r, w_r = np.polynomial.hermite.hermgauss(self.n_nodes_rot)
            open_lo, open_hi = self.grid_edges[1] - 1.0, self.grid_edges[-2] + 1.0
            n_newton = self.n_newton

            def logp(value, a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, grid_lo, grid_hi,
                     is_floor, p_floor, threshold):
                mu, sd = model_terms(a_p, b_p, post_sd_p, a_m, sd_logw)
                lo, hi = grid_lo[:, None], grid_hi[:, None]
                if floor_model == 'ev_threshold':
                    # opted out below the threshold: floor bin extends up to it,
                    # bins below it lose their mass (tiny gap keeps logs finite)
                    th = threshold[:, None]
                    hi = pt.switch(is_floor[:, None] > 0.5, pt.maximum(hi, th), hi)
                    lo = pt.switch(is_floor[:, None] > 0.5, lo,
                                   pt.minimum(pt.maximum(lo, th), hi - 1e-6))
                if rotated:
                    lo, hi = lo[:, 0], hi[:, 0]
                    x_th = threshold if floor_model == 'p_threshold' else None
                    ll_model = _rotated_log_mass(a_p, b_p, post_sd_p, a_m, sd_logw, lo, hi,
                                                 lo < open_lo, hi > open_hi, z_r, np.log(w_r),
                                                 z_i, logw_i, n_newton, x_threshold=x_th)
                    if floor_model == 'p_threshold':
                        # hard threshold: opted out with probability P(x_hat < threshold)
                        ll_out = log_ndtr((threshold - a_p) / b_p)
                        ll_model = pt.switch(is_floor > 0.5, pt.logaddexp(ll_model, ll_out), ll_model)
                elif floor_model == 'p_threshold':
                    mass = _log_std_normal_mass((lo - mu) / sd, (hi - mu) / sd)
                    x_hat = a_p[:, None] + np.sqrt(2.0) * b_p[:, None] * z_o
                    z = (x_hat - threshold[:, None]) / kappa
                    ll_in = mix(log_ndtr(z) + mass)
                    ll_out = mix(log_ndtr(-z))
                    ll_model = pt.switch(is_floor > 0.5, pt.logaddexp(ll_in, ll_out), ll_in)
                else:
                    ll_model = mix(_log_std_normal_mass((lo - mu) / sd, (hi - mu) / sd))
                if floor_model is None:
                    return with_lapse(ll_model, p_lapse)
                # p_floor acts on the non-lapse trials, so the weights always sum to 1
                ll_engaged = pt.log1p(-p_floor) + ll_model
                ll_engaged = pt.switch(is_floor > 0.5, pt.logaddexp(ll_engaged, pt.log(p_floor)),
                                       ll_engaged)
                return pt.logaddexp(pt.log1p(-p_lapse) + ll_engaged,
                                    pt.log(p_lapse) + log_lapse_density)
            return logp

        def logp(value, a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, grid_lo, grid_hi,
                 is_floor, p_floor, threshold):
            mu, sd = model_terms(a_p, b_p, post_sd_p, a_m, sd_logw)
            y = value[:, None]
            dens = pm.logp(pm.Normal.dist(mu, sd), y)
            left = log_ndtr((log_lo - mu) / sd)
            right = log_ndtr((mu - log_hi) / sd)
            is_left = value <= log_lo + tol
            is_right = value >= log_hi - tol
            ll_model = pt.switch(is_left, mix(left), pt.switch(is_right, mix(right), mix(dens)))
            # lapses are continuous on (log_lo, log_hi): no point mass at the bounds
            return pt.switch(is_left | is_right, pt.log1p(-p_lapse) + ll_model,
                             with_lapse(ll_model, p_lapse))

        return logp

    def _random_fn(self):
        log_lo, log_hi = self.log_response_range
        grid = self.response_grid

        def random(a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, grid_lo=None, grid_hi=None,
                   is_floor=None, p_floor=0.0, threshold=0.0, rng=None, size=None):
            return self._simulate_trials(a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse,
                                         p_floor, threshold, rng=rng, size=size)

        return random

    def _simulate_trials(self, a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor=0.0,
                         threshold=0.0, rng=None, size=None):
        """Simulated log-WTP (on the grid when there is one)."""
        rng = np.random.default_rng(rng)
        log_lo, log_hi = self.log_response_range
        if self.response_grid is None:
            return simulate_log_wtp(a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse,
                                    log_lo, log_hi, rng=rng, size=size)
        a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor, threshold = np.broadcast_arrays(
            *[np.asarray(v, dtype=float) for v in
              (a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor, threshold)])
        shape = a_p.shape if size is None else tuple(np.atleast_1d(size))
        args = (a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor, threshold)
        a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor, threshold = [
            np.broadcast_to(v, shape) for v in args]
        x_hat_p = rng.normal(a_p, b_p)
        logw = _log_h_np(x_hat_p, post_sd_p) + rng.normal(a_m, sd_logw)
        ix = snap_to_grid(logw, self.response_grid)
        if self.floor_model == 'p_threshold':
            if self.threshold_sd > 0:
                opt_in = rng.uniform(size=shape) < _ndtr_np((x_hat_p - threshold) / self.threshold_sd)
            else:
                opt_in = x_hat_p >= threshold
            ix = np.where(opt_in, ix, 0)
        elif self.floor_model == 'ev_threshold':
            ix = np.where(logw >= threshold, ix, 0)
        u = rng.uniform(size=shape)
        ix = np.where(u < p_lapse, rng.integers(0, len(self.response_grid), size=shape), ix)
        if self.floor_model is not None:
            floor = rng.uniform(size=shape) < p_floor
            ix = np.where((u >= p_lapse) & floor, 0, ix)
        return self.log_grid[ix]

    def build_likelihood(self, parameters, save_p_choice=False):
        model = pm.Model.get_context()
        a_p, b_p, post_sd_p, a_m, sd_logw = self.trialwise_quantities(
            model['logit_p'], model['log_m'], model['p_first'], parameters)
        n = model['logit_p'].shape[0]
        ones = pt.ones(n)
        p_lapse = parameters['p_lapse'] if self.fit_lapse else self.p_lapse
        if self.response_grid is not None:
            grid_lo, grid_hi, is_floor = model['grid_lo'], model['grid_hi'], model['is_floor']
        else:
            grid_lo = grid_hi = is_floor = pt.zeros(n)
        p_floor = parameters['p_floor'] if self.floor_model else pt.zeros(n)
        if self.floor_model in ('p_threshold', 'ev_threshold'):
            threshold = parameters[self.floor_model]
        else:
            threshold = pt.zeros(n)
        pm.CustomDist('ll', a_p * ones, b_p * ones, post_sd_p * ones, a_m * ones,
                      sd_logw * ones, p_lapse * ones, grid_lo, grid_hi, is_floor,
                      p_floor * ones, threshold * ones,
                      logp=self._logp_fn(), random=self._random_fn(),
                      observed=model['log_wtp'])

    # --------------------------------------------------------- simulate / PPC
    def simulate(self, paradigm, parameters, n_samples=1, random_seed=None):
        """Simulate WTP reports.

        ``parameters``: dict of scalars (one parameter set for all trials) or a
        DataFrame indexed by ``subject`` (one row per subject; ``paradigm`` then
        needs ``subject`` as index level or column). Returns ``paradigm`` with
        a ``simulated_wtp`` column (stacked over a ``sample`` level when
        ``n_samples > 1``). Responses fall on ``response_grid`` if there is one.
        """
        rng = np.random.default_rng(random_seed)
        if isinstance(parameters, pd.DataFrame):
            subj = (paradigm.index.get_level_values('subject') if 'subject' in paradigm.index.names
                    else paradigm['subject'])
            pars = {k: parameters.loc[subj, k].values for k in parameters.columns}
        else:
            pars = dict(parameters)
        logit_p = logit_np(paradigm[self.p_col].values.astype(float))
        log_m = np.log(paradigm[self.m_col].values.astype(float))
        p_first = self._p_first(paradigm).astype(float)
        q = self.trialwise_quantities(logit_p, log_m, p_first, pars, xp=np)
        p_lapse = pars['p_lapse'] if self.fit_lapse else self.p_lapse
        p_floor = pars.get('p_floor', 0.0) if self.floor_model else 0.0
        threshold = 0.0
        if self.floor_model in ('p_threshold', 'ev_threshold'):
            threshold = pars[self.floor_model]
        q = np.broadcast_arrays(*q, p_lapse, p_floor, threshold)
        out = [paradigm.assign(simulated_wtp=np.exp(self._simulate_trials(*q, rng=rng)))
               for _ in range(n_samples)]
        if n_samples == 1:
            return out[0]
        return pd.concat(out, keys=np.arange(1, n_samples + 1), names=['sample'])

    def ppc(self, paradigm, idata, n_posterior_samples=200, random_seed=None,
            progressbar=False):
        """Posterior-predictive WTP for the fitted data.

        Returns a DataFrame indexed by ``paradigm.index`` + ``ppc_sample`` with
        column ``simulated_wtp`` (natural units, censored at the bounds).
        """
        post = idata.posterior
        n_total = post.sizes['chain'] * post.sizes['draw']
        step = max(1, n_total // n_posterior_samples)
        stacked = post.stack(sample=('chain', 'draw'))
        thinned = stacked.isel(sample=slice(None, None, step)).isel(
            sample=slice(0, n_posterior_samples))
        thinned = thinned.drop_vars(['sample', 'chain', 'draw'], errors='ignore')
        thinned = thinned.rename({'sample': 'draw'}).expand_dims('chain')
        with self.estimation_model:
            pp = pm.sample_posterior_predictive(thinned, var_names=['ll'],
                                                random_seed=random_seed,
                                                progressbar=progressbar)
        arr = np.exp(pp.posterior_predictive['ll'].values[0])
        assert arr.shape[1] == len(paradigm), 'PPC trial count does not match paradigm'
        out = pd.DataFrame(arr.T, index=paradigm.index,
                           columns=pd.Index(np.arange(arr.shape[0]), name='ppc_sample'))
        return out.stack().rename('simulated_wtp').to_frame()


class WillingnessToPayRegressionModel(RegressionModel, WillingnessToPayModel):
    """:class:`WillingnessToPayModel` with patsy formulas on any parameter.

    E.g. evidence noise that differs between visits::

        WillingnessToPayRegressionModel(
            df, order_specific_noise=False,
            fixed_regressors={'p_evidence_sd': 'C(order) * C(visit)'},
            random_regressors={'p_evidence_sd': 'C(order) * C(visit)'})
    """

    def __init__(self, paradigm, regressors=None, fixed_regressors=None,
                 random_regressors=None, **kwargs):
        RegressionModel.__init__(self, regressors, fixed_regressors=fixed_regressors,
                                 random_regressors=random_regressors)
        WillingnessToPayModel.__init__(self, paradigm, **kwargs)
