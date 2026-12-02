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

   - ``'lapse'``: with probability ``p_floor`` (the floor lapse, fitted) the
     report is the floor. Mixture::

         p_lapse * uniform + (1 - p_lapse) * (p_floor * [floor] + (1 - p_floor) * model)

   - ``'p_threshold'``: the observer opts out (reports the floor) when its
     posterior mean of logit p falls below ``p_threshold``. Hard threshold by
     default; soft with ``threshold_sd > 0``:
     ``P(opt in | x_hat_p) = Phi((x_hat_p - p_threshold) / threshold_sd)``.
   - ``'ev_threshold'``: the observer opts out when its posterior-mean EV
     ``w`` is low: ``P(opt in | log w) = Phi((log w - ev_threshold) / threshold_sd)``
     on the latent log w (before rounding); opted-out trials report the floor.
     ``threshold_sd`` (log-WTP units) defaults to 0.3 (fixed; ``fit_threshold_sd``
     fits it); 0 gives the hard threshold ``log w < ev_threshold``. The hard version
     switches whole grid bins on and off as the threshold moves, so the likelihood
     has kinks and many local optima; s = 0.3 spreads the 10-90% opt-in range over
     a factor ~2.2 in w (+-1.28 s), i.e. across the 2-4 lowest grid bins (0.2 -> 0.4
     alone spans 0.69 log units), and is of the order of the payoff noise
     ``beta_m nu_m``, so the opt-out is about as noisy as the valuation itself.

   The threshold models have no floor lapse (no ``p_floor``): the floor gets
   mass only from the opt-out and the uniform lapse. Mixture::

         p_lapse * uniform + (1 - p_lapse) * model_with_opt_out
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

Soft EV threshold: likelihood
-----------------------------
Opt-in masses of a bin, ``int_bin p(log w) Phi((log w - theta) / s)``, are computed
per line of the rotated rule: along a line log w increases in v and is
interpolated linearly between the two solved bin edges (tangent at the solved edge
for the open outer bins), so the weight is ``Phi((v - v_theta) / tau)``; the v
integral is Gauss-Legendre split at ``v_theta`` (exact hard limit as s -> 0). The
total opt-out mass ``P(log w + s eta < theta)`` (eta an independent normal, folded
into the payoff noise) is the open bottom bin below theta with the payoff SD
widened to ``sqrt(sd^2 + s^2)``, computed exactly by the same rotated scheme. With
``quadrature='gh'`` both are exact per outer node. Masses sum to 1 to ~1e-4
(rotated; the chord in the wide low-w bins) or ~1e-7 (GH).

Probability-dependent payoff noise (``fit_m_noise_p_exponent``)
---------------------------------------------------------------
Khaw, Li & Woodford (2022): an error in the payoff estimate costs in proportion to
``p_hat^2``, so payoffs are encoded less precisely when the perceived probability is
low, shrink more toward the payoff prior, and the stake-size effect is steeper at
low p. Parametric version, with ``kappa = m_noise_p_exponent``::

    nu_m,eff = nu_m (p_hat / 0.5)^-kappa,    p_hat = h(x_hat_p) = E[p | r_p]
    beta_m(x_hat_p) = sigma_m^2 / (sigma_m^2 + nu_m,eff^2)
    a_m(x_hat_p) = beta_m log m + (1 - beta_m) mu_m + beta_m nu_m,eff^2 / 2
    b_m(x_hat_p) = beta_m nu_m,eff,   x_hat_m | x_hat_p ~ N(a_m, b_m)

``nu_m`` is the order-specific payoff SD at ``p_hat = 0.5``: the normalisation keeps
its meaning (and its prior centre) whatever kappa. It should also reduce the
trade-off between ``log nu_m`` and kappa in ``log nu_m,eff = log nu_m - kappa (log
p_hat - log 0.5)`` (not checked). The observer knows its own
precision and decodes with ``nu_m,eff`` (Bayes-consistent). kappa = 0 is the model
above exactly; kappa = 1 is noise SD ~ 1/p_hat (precision ~ p_hat^2). Identity link,
prior N(0, 1). The simulator draws ``r_m ~ N(log m, nu_m,eff)`` given the trial's
``x_hat_p``.

Likelihood: ``log w = mu(x_hat_p) + sd(x_hat_p) eps`` with mean and SD depending on
x_hat_p, so the bin edges in the standardised (x_hat_p, eps) plane are curves
``eps_b(z) = (e - mu(z)) / sd(z)``. :func:`_rotated_log_mass_pdn` linearises at the
design point (edge point nearest the origin), tilts the lines so that each crosses
an edge once (``F`` is always increasing in eps, not always in x_hat_p), confines
roots to a window and uses a bracketed Newton solve (12 GH nodes, 2 Newton steps by
default). Accuracy against a dense 2D reference (max abs pmf error over the grid):
<= 2e-4 for |kappa| <= 1 across nu_p in [0.5, 2.5], nu_m in [0.05, 0.6] and the
design's (p, m) corners, except kappa = -1 with nu_m = 0.05 at (p 0.06, m 56)
(1.7e-3); at kappa = 1.5 up to ~1e-2 at (p 0.05, m 7), worse beyond. There the
edge is L-shaped (steep where beta_m -> 0 makes sd tiny, flat where beta_m is
moderate) and no single family of parallel lines resolves the bend; raising
``n_nodes_rot`` helps partly. Log payoff code only; works with motor noise,
continuous responses and every floor model.

Payoff code (``m_encoding``)
----------------------------
``'log'`` (default) is the model above. ``'power'`` and ``'power_offset'``
replace ``log m`` by a Box-Cox code with an optional offset (as
``number_encoding='power_offset'`` in bauer's ``magnitude_value``)::

    f(m) = ((m + c)^alpha - 1) / alpha        (alpha -> 0: log(m + c))
    y(m) = log m_lo + L (f(m) - f(m_lo)) / (f(m_hi) - f(m_lo)),   L = log(m_hi / m_lo)
    r_m ~ N(y(m), nu_m),   prior y ~ N(mu_m, sigma_m),   posterior N(x_hat_m, beta_m nu_m^2)

with ``alpha = m_code_exponent`` and ``c = m_code_offset`` (dots; 0 for
``'power'``), and ``m_lo``, ``m_hi`` the smallest and largest payoff in the
paradigm passed to the constructor. Choices:

- Normalisation. ``y`` is ``f`` mapped affinely so that it equals ``log m`` at
  ``m_lo`` and ``m_hi`` (an affine map of the code changes nothing but the units
  of ``nu_m``). The raw Box-Cox range over 7-56 dots grows ~25-fold from
  alpha = 0 to 1, so ``nu_m`` in raw code units would trade off with alpha by
  construction. Normalised, ``nu_m`` stays in log-equivalent units over the
  design, its prior centre (0.3) keeps its meaning, a fitted prior on the code
  stays centred on the log values, and alpha = c = 0 is exactly the log model.
- Objective prior: ``mu_m``, ``sigma_m`` are the mean and SD of ``y(m)`` over
  the constructor paradigm's payoffs, recomputed in the graph from (alpha, c).
- Report: ``E[m | r_m] = g(x_hat_m) = E[phi(Y)]``, ``Y ~ N(x_hat_m, beta_m nu_m^2)``,
  ``phi(y) = max(f^-1(y), 0)``, ``f^-1(y) = (1 + alpha f)^(1/alpha) - c``. The
  Gaussian posterior on the code has mass below the code of m = 0 (and, for
  alpha > 0, beyond the code's support ``1 + alpha f > 0``); such code values
  decode to a payoff of 0. This is a continuous extension of f^-1, not a hard
  clamp on ``1 + alpha y``: phi is exactly 0 there, so the gradient is exact,
  and phi stays log-concave, so g is log-concave (Prekopa), which the Newton
  solve relies on. g has no closed form; it is integrated with Gauss-Legendre
  over the part of the posterior above the kink (``n_nodes_m_inner`` nodes),
  because Gauss-Hermite converges slowly across it.
- alpha > 0 (softplus link, median 0.5). For alpha < 0 the code is bounded above
  and f^-1 diverges at the bound so fast that E[m | r_m] is infinite under a
  Gaussian posterior: the L2 report does not exist.
- Likelihood: ``log w = log h(x_hat_p) + log g(x_hat_m)``, no longer Gaussian
  given x_hat_p. Grid masses come from :func:`_rotated_log_mass_code`, the
  rotated rule with a safeguarded Newton solve across the bin boundary. Needs a
  ``response_grid``; no motor noise (``fit_motor_noise=False``).

Data columns: ``p`` (0 < p < 1), ``m`` (> 0), ``wtp`` (> 0) and ``order``
(``'pm'``/``'mp'``, case-insensitive; only needed with
``order_specific_noise``), with ``subject`` in the index for hierarchical fits.
"""
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor import config
from pytensor.scalar.basic import UnaryScalarOp, same_out
from pytensor.tensor.elemwise import Elemwise
from scipy.special import logsumexp as _logsumexp_np

from ..core import BaseModel, RegressionModel
from ..utils.math import inverse_softplus_np, logit_np


class ScalarStopGradient(UnaryScalarOp):
    """Scalar identity with zero gradient that also stops JAX autodiff.

    ``pytensor.gradient.zero_grad`` is a ``ViewOp``; the ``local_view_op`` rewrite
    removes every ViewOp before the graph is lowered, so in a jaxified logp it
    becomes the identity and ``jax.grad`` (numpyro, blackjax) differentiates through
    everything it was meant to hide: Newton iterates, brackets, argmin selections and
    unselected ``switch`` branches, giving NaN gradients with finite values. This
    scalar op (used through Elemwise, so it fuses like any other elemwise op) has a
    zero gradient, C code ``z = x`` and the JAX dispatch ``jax.lax.stop_gradient``.
    """

    nfunc_spec = None

    def impl(self, x):
        return x

    def c_code(self, node, name, inputs, outputs, sub):
        return f"{outputs[0]} = {inputs[0]};"

    def c_code_cache_version(self):
        return (1,)

    def grad(self, inputs, output_grads):
        return [inputs[0].zeros_like().astype(config.floatX)]


_stop_gradient = Elemwise(ScalarStopGradient(same_out, name='stop_gradient'))


def zero_grad(x):
    """Identity with zero gradient, also under JAX autodiff (see :class:`ScalarStopGradient`)."""
    return _stop_gradient(pt.as_tensor_variable(x))


try:
    from pytensor.link.jax.dispatch import jax_funcify

    @jax_funcify.register(ScalarStopGradient)
    def _jax_funcify_stop_gradient(op, **kwargs):
        import jax

        def stop_gradient(x):
            return jax.lax.stop_gradient(x)
        return stop_gradient
except ImportError:      # pragma: no cover - JAX not installed
    pass

_LOG_SQRT_PI = 0.5 * np.log(np.pi)
M_ENCODINGS = ('log', 'power', 'power_offset')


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


_GL_SOFT = np.polynomial.legendre.leggauss(6)
_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _log_line_mass_soft(v_lo, v_hi, v_th, tau, v_max=8.0):
    """Soft opt-in along a line: log ``int_{v_lo}^{v_hi} phi(v) Phi((v - v_th) / tau) dv``.

    v is a standard normal coordinate along which log w increases, linearly between
    the bin edges (``v_th``: where that line reaches the threshold; ``tau = s / slope``),
    so ``Phi((v - v_th) / tau) = P(opt in | log w)``. Gauss-Legendre (6 nodes) on the
    sub-intervals between the sorted split points ``v_th``, ``v_th +- 6 tau``, 0 and
    +-3: max abs error ~1e-5 for tau in [0.01, 20], and tau -> 0 is the hard threshold.
    Shapes broadcast.
    """
    t, w = _GL_SOFT
    a = pt.clip(v_lo, -v_max, v_max)
    b = pt.maximum(pt.clip(v_hi, -v_max, v_max), a)
    zero = 0.0 * v_th
    inner = [v_th, v_th - 6.0 * tau, v_th + 6.0 * tau, zero, zero - 3.0, zero + 3.0]
    pts = pt.sort(pt.stack([a, b] + [pt.clip(p, a, b) for p in inner], axis=-1), axis=-1)
    lo_, hi_ = pts[..., :-1, None], pts[..., 1:, None]
    half = 0.5 * (hi_ - lo_)
    x = lo_ + half * (t + 1.0)
    terms = (pt.log(pt.maximum(half, 1e-300)) + np.log(w) - 0.5 * x ** 2 - _LOG_SQRT_2PI
             + log_ndtr((x - v_th[..., None, None]) / tau[..., None, None]))
    return _lse(pt.concatenate([terms[..., i, :] for i in range(7)], axis=-1))


def _soft_chord(v_lo, v_hi, d_lo, d_hi, lo, hi, is_bottom, is_top, theta, s_th, v_max):
    """(v_th, tau) on each line from the chord of log w between the two bin edges
    (``lo`` at ``v_lo``, ``hi`` at ``v_hi``); an open edge is replaced by the tangent at
    the other edge (``d_*`` = d log w / dv there), evaluated at ``-+v_max``."""
    v_lo = pt.switch(is_bottom, -v_max, v_lo)
    v_hi = pt.switch(is_top, v_max, v_hi)
    y_lo = pt.switch(is_bottom, hi + d_hi * (v_lo - v_hi), lo)
    y_hi = pt.switch(is_top, lo + d_lo * (v_hi - v_lo), hi)
    slope = pt.maximum((y_hi - y_lo) / pt.maximum(v_hi - v_lo, 1e-12), 1e-12)
    return v_lo + (theta - y_lo) / slope, s_th / slope


def _soft_log_mass(ll_lines, logw_rot, is_floor, ll_out):
    """Average the per-line opt-in masses over the GH rule; floor trials add the
    total opt-out mass ``ll_out``."""
    ll_in = _lse(logw_rot + ll_lines) - _LOG_SQRT_PI
    return pt.switch(is_floor, pt.logaddexp(ll_in, ll_out), ll_in)


def _rotated_log_mass(a_p, b_p, post_sd, a_m, sd, lo, hi, is_bottom, is_top,
                      z_rot, logw_rot, z_inner, logw_inner, n_newton=1, x_threshold=None,
                      soft=None):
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

    ``soft = (theta, s, is_floor)``: soft opt-out on the latent log w (``floor_model=
    'ev_threshold'`` with ``threshold_sd = s > 0``). In-bin opt-in masses per line with
    log w linear between the solved edges (:func:`_log_line_mass_soft`); the total
    opt-out mass ``P(log w + s eta < theta)`` exactly, as the open bottom bin below
    theta with the payoff SD widened to ``sqrt(sd^2 + s^2)``.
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
        return v - val / zero_grad(dF), dF

    v_hi = boundary(pt.switch(is_top, 0.0, hi))[0]
    v_lo = boundary(pt.switch(is_bottom, 0.0, lo))[0]
    if soft is not None:
        theta, s_th, is_floor = soft
        v_lo, d_lo = boundary(pt.switch(is_bottom, 0.0, lo))
        v_hi, d_hi = boundary(pt.switch(is_top, 0.0, hi))
        col = lambda v: v[:, None]
        v_t, tau = _soft_chord(v_lo, v_hi, d_lo, d_hi, col(lo), col(hi), col(is_bottom),
                               col(is_top), col(theta), col(s_th), 8.0)
        ll_lines = _log_line_mass_soft(pt.switch(col(is_bottom), -8.0, v_lo),
                                       pt.switch(col(is_top), 8.0, v_hi), v_t, tau)
        ll_out = _rotated_log_mass(a_p, b_p, post_sd, a_m, pt.sqrt(sd ** 2 + s_th ** 2),
                                   theta - 1.0, theta, pt.ge(theta, theta), pt.lt(theta, theta),
                                   z_rot, logw_rot, z_inner, logw_inner, n_newton)
        return _soft_log_mass(ll_lines, logw_rot, is_floor, ll_out)
    # open-ended outer bins: put the missing edge 50 SD beyond the other one
    v_hi = pt.switch(is_top[:, None], pt.maximum(50.0, v_lo + 50.0), v_hi)
    v_lo = pt.switch(is_bottom[:, None], pt.minimum(-50.0, v_hi - 50.0), v_lo)
    if x_threshold is not None:
        v_th = ((x_threshold - a_p) / b_p)[:, None] / c[:, None] + (s / c)[:, None] * u
        # bins fully below the threshold keep a negligible sliver (finite logs/gradients)
        v_lo = pt.minimum(pt.maximum(v_lo, v_th), v_hi - 1e-8)
    return pm.math.logsumexp(logw_rot + _log_std_normal_mass(v_lo, v_hi), axis=-1) - _LOG_SQRT_PI


# ----------------------------------------------------- power-law payoff code
_ALPHA_MIN = 1e-5      # Box-Cox exponent floor (alpha -> 0 is the log code)
_LOG_FLOOR = -1e3      # log decoded payoff at quadrature nodes outside the code's support


def m_code_np(m, alpha, offset, m_lo, m_hi, xp=np):
    """Normalised payoff code: f(m) = ((m + c)^alpha - 1) / alpha, mapped affinely so
    that it equals ``log m`` at the design's smallest and largest payoff::

        y(m) = log m_lo + L (q(m) - q(m_lo)) / (q(m_hi) - q(m_lo)),  q = (m + c)^alpha,
        L = log(m_hi / m_lo)

    computed with ``expm1`` so that alpha -> 0 gives ``log(m + c)`` (rescaled), and
    ``log m`` exactly when also c = 0. ``m`` broadcasts against ``alpha``/``offset``.
    """
    a = xp.maximum(alpha, _ALPHA_MIN)
    l_lo = xp.log(m_lo + offset)
    kappa = xp.expm1(a * (xp.log(m_hi + offset) - l_lo))
    return np.log(m_lo) + np.log(m_hi / m_lo) * xp.expm1(a * (xp.log(m + offset) - l_lo)) / kappa


def _m_code_constants(alpha, offset, m_lo, m_hi, xp=np):
    """(alpha floored, log(m_lo + c), kappa = q(m_hi)/q(m_lo) - 1) of the decoder."""
    a = xp.maximum(alpha, _ALPHA_MIN)
    l_lo = xp.log(m_lo + offset)
    return a, l_lo, xp.expm1(a * (xp.log(m_hi + offset) - l_lo))


def _log_phi(y, a, l_lo, kappa, log_c, log_m_lo, L, xp=pt, slope=False):
    """log of the decoded payoff phi(y) = max(f^-1(y), 0) (and of d phi / dy).

    f^-1(y) = exp(l) - c with ``l = log(m_lo + c) + log1p(rho kappa) / alpha`` and
    ``rho = (y - log m_lo) / L``. Outside the code's support (``1 + rho kappa <= 0``
    or ``exp(l) <= c``) the payoff decodes to 0, represented by ``_LOG_FLOOR``.
    Unused switch branches only ever see safe inputs (no NaN gradients).
    ``log_c=None``: no offset (c = 0).
    """
    where = pt.switch if xp is pt else np.where
    arg = (y - log_m_lo) / L * kappa
    ok = arg > -1.0 + 1e-12
    lu = xp.log1p(where(ok, arg, 0.0))
    l = l_lo + lu / a
    if log_c is None:
        log_phi = l
    else:
        log_ratio = log_c - l                       # log(c / (m + c))
        ok = ok & (log_ratio < -1e-12)
        log_phi = l + xp.log1p(-xp.exp(where(ok, log_ratio, -1.0)))
    log_phi = where(ok, log_phi, _LOG_FLOOR)
    if not slope:
        return log_phi
    # d phi / dy = exp(l) kappa / (alpha L (1 + rho kappa))
    log_dphi = where(ok, l + xp.log(kappa / (a * L)) - lu, 2 * _LOG_FLOOR)
    return log_phi, log_dphi


def _lse(x, axis=-1):
    """Stable logsumexp (pm.math.logsumexp is plain log(sum(exp)) and relies on a graph
    rewrite that does not always fire, e.g. under constant folding)."""
    mx = zero_grad(pt.max(x, axis=axis, keepdims=True))
    return pt.log(pt.sum(pt.exp(x - mx), axis=axis)) + pt.squeeze(mx, axis=axis)


_Z_MAX = 6.0           # window of the inner payoff rule, in posterior SDs (mass beyond: 1e-9)


def _log_g_gl(x, post_sd, a, l_lo, kappa, log_c, log_m_lo, L, t_gl, logw_gl, xp=pt,
              slope=True):
    """log g(x) (and d log g / dx), g(x) = E[phi(Y)], Y ~ N(x, post_sd^2).

    phi is 0 below the code of m = 0, ``y0 = log m_lo + L ((c / (m_lo + c))^alpha - 1) / kappa``,
    and smooth above it. A Gauss-Hermite rule converges slowly across that kink, so
    integrate with Gauss-Legendre over the standardised window ``z in [max(z0, -Z), Z]``,
    ``z0 = (y0 - x) / post_sd``, ``Z = 6``, Gaussian density in the integrand. The
    window's lower end moves with the parameters, but phi(y0) = 0, so the Leibniz
    boundary term vanishes and differentiating through the node positions is exact.
    Per-trial arguments have the shape of ``x``; trailing axis = nodes.
    """
    e = lambda v: v[..., None]
    if log_c is None:
        y0 = log_m_lo - L / kappa
    else:
        y0 = log_m_lo + L * xp.expm1(a * (log_c - l_lo)) / kappa
    z_lo = xp.clip((y0 - x) / post_sd, -_Z_MAX, _Z_MAX - 1e-3)
    half = 0.5 * (_Z_MAX - z_lo)
    z = e(z_lo) + e(half) * (t_gl + 1.0)
    logw = e(xp.log(half)) + logw_gl - 0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)
    y = e(x) + e(post_sd) * z
    out = _log_phi(y, e(a), e(l_lo), e(kappa), None if log_c is None else e(log_c),
                   log_m_lo, L, xp=xp, slope=slope)
    if not slope:
        return (_lse(logw + out) if xp is pt else _logsumexp_np(logw + out, axis=-1))
    lg = _lse(logw + out[0])
    return lg, pt.exp(_lse(logw + out[1]) - lg)


def _log_g_np(x, post_sd, alpha, offset, m_lo, m_hi, n_nodes=200):
    """numpy log E[max(f^-1(Y), 0)], Y ~ N(x, post_sd^2) (simulator; many nodes)."""
    t, w = np.polynomial.legendre.leggauss(n_nodes)
    a, l_lo, kappa = _m_code_constants(np.asarray(alpha, float), np.asarray(offset, float),
                                       m_lo, m_hi)
    offset = np.asarray(offset, float)
    has_offset = np.any(offset > 0)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        log_c = np.log(np.maximum(offset, 1e-300)) if has_offset else None
        return _log_g_gl(np.asarray(x, float), np.asarray(post_sd, float), a, l_lo, kappa, log_c,
                         np.log(m_lo), np.log(m_hi / m_lo), t, np.log(w), xp=np, slope=False)


def _rotated_log_mass_code(a_p, b_p, post_sd, a_m, b_m, log_g, lo, hi, is_bottom, is_top,
                           z_rot, logw_rot, z_inner, logw_inner, n_newton=2,
                           x_threshold=None, max_step=4.0):
    """log P(lo < log h(x_hat_p) + log g(x_hat_m) < hi), x_hat_p, x_hat_m independent normals.

    The generalisation of :func:`_rotated_log_mass` to a nonlinear, monotone payoff
    term ``log g`` (``log_g(x) -> (log g, d log g / dx)``, broadcasting per-trial
    parameters over ``x`` of shape (N,) or (N, K)). In the standardised plane
    ``z_p = (x_hat_p - a_p) / b_p``, ``z_m = (x_hat_m - a_m) / b_m`` the boundary is
    linearised at ``x_hat_m = a_m`` (log g and its slope from the inner rule) and at
    the probit inverse of log h; rotate so u runs along it and v across it
    (``z_p = c v - s u``, ``z_m = s v + c u``, c, s >= 0), GH over u, and solve for the
    exact boundary in v per node.

    Newton safeguards. Along each line, F(v) = log h + log g - e is increasing (both
    slopes > 0) and, in exact arithmetic, concave: h and g are Gaussian averages of
    log-concave functions (expit; the clamped power-law decoder, see the module
    docstring), hence log-concave (Prekopa). Newton is then monotone after its first
    step. The quadrature versions are only nearly log-concave (nodes leave the decoder's
    support one at a time), so each step is (i) clipped to ``max_step`` SDs, and (ii)
    kept inside a bracket [largest v seen with F < 0, smallest v seen with F > 0]:
    a candidate outside it is replaced by the bracket's midpoint (bisection).
    """
    sq = np.sqrt(2.0)
    k = 1.0 / pt.sqrt(1.0 + np.pi * post_sd ** 2 / 8.0)
    e_mid = pt.switch(is_bottom, hi, pt.switch(is_top, lo, 0.5 * (lo + hi)))
    lg0, gm0 = log_g(a_m)
    t0 = pt.minimum(e_mid - lg0, -1e-6)
    x0 = (t0 - pt.log(-pt.expm1(t0))) / k
    g0 = k * -pt.expm1(t0)
    A_p, A_m = g0 * b_p, gm0 * b_m
    r = pt.sqrt(A_p ** 2 + A_m ** 2)
    c, s = zero_grad(A_p / r), zero_grad(A_m / r)
    v_lin = zero_grad((-lg0 - t0 - g0 * (a_p - x0)) / r)
    u = sq * z_rot
    col = lambda v: v[:, None]

    def F(v, e):
        xp_ = col(a_p) + col(b_p) * (col(c) * v - col(s) * u)
        xm_ = col(a_m) + col(b_m) * (col(s) * v + col(c) * u)
        lh, gp = _log_h_and_slope_pt(xp_, col(post_sd), z_inner, logw_inner)
        lg, gm = log_g(xm_)
        dF = gp * col(b_p) * col(c) + gm * col(b_m) * col(s)
        return lh + lg - col(e), pt.maximum(dF, 1e-12)

    def boundary(e):
        v = zero_grad(v_lin + e / r)[:, None] + 0.0 * u
        big = 1e3
        v_left, v_right = v - 2 * big, v + 2 * big
        for _ in range(n_newton):
            val, dF = F(v, e)
            neg = val < 0
            v_left = pt.switch(neg, pt.maximum(v_left, v), v_left)
            v_right = pt.switch(neg, v_right, pt.minimum(v_right, v))
            cand = v + pt.clip(-val / dF, -max_step, max_step)
            inside = (cand >= v_left) & (cand <= v_right)
            v = zero_grad(pt.switch(inside, cand, 0.5 * (v_left + v_right)))
        val, dF = F(v, e)
        return v - val / zero_grad(dF)

    v_hi = boundary(pt.switch(is_top, 0.0, hi))
    v_lo = boundary(pt.switch(is_bottom, 0.0, lo))
    v_hi = pt.switch(is_top[:, None], pt.maximum(50.0, v_lo + 50.0), v_hi)
    v_lo = pt.switch(is_bottom[:, None], pt.minimum(-50.0, v_hi - 50.0), v_lo)
    if x_threshold is not None:
        v_th = col((x_threshold - a_p) / b_p) / col(c) + col(s / c) * u
        v_lo = pt.maximum(v_lo, v_th)
    # v_lo < v_hi in exact arithmetic; at far-out nodes (negligible mass) the two solves
    # can cross numerically. Keep a sliver so logs and gradients stay finite.
    v_lo = pt.minimum(v_lo, v_hi - 1e-8)
    return _lse(logw_rot + _log_std_normal_mass(v_lo, v_hi)) - _LOG_SQRT_PI


# ------------------------------------------- probability-dependent payoff noise
_LOG_P_REF = np.log(0.5)
_EV_THRESHOLD_SD = 0.3     # default softness of the EV opt-out (log-WTP units)   # nu_m,eff = nu_m at perceived probability 0.5


def _payoff_terms_pdn(log_h, log_m, m_mu, m_sd, nu_m, kappa, sigma_motor, xp=pt,
                      slope=False):
    """Payoff side of log w given the perceived probability ``p_hat = h(x_hat_p)``.

    ``nu_eff = nu_m (p_hat / 0.5)^-kappa``, ``beta = m_sd^2 / (m_sd^2 + nu_eff^2)``::

        a_m = m_mu + beta (log m - m_mu) + m_sd^2 (1 - beta) / 2     (last term = beta nu_eff^2 / 2)
        b_m = beta nu_eff = m_sd sqrt(beta (1 - beta)),   sd = sqrt(b_m^2 + sigma_motor^2)

    computed from ``lr = log(m_sd^2 / nu_eff^2)`` with softplus, so beta -> 0 or 1 stays
    finite. Returns ``(a_m, sd, beta, log_nu_eff)``; ``slope=True``: ``(a_m, sd,
    d a_m / d log h, d sd / d log h)`` (``d log nu_eff / d log h = -kappa``).
    """
    sp = pt.softplus if xp is pt else (lambda v: np.logaddexp(0.0, v))
    log_nu = xp.log(nu_m) - kappa * (log_h - _LOG_P_REF)
    lr = 2.0 * (xp.log(m_sd) - log_nu)
    beta, one_m = xp.exp(-sp(-lr)), xp.exp(-sp(lr))
    a_m = m_mu + beta * (log_m - m_mu) + 0.5 * m_sd ** 2 * one_m
    b_m = m_sd * xp.exp(0.5 * lr - sp(lr))
    sd = xp.sqrt(b_m ** 2 + sigma_motor ** 2)
    if not slope:
        return a_m, sd, beta, log_nu
    da = 2.0 * kappa * beta * one_m * (log_m - m_mu - 0.5 * m_sd ** 2)
    dsd = -kappa * (2.0 * beta - 1.0) * b_m ** 2 / sd
    return a_m, sd, da, dsd


def _rotated_log_mass_pdn(a_p, b_p, post_sd, payoff, lo, hi, is_bottom, is_top,
                          z_rot, logw_rot, z_inner, logw_inner, n_newton=2,
                          x_threshold=None, max_step=4.0, v_max=6.5, scan_radius=8.0,
                          n_scan=33, tilt_margin=1.5, soft=None):
    """log P(lo < log w < hi), log w = log h(x_hat) + a_m(x_hat) + sd(x_hat) eps.

    :func:`_rotated_log_mass` with probability-dependent payoff noise: the payoff
    mean and SD depend on ``x_hat`` through the perceived probability, ``payoff(lh,
    slope=True) -> (a_m, sd, d a_m / d log h, d sd / d log h)`` (per-trial parameters
    broadcast over ``lh`` of shape (N,) or (N, K)). In the standardised plane
    ``z = (x_hat - a_p) / b_p``, ``eps`` the bin edge e is the curve ``F = 0``::

        F(z, eps) = log h(x_hat) + a_m(x_hat) + sd(x_hat) eps - e
        dF/dz = b_p (log h)' H,  H = 1 + a_m' + sd' eps,   dF/deps = sd > 0   (' = d / d log h)

    F is increasing in eps for every z, so the edge is the graph
    ``eps_b(z) = (e - mu(z)) / sd(z)``, ``mu = log h + a_m``.

    1. Linearisation at the design point. Scan ``z`` on ``n_scan`` points in
       ``[-R, R]`` (``R = scan_radius``), take the point of the bin-centre edge
       closest to the origin, ``min_z z^2 + eps_b(z)^2`` (grid argmin + one parabola
       step), and rotate so that the lines (``z = c v - s u``, ``eps = s v + c u``)
       cross the edge at right angles there: ``(c, s) ~ (dF/dz, sd)``. With kappa != 0
       sd changes several-fold across x_hat, so the bin-centre crossing at eps = 0
       (used for the log code) can sit far from where the bin's mass lies.
    2. Monotonicity tilt. A line crosses an edge once iff ``dF/dv = c dF/dz + s sd > 0``
       at every crossing, i.e. ``s / c > -dF/dz / sd`` at the edge points. This fails where
       H < 0: where better-perceived p increases shrinkage more than it raises log h
       (small payoffs with kappa > 0, large with kappa < 0), or through the
       ``sd' eps`` term. The scan evaluates the bound at the edge points within R of
       the origin, and the lines are tilted towards eps (along which F always
       increases) until ``s / c >= tilt_margin * max bound``; ``dF/dz`` is floored at
       ``0.02 sd`` so that c > 0 (needed for ``x_threshold``).
    3. Window. Roots are confined to ``|v| <= v_max`` (outside it the line carries
       < 1e-10 mass); open bins end at +-v_max. Edge points farther than R from the
       origin lie at ``|v| > sqrt(R^2 - u^2)``, which exceeds v_max for ``|u| < 4.66``;
       only outer GH nodes of small weight can meet a fold that the tilt did not check.
    4. Newton (``n_newton`` steps) in the bracket [-v_max, v_max] with step clipping and
       bisection fallback, as in :func:`_rotated_log_mass_code`. The last step gives the
       implicit-function gradient; node placement carries none.

    Exact up to the GH rule in u. That rule converges slowly where the edge bends
    sharply (an L-shaped edge: steep where sd is tiny because beta -> 0, flat where
    beta is moderate), which happens for |kappa| >= ~1.5 at the corners of the design.
    See the module docstring for the accuracy envelope.

    ``soft = (theta, s, is_floor)``: soft EV opt-out, as in :func:`_rotated_log_mass`
    (the opt-out mass from the same scheme with the widened payoff SD).
    """
    col = lambda v: v[:, None]
    e_mid = pt.switch(is_bottom, hi, pt.switch(is_top, lo, 0.5 * (lo + hi)))
    R, V = scan_radius, v_max
    zg = np.linspace(-R, R, n_scan)
    hz = zg[1] - zg[0]
    lh_g, gp_g = _log_h_and_slope_pt(col(a_p) + col(b_p) * zg, col(post_sd), z_inner, logw_inner)
    am_g, sd_g, da_g, dsd_g = payoff(lh_g, slope=True)
    mu_g = zero_grad(lh_g + am_g)
    sd_g, gp_g, da_g, dsd_g = [zero_grad(t) for t in (sd_g, gp_g, da_g, dsd_g)]
    # 1. design point of the bin-centre edge
    q = zg ** 2 + ((col(e_mid) - mu_g) / sd_g) ** 2
    j = pt.clip(pt.argmin(q, axis=-1), 1, n_scan - 2)
    idx = np.arange(n_scan)
    pick = lambda t, jj: pt.sum(t * pt.eq(idx, col(jj)), axis=-1)
    q0, q1, q2 = pick(q, j - 1), pick(q, j), pick(q, j + 1)
    den = q0 - 2.0 * q1 + q2
    step = pt.switch(den > 0, 0.5 * hz * (q0 - q2) / pt.maximum(den, 1e-300), 0.0)
    zs = zero_grad(pick(pt.ones_like(q) * zg, j) + pt.clip(step, -hz, hz))
    lh_s, gp_s = _log_h_and_slope_pt(a_p + b_p * zs, post_sd, z_inner, logw_inner)
    am_s, sd_s, da_s, dsd_s = [zero_grad(t) for t in payoff(lh_s, slope=True)]
    lh_s, gp_s = zero_grad(lh_s), zero_grad(gp_s)
    es = (e_mid - lh_s - am_s) / sd_s
    dz = b_p * gp_s * (1.0 + da_s + dsd_s * es)
    # 2. monotonicity tilt from the edge points of both (finite) edges within R
    T = 0.0 * a_p
    for e, is_open in ((lo, is_bottom), (hi, is_top)):
        eb = (col(e) - mu_g) / sd_g
        dFz = col(b_p) * gp_g * (1.0 + da_g + dsd_g * eb)
        ok = (zg ** 2 + eb ** 2 <= R ** 2) & ~col(is_open)
        T = pt.maximum(T, pt.max(pt.switch(ok, pt.maximum(-dFz, 0.0) / sd_g, 0.0), axis=-1))
    dz = pt.maximum(dz, 0.02 * sd_s)
    dz = zero_grad(dz / pt.maximum(1.0, tilt_margin * T * dz / sd_s))
    r = pt.sqrt(dz ** 2 + sd_s ** 2)
    c, s = zero_grad(dz / r), zero_grad(sd_s / r)
    v_base = zero_grad((dz * zs + sd_s * es - e_mid) / r)   # v0(e) = v_base + e / r
    u = np.sqrt(2.0) * z_rot

    def F(v, e):
        eps = col(s) * v + col(c) * u
        x = col(a_p) + col(b_p) * (col(c) * v - col(s) * u)
        lh, gp = _log_h_and_slope_pt(x, col(post_sd), z_inner, logw_inner)
        a_m, sd, da, dsd = payoff(lh, slope=True)
        dF = col(b_p * c) * gp * (1.0 + da + dsd * eps) + col(s) * sd
        return lh + a_m + sd * eps - col(e), pt.maximum(dF, 1e-12)

    def boundary(e):
        v = pt.clip(zero_grad(v_base + e / r), -V, V)[:, None] + 0.0 * u
        v_left, v_right = 0.0 * v - V, 0.0 * v + V
        for _ in range(n_newton):
            val, dF = F(v, e)
            neg = val < 0
            v_left = pt.switch(neg, pt.maximum(v_left, v), v_left)
            v_right = pt.switch(neg, v_right, pt.minimum(v_right, v))
            cand = v + pt.clip(-val / dF, -max_step, max_step)
            inside = (cand >= v_left) & (cand <= v_right)
            v = zero_grad(pt.switch(inside, cand, 0.5 * (v_left + v_right)))
        val, dF = F(v, e)
        return pt.clip(v - val / zero_grad(dF), -V, V), dF

    v_hi, d_hi = boundary(pt.switch(is_top, 0.0, hi))
    v_lo, d_lo = boundary(pt.switch(is_bottom, 0.0, lo))
    v_hi = pt.switch(col(is_top), V, v_hi)
    v_lo = pt.switch(col(is_bottom), -V, v_lo)
    if soft is not None:
        theta, s_th, is_floor = soft
        v_t, tau = _soft_chord(v_lo, v_hi, d_lo, d_hi, col(lo), col(hi), col(is_bottom),
                               col(is_top), col(theta), col(s_th), V)
        ll_lines = _log_line_mass_soft(v_lo, v_hi, v_t, tau)

        def payoff_wide(lh, slope=False):
            out = payoff(lh, slope=slope)
            s2 = (s_th if lh.ndim == 1 else col(s_th)) ** 2
            sd_w = pt.sqrt(out[1] ** 2 + s2)
            if not slope:
                return (out[0], sd_w) + tuple(out[2:])
            return out[0], sd_w, out[2], out[3] * out[1] / sd_w
        ll_out = _rotated_log_mass_pdn(
            a_p, b_p, post_sd, payoff_wide, theta - 1.0, theta, pt.ge(theta, theta),
            pt.lt(theta, theta), z_rot, logw_rot, z_inner, logw_inner, n_newton=n_newton,
            max_step=max_step, v_max=v_max, scan_radius=scan_radius, n_scan=n_scan,
            tilt_margin=tilt_margin)
        return _soft_log_mass(ll_lines, logw_rot, is_floor, ll_out)
    if x_threshold is not None:
        v_th = col((x_threshold - a_p) / b_p) / col(c) + col(s / c) * u
        v_lo = pt.maximum(v_lo, v_th)
    v_lo = pt.minimum(v_lo, v_hi - 1e-8)
    return _lse(logw_rot + _log_std_normal_mass(v_lo, v_hi)) - _LOG_SQRT_PI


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
    threshold_sd : float or None
        Softness of the threshold opt-out (0 = hard). ``'p_threshold'``: in logit-p
        units, default 0 (hard; needs ``quadrature='rotated'``, the plain GH rule
        needs a soft threshold, e.g. 0.25). ``'ev_threshold'``: in log-WTP units,
        ``P(opt in | log w) = Phi((log w - ev_threshold) / threshold_sd)``, default 0.3
        (see module docstring); 0 gives the hard threshold.
    fit_threshold_sd : bool
        Fit ``threshold_sd`` per subject (``'ev_threshold'`` only; softplus, prior
        centred on 0.3). Default False.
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
        Nodes and Newton steps of the rotated rule (defaults: 8 nodes, 12 with
        probability-dependent payoff noise; ``n_newton`` 1 for the log code, 2 for
        the power codes and probability-dependent payoff noise).
    m_encoding : {'log', 'power', 'power_offset'}
        Code of the payoff channel (see module docstring). 'power' adds
        ``m_code_exponent`` (alpha), 'power_offset' also ``m_code_offset`` (c, dots).
        The power codes need a ``response_grid`` and no motor noise.
    n_nodes_m_inner : int
        Gauss-Legendre nodes for ``E[m | r_m]`` under the power codes (default 20).
    fit_m_noise_p_exponent : bool
        Fit ``m_noise_p_exponent`` (kappa) per subject: payoff noise that depends on
        the perceived probability, ``nu_m,eff = nu_m (p_hat / 0.5)^-kappa`` (see module
        docstring). Default False. Log payoff code only.
    m_noise_p_exponent : float
        kappa when not fitted (default 0: payoff noise independent of p).
    """

    paradigm_keys = []

    def __init__(self, paradigm, response_range=None, order_specific_noise=True,
                 p_prior='gaussian', prior_estimate='objective',
                 p_prior_mu=None, p_prior_sd=None, m_prior_mu=None, m_prior_sd=None,
                 response_grid=None, fit_motor_noise=False, p_lapse=0.05,
                 fit_lapse=False, floor_model=None, threshold_sd=None, fit_threshold_sd=False,
                 censor_tol=1e-6,
                 quadrature='rotated', n_nodes_outer=30, n_nodes_inner=8,
                 n_nodes_rot=None, n_newton=None, m_encoding='log', n_nodes_m_inner=20,
                 fit_m_noise_p_exponent=False, m_noise_p_exponent=0.0,
                 p_col='p', m_col='m', response_col='wtp', order_col='order'):
        if p_prior not in ('gaussian', 'flat'):
            raise ValueError("p_prior must be 'gaussian' or 'flat'")
        if prior_estimate not in ('objective', 'fitted'):
            raise ValueError("prior_estimate must be 'objective' or 'fitted'")
        if m_encoding not in M_ENCODINGS:
            raise ValueError(f'm_encoding must be one of {M_ENCODINGS}')
        self.m_encoding = m_encoding
        if m_encoding != 'log':
            if response_grid is None or quadrature != 'rotated':
                raise NotImplementedError(f"m_encoding={m_encoding!r} needs a response_grid "
                                          "and quadrature='rotated'")
            if fit_motor_noise:
                raise NotImplementedError(f"m_encoding={m_encoding!r} has no motor noise "
                                          "(the payoff term is not Gaussian in log w)")
        self.fit_m_noise_p_exponent = fit_m_noise_p_exponent
        self.m_noise_p_exponent = float(m_noise_p_exponent)
        # payoff noise depends on the perceived probability (kappa fitted or fixed != 0)
        self.p_dependent_m_noise = fit_m_noise_p_exponent or self.m_noise_p_exponent != 0.0
        if self.p_dependent_m_noise and m_encoding != 'log':
            raise NotImplementedError('probability-dependent payoff noise is implemented for '
                                      "m_encoding='log' only")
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
        # only the 'lapse' floor model has a floor lapse (p_floor); the threshold
        # models put mass on the floor through the opt-out and the uniform lapse
        self.floor_lapse = floor_model == 'lapse'
        if threshold_sd is None:
            threshold_sd = _EV_THRESHOLD_SD if floor_model == 'ev_threshold' else 0.0
        self.threshold_sd = float(threshold_sd)
        if fit_threshold_sd and floor_model != 'ev_threshold':
            raise NotImplementedError("fit_threshold_sd needs floor_model='ev_threshold'")
        self.fit_threshold_sd = fit_threshold_sd
        # soft EV opt-out (threshold_sd > 0 or fitted)
        self.soft_ev = floor_model == 'ev_threshold' and (fit_threshold_sd or self.threshold_sd > 0)
        if self.soft_ev and m_encoding != 'log':
            raise NotImplementedError("a soft 'ev_threshold' is implemented for m_encoding='log' "
                                      'only (pass threshold_sd=0)')
        if self.soft_ev and self.threshold_sd <= 0:
            self.threshold_sd = _EV_THRESHOLD_SD    # used only as the simulator default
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
        # power codes: objective prior = moments of the code over the design's payoffs,
        # recomputed from (alpha, c) in the graph unless the user fixed them
        self._m_prior_fixed = (m_prior_mu is not None, m_prior_sd is not None)
        m_vals, m_counts = np.unique(np.exp(log_m), return_counts=True)
        self.m_design_values = m_vals
        self.m_design_weights = m_counts / m_counts.sum()
        self.m_design_range = (float(m_vals[0]), float(m_vals[-1]))
        if m_encoding != 'log' and m_vals[0] == m_vals[-1]:
            raise ValueError('m_encoding needs at least two different payoffs in paradigm')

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
        if n_newton is None:
            n_newton = 1 if m_encoding == 'log' and not self.p_dependent_m_noise else 2
        if n_nodes_rot is None:
            n_nodes_rot = 12 if self.p_dependent_m_noise else 8
        self.n_nodes_rot, self.n_newton = n_nodes_rot, n_newton
        self.n_nodes_m_inner = n_nodes_m_inner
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
        if self.m_encoding != 'log':
            # alpha > 0 (softplus): with alpha < 0, E[m | r_m] is infinite (see docstring)
            pars['m_code_exponent'] = {'mu_intercept': inverse_softplus_np(0.5),
                                       'sigma_intercept': 1.0, 'transform': 'softplus'}
        if self.m_encoding == 'power_offset':
            # dots; median 3, mostly 0.7-6
            pars['m_code_offset'] = {'mu_intercept': inverse_softplus_np(3.0),
                                     'sigma_intercept': 1.5, 'transform': 'softplus'}
        if self.fit_m_noise_p_exponent:
            # kappa = 0: payoff noise independent of p; > 0: noisier payoffs at low p
            pars['m_noise_p_exponent'] = {'mu_intercept': 0.0, 'sigma_intercept': 1.0,
                                          'cauchy_sigma_intercept': 0.5,
                                          'transform': 'identity'}
        if self.fit_motor_noise:
            pars['sigma_motor'] = {'mu_intercept': inverse_softplus_np(0.2), 'sigma_intercept': 0.5,
                                   'transform': 'softplus'}
        if self.fit_lapse:
            pars['p_lapse'] = {'mu_intercept': logit_np(0.05), 'sigma_intercept': 1.0,
                               'cauchy_sigma_intercept': 1.0, 'transform': 'logistic'}
        if self.floor_lapse:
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
        if self.fit_threshold_sd:
            # log-WTP units; median 0.3, mostly 0.1-0.7
            pars['threshold_sd'] = {'mu_intercept': inverse_softplus_np(_EV_THRESHOLD_SD),
                                    'sigma_intercept': 0.5, 'cauchy_sigma_intercept': 0.5,
                                    'transform': 'softplus'}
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
        """Per-trial inputs of the likelihood.

        ``m_encoding='log'``: ``(a_p, b_p, post_sd_p, a_m, sd_logw)``, see
        :func:`wtp_observer_quantities`. Power codes: ``(a_p, b_p, post_sd_p, a_m,
        b_m, post_sd_m, alpha, c)`` with ``x_hat_m ~ N(a_m, b_m)`` in code units and
        ``post_sd_m`` the observer's posterior SD on the code.
        Probability-dependent payoff noise: the five log-code quantities (``a_m`` and
        ``sd_logw`` at ``p_hat = 0.5``, i.e. for kappa = 0) followed by ``(log_m,
        m_prior_mu, m_prior_sd, nu_m, kappa, sigma_motor)``, from which the likelihood
        recomputes ``a_m`` and ``sd_logw`` as functions of ``x_hat_p``.
        """
        nu_p, nu_m = self._trialwise_evidence_sds(parameters, p_first, xp=xp)
        p_mu, p_sd, m_mu, m_sd = self._prior_values(parameters)
        sigma_motor = parameters['sigma_motor'] if self.fit_motor_noise else 0.0
        if self.p_dependent_m_noise:
            q = wtp_observer_quantities(logit_p, log_m, nu_p, nu_m, p_mu, p_sd, m_mu, m_sd,
                                        sigma_motor, flat_p_prior=self.flat_p_prior, xp=xp)
            kappa = (parameters['m_noise_p_exponent'] if self.fit_m_noise_p_exponent
                     else self.m_noise_p_exponent)
            z = 0.0 * q[3]
            return q + tuple(v + z for v in (log_m, m_mu, m_sd, nu_m, kappa, sigma_motor))
        if self.m_encoding == 'log':
            return wtp_observer_quantities(logit_p, log_m, nu_p, nu_m, p_mu, p_sd, m_mu, m_sd,
                                           sigma_motor, flat_p_prior=self.flat_p_prior, xp=xp)
        a_p, b_p, post_sd_p, _, _ = wtp_observer_quantities(
            logit_p, log_m, nu_p, nu_m, p_mu, p_sd, m_mu, m_sd, 0.0,
            flat_p_prior=self.flat_p_prior, xp=xp)
        as_t = pt.as_tensor_variable if xp is pt else (lambda v: np.asarray(v, dtype=float))
        alpha = as_t(parameters['m_code_exponent'])
        c = (as_t(parameters['m_code_offset']) if self.m_encoding == 'power_offset'
             else 0.0 * alpha)
        m_lo, m_hi = self.m_design_range
        y_m = m_code_np(xp.exp(log_m), alpha, c, m_lo, m_hi, xp=xp)
        if self.prior_estimate == 'objective':
            y_design = m_code_np(self.m_design_values, alpha[..., None], c[..., None],
                                 m_lo, m_hi, xp=xp)
            w = self.m_design_weights
            mu_obj = (w * y_design).sum(-1)
            sd_obj = xp.sqrt((w * (y_design - mu_obj[..., None]) ** 2).sum(-1))
            m_mu = m_mu if self._m_prior_fixed[0] else mu_obj
            m_sd = m_sd if self._m_prior_fixed[1] else sd_obj
        beta_m = m_sd ** 2 / (m_sd ** 2 + nu_m ** 2)
        a_m = beta_m * y_m + (1 - beta_m) * m_mu
        return (a_p, b_p, post_sd_p, a_m, beta_m * nu_m, xp.sqrt(beta_m) * nu_m,
                alpha + 0.0 * a_m, c + 0.0 * a_m)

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

        pdn = self.p_dependent_m_noise

        def make_payoff(log_m, m_mu, m_sd, nu_m, kappa, sigma_motor):
            # payoff mean/SD as functions of log h(x_hat_p) (probability-dependent noise)
            pars = (log_m, m_mu, m_sd, nu_m, kappa, sigma_motor)

            def payoff(lh, slope=False):
                pp = [v if lh.ndim == 1 else v[:, None] for v in pars]
                return _payoff_terms_pdn(lh, *pp, slope=slope)
            return payoff

        def model_terms(a_p, b_p, post_sd_p, a_m, sd_logw, extra=()):
            x_hat = a_p[:, None] + np.sqrt(2.0) * b_p[:, None] * z_o          # (N, K)
            log_h = _log_h_pt(x_hat, post_sd_p[:, None], z_i, logw_i)
            if pdn:
                a_m_x, sd_x = make_payoff(*extra)(log_h)[:2]
                return log_h + a_m_x, sd_x
            return log_h + a_m[:, None], sd_logw[:, None]

        def with_lapse(ll_model, p_lapse):
            return pt.logaddexp(pt.log1p(-p_lapse) + ll_model, pt.log(p_lapse) + log_lapse_density)

        if grid:
            floor_model, p_th_sd = self.floor_model, self.threshold_sd
            soft_ev = self.soft_ev
            floor_lapse = self.floor_lapse
            floor_hi = float(self.grid_edges[1])
            rotated = self.quadrature == 'rotated'
            z_r, w_r = np.polynomial.hermite.hermgauss(self.n_nodes_rot)
            open_lo, open_hi = self.grid_edges[1] - 1.0, self.grid_edges[-2] + 1.0
            n_newton = self.n_newton
            power = self.m_encoding != 'log'
            has_offset = self.m_encoding == 'power_offset'
            m_lo, m_hi = self.m_design_range
            z_m, w_m = np.polynomial.legendre.leggauss(self.n_nodes_m_inner)
            logw_m = np.log(w_m)

            def make_log_g(post_sd_m, alpha, offset):
                a, l_lo, kappa = _m_code_constants(alpha, offset, m_lo, m_hi, xp=pt)
                log_c = pt.log(offset) if has_offset else None
                pars = (post_sd_m, a, l_lo, kappa) + ((log_c,) if has_offset else ())

                def log_g(x):
                    pp = [v if x.ndim == 1 else v[:, None] for v in pars]
                    lc = pp[4] if has_offset else None
                    return _log_g_gl(x, pp[0], pp[1], pp[2], pp[3], lc, np.log(m_lo),
                                     np.log(m_hi / m_lo), z_m, logw_m)
                return log_g

            def logp(value, a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, grid_lo, grid_hi,
                     is_floor, p_floor, threshold, threshold_sd, *extra):
                # extra: power-code (post_sd_m, alpha, c) or p-dependent payoff-noise inputs
                mu, sd = model_terms(a_p, b_p, post_sd_p, a_m, sd_logw, extra)
                lo, hi = grid_lo[:, None], grid_hi[:, None]
                soft = (threshold, threshold_sd, is_floor > 0.5) if soft_ev else None
                if floor_model == 'ev_threshold' and not soft_ev:
                    # opted out below the threshold: floor bin extends up to it,
                    # bins below it lose their mass (tiny gap keeps logs finite)
                    th = threshold[:, None]
                    hi = pt.switch(is_floor[:, None] > 0.5, pt.maximum(hi, th), hi)
                    lo = pt.switch(is_floor[:, None] > 0.5, lo,
                                   pt.minimum(pt.maximum(lo, th), hi - 1e-6))
                if rotated:
                    lo, hi = lo[:, 0], hi[:, 0]
                    x_th = threshold if floor_model == 'p_threshold' else None
                    if pdn:
                        ll_model = _rotated_log_mass_pdn(
                            a_p, b_p, post_sd_p, make_payoff(*extra), lo, hi, lo < open_lo,
                            hi > open_hi, z_r, np.log(w_r), z_i, logw_i, n_newton,
                            x_threshold=x_th, soft=soft)
                    elif power:
                        ll_model = _rotated_log_mass_code(
                            a_p, b_p, post_sd_p, a_m, sd_logw, make_log_g(*extra), lo, hi,
                            lo < open_lo, hi > open_hi, z_r, np.log(w_r), z_i, logw_i,
                            n_newton, x_threshold=x_th)
                    else:
                        ll_model = _rotated_log_mass(a_p, b_p, post_sd_p, a_m, sd_logw, lo, hi,
                                                     lo < open_lo, hi > open_hi, z_r,
                                                     np.log(w_r), z_i, logw_i, n_newton,
                                                     x_threshold=x_th, soft=soft)
                    if floor_model == 'p_threshold':
                        # hard threshold: opted out with probability P(x_hat < threshold)
                        ll_out = log_ndtr((threshold - a_p) / b_p)
                        ll_model = pt.switch(is_floor > 0.5, pt.logaddexp(ll_model, ll_out), ll_model)
                elif floor_model == 'p_threshold':
                    mass = _log_std_normal_mass((lo - mu) / sd, (hi - mu) / sd)
                    x_hat = a_p[:, None] + np.sqrt(2.0) * b_p[:, None] * z_o
                    z = (x_hat - threshold[:, None]) / p_th_sd
                    ll_in = mix(log_ndtr(z) + mass)
                    ll_out = mix(log_ndtr(-z))
                    ll_model = pt.switch(is_floor > 0.5, pt.logaddexp(ll_in, ll_out), ll_in)
                elif soft_ev:
                    # per outer node log w ~ N(mu, sd): standardise and use the line rule
                    v_th, tau = (threshold[:, None] - mu) / sd, threshold_sd[:, None] / sd
                    ll_in = mix(_log_line_mass_soft((lo - mu) / sd, (hi - mu) / sd, v_th, tau))
                    ll_out = mix(log_ndtr(v_th / pt.sqrt(1.0 + tau ** 2)))
                    ll_model = pt.switch(is_floor > 0.5, pt.logaddexp(ll_in, ll_out), ll_in)
                else:
                    ll_model = mix(_log_std_normal_mass((lo - mu) / sd, (hi - mu) / sd))
                if not floor_lapse:
                    return with_lapse(ll_model, p_lapse)
                # p_floor acts on the non-lapse trials, so the weights always sum to 1
                ll_engaged = pt.log1p(-p_floor) + ll_model
                ll_engaged = pt.switch(is_floor > 0.5, pt.logaddexp(ll_engaged, pt.log(p_floor)),
                                       ll_engaged)
                return pt.logaddexp(pt.log1p(-p_lapse) + ll_engaged,
                                    pt.log(p_lapse) + log_lapse_density)
            return logp

        def logp(value, a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, grid_lo, grid_hi,
                 is_floor, p_floor, threshold, threshold_sd, *extra):
            mu, sd = model_terms(a_p, b_p, post_sd_p, a_m, sd_logw, extra)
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
                   is_floor=None, p_floor=0.0, threshold=0.0, threshold_sd=0.0, *extra,
                   rng=None, size=None):
            return self._simulate_trials(a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse,
                                         p_floor, threshold, threshold_sd,
                                         extra=extra or None, rng=rng, size=size)

        return random

    def _simulate_trials(self, a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor=0.0,
                         threshold=0.0, threshold_sd=0.0, extra=None, rng=None, size=None):
        """Simulated log-WTP (on the grid when there is one).

        Power codes: ``sd_logw`` is ``b_m`` and ``extra = (post_sd_m, alpha, c)``.
        Probability-dependent payoff noise: ``extra = (log_m, m_prior_mu, m_prior_sd,
        nu_m, kappa, sigma_motor)``; the payoff measurement ``r_m`` is drawn with the
        SD set by the perceived probability of the same trial."""
        rng = np.random.default_rng(rng)
        log_lo, log_hi = self.log_response_range
        pdn = self.p_dependent_m_noise
        if self.response_grid is None and not pdn:
            return simulate_log_wtp(a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse,
                                    log_lo, log_hi, rng=rng, size=size)
        extra = () if extra is None else tuple(extra)
        args = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in
                                     (a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor,
                                      threshold, threshold_sd) + extra])
        shape = args[0].shape if size is None else tuple(np.atleast_1d(size))
        args = [np.broadcast_to(v, shape) for v in args]
        a_p, b_p, post_sd_p, a_m, sd_logw, p_lapse, p_floor, threshold, threshold_sd = args[:9]
        x_hat_p = rng.normal(a_p, b_p)
        log_h = _log_h_np(x_hat_p, post_sd_p)
        if pdn:
            log_m, m_mu, m_sd, nu_m, kappa, sigma_motor = args[9:]
            with np.errstate(over='ignore'):
                _, _, beta, log_nu = _payoff_terms_pdn(log_h, log_m, m_mu, m_sd, nu_m, kappa,
                                                       sigma_motor, xp=np)
                nu_eff = np.exp(log_nu)
            r_m = rng.normal(log_m, nu_eff)
            x_hat_m = beta * r_m + (1 - beta) * m_mu
            logw = (log_h + x_hat_m + 0.5 * beta * nu_eff ** 2
                    + rng.normal(0.0, 1.0, shape) * sigma_motor)
        elif extra:
            post_sd_m, alpha, offset = args[9:]
            x_hat_m = rng.normal(a_m, sd_logw)
            logw = log_h + _log_g_np(x_hat_m, post_sd_m, alpha, offset, *self.m_design_range)
        else:
            logw = log_h + rng.normal(a_m, sd_logw)
        if self.response_grid is None:
            lapse = rng.uniform(size=shape) < p_lapse
            logw = np.where(lapse, log_lo + (log_hi - log_lo) * rng.uniform(size=shape), logw)
            return np.clip(logw, log_lo, log_hi)
        ix = snap_to_grid(logw, self.response_grid)
        if self.floor_model == 'p_threshold':
            if self.threshold_sd > 0:
                opt_in = rng.uniform(size=shape) < _ndtr_np((x_hat_p - threshold) / self.threshold_sd)
            else:
                opt_in = x_hat_p >= threshold
            ix = np.where(opt_in, ix, 0)
        elif self.floor_model == 'ev_threshold':
            if self.soft_ev:
                with np.errstate(divide='ignore'):
                    p_in = _ndtr_np((logw - threshold) / threshold_sd)
                opt_in = rng.uniform(size=shape) < p_in
            else:
                opt_in = logw >= threshold
            ix = np.where(opt_in, ix, 0)
        u = rng.uniform(size=shape)
        ix = np.where(u < p_lapse, rng.integers(0, len(self.response_grid), size=shape), ix)
        if self.floor_lapse:
            floor = rng.uniform(size=shape) < p_floor
            ix = np.where((u >= p_lapse) & floor, 0, ix)
        return self.log_grid[ix]

    def build_likelihood(self, parameters, save_p_choice=False):
        model = pm.Model.get_context()
        a_p, b_p, post_sd_p, a_m, sd_logw, *extra = self.trialwise_quantities(
            model['logit_p'], model['log_m'], model['p_first'], parameters)
        n = model['logit_p'].shape[0]
        ones = pt.ones(n)
        p_lapse = parameters['p_lapse'] if self.fit_lapse else self.p_lapse
        if self.response_grid is not None:
            grid_lo, grid_hi, is_floor = model['grid_lo'], model['grid_hi'], model['is_floor']
        else:
            grid_lo = grid_hi = is_floor = pt.zeros(n)
        p_floor = parameters['p_floor'] if self.floor_lapse else pt.zeros(n)
        if self.floor_model in ('p_threshold', 'ev_threshold'):
            threshold = parameters[self.floor_model]
        else:
            threshold = pt.zeros(n)
        threshold_sd = (parameters['threshold_sd'] if self.fit_threshold_sd
                        else self.threshold_sd)
        pm.CustomDist('ll', a_p * ones, b_p * ones, post_sd_p * ones, a_m * ones,
                      sd_logw * ones, p_lapse * ones, grid_lo, grid_hi, is_floor,
                      p_floor * ones, threshold * ones, threshold_sd * ones,
                      *[v * ones for v in extra],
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
        p_floor = pars['p_floor'] if self.floor_lapse else 0.0
        threshold = 0.0
        if self.floor_model in ('p_threshold', 'ev_threshold'):
            threshold = pars[self.floor_model]
        threshold_sd = pars['threshold_sd'] if self.fit_threshold_sd else self.threshold_sd
        q = np.broadcast_arrays(*q, p_lapse, p_floor, threshold, threshold_sd)
        base, extra = q[:5] + q[-4:], q[5:-4] or None
        out = [paradigm.assign(simulated_wtp=np.exp(self._simulate_trials(*base, extra=extra,
                                                                          rng=rng)))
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
