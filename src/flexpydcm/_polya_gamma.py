r"""Pólya-Gamma distribution :math:`\mathrm{PG}(n, c)`: the mean for :math:`n = 1`, and draws.

The augmentation of Polson, Scott & Windle (2013, "Bayesian inference for logistic models using
Pólya-Gamma latent variables", JASA 108, 1339-1349) makes a logistic likelihood conditionally
normal:

.. math::

    \frac{e^{x\psi}}{1 + e^{\psi}} = \frac12\, e^{(x - 1/2)\psi}
    \int_0^\infty e^{-\omega\psi^2/2}\, p(\omega \mid 1, 0)\, d\omega .

Variational Bayes for the MC-rDINA and MC-SDT models uses the mean. Gibbs sampling of the items on
the logit scale needs only the sum of the variables of the persons in a class, for every item:
:func:`polya_gamma_sum` draws it at once, with a very accurate approximation, and
:func:`polya_gamma` draws every variable exactly. The exact sampler follows the one of the sister
project flexpyirt (``flexpyirt.experimental._polya_gamma``).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import log_ndtr, ndtri

__all__ = ["log_cosh_half", "polya_gamma", "polya_gamma_mean", "polya_gamma_sum"]

PG_SMALL = 1e-6
r"""Below this :math:`c`, :math:`\tanh(c/2)/(2c)` is replaced by its Taylor series."""

_TRUNC = 0.64
_PI = math.pi


def log_cosh_half(c: Array) -> Array:
    r""":math:`\log\cosh(c/2)`, stable for large :math:`|c|`."""
    a = jnp.abs(c) / 2
    return a + jnp.log1p(jnp.exp(-2 * a)) - jnp.log(2.0)


def polya_gamma_mean(c: Array) -> Array:
    r"""Mean of :math:`\mathrm{PG}(1, c)`: :math:`\tanh(c/2) / (2c)`, and :math:`1/4` at 0."""
    small = jnp.abs(c) < PG_SMALL
    safe = jnp.where(small, 1.0, c)
    return jnp.where(small, 0.25 - c**2 / 48, jnp.tanh(safe / 2) / (2 * safe))


def _series_term(n: Array, x: Array) -> Array:
    r"""Series term :math:`a_n(x)` of Devroye's alternating series.

    :math:`K e^{-K^2x/2}` for :math:`x>t`, else :math:`K(2/(\pi x))^{3/2}e^{-2(n+1/2)^2/x}`, with
    :math:`K=(n+1/2)\pi`.
    """
    k = (n + 0.5) * _PI
    right = k * jnp.exp(-0.5 * k * k * x)
    safe_x = jnp.where(x > 0.0, x, 1.0)
    left = jnp.exp(
        -1.5 * (jnp.log(0.5 * _PI) + jnp.log(safe_x)) + jnp.log(k) - 2.0 * (n + 0.5) ** 2 / safe_x
    )
    return jnp.where(x > _TRUNC, right, jnp.where(x > 0.0, left, 0.0))


def _exponential_mass(z: Array) -> Array:
    """Probability of the exponential-tail proposal (BayesLogit ``mass_texpon``)."""
    t = _TRUNC
    fz = 0.125 * _PI**2 + 0.5 * z * z
    b = math.sqrt(1.0 / t) * (t * z - 1.0)
    a = -math.sqrt(1.0 / t) * (t * z + 1.0)
    x0 = jnp.log(fz) + fz * t
    xb = x0 - z + log_ndtr(b)
    xa = x0 + z + log_ndtr(a)
    q_over_p = 4.0 / _PI * (jnp.exp(xb) + jnp.exp(xa))
    return 1.0 / (1.0 + q_over_p)


_ATTEMPTS = 4
"""Truncated-inverse-Gaussian attempts per lane and iteration (the first accepted one is used)."""
_TERMS = 6
"""Series terms evaluated per lane and iteration (even, so the parity of n is kept)."""
_PROPOSE, _TIG, _SERIES, _DONE = 0, 1, 2, 3


def _tig_attempts(z: Array, mu: Array, chi_branch: Array, u: Array) -> tuple[Array, Array]:
    r"""Make ``_ATTEMPTS`` independent attempts of BayesLogit's ``rtigauss`` per lane.

    :math:`\mathrm{IG}(\mu=1/z,\lambda=1)` truncated to :math:`(0,t)`. For :math:`\mu>t`, the
    proposal :math:`X=t/(1+tE_1)^2` (requiring :math:`E_1^2\le2E_2/t`) accepted with probability
    :math:`e^{-z^2X/2}`; otherwise the inverse-Gaussian generator of Michael, Schucany & Haas
    (1976) accepted when :math:`X<t`. ``u`` has shape ``(n, 3 * _ATTEMPTS)``. Returns the first
    accepted draw of each lane and whether any attempt was accepted.
    """
    safe_mu = jnp.where(chi_branch, 1.0, mu)[:, None]
    zz = z[:, None]
    ua, ub, uc = u[:, 0::3], u[:, 1::3], u[:, 2::3]
    e1, e2 = -jnp.log(ua), -jnp.log(ub)
    x_chi = _TRUNC / (1.0 + _TRUNC * e1) ** 2
    ok_chi = (e1 * e1 <= 2.0 * e2 / _TRUNC) & (uc <= jnp.exp(-0.5 * zz * zz * x_chi))
    y = ndtri(ua) ** 2
    x_ig = (
        safe_mu
        + 0.5 * safe_mu**2 * y
        - 0.5 * safe_mu * jnp.sqrt(4.0 * safe_mu * y + (safe_mu * y) ** 2)
    )
    x_ig = jnp.where(ub > safe_mu / (safe_mu + x_ig), safe_mu**2 / x_ig, x_ig)
    ok_ig = x_ig < _TRUNC
    chi = chi_branch[:, None]
    x = jnp.where(chi, x_chi, x_ig)
    ok = jnp.where(chi, ok_chi, ok_ig)
    first = ok & (jnp.cumsum(ok, axis=1) == 1)
    picked = jnp.sum(jnp.where(first, x, 0.0), axis=1)
    return picked, jnp.any(ok, axis=1)


def polya_gamma(key: Array, c: Array) -> Array:
    r"""Draw :math:`\omega\sim\mathrm{PG}(1,c)` elementwise (Polson, Scott & Windle, 2013).

    One ``lax.while_loop`` over arrays: each lane is proposing or testing a proposal against the
    alternating series. An iteration draws one block of uniforms for all lanes, gives a proposing
    lane the exponential tail with probability ``mass_texpon`` and otherwise ``_ATTEMPTS``
    truncated-inverse-Gaussian attempts (the first accepted one is used, as a sequential loop
    would), and evaluates ``_TERMS`` series terms for each testing lane. A rejected lane proposes
    again; the loop ends when every lane is accepted (two or three iterations in practice).

    Parameters
    ----------
    key : jax.Array
        PRNG key.
    c : jax.Array
        Tilting parameters (any shape).

    Returns
    -------
    jax.Array
        Draws, same shape as ``c``.
    """
    shape = jnp.shape(c)
    flat = jnp.ravel(c)
    if not jnp.issubdtype(flat.dtype, jnp.floating):
        flat = flat.astype(float)
    dtype = flat.dtype
    n = flat.shape[0]
    z = 0.5 * jnp.abs(flat)
    fz = 0.125 * _PI**2 + 0.5 * z * z
    mass = _exponential_mass(z)
    mu = 1.0 / jnp.where(z > 0.0, z, 1e-300)
    chi_branch = mu > _TRUNC
    tiny = np.finfo(dtype).tiny
    n_uniform = 3 + 3 * _ATTEMPTS
    term_index = jnp.arange(1, _TERMS + 1, dtype=dtype)
    sign = jnp.where(jnp.mod(term_index, 2.0) == 1.0, -1.0, 1.0)

    _Carry = tuple[Array, Array, Array, Array, Array, Array]

    def body(carry: _Carry) -> _Carry:
        key, phase, x, s, y, last = carry
        key, sub = jax.random.split(key)
        u = jax.random.uniform(sub, (n, n_uniform), dtype=dtype, minval=tiny, maxval=1.0)
        # Proposals for the lanes that need one.
        x_exp = _TRUNC - jnp.log(u[:, 1]) / fz
        x_tig, ok_tig = _tig_attempts(z, mu, chi_branch, u[:, 3:])
        # A lane that picks the truncated inverse Gaussian keeps it until an attempt is accepted
        # (phase _TIG), as BayesLogit's loop inside rtigauss does; it does not pick again.
        proposing = phase == _PROPOSE
        use_exp = proposing & (u[:, 0] < mass)
        use_tig = (proposing & ~use_exp) | (phase == _TIG)
        got = use_exp | (use_tig & ok_tig)
        x = jnp.where(use_exp, x_exp, jnp.where(got, x_tig, x))
        s0 = _series_term(jnp.zeros((), dtype=dtype), x)
        s = jnp.where(got, s0, s)
        y = jnp.where(got, u[:, 2] * s0, y)
        last = jnp.where(got, 0.0, last)
        phase = jnp.where(got, _SERIES, jnp.where(use_tig, _TIG, phase))
        # Series test for the lanes that hold a proposal.
        idx = last[:, None] + term_index[None, :]
        partial = s[:, None] + jnp.cumsum(sign[None, :] * _series_term(idx, x[:, None]), axis=1)
        odd = sign[None, :] < 0.0
        accept = odd & (y[:, None] <= partial)
        reject = (~odd) & (y[:, None] > partial)
        decided = accept | reject
        first = decided & (jnp.cumsum(decided, axis=1) == 1)
        any_decided = jnp.any(decided, axis=1)
        accepted = jnp.any(first & accept, axis=1)
        testing = phase == _SERIES
        phase = jnp.where(
            testing & any_decided, jnp.where(accepted, _DONE, _PROPOSE), phase
        ).astype(phase.dtype)
        undecided = testing & ~any_decided
        s = jnp.where(undecided, partial[:, -1], s)
        last = jnp.where(undecided, last + _TERMS, last)
        return key, phase, x, s, y, last

    def cond(carry: _Carry) -> Array:
        return jnp.any(carry[1] != _DONE)

    zeros = jnp.zeros(n, dtype=dtype)
    init = (key, jnp.full(n, _PROPOSE, dtype=jnp.int32), zeros + 1.0, zeros, zeros, zeros)
    _, _, x, _, _, _ = jax.lax.while_loop(cond, body, init)
    return (0.25 * x).reshape(shape)


_SUM_TERMS = 32
"""Terms of the gamma series that :func:`polya_gamma_sum` draws one by one."""


def _standard_gamma(key: Array, shape: Array) -> Array:
    r"""Draw from :math:`\mathrm{Gamma}(a, 1)`, :math:`a \ge 1`, elementwise.

    Marsaglia & Tsang (2000): with :math:`d = a - 1/3`, :math:`z \sim \mathrm{N}(0, 1)` and
    :math:`v = (1 + z / \sqrt{9d})^3`, accept :math:`dv` when :math:`v > 0` and
    :math:`\log u < z^2/2 + d(1 - v + \log v)`. At least 95% are accepted, and one loop over
    arrays is much faster on CPUs than ``jax.random.gamma``, which loops over the elements.
    """
    d = shape - 1 / 3
    scale = 1 / jnp.sqrt(9 * d)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        key, drawn, done = carry
        key, normal_key, uniform_key = jax.random.split(key, 3)
        z = jax.random.normal(normal_key, d.shape, dtype=d.dtype)
        u = jax.random.uniform(uniform_key, d.shape, dtype=d.dtype, minval=np.finfo(d.dtype).tiny)
        root = 1 + scale * z
        v = jnp.where(root > 0, root, 1.0) ** 3
        accept = (root > 0) & (jnp.log(u) < 0.5 * z**2 + d * (1 - v + jnp.log(v)))
        return key, jnp.where(accept & ~done, d * v, drawn), done | accept

    init = (key, jnp.zeros_like(d), jnp.zeros(d.shape, dtype=bool))
    drawn: Array = jax.lax.while_loop(lambda carry: ~carry[2].all(), body, init)[1]
    return drawn


def _polya_gamma_variance(c: Array) -> Array:
    r"""Variance of :math:`\mathrm{PG}(1, c)`: :math:`(\sinh c - c) / (4c^3\cosh^2(c/2))`."""
    a = jnp.abs(c)
    small = a < 0.05
    safe = jnp.where(small, 1.0, a)
    sech2 = jnp.exp(-2 * log_cosh_half(a))
    series = (1 / 24 + a**2 / 480 + a**4 / 20160) * sech2
    return jnp.where(small, series, jnp.tanh(safe / 2) / (2 * safe**3) - sech2 / (4 * safe**2))


def polya_gamma_sum(key: Array, n: Array, c: Array) -> Array:
    r"""Draw :math:`\omega \sim \mathrm{PG}(n, c)`, the sum of n draws of PG(1, c), elementwise.

    By the definition of the distribution (Polson, Scott & Windle, 2013, Eq. 1)

    .. math::

        \omega = \frac{1}{2\pi^2} \sum_{k=1}^{\infty}
            \frac{g_k}{(k - 1/2)^2 + c^2 / (4\pi^2)}, \qquad g_k \sim \mathrm{Gamma}(n, 1).

    The first 32 terms are drawn, and the rest of the series as one gamma variate with its mean and
    variance, so that the mean and variance of :math:`\omega` are exact. The error of its skewness
    is below 1e-7 for :math:`|c| \le 10` and below 1e-5 for :math:`|c| \le 30`, where a success
    probability is within 1e-13 of 0 or 1. The cost does not depend on ``n``.

    Parameters
    ----------
    key : jax.Array
        PRNG key.
    n : jax.Array
        Numbers of summands, non-negative integers (any dtype); the sum of none is 0.
    c : jax.Array
        Tilting parameters, of the same shape.

    Returns
    -------
    jax.Array
        Draws, same shape as ``c``.
    """
    n = jnp.asarray(n, dtype=c.dtype)
    count = jnp.maximum(n, 1.0)[..., None]
    k = jnp.arange(1, _SUM_TERMS + 1, dtype=c.dtype) - 0.5
    terms = 1 / (2 * _PI**2 * (k**2 + (c[..., None] / (2 * _PI)) ** 2))
    mean = polya_gamma_mean(c)[..., None] - terms.sum(axis=-1, keepdims=True)
    variance = _polya_gamma_variance(c)[..., None] - (terms**2).sum(axis=-1, keepdims=True)
    # the rest: Gamma(count * mean^2 / variance) with the scale variance / mean
    shapes = jnp.concatenate(
        [jnp.broadcast_to(count, terms.shape), count * mean**2 / variance], axis=-1
    )
    scales = jnp.concatenate([terms, variance / mean], axis=-1)
    drawn = (scales * _standard_gamma(key, shapes)).sum(axis=-1)
    return jnp.where(n > 0, drawn, 0.0)
