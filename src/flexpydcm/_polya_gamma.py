r"""Pólya-Gamma distribution :math:`\mathrm{PG}(n, c)`: the mean for :math:`n = 1`, and draws.

The augmentation of Polson, Scott & Windle (2013, "Bayesian inference for logistic models using
Pólya-Gamma latent variables", JASA 108, 1339-1349) makes a logistic likelihood conditionally
normal:

.. math::

    \frac{e^{x\psi}}{1 + e^{\psi}} = \frac12\, e^{(x - 1/2)\psi}
    \int_0^\infty e^{-\omega\psi^2/2}\, p(\omega \mid 1, 0)\, d\omega .

Variational Bayes for the MC-rDINA and MC-SDT models uses the mean. Gibbs sampling of the items on
the logit scale needs only the sum of the variables of the persons in a class, for every item.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["log_cosh_half", "polya_gamma_mean", "polya_gamma_sum"]

PG_SMALL = 1e-6
r"""Below this :math:`c`, :math:`\tanh(c/2)/(2c)` is replaced by its Taylor series."""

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
