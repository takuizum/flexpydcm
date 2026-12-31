r"""Person fit: the :math:`l_z` statistic and the appropriateness likelihood ratio test.

Both are computed from the estimated item-by-class probabilities and class proportions.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy import stats

__all__ = ["appropriateness", "lz_sequential", "lz_statistic"]

EPS = 1e-10
"""Item probabilities are clipped to :math:`[\\epsilon, 1 - \\epsilon]`."""
N_GRID = 101
"""Grid of :math:`\\rho` values that brackets the maximum before the Newton steps."""
N_NEWTON = 60
"""Safeguarded Newton (bisection fallback) steps inside the bracket."""


def lz_statistic(
    probs: np.ndarray, responses: np.ndarray, observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Standardized log-likelihood :math:`l_z` at the classified attribute pattern.

    With :math:`P_{ij}` the success probability of item :math:`j` for the class person
    :math:`i` is classified into and the sums over the items the person answered:

    .. math::

        l_0 = \sum_j x_{ij}\log P_{ij} + (1 - x_{ij})\log(1 - P_{ij}), \qquad
        E[l_0] = \sum_j P_{ij}\log P_{ij} + (1 - P_{ij})\log(1 - P_{ij}),

        \mathrm{Var}[l_0] = \sum_j P_{ij}(1 - P_{ij})
        \left[\log\frac{P_{ij}}{1 - P_{ij}}\right]^2, \qquad
        l_z = \frac{l_0 - E[l_0]}{\sqrt{\mathrm{Var}[l_0]}}

    (Drasgow, Levine & Williams, 1985; Cui & Li, 2015).

    Parameters
    ----------
    probs : ndarray, shape (N, J)
        :math:`P_{ij}`.
    responses, observed : ndarray, shape (N, J)

    Returns
    -------
    lz : ndarray, shape (N,)
        NaN when the variance is 0 (no informative item answered).
    p : ndarray, shape (N,)
        Lower-tail standard normal p-value :math:`\Phi(l_z)`; small values flag misfit.
    """
    p = np.clip(probs, EPS, 1 - EPS)
    log_p, log_q = np.log(p), np.log1p(-p)
    l0 = (observed * (responses * log_p + (1 - responses) * log_q)).sum(axis=1)
    expected = (observed * (p * log_p + (1 - p) * log_q)).sum(axis=1)
    variance = (observed * p * (1 - p) * (log_p - log_q) ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lz = np.where(variance > 0, (l0 - expected) / np.sqrt(variance), np.nan)
    return lz, np.asarray(stats.norm.cdf(lz), dtype=float)


def lz_sequential(
    step_probs: np.ndarray,
    item_source: np.ndarray,
    item_step: np.ndarray,
    classes: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r""":math:`l_z` of the scores :math:`0, \dots, H_j` of a sequential model.

    With :math:`P_{ijh} = P(X_j = h \mid \alpha_c)` for the class :math:`c` person :math:`i`
    is classified into (Ma & de la Torre, 2016) and the sums over the items the person answered:

    .. math::

        l_0 = \sum_j \log P_{ij x_{ij}}, \qquad
        E[l_0] = \sum_j \sum_{h=0}^{H_j} P_{ijh} \log P_{ijh},

        \mathrm{Var}[l_0] = \sum_j \Bigl[\sum_h P_{ijh} (\log P_{ijh})^2
        - \Bigl(\sum_h P_{ijh} \log P_{ijh}\Bigr)^2\Bigr], \qquad
        l_z = \frac{l_0 - E[l_0]}{\sqrt{\mathrm{Var}[l_0]}},

    the mean and variance of :math:`l_0` under the model (the polytomous :math:`l_z`; Drasgow,
    Levine & Williams, 1985). With one step per item it is :func:`lz_statistic`.

    Parameters
    ----------
    step_probs : ndarray, shape (R, L)
        Step probabilities, one row per step.
    item_source, item_step : ndarray of int, shape (R,)
        Item (column of the data) and step (from 1) of every row.
    classes : ndarray of int, shape (N,)
        Class of every person.
    responses, observed : ndarray, shape (N, J)

    Returns
    -------
    lz, p : ndarray, shape (N,)
        As :func:`lz_statistic`.
    """
    l0 = np.zeros(len(responses))
    expected = np.zeros(len(responses))
    variance = np.zeros(len(responses))
    for j in range(responses.shape[1]):
        rows = np.flatnonzero(item_source == j)
        steps = step_probs[rows[np.argsort(item_step[rows])]]
        ones = np.ones((1, steps.shape[1]))
        probs = np.vstack([ones, np.cumprod(steps, axis=0)]) * np.vstack([1 - steps, ones])
        probs = np.clip(probs, EPS, 1 - EPS)  # (H_j + 1, L)
        log_p = np.log(probs)
        mean = (probs * log_p).sum(axis=0)
        spread = (probs * (log_p - mean) ** 2).sum(axis=0)
        w = observed[:, j]
        l0 += w * log_p[responses[:, j].astype(int), classes]
        expected += w * mean[classes]
        variance += w * spread[classes]
    with np.errstate(divide="ignore", invalid="ignore"):
        lz = np.where(variance > 0, (l0 - expected) / np.sqrt(variance), np.nan)
    return lz, np.asarray(stats.norm.cdf(lz), dtype=float)


def _person_loglik(
    rho: jax.Array,
    x: jax.Array,
    w: jax.Array,
    probs: jax.Array,
    log_class_probs: jax.Array,
    target: float,
) -> jax.Array:
    r""":math:`\log \sum_c \pi_c \prod_j P^{*x_j}_{jc}(1 - P^*_{jc})^{1 - x_j}` of one person."""
    mixed = (1 - rho) * probs + rho * target  # (J, L)
    # Masked logs: at rho = 1 the mixture is exactly 0 or 1, and the unused branch must not
    # put -inf (or a NaN gradient) into the sum.
    right = ((x == 1) & (w > 0))[:, None]
    wrong = ((x == 0) & (w > 0))[:, None]
    per_item = jnp.where(right, jnp.log(jnp.where(right, mixed, 1.0)), 0.0) + jnp.where(
        wrong, jnp.log1p(-jnp.where(wrong, mixed, 0.0)), 0.0
    )
    return logsumexp(log_class_probs + per_item.sum(axis=0))


@partial(jax.jit, static_argnames=("target", "probs_axis"))
def _appropriateness_kernel(
    responses: jax.Array,
    observed: jax.Array,
    probs: jax.Array,
    log_class_probs: jax.Array,
    target: float,
    probs_axis: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Maximize the person log-likelihood over rho in [0, 1] for every person.

    ``probs`` has shape (J, L), or (N, J, L) with ``probs_axis=0``: one table per person.
    Returns rho-hat, the log-likelihood there, at rho = 0, and its second derivative there.
    """
    grid = jnp.linspace(0.0, 1.0, N_GRID)

    def one(
        x: jax.Array, w: jax.Array, probs: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        f = partial(_person_loglik, x=x, w=w, probs=probs, log_class_probs=log_class_probs)
        loglik = partial(f, target=target)
        grad = jax.grad(loglik)
        hess = jax.grad(grad)
        values = jax.vmap(loglik)(grid)
        values = jnp.where(jnp.isnan(values), -jnp.inf, values)
        best = jnp.argmax(values)
        lo = grid[jnp.maximum(best - 1, 0)]
        hi = grid[jnp.minimum(best + 1, N_GRID - 1)]

        # Safeguarded Newton on the derivative inside [lo, hi] (Press et al., rtsafe):
        # the bracket keeps the derivative positive at lo and negative at hi.
        def step(
            _: int, state: tuple[jax.Array, jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            a, b, r = state
            g, h = grad(r), hess(r)
            a = jnp.where(g > 0, r, a)
            b = jnp.where(g > 0, b, r)
            newton = r - g / h
            inside = (h < 0) & (newton > a) & (newton < b)
            return a, b, jnp.where(inside, newton, 0.5 * (a + b))

        _, _, root = jax.lax.fori_loop(0, N_NEWTON, step, (lo, hi, grid[best]))
        candidates = jnp.stack([root, grid[best]])
        cand_values = jax.vmap(loglik)(candidates)
        cand_values = jnp.where(jnp.isnan(cand_values), -jnp.inf, cand_values)
        rho = candidates[jnp.argmax(cand_values)]
        return rho, jnp.max(cand_values), loglik(jnp.asarray(0.0)), hess(rho)

    return jax.vmap(one, in_axes=(0, 0, probs_axis))(responses, observed, probs)


def appropriateness(
    item_class_probs: np.ndarray,
    class_probs: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    *,
    target: float,
    classes: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    r"""Likelihood ratio test of spuriously high (``target=1``) or low (``target=0``) responding.

    Each person's success probabilities are mixed with the target,
    :math:`P^*_{jc} = (1 - \rho)P_{jc} + \rho t`, and the marginal likelihood

    .. math::

        L_i(\rho) = \sum_c \pi_c \prod_j P^{*x_{ij}}_{jc} (1 - P^*_{jc})^{1 - x_{ij}}

    (over the items the person answered) is maximized over :math:`\rho \in [0, 1]`. The test
    of :math:`\rho = 0` is :math:`T = 2[\log L_i(\hat\rho) - \log L_i(0)]`, referred to the
    mixture :math:`\tfrac12\chi^2_0 + \tfrac12\chi^2_1` because the null value is on the
    boundary: :math:`p = \tfrac12 P(\chi^2_1 > T)` (Liu, Douglas & Henson, 2009).

    With ``classes``, :math:`L_i` is the likelihood in the class :math:`\hat c_i` of the person,

    .. math::

        L_i(\rho) = \prod_j P^{*x_{ij}}_{j\hat c_i} (1 - P^*_{j\hat c_i})^{1 - x_{ij}},

    as if the class were known; ``class_probs`` is then not used. This is flexpydcm's own
    variant, and the reference distribution ignores that :math:`\hat c_i` is estimated.

    Parameters
    ----------
    item_class_probs : ndarray, shape (J, L)
    class_probs : ndarray, shape (L,)
    responses, observed : ndarray, shape (N, J)
    target : {0.0, 1.0}
    classes : ndarray of int, shape (N,), optional
        Class of every person. By default the classes are summed out.

    Returns
    -------
    dict
        ``rho``, ``se`` (:math:`1/\sqrt{-\partial^2 \log L_i}` at :math:`\hat\rho`, NaN where
        not positive), ``x2`` (:math:`T`) and ``p``, each of shape (N,).
    """
    probs = np.clip(item_class_probs, EPS, 1 - EPS)
    if classes is None:
        with np.errstate(divide="ignore"):
            log_class_probs = np.log(class_probs)
    else:
        probs = probs[:, classes].T[:, :, None]  # (N, J, 1): one class per person
        log_class_probs = np.zeros(1)
    rho, at_max, at_zero, curvature = (
        np.asarray(v)
        for v in _appropriateness_kernel(
            jnp.asarray(responses),
            jnp.asarray(observed),
            jnp.asarray(probs),
            jnp.asarray(log_class_probs),
            float(target),
            None if classes is None else 0,
        )
    )
    x2 = np.maximum(2.0 * (at_max - at_zero), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(curvature < 0, 1.0 / np.sqrt(-curvature), np.nan)
    return {"rho": rho, "se": se, "x2": x2, "p": 0.5 * stats.chi2.sf(x2, df=1)}
