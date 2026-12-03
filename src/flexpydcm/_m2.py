r"""Limited-information goodness of fit: :math:`M_2`, RMSEA2 and SRMSR (Shell layer).

The model-implied margins and their Jacobian come from the jit-able kernels
(:func:`flexpydcm._core.model_margins`, differentiated with JAX); their asymptotic covariance,
the orthogonal complement of the Jacobian and the fit indices are computed in NumPy / SciPy.

References: Maydeu-Olivares & Joe (2005, 2006); Hansen, Cai, Monroe & Li (2016) and
Liu, Tian & Xin (2016) for diagnostic classification models; MacCallum, Browne & Sugawara (1996)
for the RMSEA confidence interval.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy import optimize, stats

from flexpydcm import _core
from flexpydcm._params import FreeParameterization
from flexpydcm.errors import FlexpydcmWarning

__all__ = ["M2Result", "ci_column_names", "m2_statistic", "margin_covariance"]


@dataclass(frozen=True)
class M2Result:
    """Values reported by :meth:`FitResult.m2` before DataFrame formatting."""

    m2: float
    df: int
    p: float
    rmsea: float
    rmsea_lower: float
    rmsea_upper: float
    srmsr: float


def ci_column_names(ci: float) -> tuple[str, str]:
    """Column names of the RMSEA confidence limits, e.g. ``rmsea_5`` and ``rmsea_95`` for 0.90."""
    lower = round(50.0 * (1.0 - ci), 10)
    upper = round(50.0 * (1.0 + ci), 10)
    return f"rmsea_{lower:g}", f"rmsea_{upper:g}"


def _pairs(n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the item pairs ``(i, j)`` with ``i < j``."""
    first, second = np.triu_indices(n_items, k=1)
    return first.astype(int), second.astype(int)


def margin_covariance(P: np.ndarray, class_probs: np.ndarray) -> np.ndarray:
    r"""Asymptotic covariance :math:`\Xi_2` of the first- and second-order sample margins.

    For margins :math:`a, b` (single items, then pairs :math:`i < j` in :func:`_pairs` order),

    .. math::

        \Xi_{ab} = E[y_a y_b] - E[y_a] E[y_b], \qquad
        E\Bigl[\prod_{k \in S} y_k\Bigr] = \sum_c \pi_c \prod_{k \in S} P_{kc},

    where :math:`S` is the set of distinct items in :math:`a` and :math:`b` (responses are
    0/1, so :math:`y_k^2 = y_k`) and local independence gives the product (Maydeu-Olivares &
    Joe, 2005, 2006).

    Parameters
    ----------
    P : ndarray, shape (J, L)
        Success probabilities of the items in the latent classes.
    class_probs : ndarray, shape (L,)
        Class proportions.

    Returns
    -------
    ndarray, shape (J + J(J-1)/2, J + J(J-1)/2)
    """
    n_items = P.shape[0]
    first_item, second_item = _pairs(n_items)
    pair_index = np.arange(first_item.size)
    weighted = P * class_probs
    pair_probs = P[first_item] * P[second_item]
    e1 = P @ class_probs
    e2 = pair_probs @ class_probs

    xi11 = weighted @ P.T
    xi11[np.diag_indices(n_items)] = e1
    xi12 = weighted @ pair_probs.T
    xi12[first_item, pair_index] = e2
    xi12[second_item, pair_index] = e2
    xi22 = (pair_probs * class_probs) @ pair_probs.T
    for item in range(n_items):
        sharing = np.flatnonzero((first_item == item) | (second_item == item))
        others = np.where(first_item[sharing] == item, second_item[sharing], first_item[sharing])
        xi22[np.ix_(sharing, sharing)] = (weighted[item] * P[others]) @ P[others].T
    xi22[pair_index, pair_index] = e2

    e = np.concatenate([e1, e2])
    xi = np.block([[xi11, xi12], [xi12.T, xi22]]) - np.outer(e, e)
    return np.asarray(0.5 * (xi + xi.T), dtype=float)


def _observed_margins(
    responses: np.ndarray, observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample margins and correlations, each over the persons who answered the items.

    Returns the proportions correct (J,), the joint proportions correct of the pairs and the
    pairwise-complete Pearson correlations of the pairs.
    """
    first_item, second_item = _pairs(responses.shape[1])
    correct = responses * observed
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = correct.sum(axis=0) / observed.sum(axis=0)
        n_pair = observed.T @ observed
        joint = (correct.T @ correct) / n_pair
        # Proportions correct of item i (rows) among persons who also answered item j.
        conditional = (correct.T @ observed) / n_pair
        covariance = joint - conditional * conditional.T
        variance = conditional - conditional**2
        correlation = covariance / np.sqrt(variance * variance.T)
    pairs = (first_item, second_item)
    return p1, joint[pairs], correlation[pairs]


def _orthogonal_complement(jacobian: np.ndarray) -> tuple[np.ndarray, int]:
    """Orthonormal basis of the orthogonal complement of the column space, and its rank.

    The numerical rank uses the default tolerance of :func:`numpy.linalg.matrix_rank`.
    """
    n_margins, n_columns = jacobian.shape
    u, singular, _ = np.linalg.svd(jacobian, full_matrices=True)
    tolerance = singular.max(initial=0.0) * max(n_margins, n_columns) * np.finfo(float).eps
    rank = int((singular > tolerance).sum())
    return u[:, rank:], rank


def rmsea(m2: float, df: int, n_persons: int) -> float:
    r"""RMSEA2, :math:`\sqrt{\max(0, (M_2 - df) / (N\,df))}` (Maydeu-Olivares & Joe, 2014)."""
    return float(np.sqrt(max(0.0, (m2 - df) / (n_persons * df))))


def rmsea_ci(m2: float, df: int, n_persons: int, level: float) -> tuple[float, float]:
    r"""Confidence interval of RMSEA2 by inverting the noncentral :math:`\chi^2` distribution.

    The limits are :math:`\sqrt{\lambda / (N\,df)}` with the noncentralities :math:`\lambda` at
    which :math:`P(\chi^2_{df}(\lambda) \le M_2)` equals :math:`(1 \pm \text{level}) / 2`, or 0
    when no positive :math:`\lambda` reaches it (MacCallum, Browne & Sugawara, 1996).
    """
    tail = (1.0 - level) / 2.0

    def noncentrality(target: float, upper: float) -> float:
        def gap(lam: float) -> float:
            cdf = stats.ncx2.cdf(m2, df, lam) if lam > 0 else stats.chi2.cdf(m2, df)
            return float(cdf) - target

        if gap(0.0) <= 0.0:
            return 0.0
        upper = max(upper, 1.0)
        while gap(upper) > 0.0:
            upper *= 2.0
        return float(optimize.brentq(gap, 0.0, upper, xtol=1e-12, rtol=1e-14))

    lower = noncentrality(1.0 - tail, m2)
    upper = noncentrality(tail, max(float(n_persons), 5.0 * m2))
    scale = n_persons * df
    return float(np.sqrt(lower / scale)), float(np.sqrt(upper / scale))


def _margins_of(
    parameterization: FreeParameterization, theta: Array, problem: _core.Problem
) -> tuple[Array, Array]:
    """Item-by-class probabilities and class proportions as functions of the free parameters.

    The item probabilities are not clipped to the probability bound, so that parameters at the
    bound still have a derivative.
    """
    delta, log_class_probs = parameterization.unpack(theta, problem)
    P = _core.item_probabilities(delta, problem.M, problem.link_id, 0.0)
    return P, jnp.exp(log_class_probs)


def m2_statistic(
    parameterization: FreeParameterization,
    theta: np.ndarray,
    problem: _core.Problem,
    *,
    level: float,
) -> M2Result:
    r"""Compute :math:`M_2`, RMSEA2 and SRMSR at the free parameters ``theta``.

    .. math::

        M_2 = N\,e_2^\top \Delta_c(\Delta_c^\top \Xi_2 \Delta_c)^{-1}\Delta_c^\top e_2,
        \qquad df = \frac{J(J + 1)}{2} - \operatorname{rank}\Delta_2,

    with residual margins :math:`e_2 = \hat p_2 - \pi_2(\hat\theta)` and an orthonormal basis
    :math:`\Delta_c` of the orthogonal complement of the column space of
    :math:`\Delta_2 = \partial \pi_2 / \partial \theta^\top` (Maydeu-Olivares & Joe, 2005,
    2006; Hansen et al., 2016; Liu et al., 2016). Because :math:`\Delta_c^\top \Delta_2 = 0`,
    :math:`\sqrt N \Delta_c^\top e_2` is asymptotically normal with covariance
    :math:`\Delta_c^\top \Xi_2 \Delta_c` whatever the rank of :math:`\Delta_2`, so
    :math:`M_2 \sim \chi^2_{df}`. The rank equals the number of free parameters :math:`q`
    unless the margins do not identify the model locally, for example with ACDM items, or
    G-DINA items that require all of three attributes, under the saturated latent
    distribution. R GDINA then still uses :math:`df = J(J+1)/2 - q` with part of the
    complement (from a QR decomposition), and its values differ.
    With missing responses each sample margin is taken over the persons who answered its
    items, and :math:`N` is the number of persons.

    .. math::

        \mathrm{SRMSR} = \sqrt{\frac{\sum_{j < k} (r_{jk} - \hat r_{jk})^2}{J(J - 1)/2}}

    with pairwise-complete sample correlations :math:`r_{jk}` and model-implied correlations
    :math:`\hat r_{jk}`.
    """
    responses = np.asarray(problem.X)
    observed = np.asarray(problem.W)
    n_persons, n_items = responses.shape
    first_item, second_item = _pairs(n_items)
    theta_jax = jnp.asarray(theta)

    def stacked(values: Array) -> Array:
        P, class_probs = _margins_of(parameterization, values, problem)
        first, second = _core.model_margins(P, class_probs)
        return jnp.concatenate([first, second[first_item, second_item]])

    P, class_probs = (np.asarray(a) for a in _margins_of(parameterization, theta_jax, problem))
    expected = np.asarray(stacked(theta_jax))
    e1 = expected[:n_items]
    e2 = expected[n_items:]
    p1, p2, sample_correlation = _observed_margins(responses, observed)

    model_correlation = (e2 - e1[first_item] * e1[second_item]) / np.sqrt(
        e1[first_item] * (1 - e1[first_item]) * e1[second_item] * (1 - e1[second_item])
    )
    srmsr = float(np.sqrt(np.mean((sample_correlation - model_correlation) ** 2)))

    nan = float("nan")
    jacobian = np.asarray(jax.jacfwd(stacked)(theta_jax))
    complement, rank = _orthogonal_complement(jacobian)
    df = expected.size - rank
    if df <= 0:
        warnings.warn(
            f"M2 has {df} degrees of freedom; first- and second-order margins cannot test the "
            "model, so M2 and RMSEA2 are NaN. A more restricted latent distribution or fewer "
            "item parameters leave degrees of freedom.",
            FlexpydcmWarning,
            stacklevel=3,
        )
        return M2Result(nan, df, nan, nan, nan, nan, srmsr)

    residual = np.concatenate([p1, p2]) - expected
    projected = complement.T @ residual
    middle = complement.T @ margin_covariance(P, class_probs) @ complement
    m2 = float(n_persons * projected @ np.linalg.solve(0.5 * (middle + middle.T), projected))
    lower, upper = rmsea_ci(m2, df, n_persons, level)
    return M2Result(
        m2=m2,
        df=df,
        p=float(stats.chi2.sf(m2, df)),
        rmsea=rmsea(m2, df, n_persons),
        rmsea_lower=lower,
        rmsea_upper=upper,
        srmsr=srmsr,
    )
