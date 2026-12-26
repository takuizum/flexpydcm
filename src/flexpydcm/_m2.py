r"""Limited-information goodness of fit, from :math:`M_2` to TLI and CFI (Shell layer).

The model-implied margins and their Jacobian come from the jit-able kernels
(:func:`flexpydcm._core.model_margins`, differentiated with JAX); their asymptotic covariance,
the orthogonal complement of the Jacobian and the fit indices are computed in NumPy / SciPy.

References: Maydeu-Olivares & Joe (2005, 2006); Hansen, Cai, Monroe & Li (2016) and
Liu, Tian & Xin (2016) for diagnostic classification models; MacCallum, Browne & Sugawara (1996)
for the RMSEA confidence interval; Maydeu-Olivares & Joe (2014) for the statistic of
polytomous responses (:math:`M_{ord}`), used for sequential models, and for the independence
model as the baseline of the relative fit indices; Tucker & Lewis (1973) and Bentler (1990) for
TLI and CFI.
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

__all__ = [
    "M2Result",
    "ci_column_names",
    "independence_m2",
    "m2_statistic",
    "margin_covariance",
    "relative_fit",
    "step_rows",
]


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
    tli: float
    cfi: float


def ci_column_names(ci: float) -> tuple[str, str]:
    """Column names of the RMSEA confidence limits, e.g. ``rmsea_5`` and ``rmsea_95`` for 0.90."""
    lower = round(50.0 * (1.0 - ci), 10)
    upper = round(50.0 * (1.0 + ci), 10)
    return f"rmsea_{lower:g}", f"rmsea_{upper:g}"


def _pairs(n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the item pairs ``(i, j)`` with ``i < j``."""
    first, second = np.triu_indices(n_items, k=1)
    return first.astype(int), second.astype(int)


def step_rows(item_source: np.ndarray, item_step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Design rows of the steps of every item of a sequential model.

    Parameters
    ----------
    item_source, item_step : ndarray of int, shape (R,)
        Item (column of the data) and step of every design row.

    Returns
    -------
    rows : ndarray of int, shape (J, H)
        Row of step ``h + 1`` of item ``j``; 0 where the item has fewer steps.
    valid : ndarray of bool, shape (J, H)
        False for the padding.
    """
    n_items, n_steps = int(item_source.max()) + 1, int(item_step.max())
    rows = np.zeros((n_items, n_steps), dtype=int)
    valid = np.zeros((n_items, n_steps), dtype=bool)
    rows[item_source, item_step - 1] = np.arange(len(item_source))
    valid[item_source, item_step - 1] = True
    return rows, valid


def margin_covariance(
    P: np.ndarray, class_probs: np.ndarray, second: np.ndarray | None = None
) -> np.ndarray:
    r"""Asymptotic covariance :math:`\Xi_2` of the first- and second-order sample margins.

    For margins :math:`a, b` (single items, then pairs :math:`i < j` in :func:`_pairs` order),

    .. math::

        \Xi_{ab} = E[y_a y_b] - E[y_a] E[y_b], \qquad
        E\Bigl[\prod_{k \in S} y_k\Bigr] = \sum_c \pi_c \prod_{k \in S} P_{kc},

    where :math:`S` is the set of distinct items in :math:`a` and :math:`b` (responses are
    0/1, so :math:`y_k^2 = y_k`) and local independence gives the product (Maydeu-Olivares &
    Joe, 2005, 2006).

    For polytomous scores the margins are the means :math:`E[y_j]` and the cross-products
    :math:`E[y_j y_k]` (Maydeu-Olivares & Joe, 2014), and an item that appears in both
    :math:`a` and :math:`b` contributes its second moment:

    .. math::

        E[y_a y_b] = \sum_c \pi_c \prod_{k \in a \cap b} E[y_k^2 \mid c]
        \prod_{k \in a \triangle b} E[y_k \mid c].

    Parameters
    ----------
    P : ndarray, shape (J, L)
        Success probabilities of the items in the latent classes; for polytomous items the
        expected scores :math:`E[y_j \mid c]`.
    class_probs : ndarray, shape (L,)
        Class proportions.
    second : ndarray, shape (J, L), optional
        :math:`E[y_j^2 \mid c]`; default ``P`` (binary responses).

    Returns
    -------
    ndarray, shape (J + J(J-1)/2, J + J(J-1)/2)
    """
    n_items = P.shape[0]
    first_item, second_item = _pairs(n_items)
    pair_index = np.arange(first_item.size)
    if second is None:
        second = P
    weighted = P * class_probs
    weighted_second = second * class_probs
    pair_probs = P[first_item] * P[second_item]
    e1 = P @ class_probs
    e2 = pair_probs @ class_probs

    xi11 = weighted @ P.T
    xi11[np.diag_indices(n_items)] = second @ class_probs
    xi12 = weighted @ pair_probs.T
    xi12[first_item, pair_index] = (weighted_second[first_item] * P[second_item]).sum(axis=1)
    xi12[second_item, pair_index] = (weighted_second[second_item] * P[first_item]).sum(axis=1)
    xi22 = (pair_probs * class_probs) @ pair_probs.T
    for item in range(n_items):
        sharing = np.flatnonzero((first_item == item) | (second_item == item))
        others = np.where(first_item[sharing] == item, second_item[sharing], first_item[sharing])
        xi22[np.ix_(sharing, sharing)] = (weighted_second[item] * P[others]) @ P[others].T
    xi22[pair_index, pair_index] = (weighted_second[first_item] * second[second_item]).sum(axis=1)

    e = np.concatenate([e1, e2])
    xi = np.block([[xi11, xi12], [xi12.T, xi22]]) - np.outer(e, e)
    return np.asarray(0.5 * (xi + xi.T), dtype=float)


def _observed_margins(
    responses: np.ndarray, observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample margins and correlations, each over the persons who answered the items.

    Returns the mean scores (J,) (the proportions correct of binary items), the mean products
    of the scores of the pairs and the pairwise-complete Pearson correlations of the pairs.
    """
    first_item, second_item = _pairs(responses.shape[1])
    correct = responses * observed
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = correct.sum(axis=0) / observed.sum(axis=0)
        n_pair = observed.T @ observed
        joint = (correct.T @ correct) / n_pair
        # Mean score of item i (rows) among persons who also answered item j.
        conditional = (correct.T @ observed) / n_pair
        covariance = joint - conditional * conditional.T
        variance = ((correct**2).T @ observed) / n_pair - conditional**2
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


def independence_m2(responses: np.ndarray, observed: np.ndarray) -> tuple[float, int]:
    r""":math:`M_2` of the independence model for binary items, the baseline of TLI and CFI.

    The items are mutually independent with :math:`J` free success probabilities, estimated by
    the proportions correct :math:`\hat p_j` (over the persons who answered the item). The
    margins are :math:`\pi_j = p_j` and :math:`\pi_{jk} = p_j p_k`, so the orthogonal complement
    of their Jacobian is spanned by the :math:`J(J - 1)/2` contrasts
    :math:`e_{jk} - p_k e_j - p_j e_k`, whose covariance is diagonal with entries
    :math:`p_j(1 - p_j)\,p_k(1 - p_k)`, and :math:`e_j = 0`. The quadratic form of
    :func:`m2_statistic` is then

    .. math::

        M_{2,0} = N \sum_{j < k}
        \frac{(\hat p_{jk} - \hat p_j \hat p_k)^2}
        {\hat p_j(1 - \hat p_j)\,\hat p_k(1 - \hat p_k)},
        \qquad df_0 = \frac{J(J - 1)}{2}

    (Maydeu-Olivares & Joe, 2005, 2014), which is :math:`N` times the sum of the squared sample
    correlations when no response is missing.

    Parameters
    ----------
    responses, observed : ndarray, shape (N, J)
        Responses 0/1 and the indicator of the observed ones.

    Returns
    -------
    m2 : float
        NaN if an item has no variance.
    df : int
    """
    n_persons, n_items = responses.shape
    first_item, second_item = _pairs(n_items)
    p1, p2, _ = _observed_margins(responses, observed)
    variance = p1 * (1.0 - p1)
    with np.errstate(divide="ignore", invalid="ignore"):
        squared = (p2 - p1[first_item] * p1[second_item]) ** 2 / (
            variance[first_item] * variance[second_item]
        )
    m2 = float(n_persons * squared.sum())
    return (m2 if np.isfinite(m2) else float("nan")), first_item.size


def relative_fit(m2: float, df: int, baseline_m2: float, baseline_df: int) -> tuple[float, float]:
    r"""TLI and CFI of a model against a baseline model.

    .. math::

        \mathrm{TLI} = \frac{M_{2,0}/df_0 - M_2/df}{M_{2,0}/df_0 - 1}, \qquad
        \mathrm{CFI} = 1 - \frac{M_2 - df}{M_{2,0} - df_0}

    (Tucker & Lewis, 1973; Bentler, 1990), with CFI truncated to :math:`[0, 1]`. Both are NaN
    unless :math:`M_{2,0} > M_2` and :math:`M_{2,0} > df_0`: a baseline that already fits as
    well as the model, or as a true model would, leaves no misfit to compare with.
    """
    if not (baseline_m2 > m2 and baseline_m2 > baseline_df):
        return float("nan"), float("nan")
    baseline_ratio = baseline_m2 / baseline_df
    tli = (baseline_ratio - m2 / df) / (baseline_ratio - 1.0)
    cfi = 1.0 - (m2 - df) / (baseline_m2 - baseline_df)
    return float(tli), float(np.clip(cfi, 0.0, 1.0))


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
    steps: tuple[np.ndarray, np.ndarray] | None = None,
) -> M2Result:
    r"""Compute :math:`M_2`, RMSEA2, SRMSR, TLI and CFI at the free parameters ``theta``.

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
    :math:`\hat r_{jk}`. TLI and CFI (:func:`relative_fit`) compare :math:`M_2` with its value
    for the independence model (:func:`independence_m2`); they are NaN for polytomous items.

    With ``steps`` (:func:`step_rows`; a sequential model, Ma & de la Torre, 2016) the rows of
    the problem are the steps of :math:`J` polytomous items and the statistic is that of
    Maydeu-Olivares & Joe (2014) for the scores :math:`X_j \in \{0, \dots, H_j\}`
    (:math:`M_{ord}`): the margins are the means :math:`E[X_j]` and the cross-products
    :math:`E[X_j X_k]`, :math:`j < k`,

    .. math::

        E[X_j] = \sum_c \pi_c\,E[X_j \mid \alpha_c], \qquad
        E[X_j X_k] = \sum_c \pi_c\,E[X_j \mid \alpha_c]\,E[X_k \mid \alpha_c],

    with the moments of :func:`flexpydcm._core.score_moments`, :math:`\Xi_2` is the covariance
    of :math:`(X_j, X_j X_k)` (:func:`margin_covariance`), and :math:`\Delta_2` is their
    Jacobian with respect to the parameters of all steps and of the latent distribution.
    SRMSR uses the correlations of the scores. For binary items this is the statistic above.
    These margins never identify the steps of an item locally: its expected score
    :math:`S_{j1}(1 + S_{j2})` is unchanged when :math:`S_{j1}` is multiplied and
    :math:`1 + S_{j2}` divided by a constant, so :math:`\operatorname{rank}\Delta_2 < q` and
    the degrees of freedom exceed R GDINA's :math:`J(J+1)/2 - q`.
    """
    responses = np.asarray(problem.X)
    observed = np.asarray(problem.W)
    if steps is not None:
        # A step response is 1{X >= h}, observed when the step was reached: their sum is X.
        rows, valid = steps
        responses = np.where(valid, (responses * observed)[:, rows], 0.0).sum(axis=2)
        observed = observed[:, rows[:, 0]]
    n_persons, n_items = responses.shape
    first_item, second_item = _pairs(n_items)
    theta_jax = jnp.asarray(theta)

    def moments(values: Array) -> tuple[Array, Array, Array]:
        """Return the expected score and squared score per class, and the class proportions."""
        P, class_probs = _margins_of(parameterization, values, problem)
        if steps is None:
            return P, P, class_probs
        return (*_core.score_moments(P, jnp.asarray(steps[0]), jnp.asarray(steps[1])), class_probs)

    def stacked(values: Array) -> Array:
        P, _, class_probs = moments(values)
        first, second = _core.model_margins(P, class_probs)
        return jnp.concatenate([first, second[first_item, second_item]])

    P, P_squared, class_probs = (np.asarray(a) for a in moments(theta_jax))
    expected = np.asarray(stacked(theta_jax))
    e1 = expected[:n_items]
    e2 = expected[n_items:]
    p1, p2, sample_correlation = _observed_margins(responses, observed)

    variance = P_squared @ class_probs - e1**2
    model_correlation = (e2 - e1[first_item] * e1[second_item]) / np.sqrt(
        variance[first_item] * variance[second_item]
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
        return M2Result(nan, df, nan, nan, nan, nan, srmsr, nan, nan)

    residual = np.concatenate([p1, p2]) - expected
    projected = complement.T @ residual
    middle = complement.T @ margin_covariance(P, class_probs, P_squared) @ complement
    m2 = float(n_persons * projected @ np.linalg.solve(0.5 * (middle + middle.T), projected))
    lower, upper = rmsea_ci(m2, df, n_persons, level)
    tli = cfi = nan
    if steps is None or steps[1].shape[1] == 1:
        tli, cfi = relative_fit(m2, df, *independence_m2(responses, observed))
        if np.isnan(tli):
            warnings.warn(
                "The independence model fits the item pairs no worse than the model or than "
                "expected of a true model (or an item has no variance), so TLI and CFI are NaN.",
                FlexpydcmWarning,
                stacklevel=3,
            )
    return M2Result(
        m2=m2,
        df=df,
        p=float(stats.chi2.sf(m2, df)),
        rmsea=rmsea(m2, df, n_persons),
        rmsea_lower=lower,
        rmsea_upper=upper,
        srmsr=srmsr,
        tli=tli,
        cfi=cfi,
    )
