r"""Empirical Q-matrix validation (Shell layer).

With the posterior class probabilities :math:`r_{ic}` of a fit and the class proportions
:math:`\pi_c`, the success probability of item :math:`j` in class :math:`c` is estimated by
:math:`\hat p_{jc} = \sum_i w_{ij} x_{ij} r_{ic} / \sum_i w_{ij} r_{ic}`. A candidate q-vector
:math:`q` groups the classes by the attributes it requires; with :math:`w_g = \sum_{c \in g}
\pi_c` and :math:`\hat P_{jg} = \sum_{c \in g} \pi_c \hat p_{jc} / w_g`,

.. math::

    \varsigma^2_{jq} = \sum_g w_g\bigl(\hat P_{jg} - \bar P_j\bigr)^2, \qquad
    \bar P_j = \sum_c \pi_c \hat p_{jc}, \qquad
    \mathrm{PVAF}_{jq} = \varsigma^2_{jq} \big/ \varsigma^2_{j\mathbf 1}

is the variance of the success probabilities that :math:`q` accounts for, relative to the
q-vector requiring all attributes (de la Torre & Chiu, 2016).

The Hull method (Nájera, Sorrel, de la Torre & Abad, 2021) replaces the PVAF cutoff by the
elbow of the fit of the best q-vector with :math:`k = 1, \dots, K` attributes against its
number of parameters :math:`2^k`; see :func:`hull_statistics`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm._wald import wald_statistic

__all__ = [
    "AdditionTests",
    "QMatrixValidation",
    "attribute_restrictions",
    "best_by_size",
    "between_group_variance",
    "candidate_q_vectors",
    "hull_statistics",
    "mcfadden_r2",
    "probability_scores",
    "pvaf",
    "stepwise_wald",
    "suggest_by_hull",
    "suggest_q_vectors",
]

PSEUDO_COUNT = 1e-10
"""Added to the expected counts so that a class without examinees gets probability 0.5."""


@dataclass(frozen=True)
class QMatrixValidation:
    r"""Result of :meth:`FitResult.validate_q_matrix`.

    Attributes
    ----------
    q_matrix : DataFrame
        Suggested Q-matrix: items as the index, attributes as the columns. For a sequential
        model the index is (item, step), as :meth:`flexpydcm.Model.sequential` takes it.
    changed : DataFrame
        Entries that differ from the fitted Q-matrix: ``item``, ``attribute``, ``original``,
        ``suggested``.
    pvaf : DataFrame
        Every item and candidate q-vector: ``item``, ``pattern`` (e.g. ``"101"``),
        ``variance`` (:math:`\varsigma^2`) and ``pvaf``.

    For a sequential model ``changed`` and ``pvaf`` have a ``step`` column after ``item``.
    hull : DataFrame or None
        For ``method="hull"``, every item and number of attributes: ``item``,
        ``n_attributes``, ``pattern`` (the q-vector with the largest fit index among those with
        that many attributes), ``index`` (its PVAF or :math:`R^2`), ``st`` (the ratio of slopes,
        NaN for a point that is not an interior vertex of the hull) and ``selected``.
    """

    q_matrix: pd.DataFrame
    changed: pd.DataFrame
    pvaf: pd.DataFrame
    hull: pd.DataFrame | None = None

    def __repr__(self) -> str:
        """Summarise the suggested changes."""
        if self.changed.empty:
            return "QMatrixValidation: no change suggested"
        return f"QMatrixValidation: {len(self.changed)} entries changed\n{self.changed}"


def candidate_q_vectors(n_attributes: int) -> np.ndarray:
    """All non-zero q-vectors, by number of attributes and then as R GDINA orders them.

    Returns
    -------
    ndarray of int, shape (2**K - 1, K)
        ``100, 010, 001, 110, 101, 011, 111`` for three attributes.
    """
    rows = []
    for size in range(1, n_attributes + 1):
        for subset in itertools.combinations(range(n_attributes), size):
            row = np.zeros(n_attributes, dtype=int)
            row[list(subset)] = 1
            rows.append(row)
    return np.array(rows)


def between_group_variance(
    probs: np.ndarray, class_probs: np.ndarray, membership: np.ndarray
) -> np.ndarray:
    r"""Variance :math:`\varsigma^2` of the success probabilities between groups of classes.

    .. math::

        \varsigma^2_j = \sum_g w_g\bigl(\hat P_{jg} - \bar P_j\bigr)^2, \qquad
        w_g = \sum_{c \in g} \pi_c, \qquad
        \hat P_{jg} = \sum_{c \in g} \pi_c p_{jc} / w_g, \qquad
        \bar P_j = \sum_c \pi_c p_{jc}

    (de la Torre & Chiu, 2016). With every class a group of its own this is the G-DINA
    discrimination index.

    Parameters
    ----------
    probs : ndarray, shape (J, L)
        Success probabilities :math:`p_{jc}`.
    class_probs : ndarray, shape (L,)
    membership : ndarray, shape (L, G)
        One-hot group of every class.

    Returns
    -------
    ndarray, shape (J,)
    """
    weighted = probs * class_probs
    mean = weighted.sum(axis=1)
    w = class_probs @ membership
    group_mean = np.divide(
        weighted @ membership, w, out=np.zeros((probs.shape[0], len(w))), where=w > 0
    )
    variance: np.ndarray = ((group_mean - mean[:, None]) ** 2 * w).sum(axis=1)
    return variance


def pvaf(
    posterior: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    class_probs: np.ndarray,
    patterns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Variances :math:`\varsigma^2` and PVAF of every item and candidate q-vector.

    Parameters
    ----------
    posterior : ndarray, shape (N, L)
        Posterior class probabilities :math:`r_{ic}`.
    responses, observed : ndarray, shape (N, J)
        Responses (missing set to 0) and the observed-entry mask.
    class_probs : ndarray, shape (L,)
        Class proportions :math:`\pi_c`.
    patterns : ndarray, shape (L, K)
        Attribute patterns of the classes.

    Returns
    -------
    variance, pvaf : ndarray, shape (J, 2**K - 1)
        Columns follow :func:`candidate_q_vectors`.
    """
    correct = (observed * responses).T @ posterior
    total = observed.T @ posterior
    p = (correct + PSEUDO_COUNT) / (total + 2 * PSEUDO_COUNT)  # (J, L)
    candidates = candidate_q_vectors(patterns.shape[1])
    variances = np.empty((p.shape[0], len(candidates)))
    for index, q in enumerate(candidates):
        required = np.flatnonzero(q)
        group = (patterns[:, required] @ (2 ** np.arange(len(required)))).astype(int)
        membership = np.eye(2 ** len(required))[group]  # (L, n_groups)
        variances[:, index] = between_group_variance(p, class_probs, membership)
    return variances, variances / variances[:, -1:]


def suggest_q_vectors(pvaf_values: np.ndarray, n_attributes: int, cutoff: float) -> np.ndarray:
    """Return, per item, the q-vector with the fewest attributes whose PVAF exceeds ``cutoff``.

    Among q-vectors with the same number of attributes the largest PVAF wins (the first in
    :func:`candidate_q_vectors` order on ties), as R GDINA's ``Qval()``.

    Returns
    -------
    ndarray of int, shape (J, K)
    """
    candidates = candidate_q_vectors(n_attributes)
    sizes = candidates.sum(axis=1)
    suggested = np.tile(candidates[-1], (pvaf_values.shape[0], 1))
    for j, values in enumerate(pvaf_values):
        for size in range(1, n_attributes + 1):
            columns = np.flatnonzero(sizes == size)
            best = columns[np.argmax(values[columns])]
            if values[best] > cutoff:
                suggested[j] = candidates[best]
                break
    return suggested


def validation_tables(
    item_names: tuple[str, ...],
    attribute_names: tuple[str, ...],
    q_matrix: np.ndarray,
    variances: np.ndarray,
    pvaf_values: np.ndarray,
    cutoff: float,
    *,
    suggested: np.ndarray | None = None,
    hull: pd.DataFrame | None = None,
    steps: np.ndarray | None = None,
) -> QMatrixValidation:
    """Tabulate the PVAF and the suggested Q-matrix (by PVAF unless ``suggested`` is given).

    ``steps`` gives the step of every row of the Q-matrix of a sequential model; the rows are
    then labelled by (item, step).
    """
    n_attributes = len(attribute_names)
    if suggested is None:
        suggested = suggest_q_vectors(pvaf_values, n_attributes, cutoff)
    items, attributes = np.nonzero(suggested != q_matrix)
    labels = pattern_labels(candidate_q_vectors(n_attributes))
    n_candidates = len(labels)
    index: pd.Index = pd.Index(list(item_names))
    changed_step: dict[str, np.ndarray] = {}
    pvaf_step: dict[str, np.ndarray] = {}
    if steps is not None:
        index = pd.MultiIndex.from_arrays([list(item_names), steps], names=["item", "step"])
        changed_step = {"step": steps[items]}
        pvaf_step = {"step": np.repeat(steps, n_candidates)}
    return QMatrixValidation(
        q_matrix=pd.DataFrame(suggested, index=index, columns=list(attribute_names)),
        changed=pd.DataFrame(
            {
                "item": [item_names[j] for j in items],
                **changed_step,
                "attribute": [attribute_names[k] for k in attributes],
                "original": q_matrix[items, attributes],
                "suggested": suggested[items, attributes],
            }
        ),
        pvaf=pd.DataFrame(
            {
                "item": np.repeat(item_names, n_candidates),
                **pvaf_step,
                "pattern": labels * len(item_names),
                "variance": variances.ravel(),
                "pvaf": pvaf_values.ravel(),
            }
        ),
        hull=hull,
    )


def mcfadden_r2(
    posterior: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    patterns: np.ndarray,
) -> np.ndarray:
    r"""McFadden's pseudo :math:`R^2` of every item and candidate q-vector.

    A candidate q-vector :math:`q` groups the classes by the attributes it requires. With the
    posterior class probabilities :math:`r_{ic}`, the pooled success probability of group
    :math:`g` and the expected success probability of person :math:`i` are

    .. math::

        \hat P_{jg} = \frac{\sum_i w_{ij} x_{ij} \sum_{c \in g} r_{ic}}
                           {\sum_i w_{ij} \sum_{c \in g} r_{ic}}, \qquad
        e_{ijq} = \sum_g \Bigl(\sum_{c \in g} r_{ic}\Bigr) \hat P_{jg},

    and, with :math:`\bar x_j` the proportion of correct responses,

    .. math::

        R^2_{jq} = 1 - \frac{\sum_i w_{ij}\{x_{ij}\log e_{ijq} + (1-x_{ij})\log(1-e_{ijq})\}}
                            {\sum_i w_{ij}\{x_{ij}\log \bar x_j + (1-x_{ij})\log(1-\bar x_j)\}}

    (McFadden, 1974; as a fit index of q-vectors, Nájera et al., 2021).

    Parameters
    ----------
    posterior : ndarray, shape (N, L)
    responses, observed : ndarray, shape (N, J)
        Responses (missing set to 0) and the observed-entry mask.
    patterns : ndarray, shape (L, K)

    Returns
    -------
    ndarray, shape (J, 2**K - 1)
        Columns follow :func:`candidate_q_vectors`.
    """
    candidates = candidate_q_vectors(patterns.shape[1])
    answered = observed.sum(axis=0)
    mean = (observed * responses).sum(axis=0) / answered
    with np.errstate(divide="ignore", invalid="ignore"):
        null = np.nan_to_num(
            (observed * responses).sum(axis=0) * np.log(mean)
            + (observed * (1 - responses)).sum(axis=0) * np.log1p(-mean)
        )
    values = np.empty((responses.shape[1], len(candidates)))
    for index, q in enumerate(candidates):
        required = np.flatnonzero(q)
        group = (patterns[:, required] @ (2 ** np.arange(len(required)))).astype(int)
        membership = posterior @ np.eye(2 ** len(required))[group]  # (N, G)
        correct = (observed * responses).T @ membership  # (J, G)
        total = observed.T @ membership
        p = (correct + PSEUDO_COUNT) / (total + 2 * PSEUDO_COUNT)
        expected = np.clip(membership @ p.T, 1e-15, 1 - 1e-15)  # (N, J)
        loglik = (
            observed * (responses * np.log(expected) + (1 - responses) * np.log1p(-expected))
        ).sum(axis=0)
        values[:, index] = 1 - loglik / null
    return values


def best_by_size(values: np.ndarray, n_attributes: int) -> tuple[np.ndarray, np.ndarray]:
    """Best candidate q-vector of every item for every number of attributes.

    Parameters
    ----------
    values : ndarray, shape (J, 2**K - 1)
        Fit index of every candidate, columns as :func:`candidate_q_vectors`.

    Returns
    -------
    position : ndarray of int, shape (J, K)
        Column of the candidate with the largest value among those with ``k + 1`` attributes
        (the first on ties).
    best : ndarray, shape (J, K)
        Its value.
    """
    sizes = candidate_q_vectors(n_attributes).sum(axis=1)
    position = np.empty((values.shape[0], n_attributes), dtype=int)
    for size in range(1, n_attributes + 1):
        columns = np.flatnonzero(sizes == size)
        position[:, size - 1] = columns[np.argmax(values[:, columns], axis=1)]
    return position, np.take_along_axis(values, position, axis=1)


def hull_statistics(best: np.ndarray) -> np.ndarray:
    r"""Ratio of slopes at the vertices of the upper convex hull of fit against complexity.

    For one item, the points are :math:`(n_0, f_0) = (0, 0)` and :math:`(n_k, f_k) = (2^k,
    f_k)` for :math:`k = 1, \dots, K`, with :math:`f_k` the fit index of the best q-vector
    with :math:`k` attributes and :math:`2^k` its number of parameters in the saturated model.
    Points below the upper convex hull are removed (a point is removed when the slope from its
    predecessor to its successor exceeds the slope from its predecessor to itself), and for
    every remaining interior point, with neighbours :math:`h` and :math:`l` on the hull,

    .. math::

        st_k = \frac{(f_k - f_h)/(n_k - n_h)}{(f_l - f_k)/(n_l - n_k)}

    (Lorenzo-Seva, Timmerman & Kiers, 2011; for q-vectors, Nájera et al., 2021). When only the
    end points remain, the q-vector with all attributes gets :math:`st_K = 1`.

    Parameters
    ----------
    best : ndarray, shape (J, K)
        Fit index of the best q-vector for every number of attributes.

    Returns
    -------
    ndarray, shape (J, K)
        :math:`st_k`, NaN where the point is not an interior vertex of the hull. Infinite when
        the fit does not increase beyond the point.
    """
    n_items, n_attributes = best.shape
    statistics = np.full((n_items, n_attributes), np.nan)
    complexity = np.concatenate([[0.0], 2.0 ** np.arange(1, n_attributes + 1)])
    for j in range(n_items):
        fit = np.concatenate([[0.0], best[j]])
        kept = list(range(n_attributes + 1))
        i = 0
        while i + 2 < len(kept):
            a, b, c = kept[i], kept[i + 1], kept[i + 2]
            slope_next = (fit[b] - fit[a]) / (complexity[b] - complexity[a])
            slope_skip = (fit[c] - fit[a]) / (complexity[c] - complexity[a])
            if slope_skip > slope_next:
                del kept[i + 1]
                i = 0
            else:
                i += 1
        if len(kept) == 2:
            statistics[j, -1] = 1.0
            continue
        for before, k, after in zip(kept, kept[1:], kept[2:], strict=False):
            left = (fit[k] - fit[before]) / (complexity[k] - complexity[before])
            right = (fit[after] - fit[k]) / (complexity[after] - complexity[k])
            with np.errstate(divide="ignore", invalid="ignore"):
                statistics[j, k - 1] = np.divide(left, right)
    return statistics


def suggest_by_hull(
    values: np.ndarray, n_attributes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return, per item, the best q-vector with the number of attributes at the largest |st|.

    Parameters
    ----------
    values : ndarray, shape (J, 2**K - 1)
        Fit index (PVAF or :math:`R^2`) of every candidate q-vector.

    Returns
    -------
    suggested : ndarray of int, shape (J, K)
    position : ndarray of int, shape (J, K)
        Column of the best candidate for every number of attributes.
    best, statistics : ndarray, shape (J, K)
        Its fit index and :math:`st` (:func:`hull_statistics`).
    """
    candidates = candidate_q_vectors(n_attributes)
    position, best = best_by_size(values, n_attributes)
    statistics = hull_statistics(best)
    magnitude = np.abs(np.nan_to_num(statistics, nan=0.0, posinf=np.inf, neginf=np.inf))
    selected = np.argmax(magnitude, axis=1)
    suggested = candidates[position[np.arange(len(position)), selected]]
    return suggested, position, best, statistics


def hull_table(
    item_names: tuple[str, ...],
    n_attributes: int,
    suggested: np.ndarray,
    position: np.ndarray,
    best: np.ndarray,
    statistics: np.ndarray,
) -> pd.DataFrame:
    """Tabulate the hull of every item (see :class:`QMatrixValidation`)."""
    candidates = candidate_q_vectors(n_attributes)
    labels = np.array(pattern_labels(candidates))
    sizes = np.tile(np.arange(1, n_attributes + 1), len(item_names))
    return pd.DataFrame(
        {
            "item": np.repeat(item_names, n_attributes),
            "n_attributes": sizes,
            "pattern": labels[position.ravel()],
            "index": best.ravel(),
            "st": statistics.ravel(),
            "selected": sizes == np.repeat(suggested.sum(axis=1), n_attributes),
        }
    )


def _group_index(patterns: np.ndarray, attributes: list[int]) -> np.ndarray:
    """Reduced pattern of every class over ``attributes``, the first most significant."""
    n = len(attributes)
    return (patterns[:, attributes] @ (2 ** np.arange(n - 1, -1, -1))).astype(int)


def probability_scores(
    posterior: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    groups: np.ndarray,
    probabilities: np.ndarray,
) -> np.ndarray:
    r"""Per-person scores of one item with respect to its group success probabilities.

    .. math::

        s_{ig} = \sum_{c \in g} r_{ic}\,w_{i}\,\frac{x_{i} - p_g}{p_g (1 - p_g)}

    the derivative of the marginal log-likelihood of person :math:`i` with respect to
    :math:`p_g` (Louis, 1982), at the posterior :math:`r_{ic}` of the fit.

    Parameters
    ----------
    posterior : ndarray, shape (N, L)
    responses, observed : ndarray, shape (N,)
        The item's responses and observed-entry mask.
    groups : ndarray of int, shape (L,)
        Group of every class.
    probabilities : ndarray, shape (G,)

    Returns
    -------
    ndarray, shape (N, G)
    """
    membership = posterior @ np.eye(len(probabilities))[groups]
    residual = observed[:, None] * (responses[:, None] - probabilities)
    scores: np.ndarray = membership * residual / (probabilities * (1 - probabilities))
    return scores


def attribute_restrictions(n_attributes: int) -> list[np.ndarray]:
    """Restrictions that each attribute has no effect, over the reduced patterns.

    Returns
    -------
    list of ndarray, shape (2**(n - 1), 2**n)
        For attribute :math:`a`, one row per pattern of the other attributes contrasting the
        pattern without and with :math:`a` (the first attribute is the most significant bit).
    """
    patterns = attribute_patterns(n_attributes).astype(int)
    index = patterns @ (2 ** np.arange(n_attributes - 1, -1, -1))
    restrictions = []
    for a in range(n_attributes):
        rows = []
        for pattern, column in zip(patterns, index, strict=True):
            if pattern[a] == 0:
                row = np.zeros(len(index))
                row[column] = 1.0
                row[column + 2 ** (n_attributes - 1 - a)] = -1.0
                rows.append(row)
        restrictions.append(np.array(rows))
    return restrictions


def _wald_p(estimate: np.ndarray, vcov: np.ndarray, R: np.ndarray) -> float:
    x2, _ = wald_statistic(estimate, vcov, R)
    return float(stats.chi2.sf(x2, len(R)))


@dataclass(frozen=True, eq=False)
class AdditionTests:
    """Wald tests of the attributes of enlarged q-vectors of one fit (see :func:`stepwise_wald`).

    Build it with :meth:`from_fit`; :meth:`__call__` tests adding each attribute to a set.
    """

    posterior: np.ndarray
    responses: np.ndarray
    observed: np.ndarray
    patterns: np.ndarray
    blocks: list[np.ndarray]
    correct: np.ndarray
    total: np.ndarray

    @classmethod
    def from_fit(
        cls,
        posterior: np.ndarray,
        responses: np.ndarray,
        observed: np.ndarray,
        patterns: np.ndarray,
        reduced: np.ndarray,
        item_class_probs: np.ndarray,
    ) -> AdditionTests:
        """Precompute every item's probability scores at the fit's estimates.

        ``reduced`` is the reduced pattern of every class for every item of the fitted
        (saturated) model, shape (J, L).
        """
        blocks = []
        for m in range(responses.shape[1]):
            n_groups = int(reduced[m].max()) + 1
            probabilities = np.array(
                [item_class_probs[m, reduced[m] == g][0] for g in range(n_groups)]
            )
            blocks.append(
                probability_scores(
                    posterior, responses[:, m], observed[:, m], reduced[m], probabilities
                )
            )
        return cls(
            posterior=posterior,
            responses=responses,
            observed=observed,
            patterns=patterns,
            blocks=blocks,
            correct=(observed * responses).T @ posterior,
            total=observed.T @ posterior,
        )

    def __call__(self, item: int, current: list[int]) -> list[tuple[int, list[int], np.ndarray]]:
        """Test adding each other attribute to ``current`` for ``item``.

        Returns
        -------
        list of (attribute, enlarged attributes (sorted), p-values of their effects)
        """
        j = item
        out = []
        for k in (a for a in range(self.patterns.shape[1]) if a not in current):
            enlarged = sorted([*current, k])
            groups = _group_index(self.patterns, enlarged)
            onehot = np.eye(2 ** len(enlarged))[groups]
            probabilities = (self.correct[j] @ onehot) / (self.total[j] @ onehot)
            scores = np.hstack(
                [
                    *self.blocks[:j],
                    probability_scores(
                        self.posterior,
                        self.responses[:, j],
                        self.observed[:, j],
                        groups,
                        probabilities,
                    ),
                    *self.blocks[j + 1 :],
                ]
            )
            start = sum(block.shape[1] for block in self.blocks[:j])
            own = slice(start, start + len(probabilities))
            vcov = np.linalg.pinv(scores.T @ scores, hermitian=True)[own, own]
            p_values = np.array(
                [_wald_p(probabilities, vcov, R) for R in attribute_restrictions(len(enlarged))]
            )
            out.append((k, enlarged, p_values))
        return out


def stepwise_wald(
    tests: AdditionTests, pvaf_values: np.ndarray, *, cutoff: float, alpha: float
) -> np.ndarray:
    r"""Stepwise Wald Q-matrix validation (Ma & de la Torre, 2020), as R GDINA's ``Qval()``.

    For every item, start from the attribute with the largest PVAF. While the PVAF of the
    current q-vector is below ``cutoff``, try adding each other attribute: the item is pooled
    into the groups of the enlarged q-vector, :math:`\hat P_{jg} = \sum_{c \in g} R_{jc} /
    \sum_{c \in g} N_{jc}`, and the effect of every attribute is tested by a Wald test with the
    covariance from the outer product of the per-person scores of all items' success
    probabilities (the other items at their estimates; the latent distribution left out, as
    GDINA's ``SE.type = 2``). Among the added attributes with a significant effect
    (:math:`p < \alpha`) the one whose q-vector has the largest PVAF is added, and attributes
    of the current q-vector whose effect is no longer significant (:math:`p > \alpha`) are
    removed. Stop when no addition is significant, the PVAF reaches ``cutoff`` or :math:`K - 1`
    steps were taken.

    Parameters
    ----------
    tests : AdditionTests
        The fit's Wald tests of added attributes.
    pvaf_values : ndarray, shape (J, 2**K - 1)
        From :func:`pvaf`.
    cutoff, alpha : float

    Returns
    -------
    ndarray of int, shape (J, K)
        Suggested q-vectors.
    """
    n_items, n_attributes = pvaf_values.shape[0], tests.patterns.shape[1]
    candidates = candidate_q_vectors(n_attributes)
    column: dict[tuple[int, ...], int] = {
        tuple(int(a) for a in np.flatnonzero(q)): index for index, q in enumerate(candidates)
    }
    suggested = np.zeros((n_items, n_attributes), dtype=int)
    for j in range(n_items):
        current = [int(np.argmax(pvaf_values[j, :n_attributes]))]
        loop = pvaf_values[j, current[0]] < cutoff
        iteration = 1
        while loop and iteration < n_attributes:
            significant = [
                (k, enlarged, p_values)
                for k, enlarged, p_values in tests(j, current)
                if p_values[enlarged.index(k)] < alpha
            ]
            if not significant:
                break
            k, enlarged, p_values = max(
                significant, key=lambda entry: pvaf_values[j, column[tuple(entry[1])]]
            )
            removed = [a for a, p in zip(enlarged, p_values, strict=True) if a != k and p > alpha]
            current = [a for a in enlarged if a not in removed]
            loop = pvaf_values[j, column[tuple(current)]] < cutoff
            iteration += 1
        suggested[j, current] = 1
    return suggested
