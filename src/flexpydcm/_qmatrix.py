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
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from flexpydcm._design import pattern_labels

__all__ = ["QMatrixValidation", "candidate_q_vectors", "pvaf", "suggest_q_vectors"]

PSEUDO_COUNT = 1e-10
"""Added to the expected counts so that a class without examinees gets probability 0.5."""


@dataclass(frozen=True)
class QMatrixValidation:
    r"""Result of :meth:`FitResult.validate_q_matrix`.

    Attributes
    ----------
    q_matrix : DataFrame
        Suggested Q-matrix: items as the index, attributes as the columns.
    changed : DataFrame
        Entries that differ from the fitted Q-matrix: ``item``, ``attribute``, ``original``,
        ``suggested``.
    pvaf : DataFrame
        Every item and candidate q-vector: ``item``, ``pattern`` (e.g. ``"101"``),
        ``variance`` (:math:`\varsigma^2`) and ``pvaf``.
    """

    q_matrix: pd.DataFrame
    changed: pd.DataFrame
    pvaf: pd.DataFrame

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
    weighted = p * class_probs
    mean = weighted.sum(axis=1)  # (J,)
    variances = np.empty((p.shape[0], len(candidates)))
    for index, q in enumerate(candidates):
        required = np.flatnonzero(q)
        group = (patterns[:, required] @ (2 ** np.arange(len(required)))).astype(int)
        onehot = np.eye(2 ** len(required))[group]  # (L, n_groups)
        w = class_probs @ onehot
        occupied = w > 0
        group_mean = np.divide(
            weighted @ onehot, w, out=np.zeros((p.shape[0], len(w))), where=occupied
        )
        variances[:, index] = ((group_mean - mean[:, None]) ** 2 * w).sum(axis=1)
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
) -> QMatrixValidation:
    """Tabulate the PVAF and the suggested Q-matrix."""
    n_attributes = len(attribute_names)
    suggested = suggest_q_vectors(pvaf_values, n_attributes, cutoff)
    items, attributes = np.nonzero(suggested != q_matrix)
    labels = pattern_labels(candidate_q_vectors(n_attributes))
    n_candidates = len(labels)
    return QMatrixValidation(
        q_matrix=pd.DataFrame(suggested, index=list(item_names), columns=list(attribute_names)),
        changed=pd.DataFrame(
            {
                "item": [item_names[j] for j in items],
                "attribute": [attribute_names[k] for k in attributes],
                "original": q_matrix[items, attributes],
                "suggested": suggested[items, attributes],
            }
        ),
        pvaf=pd.DataFrame(
            {
                "item": np.repeat(item_names, n_candidates),
                "pattern": labels * len(item_names),
                "variance": variances.ravel(),
                "pvaf": pvaf_values.ravel(),
            }
        ),
    )
