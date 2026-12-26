r"""Attribute-level reliability (Shell layer).

Measures of agreement of a 2 x 2 table of two classifications of an attribute (Johnson &
Sinharay, 2018) and the test-retest reliability of Templin & Bradshaw (2013), from the
posterior class probabilities of the persons. The formulas were checked against the source of the
R package measr 2.1.0, not against the text of the two articles.
"""

from __future__ import annotations

import numpy as np

from flexpydcm._classification import attribute_agreement_tables
from flexpydcm._factor import tetrachoric_from_proportions

__all__ = ["agreement_measures", "attribute_reliability", "retest_tables"]


def retest_tables(mastery: np.ndarray) -> np.ndarray:
    r"""Tabulate the expected mastery status of the same persons at two occasions.

    Person :math:`i` masters attribute :math:`k` at either occasion with the posterior
    probability :math:`p_{ik}`, independently given the responses (Templin & Bradshaw, 2013):

    .. math::

        \hat P(\alpha^{(1)}_k = a, \alpha^{(2)}_k = b) =
        \frac1N \sum_i p_{ik}^{a + b} (1 - p_{ik})^{2 - a - b}

    Parameters
    ----------
    mastery : ndarray, shape (N, K)

    Returns
    -------
    ndarray, shape (K, 2, 2)
    """
    status = np.stack([1 - mastery, mastery])
    tables: np.ndarray = np.einsum("aik,bik->kab", status, status) / len(mastery)
    return tables


def _tetrachoric(tables: np.ndarray) -> np.ndarray:
    tables = tables / tables.sum(axis=(1, 2), keepdims=True)
    first, second = tables[:, 1].sum(axis=1), tables[:, :, 1].sum(axis=1)
    values = np.full(len(tables), np.nan)
    varies = (np.minimum(first, second) > 0) & (np.maximum(first, second) < 1)
    values[varies] = tetrachoric_from_proportions(
        first[varies], second[varies], tables[varies, 1, 1]
    )
    return values


def agreement_measures(tables: np.ndarray) -> dict[str, np.ndarray]:
    r"""Measures of agreement of 2 x 2 tables (Johnson & Sinharay, 2018).

    With :math:`p_{ab}` the joint probability of the estimated status :math:`a` and the
    reference :math:`b` (the true status, or the status estimated from a second
    administration), and :math:`P = p_{00} + p_{11}` the agreement:

    .. math::

        \kappa = \frac{P - \sum_a p_{a\cdot}p_{\cdot a}}{1 - \sum_a p_{a\cdot}p_{\cdot a}},
        \qquad
        \lambda = \frac{P - \max_b p_{\cdot b}}{1 - \max_b p_{\cdot b}}, \qquad
        \text{sensitivity} = \frac{p_{11}}{p_{\cdot 1}}, \qquad
        \text{specificity} = \frac{p_{00}}{p_{\cdot 0}},

    Youden's index, sensitivity + specificity - 1, and the tetrachoric correlation.

    Parameters
    ----------
    tables : ndarray, shape (K, 2, 2)

    Returns
    -------
    dict of ndarray, shape (K,)
        ``kappa``, ``lambda``, ``youden``, ``tetrachoric``, ``sensitivity`` and
        ``specificity``; NaN where undefined (e.g. nobody masters the attribute).
    """
    p = tables / tables.sum(axis=(1, 2), keepdims=True)
    agreement = p[:, 0, 0] + p[:, 1, 1]
    estimated, reference = p.sum(axis=2), p.sum(axis=1)
    chance = (estimated * reference).sum(axis=1)
    largest = reference.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sensitivity = p[:, 1, 1] / reference[:, 1]
        specificity = p[:, 0, 0] / reference[:, 0]
        return {
            "kappa": np.where(chance < 1, (agreement - chance) / (1 - chance), np.nan),
            "lambda": np.where(largest < 1, (agreement - largest) / (1 - largest), np.nan),
            "youden": sensitivity + specificity - 1,
            "tetrachoric": _tetrachoric(tables),
            "sensitivity": sensitivity,
            "specificity": specificity,
        }


def attribute_reliability(
    posterior: np.ndarray,
    estimated: np.ndarray,
    class_probs: np.ndarray,
    patterns: np.ndarray,
) -> dict[str, np.ndarray]:
    """Columns of :meth:`FitResult.reliability`, each of shape (K,).

    Parameters
    ----------
    posterior : ndarray, shape (N, L)
    estimated : ndarray, shape (N, K)
        Status 0/1 each person is classified into.
    class_probs : ndarray, shape (L,)
    patterns : ndarray, shape (L, K)
    """
    accuracy, consistency = attribute_agreement_tables(posterior, estimated, class_probs, patterns)
    with_truth = agreement_measures(accuracy)
    with_replication = agreement_measures(consistency)
    return {
        "retest_reliability": _tetrachoric(retest_tables(posterior @ patterns)),
        "accuracy": np.trace(accuracy, axis1=1, axis2=2),
        "accuracy_kappa": with_truth["kappa"],
        "accuracy_lambda": with_truth["lambda"],
        "accuracy_youden": with_truth["youden"],
        "accuracy_tetrachoric": with_truth["tetrachoric"],
        "sensitivity": with_truth["sensitivity"],
        "specificity": with_truth["specificity"],
        "consistency": np.trace(consistency, axis1=1, axis2=2),
        "consistency_kappa": with_replication["kappa"],
        "consistency_lambda": with_replication["lambda"],
        "consistency_tetrachoric": with_replication["tetrachoric"],
    }
