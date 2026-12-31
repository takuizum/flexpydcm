r"""Classification accuracy and consistency (Shell layer).

Estimated from the posterior class probabilities of the persons, without simulation
(Cui, Gierl & Chang, 2012; Wang, Song, Chen, Meng & Ding, 2015).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["ClassificationAccuracy", "attribute_agreement_tables", "classification_statistics"]


@dataclass(frozen=True, eq=False, repr=False)
class ClassificationAccuracy:
    """Classification accuracy and consistency of a fitted model.

    Returned by :meth:`FitResult.classification_accuracy` (and the same method of
    :class:`VBFitResult`).
    """

    patterns: pd.DataFrame
    """Whole attribute patterns: one row with ``accuracy`` and ``consistency``."""
    attributes: pd.DataFrame
    """Each attribute: columns ``attribute``, ``accuracy`` and ``consistency``."""
    classes: pd.DataFrame
    """Each latent class: ``pattern``, ``proportion`` and ``accuracy``, the probability that a
    person of the class is classified into it (NaN for a class no person belongs to)."""
    confusion: pd.DataFrame
    r"""Estimated :math:`P(\hat c = c' \mid c)`: rows are the true patterns :math:`c`, columns
    the patterns :math:`c'` persons are classified into."""

    def __repr__(self) -> str:
        """Return the pattern- and attribute-level table."""
        rows = pd.concat(
            [
                self.patterns.assign(attribute="(pattern)"),
                self.attributes,
            ],
            ignore_index=True,
        )[["attribute", "accuracy", "consistency"]]
        return "Classification accuracy and consistency\n" + rows.to_string(index=False)


def _consistency(class_probs: np.ndarray, posterior: np.ndarray, assigned: np.ndarray) -> float:
    r""":math:`\sum_c \pi_c \sum_{c'} \hat P(\hat c = c' \mid c)^2` (Cui, Gierl & Chang, 2012).

    ``assigned`` is the one-hot classification of each person, shape (N, number of outcomes).
    """
    joint = posterior.T @ assigned
    total = joint.sum(axis=1)
    occupied = total > 0
    conditional = joint[occupied] / total[occupied, None]
    return float(class_probs[occupied] @ (conditional**2).sum(axis=1))


def attribute_agreement_tables(
    posterior: np.ndarray,
    estimated: np.ndarray,
    class_probs: np.ndarray,
    patterns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Joint probabilities of the estimated status of every attribute and what it is compared to.

    With the posterior class probabilities :math:`r_{ic}` and the estimated status
    :math:`\hat\alpha_{ik}`, the table of the estimated and the true status and the table of the
    status estimated from two independent administrations are

    .. math::

        A_{k,ab} = \frac1N \sum_i 1[\hat\alpha_{ik} = a] \sum_{c: \alpha_{ck} = b} r_{ic},
        \qquad
        C_{k,ab} = \sum_c \pi_c \hat P(\hat\alpha_k = a \mid c) \hat P(\hat\alpha_k = b \mid c),
        \qquad
        \hat P(\hat\alpha_k = a \mid c) = \frac{\sum_i r_{ic}\,1[\hat\alpha_{ik} = a]}
                                              {\sum_i r_{ic}}.

    Their diagonals sum to the accuracy and the consistency of the attribute (Wang et al.,
    2015; Johnson & Sinharay, 2018).

    Parameters
    ----------
    posterior : ndarray, shape (N, L)
    estimated : ndarray, shape (N, K)
        Status 0/1 each person is classified into.
    class_probs : ndarray, shape (L,)
    patterns : ndarray, shape (L, K)

    Returns
    -------
    accuracy, consistency : ndarray, shape (K, 2, 2)
        Rows are the estimated status, columns the true status or the second administration's.
    """
    mastery = posterior @ patterns
    assigned = np.stack([1 - estimated, estimated])  # (2, N, K)
    accuracy = np.einsum("aik,bik->kab", assigned, np.stack([1 - mastery, mastery]))
    total = posterior.sum(axis=0)
    occupied = total > 0
    joint = np.einsum("ic,aik->kac", posterior[:, occupied], assigned, optimize=True)
    conditional = joint / total[occupied]
    consistency = np.einsum(
        "c,kac,kbc->kab", class_probs[occupied], conditional, conditional, optimize=True
    )
    return accuracy / len(posterior), consistency


def classification_statistics(
    posterior: np.ndarray,
    classified: np.ndarray,
    class_probs: np.ndarray,
    patterns: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Accuracy and consistency of a classification, for patterns and attributes.

    With posterior class probabilities :math:`r_{ic}` and classified classes
    :math:`\hat c_i`:

    .. math::

        \hat P(\hat c = c' \mid c) = \frac{\sum_i r_{ic}\,1[\hat c_i = c']}{\sum_i r_{ic}},
        \qquad
        \tau = \frac1N \sum_i r_{i \hat c_i}, \qquad
        \gamma = \sum_c \pi_c \sum_{c'} \hat P(\hat c = c' \mid c)^2

    (Cui, Gierl & Chang, 2012; Wang et al., 2015). For attribute :math:`k` the classification
    is :math:`\hat\alpha_{ik}`, the accuracy :math:`\tau_k = \frac1N \sum_i \sum_{c:
    \alpha_{ck} = \hat\alpha_{ik}} r_{ic}` and the consistency
    :math:`\gamma_k = \sum_c \pi_c \sum_{a \in \{0, 1\}} \hat P(\hat\alpha_k = a \mid c)^2`.

    Parameters
    ----------
    posterior : ndarray, shape (N, L)
    classified : ndarray of int, shape (N,)
        Class each person is classified into.
    class_probs : ndarray, shape (L,)
    patterns : ndarray, shape (L, K)

    Returns
    -------
    accuracy, consistency : float
        Of whole patterns.
    attribute_accuracy, attribute_consistency : ndarray, shape (K,)
    class_accuracy : ndarray, shape (L,)
    confusion : ndarray, shape (L, L)
    """
    n_persons, n_classes = posterior.shape
    assigned = np.eye(n_classes)[classified]
    accuracy = float(posterior[np.arange(n_persons), classified].mean())
    consistency = _consistency(class_probs, posterior, assigned)
    joint = posterior.T @ assigned
    total = joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        confusion = np.where(total > 0, joint / total, np.nan)

    accuracy_tables, consistency_tables = attribute_agreement_tables(
        posterior, patterns[classified], class_probs, patterns
    )
    attribute_accuracy = np.trace(accuracy_tables, axis1=1, axis2=2)
    attribute_consistency = np.trace(consistency_tables, axis1=1, axis2=2)
    return (
        accuracy,
        consistency,
        attribute_accuracy,
        attribute_consistency,
        np.diag(confusion).copy(),
        confusion,
    )
