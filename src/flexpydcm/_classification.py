r"""Classification accuracy and consistency (Shell layer).

Estimated from the posterior class probabilities of the persons, without simulation
(Cui, Gierl & Chang, 2012; Wang, Song, Chen, Meng & Ding, 2015).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["ClassificationAccuracy", "classification_statistics"]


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

    estimated = patterns[classified]
    mastery = posterior @ patterns
    attribute_accuracy = (estimated * mastery + (1 - estimated) * (1 - mastery)).mean(axis=0)
    attribute_consistency = np.array(
        [
            _consistency(
                class_probs, posterior, np.column_stack([1 - estimated[:, k], estimated[:, k]])
            )
            for k in range(patterns.shape[1])
        ]
    )
    return (
        accuracy,
        consistency,
        attribute_accuracy,
        attribute_consistency,
        np.diag(confusion).copy(),
        confusion,
    )
