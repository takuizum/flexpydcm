"""Kernels of the total score: pure functions of NumPy arrays."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def lord_wingersky(category_probs: Sequence[np.ndarray]) -> np.ndarray:
    r"""Return the distribution of the total score in every latent class.

    The recursion of Lord and Wingersky (1984) over the items, which are independent given the
    class :math:`c`:

    .. math::

        f_j(s \mid c) = \sum_{h=0}^{H_j} f_{j-1}(s - h \mid c)\, P(X_j = h \mid c),
        \qquad f_0(0 \mid c) = 1.

    All terms are non-negative, so small probabilities keep their relative accuracy.

    Parameters
    ----------
    category_probs : sequence of ndarray of shape (H_j + 1, n_classes)
        Probabilities of the scores 0, ..., H_j of every item.

    Returns
    -------
    ndarray of shape (sum of H_j + 1, n_classes)

    References
    ----------
    Lord, F. M., & Wingersky, M. S. (1984). Comparison of IRT true-score and equipercentile
    observed-score "equatings". *Applied Psychological Measurement*, 8(4), 453-461.
    """
    distribution = np.ones((1, category_probs[0].shape[1]))
    for probs in category_probs:
        n_scores, top = len(distribution), len(probs) - 1
        updated = np.zeros((n_scores + top, probs.shape[1]))
        for h, p in enumerate(probs):
            updated[h : h + n_scores] += distribution * p
        distribution = updated
    return distribution
