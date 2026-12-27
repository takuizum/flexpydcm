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


def percentile_rank(probabilities: np.ndarray) -> np.ndarray:
    r"""Return the percentile rank (as a proportion) of the scores 0, 1, ....

    :math:`P(x) = F(x - 1) + f(x) / 2`, with the probability of every score spread evenly over
    :math:`[x - \tfrac12, x + \tfrac12)` (Kolen & Brennan, 2014, ch. 2).
    """
    return np.asarray(np.cumsum(probabilities) - probabilities / 2)


def _inverse_percentile_rank(p: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Return the mean of the smallest and the largest score with the percentile ranks ``p``."""
    n = len(probabilities)
    cumulative = np.cumsum(probabilities)
    below = np.concatenate([[0.0], cumulative[:-1]])
    ends = []
    for side in ("left", "right"):
        # left: the first y with G(y) >= p; right: the first y with G(y) > p.
        y = np.searchsorted(cumulative, p, side=side)
        inside = np.minimum(y, n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = (p - below[inside]) / probabilities[inside]
        share = np.where(probabilities[inside] > 0, share, 0.0)
        ends.append(np.where(y >= n, n - 0.5, inside - 0.5 + np.clip(share, 0.0, 1.0)))
    return np.asarray((ends[0] + ends[1]) / 2)


def equipercentile(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    r"""Return the equipercentile equivalents on the old form of the scores of the new form.

    .. math::

        e_Y(x) = Q^{-1}\bigl(P(x)\bigr), \qquad
        Q^{-1}(p) = \frac{p - G(y - 1)}{g(y)} + y - \tfrac12,
        \quad y = \min\{y : G(y) \ge p\},

    with the percentile ranks :math:`P` and :math:`Q` of the two forms (:func:`percentile_rank`).
    Where scores without probability make :math:`Q^{-1}(p)` an interval, its midpoint is used
    (Kolen & Brennan, 2014, ch. 2).

    Scores above the median are equated from the top (both forms reversed). The uniform spread is
    symmetric, so the result is the same, but small upper tail probabilities are not lost in the
    rounding of :math:`1 - F(x)`: in one latent class they can be far below ``1e-16``.

    Parameters
    ----------
    new, old : ndarray of shape (n_scores,)
        Probabilities of the scores 0, 1, ... of the two forms.

    Returns
    -------
    ndarray of the shape of ``new``

    References
    ----------
    Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
    Springer.
    """
    f, g = new / new.sum(), old / old.sum()
    from_bottom = _inverse_percentile_rank(percentile_rank(f), g)
    from_top = _inverse_percentile_rank(percentile_rank(f[::-1]), g[::-1])[::-1]
    return np.where(percentile_rank(f) <= 0.5, from_bottom, len(g) - 1 - from_top)
