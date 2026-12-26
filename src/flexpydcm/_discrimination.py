r"""Discrimination indices of the items and the test (Shell layer).

The G-DINA discrimination index (GDI; de la Torre & Chiu, 2016) is the variance of the success
probabilities over the classes, the quantity that the PVAF of :mod:`flexpydcm._qmatrix` divides.
The cognitive diagnostic index (CDI; Henson & Douglas, 2005) and its attribute-level version
(Henson, Roussos, Douglas & He, 2008) average the Kullback-Leibler information between classes.
The formulas of the CDI were checked against the source of R CDM's ``cdi.kli()``, not against
the text of the two articles.
"""

from __future__ import annotations

import numpy as np

from flexpydcm._qmatrix import between_group_variance

__all__ = [
    "attribute_kl_discrimination",
    "gdina_discrimination",
    "kl_discrimination",
    "probability_difference",
]

KL_SHRINKAGE = 1e-7
r""":math:`\epsilon` of :math:`(P + \epsilon)/(1 + 2\epsilon)`, which keeps the Kullback-Leibler
information finite when a success probability is 0 or 1 (the value R CDM uses)."""


def gdina_discrimination(item_class_probs: np.ndarray, class_probs: np.ndarray) -> np.ndarray:
    r"""G-DINA discrimination index of every item (de la Torre & Chiu, 2016).

    .. math::

        \varsigma^2_j = \sum_c \pi_c \bigl(P_j(\alpha_c) - \bar P_j\bigr)^2, \qquad
        \bar P_j = \sum_c \pi_c P_j(\alpha_c)

    Parameters
    ----------
    item_class_probs : ndarray, shape (J, L)
    class_probs : ndarray, shape (L,)

    Returns
    -------
    ndarray, shape (J,)
    """
    return between_group_variance(item_class_probs, class_probs, np.eye(len(class_probs)))


def probability_difference(item_class_probs: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    r""":math:`P_j(\mathbf 1) - P_j(\mathbf 0)`; :math:`1 - s_j - g_j` for DINA and DINO items.

    Parameters
    ----------
    item_class_probs : ndarray, shape (J, L)
    patterns : ndarray, shape (L, K)

    Returns
    -------
    ndarray, shape (J,)
    """
    size = patterns.sum(axis=1)
    difference: np.ndarray = item_class_probs[:, size.argmax()] - item_class_probs[:, size.argmin()]
    return difference


def _shrink(probs: np.ndarray) -> np.ndarray:
    return (probs + KL_SHRINKAGE) / (1 + 2 * KL_SHRINKAGE)


def kl_discrimination(item_class_probs: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    r"""Cognitive diagnostic index of every item (Henson & Douglas, 2005).

    With the Kullback-Leibler information between the classes :math:`u` and :math:`v`

    .. math::

        D_{juv} = P_{ju}\log\frac{P_{ju}}{P_{jv}}
            + (1 - P_{ju})\log\frac{1 - P_{ju}}{1 - P_{jv}},

    the index is its mean over all ordered pairs, weighted by the inverse of the Hamming
    distance :math:`h_{uv} = \sum_k |\alpha_{uk} - \alpha_{vk}|`:

    .. math::

        \mathrm{CDI}_j = \frac{\sum_{u \ne v} h_{uv}^{-1} D_{juv}}{\sum_{u \ne v} h_{uv}^{-1}}

    The double sum is computed as :math:`\sum_u w_{u\cdot} (P_u \log P_u + Q_u \log Q_u) -
    \sum_{uv} w_{uv} (P_u \log P_v + Q_u \log Q_v)`, with :math:`w = h^{-1}`, :math:`Q = 1 - P`.

    Parameters
    ----------
    item_class_probs : ndarray, shape (J, L)
        Only the classes the model permits.
    patterns : ndarray, shape (L, K)

    Returns
    -------
    ndarray, shape (J,)
    """
    p = _shrink(item_class_probs)
    x = patterns.astype(float)
    size = x.sum(axis=1)
    distance = size[:, None] + size - 2 * x @ x.T
    weights = np.divide(1.0, distance, out=np.zeros_like(distance), where=distance > 0)
    total = np.zeros(len(p))
    for q in (p, 1 - p):
        total += (q * np.log(q)) @ weights.sum(axis=1)
        total -= ((q @ weights) * np.log(q)).sum(axis=1)
    cdi: np.ndarray = total / weights.sum()
    return cdi


def attribute_kl_discrimination(item_class_probs: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    r"""Attribute-level discrimination of every item (Henson et al., 2008, index A).

    The unweighted mean of :math:`D_{juv}` (:func:`kl_discrimination`) over the ordered pairs of
    classes that differ in attribute :math:`k` only, i.e. of masters against non-masters and of
    non-masters against masters, the other attributes held fixed:

    .. math::

        d_{jk} = \frac{1}{|\Omega_k|} \sum_{(u, v) \in \Omega_k} D_{juv}, \qquad
        \Omega_k = \{(u, v): \alpha_{uk} \ne \alpha_{vk},\ \alpha_{ul} = \alpha_{vl}\ \forall
        l \ne k\}

    Parameters
    ----------
    item_class_probs : ndarray, shape (J, L)
        Only the classes the model permits.
    patterns : ndarray, shape (L, K)

    Returns
    -------
    ndarray, shape (J, K)
        Zero for an attribute the item does not require; NaN when no two permitted classes
        differ in the attribute only.
    """
    p = _shrink(item_class_probs)
    position = {tuple(row): c for c, row in enumerate(patterns.astype(int).tolist())}
    values = np.full((len(p), patterns.shape[1]), np.nan)
    for k in range(patterns.shape[1]):
        pairs = [
            (c, position[masters])
            for row, c in position.items()
            if row[k] == 0 and (masters := (*row[:k], 1, *row[k + 1 :])) in position
        ]
        if pairs:
            low, high = p[:, [c for c, _ in pairs]], p[:, [c for _, c in pairs]]
            # D_uv + D_vu = (P_u - P_v)(logit P_u - logit P_v)
            both = (high - low) * (np.log(high / low) - np.log((1 - high) / (1 - low)))
            values[:, k] = both.mean(axis=1) / 2
    return values
