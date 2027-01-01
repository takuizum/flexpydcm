r"""Wald tests of reduced item models against the saturated G-DINA model (Shell layer).

An item :math:`j` fitted with the saturated G-DINA model has one success probability
:math:`p_{jg}` per reduced pattern :math:`g = 1, \dots, 2^{K^*_j}` of its required attributes.
A reduced model with link :math:`h` and design matrix :math:`D` (over the reduced patterns)
holds exactly when :math:`h(p_j)` lies in the column space of :math:`D`, that is when

.. math::

    R\,h(p_j) = 0

for a matrix :math:`R` whose rows span the orthogonal complement of the columns of :math:`D`
(de la Torre, 2011; de la Torre & Lee, 2013; Ma, Iaconangelo & de la Torre, 2016). The Wald
statistic does not depend on which such :math:`R` is used.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from flexpydcm import _core
from flexpydcm._design import LINK_IDS, Design, attribute_patterns, structure_columns
from flexpydcm.items import ItemModel

__all__ = [
    "is_special_case",
    "item_wald_tests",
    "orthogonal_complement",
    "restriction_matrix",
    "usable_covariance",
    "wald_statistic",
]


def restriction_matrix(
    structure: str, n_required: int, occurs: np.ndarray | None = None
) -> np.ndarray:
    r"""Return a restriction matrix of an item structure over the reduced patterns.

    Parameters
    ----------
    structure : {"conjunctive", "disjunctive", "additive", "saturated"}
    n_required : int
        Number of required attributes :math:`K^*`.
    occurs : ndarray of bool, shape (2**K*,), optional
        The reduced patterns that permitted classes have (default: all). Under an attribute
        hierarchy the others are left out: no person has them.

    Returns
    -------
    ndarray, shape (n_occurring - rank D, n_occurring)
        Orthonormal rows :math:`R` with :math:`R D = 0`, where :math:`D` is the design matrix of
        the structure over the (occurring) reduced patterns in binary counting order: without a
        hierarchy ``rank(D)`` is 2 for DINA and DINO (:math:`2^{K^*} - 2` restrictions) and
        :math:`K^* + 1` for the additive models (:math:`2^{K^*} - K^* - 1` restrictions).
    """
    design = structure_columns(attribute_patterns(n_required), structure)
    return orthogonal_complement(design if occurs is None else design[occurs])


def orthogonal_complement(design: np.ndarray) -> np.ndarray:
    """Orthonormal rows ``R`` that span the vectors orthogonal to the columns of ``design``."""
    u, singular, _ = np.linalg.svd(design, full_matrices=True)
    rank = int((singular > singular.max() * 1e-10).sum())
    restriction: np.ndarray = u[:, rank:].T
    return restriction


def is_special_case(reduced: np.ndarray, design: np.ndarray) -> bool:
    r"""Whether an item design is a proper special case of a saturated one.

    Both have one row per attribute pattern. The saturated design has a free success
    probability for every distinct row, so that a reduced model is a special case, whatever its
    link, when its columns lie in the column space of ``design``; it is a proper one when its
    rank is lower.
    """
    rank = np.linalg.matrix_rank
    n_params = int(rank(design))
    return int(rank(np.hstack([design, reduced]))) == n_params and int(rank(reduced)) < n_params


def usable_covariance(vcov: np.ndarray, *, tol: float = 1e-8) -> bool:
    r"""Whether a covariance matrix is finite and positive semidefinite, with positive variances.

    An inverse information matrix that is not positive semidefinite (an estimate at the
    boundary, a likelihood that is not locally concave) can make the Wald quadratic form
    negative. The smallest eigenvalue must not be below :math:`-\text{tol}` times the largest
    absolute eigenvalue. A variance of 0 means that the parameter is not identified
    (:func:`flexpydcm._se.covariance`).
    """
    if vcov.size == 0:
        return True
    if not np.isfinite(vcov).all() or not (np.diag(vcov) > 0).all():
        return False
    eigenvalues = np.linalg.eigvalsh(0.5 * (vcov + vcov.T))
    scale = max(float(np.abs(eigenvalues).max()), np.finfo(float).tiny)
    return bool(eigenvalues.min() >= -tol * scale)


def wald_statistic(estimate: np.ndarray, vcov: np.ndarray, R: np.ndarray) -> tuple[float, int]:
    r"""Wald statistic of the linear hypothesis :math:`R\theta = 0`.

    .. math::

        W = (R\hat\theta)^\top \bigl(R\hat V R^\top\bigr)^{+} (R\hat\theta),
        \qquad df = \operatorname{rank}(R\hat V R^\top)

    with the Moore-Penrose inverse (Wald, 1943).

    Returns
    -------
    x2 : float
    df : int
    """
    contrast = R @ estimate
    middle = R @ vcov @ R.T
    middle = 0.5 * (middle + middle.T)
    statistic = float(contrast @ np.linalg.pinv(middle, hermitian=True) @ contrast)
    return statistic, int(np.linalg.matrix_rank(middle, hermitian=True))


def item_wald_tests(
    design: Design,
    item: int,
    delta: np.ndarray,
    vcov: np.ndarray,
    models: list[ItemModel],
    *,
    n_groups: int = 1,
    reduced_designs: Sequence[np.ndarray] | None = None,
) -> list[tuple[float, int, float]]:
    r"""Wald tests of reduced models for one saturated item.

    The success probabilities of the reduced patterns (under an attribute hierarchy, those
    that permitted classes have) are
    :math:`p_j = g^{-1}(M_j\delta_j)` with the item's own link :math:`g`; for a reduced model
    with link :math:`h` the transformed probabilities :math:`h(p_j)` have the delta-method
    covariance :math:`J \hat V_{\delta_j} J^\top`, :math:`J = \partial h(p_j) / \partial
    \delta_j`, computed by automatic differentiation.

    For an item freed across groups, :math:`\delta_j = (\delta^{(1)}_j, \dots,
    \delta^{(G)}_j)` stacks the parameters of the groups and the hypothesis is that the reduced
    model holds in every group, :math:`(I_G \otimes R)\,h(p_j) = 0`, with :math:`G` times the
    degrees of freedom.

    Parameters
    ----------
    design : Design
        Compiled design; the item must have the saturated structure.
    item : int
        Item index (design row); for an item freed across groups, that of any group.
    delta : ndarray, shape (n_groups * n_params_j,)
        Free parameters of the item, group by group.
    vcov : ndarray, shape (n_groups * n_params_j, n_groups * n_params_j)
        Their covariance.
    models : list of ItemModel
        Reduced models to test.
    n_groups : int
        Number of groups whose parameters are stacked in ``delta``.
    reduced_designs : sequence of ndarray, shape (L, P), optional
        Design matrix of every reduced model over the latent classes (default: the structures
        of the models over the indicators of the required attributes).

    Returns
    -------
    list of (x2, df, p)
    """
    n_params = len(delta) // n_groups
    n_required = int(design.n_required[item])
    _, classes = design.reduced_patterns(item)
    occurs = np.isin(np.arange(len(classes)), design.reduced[item][design.class_mask])
    classes = classes[occurs]
    M = jnp.asarray(design.M[item][classes][:, :n_params])
    own_link = jnp.asarray(design.link_id[item])
    results = []
    for m, model in enumerate(models):
        link = jnp.asarray(LINK_IDS[model.link])

        def transformed(values: jax.Array, link: jax.Array = link) -> jax.Array:
            probabilities = _core._inverse_link(values.reshape(n_groups, -1) @ M.T, own_link)
            return _core._link(probabilities, link).ravel()

        point = jnp.asarray(delta)
        estimate = np.asarray(transformed(point))
        jacobian = np.asarray(jax.jacfwd(transformed)(point))
        if reduced_designs is None:
            restriction = restriction_matrix(model.structure, n_required, occurs)
        else:
            restriction = orthogonal_complement(reduced_designs[m][classes])
        R = np.kron(np.eye(n_groups), restriction)
        x2, df = wald_statistic(estimate, jacobian @ vcov @ jacobian.T, R)
        results.append((x2, df, float(stats.chi2.sf(x2, df)) if df > 0 else np.nan))
    return results
