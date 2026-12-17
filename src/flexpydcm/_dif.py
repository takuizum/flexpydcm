r"""Differential item functioning across groups (Shell layer).

An item shows DIF when its parameters differ between groups of persons with the same
attribute pattern. Each tested item is freed across groups (:meth:`Model.free_across_groups`)
with the other items shared as anchors, and its group-specific parameters
:math:`\beta_j = (\delta^{(1)}_j, \dots, \delta^{(G)}_j)` are compared:

.. math::

    W_j = (R\hat\beta_j)^\top \bigl(R\hat\Sigma_{\beta_j}R^\top\bigr)^{+} (R\hat\beta_j),
    \qquad R = \bigl[-\mathbf 1_{G-1} \otimes I_{p_j},\; I_{G-1} \otimes I_{p_j}\bigr]

with :math:`df = p_j(G - 1)` (Hou, de la Torre & Nandakumar, 2014), or by the likelihood ratio
against the fit with all items shared (Thissen, Steinberg & Wainer, 1993; Ma, Terzi & de la
Torre, 2021).

An item of a sequential model (Ma & de la Torre, 2016) is freed with all its steps, and
:math:`\delta^{(g)}_j` stacks the parameters of its steps, so that :math:`p_j` is their total
number.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from flexpydcm._wald import usable_covariance, wald_statistic

if TYPE_CHECKING:
    from flexpydcm.result import FitResult

__all__ = ["group_contrast", "group_wald_test"]


def group_contrast(n_params: int, n_groups: int) -> np.ndarray:
    """Contrasts of every group against the first, shape (p (G - 1), p G)."""
    identity = np.eye(n_params)
    return np.hstack(
        [
            np.kron(-np.ones((n_groups - 1, 1)), identity),
            np.kron(np.eye(n_groups - 1), identity),
        ]
    )


def group_wald_test(
    result: FitResult, item: str, *, block_diagonal: bool = False, step: int | None = None
) -> tuple[float, int, float]:
    r"""Wald test that an item freed across groups has the same parameters in every group.

    Parameters
    ----------
    result : FitResult
        Multiple-group fit in which ``item`` is freed across groups, with :attr:`vcov`.
    item : str
        Item name.
    block_diagonal : bool
        Ignore the covariances between the groups' parameters, as R GDINA's ``dif()``.
    step : int, optional
        Test the parameters of this step of an item of a sequential model only, as R GDINA's
        ``dif(sequential = TRUE)``, which tests every step by itself (default: all steps
        together).

    Returns
    -------
    x2, df, p
        ``x2`` and ``p`` are NaN when the statistic is not valid: the covariance of the
        parameters is not finite and positive semidefinite, or a success probability of the
        item is at the bound of the EM (``probability_bound``).
    """
    assert result.vcov is not None
    free = result.free_parameters
    blocks = []
    for group in result.groups:
        rows = (free["block"] == "item") & (free["item"] == item) & (free["group"] == group)
        if step is not None:
            rows &= free["step"] == step
        blocks.append(np.flatnonzero(rows.to_numpy()))
    positions = np.concatenate(blocks)
    estimate = free["estimate"].to_numpy()[positions]
    vcov = result.vcov[np.ix_(positions, positions)]
    if block_diagonal:
        n_params = len(blocks[0])
        same_group = np.kron(np.eye(len(blocks)), np.ones((n_params, n_params)))
        vcov = vcov * same_group
    R = group_contrast(len(blocks[0]), len(blocks))
    if not usable_covariance(vcov) or _at_bound(result, item, step):
        return np.nan, len(R), np.nan
    x2, df = wald_statistic(estimate, vcov, R)
    return x2, df, float(stats.chi2.sf(x2, df)) if df > 0 else np.nan


def _at_bound(result: FitResult, item: str, step: int | None) -> bool:
    """Whether a success probability of the item is at the bound of the EM."""
    table = result.item_probabilities
    rows = table["item"] == item
    if step is not None:
        rows &= table["step"] == step
    probabilities = table.loc[rows, "probability"].to_numpy(dtype=float)
    bound = result._method.probability_bound
    margin = 1e-6 * bound
    return bool(((probabilities <= bound + margin) | (probabilities >= 1 - bound - margin)).any())
