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

With :math:`F` the set of items free across groups, item :math:`j` is tested by comparing the
models with :math:`F \cup \{j\}` and :math:`F \setminus \{j\}` free (:class:`DIFTests`):
:meth:`FitResult.dif` uses one :math:`F`, :func:`flexpydcm.dif_screen` changes it between rounds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import stats

from flexpydcm._wald import usable_covariance, wald_statistic
from flexpydcm.errors import SpecificationError

if TYPE_CHECKING:
    from flexpydcm._se import SEMethod
    from flexpydcm.model import Model
    from flexpydcm.result import FitResult

__all__ = [
    "DIFTests",
    "check_dif_model",
    "difference_summary",
    "expected_item_scores",
    "group_contrast",
    "group_wald_test",
    "invalid_wald_message",
    "select_items",
]


def check_dif_model(spec: Model, feature: str) -> None:
    """Raise unless ``feature`` can test the items of ``spec`` for DIF."""
    if spec.is_mc:
        raise SpecificationError(f"{feature} is not available for {spec.polytomous_kind} yet.")
    if spec.has_polytomous_attributes:
        raise SpecificationError(f"{feature} is not available for polytomous attributes yet.")
    if spec.constrained_items:
        raise SpecificationError(
            f"{feature} is not available for models with fixed or equal item parameters yet."
        )
    if not spec.group_names:
        raise SpecificationError(f"{feature} needs a multiple-group fit; use Model.with_groups().")


def select_items(spec: Model, items: Iterable[str], purpose: str) -> list[str]:
    """Return the named items without duplicates; all must be shared across groups.

    ``purpose`` completes "Items already freed across groups cannot ..." in the error.
    """
    if isinstance(items, str):
        raise SpecificationError(f"Item names must be given as a list, got the str {items!r}.")
    selected = list(dict.fromkeys(str(name) for name in items))
    unknown = [name for name in selected if name not in spec.item_names]
    if unknown:
        raise SpecificationError(f"Unknown items: {', '.join(unknown)}.")
    freed = [name for name in selected if name in spec.free_items]
    if freed:
        raise SpecificationError(
            f"Items already freed across groups cannot {purpose}: {', '.join(freed)}."
        )
    return selected


def invalid_wald_message(items: Iterable[str]) -> str:
    """Warning for the items whose Wald statistic is NaN."""
    return (
        f"The Wald statistic is not valid for {', '.join(items)}: a success probability is at "
        "the bound of the EM or the covariance of the item's parameters is not positive "
        "semidefinite; x2 and p are NaN. Use test='lr' for these items."
    )


@dataclass
class DIFTests:
    r"""DIF tests of single items, given which other items are free across groups.

    Parameters
    ----------
    spec : Model
        The multiple-group model. Items it frees across groups stay free.
    refit : callable
        ``refit(spec, se)`` fits a model to the data.
    test : {"wald", "lr"}
    se : {"hessian", "opg", "sandwich"} or None
        Covariance of the fits whose parameters a Wald test compares.
    fits : dict
        Fits by the set of free items and ``se``; every model is fitted once.
    """

    spec: Model
    refit: Callable[[Model, SEMethod | None], FitResult]
    test: Literal["wald", "lr"]
    se: SEMethod | None
    fits: dict[tuple[frozenset[str], SEMethod | None], FitResult] = field(default_factory=dict)

    def fit(self, free: frozenset[str], se: SEMethod | None) -> FitResult:
        """Fit the model with the items ``free`` freed across groups."""
        if (free, se) not in self.fits:
            self.fits[free, se] = self.refit(self.spec.free_across_groups(items=free), se)
        return self.fits[free, se]

    def run(self, item: str, free: frozenset[str]) -> dict[str, Any]:
        r"""Test ``item``, every other item free or shared as in ``free``.

        ``test="wald"``: :func:`group_wald_test` in the model with :math:`F \cup \{j\}` free.
        ``test="lr"``: :math:`X^2 = 2(\ell_{F \cup \{j\}} - \ell_{F \setminus \{j\}})` with
        :math:`df` the difference in the numbers of parameters.
        """
        if self.test == "wald":
            freed = self.fit(free | {item}, self.se)
            x2, df, p = group_wald_test(freed, item)
            converged = freed.converged
        else:
            freed, shared = self.fit(free | {item}, None), self.fit(free - {item}, None)
            x2 = 2 * (freed.loglik - shared.loglik)
            df = freed.n_params - shared.n_params
            p = float(stats.chi2.sf(x2, df))
            converged = freed.converged and shared.converged
        return {"item": item, "converged": converged, "x2": x2, "df": df, "p": p}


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


def expected_item_scores(result: FitResult) -> np.ndarray:
    r"""Return the expected score of every item in every group and latent class.

    :math:`E^{(g)}_{jc} = \sum_{h=1}^{H_j} P^{(g)}(X_j \ge h \mid c)
    = \sum_{h=1}^{H_j} \prod_{l=1}^{h} S^{(g)}_{jlc}` with the step probabilities
    :math:`S^{(g)}_{jlc}` of a sequential item (Ma & de la Torre, 2016); for a binary item the
    success probability :math:`P^{(g)}_{jc}`.

    Returns
    -------
    ndarray, shape (n_groups, n_items, n_classes)
        Items in the order of ``result.spec.response_items``.
    """
    design = result._design
    n_items = len(result.spec.response_items)
    scores = np.empty((len(result.groups), n_items, result.item_class_probs.shape[1]))
    for g in range(len(result.groups)):
        in_group = (design.item_group == g) | (design.item_group < 0)
        for j in range(n_items):
            rows = np.flatnonzero((design.item_source == j) & in_group)
            steps = result.item_class_probs[rows[np.argsort(design.item_step[rows])]]
            scores[g, j] = np.cumprod(steps, axis=0).sum(axis=0)
    return scores


def difference_summary(difference: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    r"""Summarize the differences of the expected scores over the latent classes.

    For :math:`D_c` and weights :math:`w_c` that sum to one: :math:`\sum_c w_c D_c`,
    :math:`\sum_c w_c |D_c|`, and the :math:`D_c` with the largest :math:`|D_c|` among the
    classes with :math:`w_c > 0`, with its sign.
    """
    present = difference[weights > 0]
    return {
        "signed_difference": float(weights @ difference),
        "unsigned_difference": float(weights @ np.abs(difference)),
        "maximum_difference": float(present[np.abs(present).argmax()]),
    }
