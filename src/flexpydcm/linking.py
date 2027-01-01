r"""Forms linked by common items (Shell layer).

With a correct model and an unrestricted distribution of the attributes the item parameters do not
depend on the population (de la Torre & Lee, 2010), and the Q-matrix gives the attributes the same
meaning in every form. So forms with common items need no transformation of a scale:

- together: a multiple-group model (:meth:`Model.with_groups`) with one group per form, whose
  responses to the items of the other forms are missing;
- one after the other: :func:`fix_common_items` fixes the common items at the values of an earlier
  fit, and the new items and the distribution of the attributes are estimated.

:func:`screen_common_items` looks for common items whose parameters have changed (item parameter
drift). :func:`propagate_bank_uncertainty` adds the sampling error of the fixed values to the
standard errors of the new fit.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm import _core
from flexpydcm._data import person_index, prepare_groups, prepare_responses
from flexpydcm._hypothesis import items_at_bound
from flexpydcm._padjust import PAdjust, adjust_p, check_p_adjust
from flexpydcm._polars import frame_to_pandas
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem, is_complete
from flexpydcm._wald import usable_covariance, wald_statistic
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.fit import fit, with_covariance
from flexpydcm.items import ItemModel
from flexpydcm.lagrange import (
    _fixed_at_bound,
    _inverse,
    _item_pseudo_counts,
    release_constraints,
    score_and_information,
)
from flexpydcm.latent import Saturated
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior
from flexpydcm.result import FitResult

__all__ = [
    "CommonItemScreeningResult",
    "LinkedFitResult",
    "ScreeningStatistic",
    "fix_common_items",
    "propagate_bank_uncertainty",
    "screen_common_items",
]

ScreeningStatistic = Literal["wald", "rmsd"]


@dataclass(frozen=True, eq=False, repr=False)
class CommonItemScreeningResult:
    """Result of :func:`screen_common_items`."""

    table: pd.DataFrame
    """One row per common item: ``item`` (name in the source), ``target_item``, ``x2``, ``df``,
    ``p``, ``adj_p``, ``rmsd``, ``maximum_difference`` (the difference of the expected item
    score, source minus target, that is largest in absolute value over the latent classes of the
    target) and ``flagged``."""
    parameters: pd.DataFrame
    """One row per parameter of the common items: ``item``, ``target_item``, ``step`` (sequential
    models only), ``param``, ``source``, ``target``, ``difference`` (source minus target) and
    ``se`` of the difference."""
    kept_items: list[str]
    """Common items that are not flagged (names in the source)."""
    flagged_items: list[str]
    """Flagged common items (names in the source)."""
    fit: FitResult | None
    """The source model estimated again with the kept items fixed at the target's values, or
    ``None`` without ``data``."""
    statistic: str
    """``"wald"`` or ``"rmsd"``."""

    def __repr__(self) -> str:
        """Return the flagged items and the table."""
        flagged = ", ".join(self.flagged_items) or "none"
        return (
            f"Common item screening ({self.statistic}): {len(self.table)} items\n"
            f"Flagged: {flagged}\n{self.table.to_string(index=False)}"
        )


@dataclass(frozen=True, eq=False, repr=False)
class LinkedFitResult:
    """Result of :func:`propagate_bank_uncertainty`, and the item bank for the next form."""

    fit: FitResult
    """The fit of the new form with the corrected ``vcov`` and standard errors. The estimates are
    unchanged. Methods that fit a model again start from the uncorrected covariance."""
    parameters: pd.DataFrame
    """One row per free parameter, as :attr:`FitResult.free_parameters`, with ``se_fixed`` (the
    values of the bank taken as known) and the corrected ``se``."""
    bank: pd.DataFrame
    """Item parameters of the new form and of the items that only the bank has: ``item``, ``param``,
    ``value`` and ``se``. An item of the new form replaces one of the bank with the same name."""
    bank_vcov: np.ndarray
    """Joint covariance matrix of the rows of ``bank``."""
    _models: dict[str, ItemModel]

    def __repr__(self) -> str:
        """Return the table of the free parameters."""
        return (
            f"Linked fit: {self.fit.n_persons} persons, {self.bank['item'].nunique()} items in the "
            f"bank\n{self.parameters.to_string(index=False)}"
        )


@dataclass(frozen=True, eq=False)
class _ItemEstimate:
    """The design rows of one item (one per step) in one group of a fit."""

    result: FitResult
    rows: np.ndarray

    @property
    def names(self) -> list[tuple[int, str]]:
        """Step and name of every parameter."""
        design = self.result._design
        return [(int(design.item_step[j]), name) for j in self.rows for name in self._params(j)]

    def _params(self, j: int) -> tuple[str, ...]:
        return self.result._design.param_names[j]

    @property
    def values(self) -> np.ndarray:
        return np.concatenate([self.result._delta[j, : len(self._params(j))] for j in self.rows])

    @property
    def covariance(self) -> np.ndarray:
        r"""Covariance of the parameters; fixed parameters have variance 0.

        With :math:`\delta = A\phi + b` it is :math:`A_j \hat V A_j^\top`.
        """
        design = self.result._design
        n_values = len(self.values)
        if self.result.vcov is None:
            return np.full((n_values, n_values), np.nan)
        columns = np.concatenate(
            [design.entry_column[j, : len(self._params(j))] for j in self.rows]
        )
        A = np.zeros((n_values, len(self.result.vcov)))
        free = np.flatnonzero(columns >= 0)
        A[free, columns[free]] = 1.0
        # Only the item's own entries: others can be NaN without affecting this item.
        used = np.unique(columns[free])
        return np.asarray(A[:, used] @ self.result.vcov[np.ix_(used, used)] @ A[:, used].T)

    @property
    def at_bound(self) -> bool:
        return bool(items_at_bound(self.result)[self.rows].any())

    def expected_scores(self, values: np.ndarray) -> np.ndarray:
        r"""Return the expected score in every class of this fit at other values of the parameters.

        :math:`E_c = \sum_h \prod_{l \le h} S_{lc}` with the step probabilities :math:`S_{lc}`, the
        success probability for a binary item.
        """
        design = self.result._design
        steps, start = [], 0
        for j in self.rows:
            stop = start + len(self._params(j))
            eta = design.M[j][:, : stop - start] @ values[start:stop]
            steps.append(
                np.asarray(_core._inverse_link(jnp.asarray(eta), jnp.asarray(design.link_id[j])))
            )
            start = stop
        return np.asarray(np.cumprod(np.clip(steps, 0.0, 1.0), axis=0).sum(axis=0))


def _group_index(result: FitResult, group: str | None, role: str) -> int:
    """Position of the group to use (-1 for a single population)."""
    if not result.groups:
        if group is not None:
            raise SpecificationError(f"{role}_group is given, but {role} has no groups.")
        return -1
    if group not in result.groups:
        raise SpecificationError(
            f"{role} has the groups {', '.join(result.groups)}; choose one with {role}_group."
        )
    return result.groups.index(group)


def _estimate(result: FitResult, item: str, group: int) -> _ItemEstimate:
    design = result._design
    named = np.array([name == item for name, _ in design.item_rows])
    rows = np.flatnonzero(named & ((design.item_group < 0) | (design.item_group == group)))
    return _ItemEstimate(result, rows[np.argsort(design.item_step[rows], kind="stable")])


def _common_items(
    items: Iterable[str] | Mapping[str, str] | None, source: Iterable[str], target: Iterable[str]
) -> dict[str, str]:
    """Map the names of the common items in the source to those in the target."""
    source, target = list(source), set(target)
    if isinstance(items, str):
        raise SpecificationError(f"Item names must be given as a list, got the str {items!r}.")
    if items is None:
        pairs = {name: name for name in source if name in target}
    elif isinstance(items, Mapping):
        pairs = {str(a): str(b) for a, b in items.items()}
    else:
        pairs = {str(name): str(name) for name in items}
    unknown = [name for name in pairs if name not in source]
    unknown += [name for name in pairs.values() if name not in target]
    if unknown:
        raise SpecificationError(f"Unknown common items: {', '.join(dict.fromkeys(unknown))}.")
    if len(set(pairs.values())) < len(pairs):
        raise SpecificationError("Two common items are matched with the same item.")
    if not pairs:
        raise SpecificationError("There are no common items.")
    return pairs


def _different_item(item: str) -> SpecificationError:
    return SpecificationError(
        f"The common item {item!r} has another item model or other parameters in the two forms; "
        "it must have the same model and require the same attributes, with the same names and in "
        "the same order."
    )


def fix_common_items(
    spec: Model,
    bank: FitResult | LinkedFitResult | pd.DataFrame,
    *,
    items: Iterable[str] | Mapping[str, str] | None = None,
) -> Model:
    r"""Fix the common items of a new form at the values of an item bank.

    Fitting the model that is returned estimates the new items and the distribution of the
    attributes in the new population on the terms of the bank (fixed parameter calibration; Kim,
    2006, for item response models). It is :meth:`Model.fix` for every parameter of the common
    items, after a check that these are the same items.

    The values are taken as known: the standard errors of the new fit do not contain the sampling
    error of the bank, which :func:`propagate_bank_uncertainty` adds. Look for items that have
    changed with :func:`screen_common_items` first, since a wrong fixed value biases the other
    estimates.

    Parameters
    ----------
    spec : Model
        The model of the new form, for binary items.
    bank : FitResult, LinkedFitResult or DataFrame
        An earlier fit, or its (possibly saved) table :meth:`FitResult.parameter_table` with the
        columns ``item``, ``param`` and ``value``. For a table only the names of the parameters
        can be compared, not the item models.
    items : iterable of str or mapping of str to str, optional
        Common items; a mapping gives the name in the bank of every item of ``spec``. Default: all
        items with the same name in both.

    Returns
    -------
    Model

    Raises
    ------
    SpecificationError
        If there are no common items, an item is unknown, or a common item has another model or
        other parameters.

    References
    ----------
    Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of
    Educational Measurement*, 43(4), 355-381.
    """
    if not isinstance(spec, Model):
        raise SpecificationError(f"fix_common_items() needs a Model, got {type(spec).__name__}.")
    if isinstance(bank, FitResult):
        if bank.spec.is_mc:
            raise SpecificationError(
                f"fix_common_items() is not available for {bank.spec.polytomous_kind}."
            )
        table = bank.parameter_table()
        models = dict(bank.spec.items)
    elif isinstance(bank, LinkedFitResult):
        table, models = bank.bank, bank._models
    else:
        table, models = frame_to_pandas(bank), {}
        if not isinstance(table, pd.DataFrame):
            raise SpecificationError(
                f"bank must be a FitResult or a parameter table, got {type(bank).__name__}."
            )
    missing = [name for name in ("item", "param", "value") if name not in table.columns]
    if missing:
        raise SpecificationError(f"The parameter table lacks the columns {', '.join(missing)}.")
    names = table["item"].astype(str)
    pairs = _common_items(items, spec.item_names, names[names != "__latent__"])
    new = spec.parameter_table()
    new_models = dict(spec.items)
    fixed = spec
    for item, source in pairs.items():
        rows = table[names == source]
        if rows["param"].duplicated().any():
            raise SpecificationError(
                f"The bank has several values of {source!r}: it is freed across groups or has "
                "several steps."
            )
        params = [str(name) for name in rows["param"]]
        expected = new.loc[new["item"] == item, "param"].tolist()
        if params != expected or (models and models[source] != new_models[item]):
            raise _different_item(item)
        values = dict(zip(params, rows["value"].astype(float), strict=True))
        fixed = fixed.fix(item=item, **values)
    return fixed


def screen_common_items(
    source: FitResult,
    target: FitResult,
    *,
    items: Iterable[str] | Mapping[str, str] | None = None,
    statistic: ScreeningStatistic = "wald",
    alpha: float = 0.05,
    p_adjust: PAdjust = "BH",
    threshold: float = 0.1,
    source_group: str | None = None,
    target_group: str | None = None,
    data: Any = None,
    group: Any = None,
    item_names: Iterable[str] | None = None,
) -> CommonItemScreeningResult:
    r"""Look for common items whose parameters differ between two separate fits.

    ``source`` (the new form) and ``target`` (the item bank) are fits to different persons, each
    with its own free item parameters. For common item :math:`j` with the parameters
    :math:`\hat\delta_j` and their covariance :math:`\hat V_j` in each fit,

    .. math::

        W_j = d_j^\top \bigl(\hat V^{(s)}_j + \hat V^{(t)}_j\bigr)^{-1} d_j \sim \chi^2_{p_j},
        \qquad d_j = \hat\delta^{(s)}_j - \hat\delta^{(t)}_j,

    is the Wald test of equal parameters (Lord, 1980, for item response models), and

    .. math::

        \mathrm{RMSD}_j = \Bigl\{\sum_c \hat\pi^{(t)}_c
        \bigl[E^{(s)}_{jc} - E^{(t)}_{jc}\bigr]^2\Bigr\}^{1/2}

    is the size of the difference in score points, with the expected item scores
    :math:`E_{jc}` (the success probability of a binary item) and the class proportions of the
    target. For fits with sampling weights these are the weighted estimates, and the Wald test
    needs their design-based covariance (``se="sandwich"``).

    Unlike in item response models no scale is transformed, so the statistics of an item do not
    depend on which other items are kept: the flags need one step, without purification.
    The invariance needs the right item model: with a model that does not fit, e.g. DINA for items
    that partial mastery helps to solve, the parameters differ between populations without drift.
    To test the items within one fit of both forms use :func:`~flexpydcm.dif_screen` with
    ``items`` = the common items.

    Parameters
    ----------
    source, target : FitResult
        EM fits of the new and the reference form to independent samples. The common items must have
        the same item model and required attributes in both. The Wald test needs standard errors
        (``se`` of :func:`~flexpydcm.fit`).
    items : iterable of str or mapping of str to str, optional
        Common items; a mapping gives the target's name of every item of the source. Default: all
        items with the same name in both.
    statistic : {"wald", "rmsd"}
        Statistic that flags an item: ``adj_p < alpha`` or ``rmsd > threshold``. The table has both.
    alpha : float
        Level of the flags of ``"wald"``, in (0, 1).
    p_adjust : {"BH", "holm", "none"}
        Adjustment of the p-values over the common items.
    threshold : float
        ``"rmsd"`` flags an item with a larger RMSD. The RMSD contains sampling error, so in small
        samples it is above 0 without drift.
    source_group, target_group : str, optional
        Group whose items and class proportions are used, for a multiple-group fit.
    data : DataFrame or array-like, optional
        The responses of the source. If given, the source model is fitted to them again with the
        items that are not flagged fixed at the target's values (:func:`fix_common_items`), with the
        same sampling weights, so the rows must be in the order of the first fit.
    group : array-like, optional
        Group labels of ``data``, for a multiple-group source.
    item_names : iterable of str, optional
        Column names when ``data`` is an array.

    Returns
    -------
    CommonItemScreeningResult

    Warns
    -----
    FlexpydcmWarning
        If a Wald statistic is NaN, because a success probability is at the bound of the EM
        (``probability_bound``) or the covariance is not positive definite. ``"wald"`` does not flag
        the item; see its ``rmsd``.

    Raises
    ------
    SpecificationError
        If there are no common items, their models differ, the standard errors are missing,
        or an option is invalid.

    References
    ----------
    de la Torre, J., & Lee, Y.-S. (2010). A note on the invariance of the DINA model parameters.
    *Journal of Educational Measurement*, 47(1), 115-127.

    Lord, F. M. (1980). *Applications of item response theory to practical testing problems*.
    Erlbaum.
    """
    check_x64()
    check_p_adjust(p_adjust)
    if statistic not in get_args(ScreeningStatistic):
        raise SpecificationError(f"Unknown statistic={statistic!r}; use 'wald' or 'rmsd'.")
    if not 0.0 < alpha < 1.0:
        raise SpecificationError(f"alpha must be in (0, 1), got {alpha}.")
    if not 0.0 < threshold < np.inf:
        raise SpecificationError(f"threshold must be positive, got {threshold}.")
    for role, result in (("source", source), ("target", target)):
        if not isinstance(result, FitResult):
            raise SpecificationError(
                f"{role} must be a FitResult of an EM fit, got {type(result).__name__}."
            )
        for unsupported, what in (
            (result.spec.is_mc, result.spec.polytomous_kind if result.spec.is_mc else ""),
            (bool(result.spec.components), "mixture models"),
            (result.spec.has_covariates, "models with covariates"),
            (result.spec.has_polytomous_attributes, "polytomous attributes"),
        ):
            if unsupported:
                raise SpecificationError(f"screen_common_items() is not available for {what} yet.")
        latents = [latent for _, latent in result.spec.groups or ()] or [result.spec.latent]
        if not all(isinstance(latent, Saturated) for latent in latents):
            warnings.warn(
                f"The attributes of {role} do not have the saturated distribution. If the "
                "distribution is wrong, the item parameters can differ between populations without "
                "drift.",
                FlexpydcmWarning,
                stacklevel=2,
            )
        if statistic == "wald" and result.vcov is None:
            raise SpecificationError(
                f"The Wald test needs standard errors: fit {role} with se='hessian', 'opg' or "
                "'sandwich', or use statistic='rmsd'."
            )
    pairs = _common_items(items, source.spec.response_items, target.spec.response_items)
    groups = (
        _group_index(source, source_group, "source"),
        _group_index(target, target_group, "target"),
    )
    weights = np.atleast_2d(target.class_probs)[max(groups[1], 0)]
    source_models, target_models = dict(source.spec.items), dict(target.spec.items)

    rows, parameters = [], []
    for name, target_name in pairs.items():
        new, old = _estimate(source, name, groups[0]), _estimate(target, target_name, groups[1])
        if new.names != old.names or source_models[name] != target_models[target_name]:
            raise _different_item(name)
        difference = new.values - old.values
        covariance = new.covariance + old.covariance
        x2, df, p = np.nan, len(difference), np.nan
        if usable_covariance(covariance) and not (new.at_bound or old.at_bound):
            value, rank = wald_statistic(difference, covariance, np.eye(df))
            if rank == df:
                x2, p = value, float(stats.chi2.sf(value, df))
        curve = old.expected_scores(new.values) - old.expected_scores(old.values)
        present = curve[weights > 0]
        rows.append(
            {
                "item": name,
                "target_item": target_name,
                "x2": x2,
                "df": df,
                "p": p,
                "rmsd": float(np.sqrt(weights @ curve**2)),
                "maximum_difference": float(present[np.abs(present).argmax()]),
            }
        )
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(covariance))
        for (step, param), a, b, error in zip(new.names, new.values, old.values, se, strict=True):
            parameters.append(
                {"item": name, "target_item": target_name}
                | ({"step": step} if source.spec.is_sequential else {})
                | {"param": param, "source": a, "target": b, "difference": a - b, "se": error}
            )
    table = pd.DataFrame(rows)
    table.insert(5, "adj_p", adjust_p(table["p"].to_numpy(dtype=float), p_adjust))
    table["flagged"] = table["adj_p"] < alpha if statistic == "wald" else table["rmsd"] > threshold
    invalid = table.loc[table["x2"].isna(), "item"].tolist()
    if statistic == "wald" and invalid:
        warnings.warn(
            f"The Wald statistic is not valid for {', '.join(invalid)}: a success probability is "
            "at the bound of the EM or the covariance is not positive definite; x2 and p are NaN "
            "and the items are not flagged. See their rmsd.",
            FlexpydcmWarning,
            stacklevel=2,
        )
    flagged = table.loc[table["flagged"], "item"].tolist()
    kept = {name: old for name, old in pairs.items() if name not in flagged}
    refit = None
    if data is not None:
        names = None if item_names is None else list(item_names)
        refit = _refit(source, target, kept, data, group, names, groups[1])
    return CommonItemScreeningResult(
        table=table,
        parameters=pd.DataFrame(parameters),
        kept_items=list(kept),
        flagged_items=flagged,
        fit=refit,
        statistic=statistic,
    )


def _refit(
    source: FitResult,
    target: FitResult,
    kept: dict[str, str],
    data: Any,
    group: Any,
    item_names: list[str] | None,
    target_group: int,
) -> FitResult:
    """Fit the source model with the kept items fixed at the target's values."""
    spec = source.spec
    for name, target_name in kept.items():
        estimate = _estimate(target, target_name, target_group)
        params = [param for _, param in estimate.names]
        spec = spec.fix(item=name, **dict(zip(params, estimate.values.tolist(), strict=True)))
    method = replace(source._method, track=False, init=None)
    if (prior := method.item_prior) is not None:  # the fixed items have none
        priors = dict.fromkeys(spec.item_names, prior) if isinstance(prior, BetaPrior) else prior
        priors = {name: value for name, value in priors.items() if name not in kept}
        method = replace(method, item_prior=priors or None)
    return fit(
        spec,
        data,
        group=group,
        weights=source._weights,
        item_names=item_names,
        method=method,
        se=source.se_method,
    )


def _bank_covariance(
    bank: FitResult | LinkedFitResult,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, ItemModel]]:
    """Item parameters of a bank with one value each, their covariance and the item models."""
    if isinstance(bank, LinkedFitResult):
        return bank.bank, bank.bank_vcov, bank._models
    design = bank._design
    assert bank.vcov is not None
    names = [name for name, _ in design.item_rows]
    rows = [
        (name, param, bank._delta[j, p], design.entry_column[j, p])
        for j, name in enumerate(names)
        if names.count(name) == 1  # neither freed across groups nor with several steps
        for p, param in enumerate(design.param_names[j])
    ]
    table = pd.DataFrame(rows, columns=["item", "param", "value", "column"])
    column = table.pop("column").to_numpy(dtype=int)
    free = column >= 0
    vcov = np.zeros((len(table), len(table)))
    vcov[np.ix_(free, free)] = bank.vcov[np.ix_(column[free], column[free])]
    return table, vcov, dict(bank.spec.items)


def _check_propagation(result: Any, bank: Any) -> None:
    """Raise for the fits that :func:`propagate_bank_uncertainty` does not take."""
    if not isinstance(result, FitResult):
        raise SpecificationError(
            "propagate_bank_uncertainty() needs the FitResult of the new form, got "
            f"{type(result).__name__}."
        )
    if not isinstance(bank, FitResult | LinkedFitResult):
        raise SpecificationError(
            "bank must be a FitResult or a LinkedFitResult, which have the covariance of the "
            f"estimates; got {type(bank).__name__}."
        )
    fits = [result, bank] if isinstance(bank, FitResult) else [result]
    for one in fits:
        if one.vcov is None:
            raise SpecificationError(
                "propagate_bank_uncertainty() needs the covariance of the estimates of both fits; "
                "fit with se='hessian', 'opg' or 'sandwich'."
            )
        for unsupported, what in [
            (one.spec.is_mc, one.spec.polytomous_kind),
            (bool(one.spec.components), "mixture models"),
            (one.spec.has_covariates, "models with covariates"),
            (any(model.monotone for _, model in one.spec.items), "monotone items"),
        ]:
            if unsupported:
                raise SpecificationError(
                    f"propagate_bank_uncertainty() is not available for {what} yet."
                )


def propagate_bank_uncertainty(
    result: FitResult,
    bank: FitResult | LinkedFitResult,
    data: Any,
    *,
    items: Iterable[str] | Mapping[str, str] | None = None,
    group: Any = None,
    item_names: Iterable[str] | None = None,
) -> LinkedFitResult:
    r"""Add the sampling error of the item bank to the standard errors of a linked form.

    A fit of ``fix_common_items(spec, bank)`` takes the values :math:`\hat\beta` of the common
    items as known. Its estimates :math:`\hat\psi` (new items and distribution of the attributes)
    are a function of them, whose derivative follows from the likelihood equations
    :math:`\nabla_\psi \ell(\psi, \beta) = 0`:

    .. math::

        D = \frac{\partial \hat\psi}{\partial \beta^\top} = -H_{\psi\psi}^{-1} H_{\psi\beta},
        \qquad
        \operatorname{Cov}(\hat\psi) = V_\psi + D V_\beta D^\top, \qquad
        \operatorname{Cov}(\hat\psi, \hat\beta) = D V_\beta,

    with the observed information :math:`H = -\nabla^2 \ell` of the new data, the covariance
    :math:`V_\psi` of the fit and :math:`V_\beta` of the bank. This is the covariance of a two-step
    (pseudo) maximum likelihood estimate (Gong & Samaniego, 1981) whose first step uses other
    persons, as in Murphy and Topel (1985).

    The result is the bank of the next form: it carries the joint covariance of all items, so the
    errors accumulate over a chain of forms. Pass it, not its ``fit``, as ``bank``.

    Parameters
    ----------
    result : FitResult
        Fit of ``fix_common_items(spec, bank)`` with standard errors.
    bank : FitResult or LinkedFitResult
        The bank the values were taken from, with standard errors. Its persons must not be among
        those of ``result``.
    data : array-like or DataFrame
        The responses ``result`` was fitted to.
    items : iterable of str or mapping of str to str, optional
        As for :func:`fix_common_items`. Default: the items of ``result`` with fixed parameters and
        the same name in the bank.
    group, item_names : optional
        As for :func:`~flexpydcm.fit`.

    Returns
    -------
    LinkedFitResult

    Warns
    -----
    FlexpydcmWarning
        If a common item of the bank has a success probability at the bound of the EM, where its
        covariance is not valid, or was itself fixed in the bank, which then lacks its error.

    Raises
    ------
    SpecificationError
        If a fit has no covariance, ``data`` are not those of ``result``, a common item is not
        fixed at the value of the bank, or the model is not supported (MC-DINA, mixtures,
        covariates, monotone items).

    Notes
    -----
    Only sampling error is added. The bias from common items that have changed is not
    (:func:`screen_common_items`).

    References
    ----------
    Gong, G., & Samaniego, F. J. (1981). Pseudo maximum likelihood estimation: Theory and
    applications. *The Annals of Statistics*, 9(4), 861-869.

    Murphy, K. M., & Topel, R. H. (1985). Estimation and inference in two-step econometric models.
    *Journal of Business & Economic Statistics*, 3(4), 370-379.
    """
    check_x64()
    _check_propagation(result, bank)
    assert result.vcov is not None
    spec = result.spec
    table, V_bank, models = _bank_covariance(bank)
    fixed = {(item, param): value for item, param, value in spec.fixed}
    bank_row = {key: k for k, key in enumerate(zip(table["item"], table["param"], strict=True))}
    if items is None:
        in_bank = set(table["item"])
        items = [name for name in dict.fromkeys(i for i, _ in fixed) if name in in_bank]
    pairs = _common_items(items, spec.item_names, table["item"])
    design = result._design
    params = {name: design.param_names[j] for j, (name, _) in enumerate(design.item_rows)}
    common: dict[tuple[str, str], int] = {}  # fixed parameter -> row of the bank
    for item, source in pairs.items():
        for param in params[item]:
            row = bank_row.get((source, param))
            if row is None:
                raise _different_item(item)
            value = float(table["value"].iloc[row])
            if not np.isclose(fixed.get((item, param), np.nan), value, rtol=1e-6, atol=1e-8):
                raise SpecificationError(
                    f"Parameter {param!r} of the common item {item!r} is not fixed at the value of "
                    "the bank; fit fix_common_items(spec, bank) first."
                )
            common[item, param] = row
    used = list(common.values())
    if not np.isfinite(V_bank[np.ix_(used, used)]).all():
        raise SpecificationError("The covariance of the common items in the bank is not finite.")
    _warn_invalid_bank(bank, list(pairs.values()))

    # H of the larger model in which the common items are free, at the estimates.
    released = release_constraints(
        result, replace(spec, fixed=tuple(f for f in spec.fixed if f[:2] not in common))
    )
    names = None if item_names is None else list(item_names)
    responses, observed, _ = prepare_responses(spec, data, item_names=names)
    group_index = prepare_groups(spec, group, responses.shape[0], index=person_index(data))
    different = "data (or group) are not those the model was fitted to"
    if responses.shape[0] != len(result.posterior):
        raise SpecificationError(f"{different}: the number of persons differs.")
    problem = build_problem(
        released.design, responses, observed, group_index, person_weight=result._weights
    )
    loglik = float(
        released.parameterization.log_likelihood(
            jnp.asarray(released.theta),
            problem,
            result._method.probability_bound,
            complete=is_complete(problem),
        )
    )
    if not np.isclose(loglik, result.loglik, rtol=1e-8, atol=1e-6):
        raise SpecificationError(
            f"{different}: the log-likelihood at the estimates is {loglik:.6f}, but the fit has "
            f"{result.loglik:.6f}."
        )
    class_prior = result._method.class_prior
    _, H = score_and_information(
        released.parameterization,
        problem,
        released.theta,
        "hessian",
        item_pseudo_counts=_item_pseudo_counts(result, released, [], None),
        class_pseudo_count=None if class_prior is None else class_prior.concentration - 1,
    )
    free = _fixed_at_bound(result)  # probabilities at the bound do not respond
    basis = released.basis @ free
    inverse = _inverse(basis.T @ H @ basis)
    if inverse is None:
        raise SpecificationError(
            "The information matrix of the new form is not positive definite at the estimates: its "
            "parameters may not be identified, or the EM has not converged."
        )
    rows = {name: j for j, (name, _) in enumerate(released.design.item_rows)}
    positions = [
        released.design.entry_column[rows[item], params[item].index(param)]
        for item, param in common
    ]
    D = -free @ inverse @ basis.T @ H[:, positions]
    cross = D @ V_bank[used]  # with every parameter of the bank
    V = result.vcov + D @ V_bank[np.ix_(used, used)] @ D.T
    V = 0.5 * (V + V.T)
    identified = np.diag(result.vcov) > 0  # the others keep a missing standard error
    V = V * np.outer(identified, identified)
    corrected = with_covariance(result, V)

    frame = result.free_parameters.copy()
    for column, matrix in (("se_fixed", result.vcov), ("se", V)):
        variance = np.diag(matrix)
        frame[column] = np.sqrt(np.where(variance > 0, variance, np.nan))
    new_bank, new_vcov = _next_bank(result, table, V, cross, V_bank, common)
    return LinkedFitResult(
        fit=corrected,
        parameters=frame,
        bank=new_bank,
        bank_vcov=new_vcov,
        _models={**models, **dict(spec.items)},
    )


def _warn_invalid_bank(bank: FitResult | LinkedFitResult, items: list[str]) -> None:
    if isinstance(bank, LinkedFitResult):
        return
    design = bank._design
    names = np.array([name for name, _ in design.item_rows])
    at_bound = set(names[items_at_bound(bank)])
    fixed = {item for item, _, _ in bank.spec.fixed}
    table, vcov, _ = _bank_covariance(bank)
    free = np.isin(table["item"], list(fixed), invert=True)
    missing = set(table["item"][free & ~(np.diag(vcov) > 0)]) - at_bound
    for invalid, why in [
        (
            missing,
            "parameters without a standard error in the bank (they may not be identified), whose "
            "sampling error is taken as 0",
        ),
        (at_bound, "a success probability at the bound of the EM, so its covariance is not valid"),
        (
            fixed,
            "parameters fixed in the bank, whose sampling error is taken as 0; if they come from "
            "an earlier bank, pass the LinkedFitResult of propagate_bank_uncertainty() as bank",
        ),
    ]:
        if named := [name for name in items if name in invalid]:
            warnings.warn(
                f"The common items {', '.join(named)} have {why}.",
                FlexpydcmWarning,
                stacklevel=3,
            )


def _next_bank(
    result: FitResult,
    bank: pd.DataFrame,
    V: np.ndarray,
    cross: np.ndarray,
    V_bank: np.ndarray,
    common: Mapping[tuple[str, str], int],
) -> tuple[pd.DataFrame, np.ndarray]:
    r"""Item parameters of the new form and of the rest of the bank, with their covariance.

    Every row is an entry of :math:`(\hat\psi, \hat\beta)` or a constant; with the selection
    matrix :math:`T` the covariance is :math:`T \Sigma T^\top`.
    """
    design = result._design
    names = [name for name, _ in design.item_rows]
    n_free = len(V)
    rows: list[tuple[str, str, float, int]] = []
    for j, name in enumerate(names):
        if names.count(name) > 1:
            continue
        for p, param in enumerate(design.param_names[j]):
            source = common.get((name, param))
            column = int(design.entry_column[j, p]) if source is None else n_free + source
            rows.append((name, param, float(result._delta[j, p]), column))
    old = zip(bank["item"], bank["param"], bank["value"], strict=True)
    rows += [(i, p, float(v), n_free + k) for k, (i, p, v) in enumerate(old) if i not in names]
    table = pd.DataFrame(rows, columns=["item", "param", "value", "column"])
    columns = table.pop("column").to_numpy(dtype=int)
    sigma = np.block([[V, cross], [cross.T, V_bank]])
    free = columns >= 0
    vcov = np.zeros((len(table), len(table)))
    vcov[np.ix_(free, free)] = sigma[np.ix_(columns[free], columns[free])]
    variance = np.diag(vcov)
    table["se"] = np.sqrt(np.where(variance > 0, variance, np.nan))
    return table, vcov
