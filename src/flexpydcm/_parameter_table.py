r"""Parameter table: one row per parameter, edited with pandas (Shell layer).

The layer behind :meth:`flexpydcm.Model.parameter_table`,
:meth:`flexpydcm.FitResult.parameter_table` and ``fit(..., table=...)``. A table is another way to
write a :class:`~flexpydcm.Model` and the settings of an :class:`~flexpydcm.EM`, not a second path
to the kernels: :func:`apply_table` turns the fixed rows into ``Model.fixed``, the rows sharing a
``free_id`` into ``Model.equal_items``, the priors into ``EM.item_prior`` and the values into the
starting values behind ``EM.init``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from flexpydcm import _core
from flexpydcm._design import Design, compile_design, pattern_labels, starting_delta
from flexpydcm._hypothesis import item_parameter_names
from flexpydcm._polars import frame_to_pandas
from flexpydcm._starts import StartingValues, constrained_start
from flexpydcm._tables import parameter_frame
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior

__all__ = ["LATENT_ITEM", "apply_table", "design_table", "model_table"]

LATENT_ITEM = "__latent__"
"""``item`` of the rows of the latent distribution."""

KEY_COLUMNS = ("item", "step", "group", "component", "param")
"""Columns that identify a row (``step``, ``group`` and ``component`` only where they apply)."""

PROBABILITY_TOLERANCE = 1e-9
"""Rounding error allowed in starting success probabilities outside [0, 1]."""


def check_supported(spec: Model) -> None:
    """Reject the models without a parameter table."""
    for unsupported, what in (
        (spec.is_longitudinal, "longitudinal models"),
        (bool(spec.cluster_classes), "multilevel models"),
        (spec.has_covariates, "covariates"),
        (spec.is_mc_rdina, "MC-rDINA models"),
    ):
        if unsupported:
            raise SpecificationError(f"The parameter table does not support {what} yet.")


def model_table(spec: Model) -> pd.DataFrame:
    """Return the table of a model with the default starting values of EM."""
    check_supported(spec)
    design = compile_design(spec)
    delta, latent = _default_start(design)
    return design_table(design, delta, latent)


def _default_start(design: Design) -> tuple[np.ndarray, np.ndarray]:
    """Return the item and latent parameters where :func:`flexpydcm.fit` starts by default."""
    delta = starting_delta(design)
    if design.has_constraints:
        delta = constrained_start(design, delta, -PROBABILITY_TOLERANCE)
    if design.latent_kind == "saturated" and not design.component_names:
        with np.errstate(divide="ignore"):
            start = np.log(design.class_mask / design.class_mask.sum())
    else:
        start = design.latent_start
    return delta, np.tile(start, (design.n_groups, 1))


def _latent_entries(
    design: Design,
) -> tuple[list[tuple[str | None, str]], tuple[np.ndarray, np.ndarray]]:
    """Group and name of the latent rows and their (group, position) in the latent parameters."""
    if design.latent_kind != "saturated":
        return design.free_latent_labels, design.free_latent_entries
    labels = pattern_labels(design.patterns)
    if design.component_names:
        components = np.repeat(design.component_names, design.n_patterns)
        labels = [f"{x}[{g}]" for x, g in zip(labels, components, strict=True)]
    permitted = np.flatnonzero(design.class_mask)
    groups: Sequence[str | None] = design.group_names or (None,)
    return (
        [(group, labels[c]) for group in groups for c in permitted],
        (np.repeat(np.arange(len(groups)), len(permitted)), np.tile(permitted, len(groups))),
    )


def design_table(
    design: Design,
    delta: np.ndarray,
    latent_params: np.ndarray,
    item_prior: BetaPrior | Mapping[str, BetaPrior] | None = None,
) -> pd.DataFrame:
    """Tabulate item and latent parameters (see :meth:`flexpydcm.Model.parameter_table`).

    Parameters
    ----------
    design : Design
    delta : ndarray, shape (J, P)
    latent_params : ndarray, shape (n_groups, ...) or (...)
        Log class proportions for the saturated distribution, which the table shows as
        proportions; the parameters of the other distributions.
    item_prior : BetaPrior or mapping of str to BetaPrior, optional
        As in :class:`~flexpydcm.EM`.
    """
    lower, upper = _parameter_bounds(design)
    items = parameter_frame(
        design,
        {
            "value": delta,
            "free": design.entry_column >= 0,
            "lower": lower,
            "upper": upper,
            "free_id": design.entry_column,
        },
    )
    names = [name for row in item_parameter_names(design) for name in row]
    priors = [
        item_prior.get(item) if isinstance(item_prior, Mapping) else item_prior
        for item in items["item"]
    ]

    labels, positions = _latent_entries(design)
    values = np.asarray(latent_params, dtype=float).reshape(design.n_groups, -1)[positions]
    saturated = design.latent_kind == "saturated"
    if saturated:
        values = np.exp(values)
    n = values.size
    latent: dict[str, Any] = {
        "item": [LATENT_ITEM] * n,
        "param": [param for _, param in labels],
        "value": values,
        "free": np.ones(n, dtype=bool),
        "lower": np.full(n, 0.0 if saturated else -np.inf),
        "upper": np.full(n, 1.0 if saturated else np.inf),
        "free_id": design.n_free_item_params + np.arange(n),
    }
    if "group" in items.columns:
        latent["group"] = [group for group, _ in labels]
    if "component" in items.columns:
        latent["component"] = [None] * n
    if "step" in items.columns:
        latent["step"] = np.zeros(n, dtype=int)
    names += [
        f"latent.{param}" if group is None else f"{group}.latent.{param}" for group, param in labels
    ]

    table = pd.DataFrame(
        {
            name: [*items[name], *latent[name]]
            for name in items.columns
            if name not in ("group", "component")
        }
        | {
            name: pd.Series([*items[name], *latent[name]], dtype=object)
            for name in ("group", "component")
            if name in items.columns
        }
    )
    table["prior"] = pd.Series([*priors, *[None] * n], dtype=object)
    keys = [name for name in KEY_COLUMNS if name in table.columns]
    table = table[[*keys, "value", "free", "lower", "upper", "prior", "free_id"]]
    table.index = pd.Index(names, name="name")
    return table


def _parameter_bounds(design: Design) -> tuple[np.ndarray, np.ndarray]:
    r"""Smallest and largest value of every item parameter that valid probabilities allow.

    The extremes of :math:`\delta_{jp}` subject to :math:`0 \le g^{-1}(M_j\delta_j) \le 1`: no
    bound for the logit link; for the identity and log links a linear program, solved directly
    when the parameters and the success probabilities are one to one.
    """
    J, _, P = design.M.shape
    lower, upper = np.full((J, P), -np.inf), np.full((J, P), np.inf)
    solved: dict[tuple[str, bytes, int], tuple[np.ndarray, np.ndarray]] = {}
    for j in range(J):
        link = design.links[j]
        if link == "logit":
            continue
        used = np.flatnonzero(design.mask[j])
        relevant = design.class_mask & (design.item_relevance[j] > 0)
        rows = np.unique(design.M[j][np.ix_(relevant, used)], axis=0)
        key = (link, rows.tobytes(), len(used))
        if key not in solved:
            solved[key] = _extremes(rows, -np.inf if link == "log" else 0.0, link)
        lower[j, used], upper[j, used] = solved[key]
    return lower, upper


def _extremes(rows: np.ndarray, low: float, link: str) -> tuple[np.ndarray, np.ndarray]:
    r"""Extremes of every :math:`\delta_p` subject to ``low`` <= rows @ delta <= high."""
    high = 0.0 if link == "log" else 1.0
    n_rows, n_params = rows.shape
    if n_rows == n_params and np.linalg.matrix_rank(rows) == n_params:
        inverse = np.linalg.inv(rows)
        inverse = np.where(np.abs(inverse) < 1e-10, 0.0, inverse)
        with np.errstate(invalid="ignore"):
            at_low = np.where(inverse == 0, 0.0, inverse * low)
        at_high = inverse * high
        smallest = np.minimum(at_low, at_high).sum(axis=1)
        largest = np.maximum(at_low, at_high).sum(axis=1)
    else:
        constraints, limits = rows, np.full(n_rows, high)
        if np.isfinite(low):
            constraints = np.vstack([rows, -rows])
            limits = np.concatenate([limits, np.full(n_rows, -low)])

        def smallest_value(objective: np.ndarray) -> float:
            solution = linprog(objective, A_ub=constraints, b_ub=limits, bounds=(None, None))
            return float(solution.fun) if solution.status == 0 else -np.inf

        unit = np.eye(n_params)
        smallest = np.array([smallest_value(row) for row in unit])
        largest = np.array([-smallest_value(-row) for row in unit])
    # Integer extremes, without the rounding error of the solution and negative zeros.
    return np.round(smallest, 10) + 0.0, np.round(largest, 10) + 0.0


def _missing(value: Any) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value))


def _list(names: Sequence[Any], limit: int = 5) -> str:
    """Join the first ``limit`` names."""
    more = len(names) - limit
    return ", ".join(str(name) for name in names[:limit]) + (
        f" and {more} more" if more > 0 else ""
    )


def _keys(table: pd.DataFrame, columns: Sequence[str]) -> list[tuple[Any, ...]]:
    """Return the row keys, with missing groups as ``None``."""

    def entry(column: str, value: Any) -> Any:
        if _missing(value):
            return None
        if column == "step":
            try:
                return int(value)
            except (TypeError, ValueError):
                return value
        return str(value)

    rows = zip(*(table[column] for column in columns), strict=True)
    return [
        tuple(entry(column, value) for column, value in zip(columns, row, strict=True))
        for row in rows
    ]


def _numbers(table: pd.DataFrame, column: str) -> np.ndarray:
    """Return a numeric column; an entry that is not a number raises with its row."""
    out = np.empty(len(table))
    for i, value in enumerate(table[column]):
        try:
            out[i] = np.nan if _missing(value) else float(value)
        except (TypeError, ValueError) as error:
            raise SpecificationError(
                f"Column {column!r} of the parameter table must hold numbers, got {value!r} at "
                f"{table.index[i]}."
            ) from error
    return out


def _aligned(table: Any, default: pd.DataFrame) -> pd.DataFrame:
    """Return the user's rows in the order and with the names of the default table."""
    table = frame_to_pandas(table)
    if not isinstance(table, pd.DataFrame):
        raise SpecificationError(
            f"table must be the DataFrame of Model.parameter_table(), got {type(table).__name__}."
        )
    missing = [column for column in default.columns if column not in table.columns]
    if missing:
        raise SpecificationError(f"The parameter table lacks the columns {_list(missing)}.")
    columns = [column for column in KEY_COLUMNS if column in default.columns]
    expected, given = _keys(default, columns), _keys(table, columns)
    position = {key: i for i, key in enumerate(given)}
    unknown = [key for key in position if key not in set(expected)]
    lost = [name for name, key in zip(default.index, expected, strict=True) if key not in position]
    if unknown or lost or len(position) < len(given):
        problems = []
        if unknown:
            rows = [".".join(str(part) for part in key if part is not None) for key in unknown]
            problems.append(f"unknown rows {_list(rows)}")
        if lost:
            problems.append(f"missing rows {_list(lost)}")
        if len(position) < len(given):
            problems.append("repeated rows")
        raise SpecificationError(
            f"The parameter table must keep the rows of Model.parameter_table(): "
            f"{'; '.join(problems)}."
        )
    aligned = table.iloc[[position[key] for key in expected]].copy()
    aligned.index = default.index
    return aligned


def _free_column(table: pd.DataFrame) -> np.ndarray:
    out = np.empty(len(table), dtype=bool)
    for i, value in enumerate(table["free"]):
        if _missing(value) or isinstance(value, str) or value not in (0, 1):
            raise SpecificationError(
                f"Column 'free' of the parameter table must be True or False, got {value!r} at "
                f"{table.index[i]}."
            )
        out[i] = bool(value)
    return out


def _free_ids(table: pd.DataFrame) -> np.ndarray:
    ids = _numbers(table, "free_id")
    bad = np.flatnonzero(np.isinf(ids) | (np.isfinite(ids) & (ids != np.round(ids))))
    if bad.size:
        raise SpecificationError(
            f"Column 'free_id' of the parameter table must hold integers, got {ids[bad[0]]} at "
            f"{table.index[bad[0]]}."
        )
    return np.where(np.isnan(ids) | (ids < 0), -1, ids).astype(int)


def _equal_items(
    table: pd.DataFrame, free: np.ndarray, ids: np.ndarray, is_item: np.ndarray
) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """Return ``Model.equal_items`` of the rows sharing a ``free_id``."""
    equal = []
    for label in dict.fromkeys(int(i) for i in ids if i >= 0):
        rows = np.flatnonzero(ids == label)
        tied = rows[free[rows]]
        if len(rows) > 1 and 0 < len(tied) < len(rows):
            fixed = table.index[rows[~free[rows]]]
            warnings.warn(
                f"{_list(list(fixed))} of the parameter table is fixed, so its free_id {label} "
                f"does not make it equal to {_list(list(table.index[tied]))}. Fix all of them at "
                "one value, or give the fixed rows free_id -1.",
                FlexpydcmWarning,
                stacklevel=5,
            )
        if len(tied) < 2:
            continue
        names = f"{_list(list(table.index[tied]))} share free_id {label}"
        if not is_item[tied].all():
            raise SpecificationError(
                f"{names}, but the parameters of the latent distribution cannot be made equal to "
                "others."
            )
        items = tuple(str(item) for item in table["item"].iloc[tied])
        params = {str(param) for param in table["param"].iloc[tied]}
        if len(params) > 1 or len(set(items)) < len(items):
            raise SpecificationError(
                f"{names}, but only the same parameter of different items can be made equal, as "
                "in Model.equal_across_items()."
            )
        equal.append((items, tuple(params)))
    return tuple(equal)


def _item_priors(
    table: pd.DataFrame, free: np.ndarray, is_item: np.ndarray
) -> dict[str, BetaPrior] | None:
    """Return ``EM.item_prior`` of the ``prior`` column; items fixed as a whole need none."""
    priors = [None if _missing(prior) else prior for prior in table["prior"]]
    for name, prior, item in zip(table.index, priors, is_item, strict=True):
        if prior is None:
            continue
        if not item:
            raise SpecificationError(
                f"The parameter table has a prior for {name}; give the class proportions a prior "
                "with EM(class_prior=...)."
            )
        if not isinstance(prior, BetaPrior):
            raise SpecificationError(
                f"Column 'prior' of the parameter table must hold a BetaPrior or None, got "
                f"{prior!r} at {name}."
            )
    out: dict[str, BetaPrior] = {}
    items = table["item"].astype(str).to_numpy()
    for item in dict.fromkeys(items[is_item]):
        rows = np.flatnonzero((items == item) & is_item)
        given = {priors[i] for i in rows}
        if given == {None} or not free[rows].any():
            continue
        if len(given) > 1:
            raise SpecificationError(
                f"The rows of item {item!r} have different priors in the parameter table. The Beta "
                "prior applies to every success probability of the item, not to one parameter: "
                "give all rows of the item the same prior."
            )
        (prior,) = given
        assert prior is not None
        out[item] = prior
    return out or None


def _latent_start(table: pd.DataFrame, values: np.ndarray, design: Design) -> np.ndarray:
    """Return the latent parameters (n_groups, ...) of the values of the latent rows."""
    _, positions = _latent_entries(design)
    if design.latent_kind != "saturated":
        entry = design.latent_entry
        return np.where(entry < 0, 0.0, values[entry])
    values = values.reshape(design.n_groups, -1)
    if (values <= 0).any():
        bad = table.index[len(table) - values.size :][values.ravel() <= 0]
        raise SpecificationError(
            "The class proportions of the parameter table must be positive; check "
            f"{_list(list(bad))}."
        )
    latent = np.full((design.n_groups, len(design.class_mask)), -np.inf)
    latent[positions] = np.log(values / values.sum(axis=1, keepdims=True)).ravel()
    return latent


def _check_probabilities(design: Design, delta: np.ndarray) -> None:
    """Raise if unconstrained items start with a success probability outside [0, 1]."""
    eta = np.einsum("jlp,jp->jl", design.M, delta)
    P = np.asarray(_core._inverse_link(jnp.asarray(eta), jnp.asarray(design.link_id)[:, None]))
    used = design.class_mask & (design.item_relevance > 0)
    outside = (P < -PROBABILITY_TOLERANCE) | (P > 1 + PROBABILITY_TOLERANCE)
    bad = (outside & used).any(axis=1) & ~design.constrained
    if bad.any():
        names = dict.fromkeys(design.item_rows[j][0] for j in np.flatnonzero(bad))
        raise SpecificationError(
            f"The values of {_list(list(names))} in the parameter table give a success "
            "probability outside [0, 1]."
        )


def apply_table(spec: Model, table: Any, method: EM | VB) -> tuple[Model, EM]:
    """Return the model and the EM settings that a parameter table describes.

    The table replaces the fixed and equal parameters of ``spec``.

    Raises
    ------
    SpecificationError
        If the table does not have the rows of ``spec.parameter_table()``, an entry is invalid,
        the model or the EM cannot express it, or ``method`` sets the same thing.
    """
    check_supported(spec)
    if not isinstance(method, EM):
        raise SpecificationError("fit(table=...) needs EM; VB does not support it.")
    if method.init is not None:
        raise SpecificationError(
            "Give the starting values in the table or with EM(init=...), not both: "
            "FitResult.parameter_table() has the estimates of an earlier fit as values."
        )
    default = model_table(spec)
    aligned = _aligned(table, default)
    is_item = (default["item"] != LATENT_ITEM).to_numpy()
    values, free, ids = _numbers(aligned, "value"), _free_column(aligned), _free_ids(aligned)
    if not np.isfinite(values).all():
        bad = list(aligned.index[~np.isfinite(values)])
        raise SpecificationError(
            f"The values of {_list(bad)} in the parameter table must be finite."
        )
    if not free[~is_item].all():
        raise SpecificationError(
            f"{_list(list(aligned.index[~is_item & ~free]))} cannot be fixed in the parameter "
            "table: the latent distribution is always estimated. EM(fixed_mastery=...) fixes the "
            "mastery proportion of an attribute."
        )
    for column in ("lower", "upper"):
        given, expected = _numbers(aligned, column), default[column].to_numpy()
        changed = ~np.isclose(given, expected, rtol=0, atol=1e-8)
        if changed.any():
            raise SpecificationError(
                f"Column {column!r} of the parameter table was changed at "
                f"{_list(list(aligned.index[changed]))}, but it only shows the range that valid "
                "probabilities allow; EM(probability_bound=...) and monotone=True restrict the "
                "estimates."
            )
    fixed_rows = np.flatnonzero(is_item & ~free)
    outside = [
        i
        for i in fixed_rows
        if not default["lower"].iloc[i] <= values[i] <= default["upper"].iloc[i]
    ]
    if outside:
        labels = [aligned.index[int(i)] for i in outside]
        raise SpecificationError(
            f"The fixed values of {_list(labels)} in the parameter table "
            "are outside [lower, upper]."
        )

    priors = _item_priors(aligned, free, is_item)
    if priors is not None and method.item_prior is not None:
        raise SpecificationError(
            "Give the item priors in the table or with EM(item_prior=...), not both."
        )
    fitted = replace(
        spec,
        fixed=tuple(
            (str(aligned["item"].iloc[i]), str(aligned["param"].iloc[i]), float(values[i]))
            for i in fixed_rows
        ),
        equal_items=_equal_items(aligned, free, ids, is_item),
    )
    design = compile_design(fitted)
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = values[is_item]
    # Items whose free values were left alone start as with Model.fix(): the default start
    # moves with a fixed value, which could otherwise push a probability out of (0, 1).
    edited = np.zeros(design.mask.shape, dtype=bool)
    edited[design.mask] = (
        free & ~np.isclose(values, default["value"].to_numpy(), rtol=1e-12, atol=1e-12)
    )[is_item]
    untouched = ~edited.any(axis=1)
    delta[untouched] = starting_delta(design)[untouched]
    _check_probabilities(design, delta)
    settings: dict[str, Any] = {
        "init": StartingValues(delta, _latent_start(aligned, values[~is_item], design))
    }
    if priors is not None:
        settings["item_prior"] = priors
    return fitted, replace(method, **settings)
