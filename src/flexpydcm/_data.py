"""Validate response data against a model specification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from flexpydcm._design import Design
from flexpydcm._polars import frame_to_pandas
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

__all__ = [
    "check_person_index",
    "expand_responses",
    "person_index",
    "prepare_groups",
    "prepare_responses",
    "prepare_weights",
]


def person_index(data: Any) -> pd.Index | None:
    """Return the row labels of a pandas DataFrame; ``None`` for data without row labels."""
    return data.index if isinstance(data, pd.DataFrame) else None


def check_person_index(values: Any, index: pd.Index | None, name: str) -> None:
    """Raise if a pandas ``values`` has other row labels than the responses.

    Parameters
    ----------
    values : object
        Argument with one value per person. Only a pandas object has row labels to compare;
        anything else is matched with the responses by position.
    index : Index or None
        Row labels of the responses (:func:`person_index`); ``None`` checks nothing.
    name : str
        Name of the argument, for the message.

    Raises
    ------
    SpecificationError
        If the labels differ, or have another order.
    """
    if index is None or not isinstance(values, pd.Series | pd.DataFrame):
        return
    if not values.index.equals(index):
        raise SpecificationError(
            f"{name} must have the same index as the responses, in the same order. Reorder it "
            f"with {name}.loc[data.index], or pass {name}.to_numpy() to match the persons by "
            "position."
        )


def prepare_responses(
    spec: Model, data: Any, *, item_names: Sequence[str] | None = None
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Return responses in model item order with an observed-entry mask.

    Parameters
    ----------
    spec : Model
        Model specification.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1 (0, 1, ..., H for a sequential item); NaN is missing.
    item_names : sequence of str, optional
        Column names when ``data`` is an array (default: the model's item order).

    Returns
    -------
    responses : ndarray of float, shape (n_persons, n_items)
        Responses with missing entries set to 0.
    observed : ndarray of float, shape (n_persons, n_items)
        1 where the response is observed, 0 where it is missing.
    index : Index
        Row labels of ``data``.

    Raises
    ------
    SpecificationError
        If the columns are not exactly the model's items or a response is not 0, 1 (up to
        the number of steps of a sequential item) or NaN.
    """
    data = frame_to_pandas(data)
    if isinstance(data, pd.DataFrame):
        frame = data.set_axis(data.columns.astype(str), axis=1)
    else:
        values = np.asarray(data, dtype=float)
        if values.ndim != 2:
            raise SpecificationError("data must be a (persons × items) table.")
        names = spec.response_items if item_names is None else [str(name) for name in item_names]
        if len(names) != values.shape[1]:
            raise SpecificationError(
                f"data has {values.shape[1]} columns, but {len(names)} item names."
            )
        frame = pd.DataFrame(values, columns=list(names))
    items = spec.response_items
    if set(frame.columns) != set(items) or frame.shape[1] != spec.n_items:
        raise SpecificationError("The columns of data must be exactly the model's items.")
    try:
        values = frame[list(items)].to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise SpecificationError("Responses must be numeric (0, 1 or NaN).") from error
    observed = ~np.isnan(values)
    responses = np.where(observed, values, 0.0)
    if spec.is_mc:
        return _option_positions(spec, responses, observed), observed.astype(float), frame.index
    highest = np.asarray(spec.max_scores, dtype=float)
    valid = (responses == np.round(responses)) & (responses >= 0) & (responses <= highest)
    if not valid.all():
        if not spec.is_sequential:
            raise SpecificationError("Responses must be 0, 1 or NaN.")
        bad = [items[j] for j in np.flatnonzero(~valid.all(axis=0))]
        raise SpecificationError(
            f"Responses of a sequential item must be 0, 1, ..., H (its number of steps) or NaN; "
            f"not so for {', '.join(bad)}."
        )
    return responses, observed.astype(float), frame.index


def _option_positions(spec: Model, responses: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Recode the options of a multiple-choice model to their positions ``0, ..., H - 1``.

    The positions follow :attr:`Model.options`: ascending codes for an MC-DINA model, the
    stick-breaking order for an MC-rDINA model.
    """
    positions = np.zeros_like(responses)
    bad = []
    for j, codes in enumerate(spec.options):
        values = np.asarray(codes)
        ascending = np.argsort(values)
        found = np.minimum(np.searchsorted(values[ascending], responses[:, j]), len(codes) - 1)
        position = ascending[found]
        if not (~observed[:, j] | (values[position] == responses[:, j])).all():
            bad.append(spec.response_items[j])
        positions[:, j] = position
    if bad:
        raise SpecificationError(
            f"Responses of a multiple-choice item must be one of its options (the q_matrix "
            f"index) or NaN; not so for {', '.join(bad)}."
        )
    return positions


def prepare_groups(
    spec: Model,
    group: Any,
    n_persons: int,
    *,
    require_all: bool = True,
    index: pd.Index | None = None,
) -> np.ndarray:
    """Return the group index of every person.

    Parameters
    ----------
    spec : Model
        Model specification.
    group : array-like of shape (n_persons,) or None
        Group label of every person, one of ``spec.group_names`` (compared as strings);
        required for a multiple-group model and not allowed otherwise.
    n_persons : int
        Number of persons in the data.
    require_all : bool
        Whether every group must have persons: required for estimation, not for scoring with
        estimated parameters.
    index : Index, optional
        Row labels of the responses; when given, a pandas ``group`` must have the same.

    Returns
    -------
    ndarray of int, shape (n_persons,)
        Indices into ``spec.group_names`` (all 0 for a single population).

    Raises
    ------
    SpecificationError
        If ``group`` is missing or given when it should not be, has the wrong length or other
        row labels than the responses, contains an unknown label, or (with ``require_all``) a
        group has no persons.
    """
    names = spec.group_names
    if not names:
        if group is not None:
            raise SpecificationError(
                "group is given, but the model has no groups; use with_groups()."
            )
        return np.zeros(n_persons, dtype=int)
    if group is None:
        raise SpecificationError(
            f"The model has groups ({', '.join(names)}); give every person's group with group=."
        )
    labels = np.asarray(group, dtype=object).astype(str)
    if labels.shape != (n_persons,):
        raise SpecificationError(
            f"group has shape {labels.shape}, but the data have {n_persons} persons."
        )
    check_person_index(group, index, "group")
    unknown = sorted(set(labels) - set(names))
    if unknown:
        raise SpecificationError(
            f"Unknown groups: {', '.join(unknown)}; the model has {', '.join(names)}."
        )
    codes = np.array([names.index(label) for label in labels], dtype=int)
    empty = [name for g, name in enumerate(names) if not (codes == g).any()]
    if require_all and empty:
        raise SpecificationError(f"No persons in group {', '.join(empty)}.")
    return codes


def prepare_weights(
    weights: Any,
    group_index: np.ndarray,
    group_names: Sequence[str] = (),
    *,
    index: pd.Index | None = None,
) -> np.ndarray:
    """Return the sampling weights of the persons, as given (not rescaled).

    Parameters
    ----------
    weights : array-like of shape (n_persons,)
        One finite, non-negative number per person, in the order of the data.
    group_index : ndarray of int, shape (n_persons,)
        Group of every person (:func:`prepare_groups`).
    group_names : sequence of str
        Names of the groups (empty for a single population).
    index : Index, optional
        Row labels of the responses; when given, a pandas ``weights`` must have the same.

    Returns
    -------
    ndarray of float, shape (n_persons,)

    Raises
    ------
    SpecificationError
        If ``weights`` is not numeric, has the wrong length or other row labels than the
        responses, contains a negative or non-finite value, or gives a whole group (or
        all persons) weight 0.
    """
    try:
        values = np.array(weights, dtype=float)
    except (TypeError, ValueError) as error:
        raise SpecificationError("weights must be numeric, one number per person.") from error
    n_persons = len(group_index)
    if values.shape != (n_persons,):
        raise SpecificationError(
            f"weights has shape {values.shape}, but the data have {n_persons} persons."
        )
    check_person_index(weights, index, "weights")
    if not (np.isfinite(values) & (values >= 0)).all():
        raise SpecificationError("weights must be finite and non-negative.")
    if not (values > 0).any():
        raise SpecificationError("weights must not all be 0.")
    empty = [name for g, name in enumerate(group_names) if not (values[group_index == g] > 0).any()]
    if empty:
        raise SpecificationError(f"All weights are 0 in group {', '.join(empty)}.")
    return values


def expand_responses(
    design: Design, responses: np.ndarray, observed: np.ndarray, group_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Map responses in model item order to the design rows.

    A virtual item of a group (an item freed across groups) is observed only for the persons
    of that group; the virtual items of a mixture component are observed for every person
    (they apply to the classes of their component, see ``Design.relevance``). Step
    :math:`h` of a sequential item is the binary response
    :math:`1\{X \ge h\}`, observed only when :math:`X \ge h - 1` (for a binary item, step 1
    is the response itself).

    Returns
    -------
    responses, observed : ndarray, shape (n_persons, n_design_rows)
    """
    source = design.item_source
    step = design.item_step
    values = responses[:, source]
    belongs = (design.item_group < 0) | (design.item_group == group_index[:, None])
    if design.component_names:  # every person answers the virtual items of every component
        belongs = np.ones_like(belongs)
    reached = values >= step - 1
    return (values >= step).astype(float), observed[:, source] * belongs * reached
