"""Validate response data against a model specification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from flexpydcm._design import Design
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

__all__ = ["expand_responses", "prepare_groups", "prepare_responses"]


def prepare_responses(
    spec: Model, data: Any, *, item_names: Sequence[str] | None = None
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Return responses in model item order with an observed-entry mask.

    Parameters
    ----------
    spec : Model
        Model specification.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing.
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
        If the columns are not exactly the model's items or a response is not 0, 1 or NaN.
    """
    if isinstance(data, pd.DataFrame):
        frame = data.set_axis(data.columns.astype(str), axis=1)
    else:
        values = np.asarray(data, dtype=float)
        if values.ndim != 2:
            raise SpecificationError("data must be a (persons × items) table.")
        names = spec.item_names if item_names is None else [str(name) for name in item_names]
        if len(names) != values.shape[1]:
            raise SpecificationError(
                f"data has {values.shape[1]} columns, but {len(names)} item names."
            )
        frame = pd.DataFrame(values, columns=list(names))
    if set(frame.columns) != set(spec.item_names) or frame.shape[1] != spec.n_items:
        raise SpecificationError("The columns of data must be exactly the model's items.")
    try:
        values = frame[list(spec.item_names)].to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise SpecificationError("Responses must be numeric (0, 1 or NaN).") from error
    observed = ~np.isnan(values)
    responses = np.where(observed, values, 0.0)
    if not np.isin(responses, (0.0, 1.0)).all():
        raise SpecificationError("Responses must be 0, 1 or NaN.")
    return responses, observed.astype(float), frame.index


def prepare_groups(spec: Model, group: Any, n_persons: int) -> np.ndarray:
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

    Returns
    -------
    ndarray of int, shape (n_persons,)
        Indices into ``spec.group_names`` (all 0 for a single population).

    Raises
    ------
    SpecificationError
        If ``group`` is missing or given when it should not be, has the wrong length, contains
        an unknown label, or a group has no persons.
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
    unknown = sorted(set(labels) - set(names))
    if unknown:
        raise SpecificationError(
            f"Unknown groups: {', '.join(unknown)}; the model has {', '.join(names)}."
        )
    index = np.array([names.index(label) for label in labels], dtype=int)
    empty = [name for g, name in enumerate(names) if not (index == g).any()]
    if empty:
        raise SpecificationError(f"No persons in group {', '.join(empty)}.")
    return index


def expand_responses(
    design: Design, responses: np.ndarray, observed: np.ndarray, group_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map responses in model item order to the design rows.

    A virtual item of a group (an item freed across groups) is observed only for the persons
    of that group.

    Returns
    -------
    responses, observed : ndarray, shape (n_persons, n_design_rows)
    """
    source = design.item_source
    belongs = (design.item_group < 0) | (design.item_group == group_index[:, None])
    return responses[:, source], observed[:, source] * belongs
