"""Validate response data against a model specification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

__all__ = ["prepare_responses"]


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
