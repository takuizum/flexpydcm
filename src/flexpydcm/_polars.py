"""Read polars DataFrames as pandas ones at the public entry points.

polars is optional (``flexpydcm[polars]``) and is never imported here: a polars object can only
exist once its caller has imported polars. Results are always pandas.

polars has no row labels, so the labels pandas keeps in the index are read from columns:

* a Q-matrix with one row per item may start with a string column of item names; without one, its
  rows are in item order, as for an array;
* a Q-matrix with one row per (item, option) or (item, step) starts with those two columns.

Persons are identified by their position.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import pandas as pd

__all__ = ["frame_to_pandas", "is_polars_frame", "q_to_pandas"]


def is_polars_frame(data: Any) -> bool:
    """Whether ``data`` is a polars DataFrame."""
    polars = sys.modules.get("polars")
    return polars is not None and isinstance(data, polars.DataFrame)


def frame_to_pandas(data: Any) -> Any:
    """Return a polars DataFrame as a pandas one; any other object unchanged.

    The columns go through NumPy, because ``polars.DataFrame.to_pandas`` needs pyarrow.
    Nulls become missing values.
    """
    if not is_polars_frame(data):
        return data
    return pd.DataFrame(
        {column.name: column.to_numpy() for column in data.get_columns()},
        index=pd.RangeIndex(data.height),
    )


def q_to_pandas(q_matrix: Any, *, items: Sequence[Any] | None = None, levels: int = 1) -> Any:
    """Return a polars Q-matrix as a pandas one indexed by its rows; anything else unchanged.

    Parameters
    ----------
    q_matrix : object
        The Q-matrix as given by the caller.
    items : sequence, optional
        Item names of the rows of a polars Q-matrix without a column of names (default:
        ``item1, item2, ...``, as for an array).
    levels : {1, 2}
        1 for one row per item; 2 for one row per (item, option) or (item, step), taken from
        the first two columns.

    Returns
    -------
    object
        A pandas DataFrame for a polars input, else ``q_matrix``.
    """
    if not is_polars_frame(q_matrix):
        return q_matrix
    frame = frame_to_pandas(q_matrix)
    if levels == 2:
        # With fewer columns there is no index to build: the caller reports what it needs.
        return frame.set_index(list(frame.columns[:2])) if frame.shape[1] > 2 else frame
    polars = sys.modules["polars"]
    first = q_matrix.dtypes[0] if q_matrix.width else None
    if first == polars.String or isinstance(first, polars.Categorical | polars.Enum):
        return frame.set_index(frame.columns[0])
    if items is None or len(items) != len(frame):
        items = [f"item{j + 1}" for j in range(len(frame))]
    return frame.set_axis(pd.Index(list(items)), axis=0)
