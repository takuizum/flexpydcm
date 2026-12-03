"""Multiple-comparison adjustment of p-values (Shell layer)."""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np

from flexpydcm.errors import SpecificationError

__all__ = ["PAdjust", "adjust_p", "check_p_adjust"]

PAdjust = Literal["holm", "BH", "none"]


def check_p_adjust(method: str) -> None:
    """Raise :class:`SpecificationError` for an unknown adjustment method."""
    if method not in get_args(PAdjust):
        raise SpecificationError(f"Unknown p_adjust={method!r}; use 'holm', 'BH' or 'none'.")


def adjust_p(p: np.ndarray, method: PAdjust) -> np.ndarray:
    r"""Adjust p-values for multiple tests, as R's ``p.adjust`` (NaN entries are left out).

    With the sorted p-values :math:`p_{(1)} \le \dots \le p_{(m)}`:

    - ``"holm"`` (Holm, 1979): :math:`\tilde p_{(i)} = \max_{k \le i} \min\{1, (m - k + 1)
      p_{(k)}\}`;
    - ``"BH"`` (Benjamini & Hochberg, 1995): :math:`\tilde p_{(i)} = \min_{k \ge i}
      \min\{1, \tfrac{m}{k} p_{(k)}\}`;
    - ``"none"``: unchanged.
    """
    check_p_adjust(method)
    p = np.asarray(p, dtype=float)
    if method == "none":
        return p.copy()
    adjusted = np.full(p.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    m = finite.size
    if m == 0:
        return adjusted
    order = finite[np.argsort(p[finite], kind="stable")]
    ranks = np.arange(1, m + 1)
    if method == "holm":
        values = np.maximum.accumulate((m - ranks + 1) * p[order])
    else:
        values = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    adjusted[order] = np.minimum(values, 1.0)
    return adjusted
