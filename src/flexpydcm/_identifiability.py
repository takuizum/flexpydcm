r"""Identifiability of the Q-matrix (Shell layer).

The Q-matrix :math:`Q` (:math:`J \times K`), the item parameters and the class proportions are
*strictly* identifiable when no other Q-matrix (up to a permutation of its columns) and
parameters give the same distribution of the responses, and *generically* identifiable when this
holds except on a set of parameters of measure zero (Gu & Xu, 2021). Rows without attributes are
ignored (Gu & Xu, 2021, Proposition 1).

Conditions of Gu & Xu (2021), with all class proportions positive and :math:`1 - s_j > g_j`:

A. *Completeness*: :math:`Q` contains the identity, :math:`Q = (I_K^\top, Q^{*\top})^\top` after
   a permutation of the rows.
B. *Distinctness*: the columns of :math:`Q^*` are distinct.
C. *Repetition*: every attribute is required by at least three items.
D. *Double generic completeness*: :math:`Q = (Q_1^\top, Q_2^\top, Q'^\top)^\top` after a
   permutation of the rows, with :math:`Q_1` and :math:`Q_2` square matrices that have ones on
   the diagonal after a permutation of their rows (any off-diagonal entries).
E. *Generic repetition*: every column of :math:`Q'` contains a one.

Results used:

* DINA and DINO (Theorem 1): strictly identifiable if and only if A, B and C hold.
* DINA and DINO, generic (Theorem 2 and Proposition 2): A is necessary; not identifiable when an
  attribute is required by one item. When an attribute is required by two items, the unit
  vector :math:`e_k` and :math:`(1, v)`, with :math:`Q^*` the other rows without the attribute:
  not identifiable if :math:`v = \mathbf 1`; identifiable if :math:`v = \mathbf 0` and
  :math:`Q^*` satisfies A, B and C or contains two identity matrices. For two attributes these
  cases are exhaustive.
* General models such as the G-DINA model (Theorems 3 to 5 and Proposition 3): A, B and C are
  necessary for strict identifiability (the DINA model is a special case); C and generic
  completeness (one square submatrix with ones on the diagonal) are necessary for generic
  identifiability, D and E are sufficient, and necessary for two attributes.

Where the theorems decide nothing, the answer is ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from flexpydcm._polars import is_polars_frame, q_to_pandas
from flexpydcm.errors import SpecificationError

__all__ = ["QMatrixIdentifiability", "check_identifiability"]

IdentifiabilityModel = Literal["dina", "general"]


@dataclass(frozen=True)
class QMatrixIdentifiability:
    """Result of :func:`check_identifiability`.

    Attributes
    ----------
    strict : bool or None
        Whether the Q-matrix and the parameters are strictly identifiable; ``None`` when the
        conditions decide nothing (``model="general"`` with the necessary conditions met).
    generic : bool or None
        Whether they are generically identifiable; ``None`` when the conditions decide nothing.
    conditions : dict of str to bool
        ``completeness`` (A), ``distinctness`` (B), ``repetition`` (C) and, for
        ``model="general"``, ``generic_completeness`` and ``double_generic_completeness`` (D
        and E together).
    """

    strict: bool | None
    generic: bool | None
    conditions: dict[str, bool]


def _identity_rows(q: np.ndarray) -> list[int] | None:
    """First row equal to every unit vector, or ``None`` if one is missing (Condition A)."""
    single = q.sum(axis=1) == 1
    rows = []
    for k in range(q.shape[1]):
        found = np.flatnonzero(single & (q[:, k] == 1))
        if len(found) == 0:
            return None
        rows.append(int(found[0]))
    return rows


def _strict_conditions(q: np.ndarray) -> tuple[bool, bool, bool]:
    """Conditions A, B and C of Gu & Xu (2021, Theorem 1)."""
    n_attributes = q.shape[1]
    repetition = bool((q.sum(axis=0) >= 3).all())
    identity = _identity_rows(q)
    if identity is None:
        return False, False, repetition
    rest = np.delete(q, identity, axis=0)
    distinct = len({tuple(column) for column in rest.T}) == n_attributes
    return True, distinct, repetition


def _matched(q: np.ndarray, copies: int) -> bool:
    """Whether every attribute can be given ``copies`` items that require it, all distinct."""
    if q.shape[0] < copies * q.shape[1]:
        return False
    graph = csr_matrix(np.tile(q, (1, copies)))  # items x (attribute copies)
    matching = maximum_bipartite_matching(graph, perm_type="row")
    return bool((matching >= 0).all())


def _double_generic_completeness(q: np.ndarray) -> bool:
    """Conditions D and E: two disjoint generically complete blocks, the rest covers all.

    Every attribute needs a witness among the remaining rows; the witnesses are searched depth
    first (one row may serve several attributes), and the other rows must give two distinct
    items to every attribute.
    """
    n_items, n_attributes = q.shape
    seen: set[frozenset[int]] = set()

    def search(attribute: int, witnesses: frozenset[int]) -> bool:
        if witnesses in seen:
            return False
        others = np.array(sorted(set(range(n_items)) - witnesses), dtype=int)
        if not _matched(q[others], 2):
            seen.add(witnesses)
            return False
        while attribute < n_attributes and any(q[j, attribute] for j in witnesses):
            attribute += 1
        if attribute == n_attributes:
            return True
        for j in np.flatnonzero(q[:, attribute]):
            if search(attribute + 1, witnesses | {int(j)}):
                return True
        seen.add(witnesses)
        return False

    return search(0, frozenset())


def _dina_generic(q: np.ndarray) -> bool | None:
    """Decide generic identifiability under the DINA model when A, B and C do not all hold."""
    n_attributes = q.shape[1]
    complete, distinct, _ = _strict_conditions(q)
    counts = q.sum(axis=0)
    if not complete or (counts == 1).any():
        return False
    if n_attributes == 2 and not distinct and (counts >= 3).all():
        return False
    decided: bool | None = None if n_attributes > 2 else False
    for k in np.flatnonzero(counts == 2):
        items = np.flatnonzero(q[:, k])
        v = np.delete(q[items], k, axis=1)
        v = v[v.sum(axis=1) > 0]  # the row that is not the unit vector, if any
        rest = np.delete(np.delete(q, items, axis=0), k, axis=1)
        if len(v) == 1 and v.all():
            return False  # Theorem 2 (a)
        if len(v) == 0:  # Theorem 2 (b): both items require only this attribute
            if n_attributes == 1:
                continue
            twice = all((rest[rest.sum(axis=1) == 1].sum(axis=0) >= 2).tolist())
            if all(_strict_conditions(rest)) or twice:
                decided = True
    return decided


def check_identifiability(
    q_matrix: Any, *, model: IdentifiabilityModel = "dina"
) -> QMatrixIdentifiability:
    r"""Check the conditions for the identifiability of a Q-matrix (Gu & Xu, 2021).

    For the DINA and DINO models the Q-matrix, the slip and guessing parameters and the class
    proportions are strictly identifiable if and only if, after a permutation of the rows,

    .. math::

        Q = \begin{pmatrix} I_K \\ Q^* \end{pmatrix}

    (completeness), the columns of :math:`Q^*` are distinct (distinctness) and every attribute
    is required by at least three items (repetition). For general models (``model="general"``:
    G-DINA and other models with more than two parameters per item) these conditions are
    necessary, and generic identifiability holds when
    :math:`Q = (Q_1^\top, Q_2^\top, Q'^\top)^\top` with ones on the diagonals of the square
    matrices :math:`Q_1` and :math:`Q_2` and a one in every column of :math:`Q'`. See the
    module docstring for the complete list of results. The class proportions are assumed
    positive and unrestricted (no attribute hierarchy).

    Parameters
    ----------
    q_matrix : array-like or DataFrame, shape (n_items, n_attributes)
        Entries 0 or 1, one row per item. The rows of the options of multiple-choice items
        (:meth:`Model.mc_dina`) or of the steps of sequential items
        (:meth:`Model.sequential`) are not items, so the theorems do not apply to them.
    model : {"dina", "general"}
        ``"dina"`` for the DINA and DINO models, ``"general"`` for the others.

    Returns
    -------
    QMatrixIdentifiability
        ``strict``, ``generic`` (``None`` where the theorems decide nothing) and
        ``conditions``.

    Raises
    ------
    SpecificationError
        If ``model`` is unknown, ``q_matrix`` is not a matrix of 0 and 1 with at least one
        attribute, or it has several rows per item: a DataFrame with an (item, option) or
        (item, step) index, or a polars DataFrame whose column of item names has repeated names.
    """
    if model not in get_args(IdentifiabilityModel):
        raise SpecificationError(f"Unknown model={model!r}; use 'dina' or 'general'.")
    frame = q_to_pandas(q_matrix)
    if isinstance(frame, pd.DataFrame) and (
        isinstance(frame.index, pd.MultiIndex)
        or (is_polars_frame(q_matrix) and frame.index.has_duplicates)
    ):
        raise SpecificationError(
            "check_identifiability() needs a q_matrix with one row per item; the conditions do not "
            "apply to the rows of a multiple-choice (item, option) or sequential (item, step) "
            "q_matrix."
        )
    q = np.asarray(frame)
    if q.ndim != 2 or q.shape[1] == 0 or not np.isin(q, (0, 1)).all():
        raise SpecificationError("q_matrix must be a matrix of 0 and 1 with attributes.")
    q = q.astype(int)
    q = q[q.sum(axis=1) > 0]
    complete, distinct, repetition = _strict_conditions(q)
    conditions = {"completeness": complete, "distinctness": distinct, "repetition": repetition}
    strict = complete and distinct and repetition
    if model == "dina":
        return QMatrixIdentifiability(strict, True if strict else _dina_generic(q), conditions)
    generically_complete = _matched(q, 1)
    double = generically_complete and repetition and _double_generic_completeness(q)
    conditions |= {
        "generic_completeness": generically_complete,
        "double_generic_completeness": double,
    }
    generic: bool | None
    if double:
        generic = True
    elif not repetition or not generically_complete or q.shape[1] == 2:
        generic = False
    else:
        generic = None
    return QMatrixIdentifiability(None if strict else False, generic, conditions)
