r"""Compile a :class:`~flexpydcm.Model` into padded design arrays (NumPy, built once per fit).

Every item model is written as

.. math::

    P(X_j = 1 \mid \alpha_c) = g_j^{-1}\bigl(M_j[c, :]\,\delta_j\bigr)

where :math:`M_j` is an (L, P) design matrix over all :math:`L = 2^K` attribute patterns. Items
are padded to a common number of parameters P and groups G so that estimation is vectorised
over items.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from flexpydcm.latent import HigherOrder, Independent, LogLinear
from flexpydcm.model import Model

__all__ = [
    "LINK_IDS",
    "Design",
    "attribute_patterns",
    "compile_design",
    "pattern_labels",
    "starting_delta",
]

LINK_IDS = {"identity": 0, "logit": 1, "log": 2}
"""Integer codes of the link functions used inside jit kernels."""


def attribute_patterns(n_attributes: int) -> np.ndarray:
    """Return all attribute patterns in binary counting order.

    Parameters
    ----------
    n_attributes : int
        Number of attributes K.

    Returns
    -------
    ndarray of float, shape (2**K, K)
        Rows ``000, 001, 010, ...``; the first attribute changes slowest.
    """
    return np.array(list(itertools.product([0.0, 1.0], repeat=n_attributes)))


def pattern_labels(patterns: np.ndarray) -> list[str]:
    """Return patterns as strings such as ``"101"``."""
    return ["".join(str(int(value)) for value in row) for row in patterns]


@dataclass(frozen=True, eq=False)
class Design:
    """Padded design arrays of a model.

    Attributes
    ----------
    patterns : ndarray, shape (L, K)
        Attribute patterns of the latent classes.
    M : ndarray, shape (J, L, P)
        Design matrices, zero padded.
    M_pinv : ndarray, shape (J, P, L)
        Pseudo-inverses of the design matrices.
    mask : ndarray of bool, shape (J, P)
        ``True`` for real (not padded) parameters.
    H : ndarray, shape (J, L, G)
        One-hot map from latent classes to groups that share a success probability.
    closed_form : ndarray of bool, shape (J,)
        Whether the M-step of the item is the group-wise proportion correct.
    link_id : ndarray of int, shape (J,)
        Link codes (see :data:`LINK_IDS`).
    reduced : ndarray of int, shape (J, L)
        Index of the reduced pattern (over the required attributes only) of each class.
    n_required : ndarray of int, shape (J,)
        Number of required attributes per item.
    param_names : tuple of tuple of str
        Parameter names per item.
    links, structures : tuple of str
        Link and effective structure per item.
    class_mask : ndarray of bool, shape (L,)
        ``True`` for patterns permitted by the attribute hierarchy.
    latent_kind : str
        Kernel of the latent distribution: ``"saturated"``, ``"log_linear"`` or
        ``"higher_order_free"`` / ``"_equal"`` / ``"_fixed"``.
    latent_design : ndarray, shape (L, n_latent_params)
        Design matrix of the log-linear model (no columns for other kinds).
    latent_param_names : tuple of str
        Names of the latent parameters (empty for the saturated distribution).
    latent_start : ndarray, shape (n_latent_params,)
        Starting values of the latent parameters.
    nodes, log_weights : ndarray, shape (n_points,)
        Quadrature grid of the higher-order ability (a single node for other kinds).
    item_rows : tuple of (str, str or None)
        Item name and group of every design row. An item freed across groups has one row per
        group (a *virtual item* answered only by that group); a shared item has one row with
        group ``None``.
    item_source : ndarray of int, shape (J,)
        Column of the response data behind every design row.
    item_group : ndarray of int, shape (J,)
        Group index of every design row, ``-1`` for shared items.
    group_names : tuple of str
        Groups of a multiple-group model (empty for a single population).
    """

    patterns: np.ndarray
    M: np.ndarray
    M_pinv: np.ndarray
    mask: np.ndarray
    H: np.ndarray
    closed_form: np.ndarray
    link_id: np.ndarray
    reduced: np.ndarray
    n_required: np.ndarray
    param_names: tuple[tuple[str, ...], ...]
    links: tuple[str, ...]
    structures: tuple[str, ...]
    class_mask: np.ndarray
    latent_kind: str
    latent_design: np.ndarray
    latent_param_names: tuple[str, ...]
    latent_start: np.ndarray
    nodes: np.ndarray
    log_weights: np.ndarray
    item_rows: tuple[tuple[str, str | None], ...]
    item_source: np.ndarray
    item_group: np.ndarray
    group_names: tuple[str, ...]

    @property
    def n_groups(self) -> int:
        """Number of groups (1 for a single population)."""
        return max(1, len(self.group_names))

    @property
    def n_latent_params(self) -> int:
        """Number of free parameters of the latent distribution of one group."""
        if self.latent_kind == "saturated":
            return int(self.class_mask.sum()) - 1
        return len(self.latent_param_names)

    def reduced_patterns(self, item: int) -> tuple[list[str], np.ndarray]:
        """Return the reduced pattern labels of an item and one latent class for each."""
        n_required = int(self.n_required[item])
        labels = [format(g, f"0{n_required}b") for g in range(2**n_required)]
        classes = np.array([int(np.argmax(self.reduced[item] == g)) for g in range(len(labels))])
        return labels, classes


def _subsets(n_required: int) -> list[tuple[int, ...]]:
    """All subsets of the required attributes, by size then lexicographically."""
    return [
        subset
        for size in range(n_required + 1)
        for subset in itertools.combinations(range(n_required), size)
    ]


def structure_columns(alpha: np.ndarray, structure: str) -> np.ndarray:
    r"""Return the design matrix of an item structure.

    Parameters
    ----------
    alpha : ndarray, shape (n_rows, K*)
        Patterns of the required attributes.
    structure : {"saturated", "conjunctive", "disjunctive", "additive"}

    Returns
    -------
    ndarray, shape (n_rows, n_params)
        Columns :math:`\prod_{k \in S}\alpha_k` for all subsets S (saturated), :math:`1,
        \prod_k\alpha_k` (conjunctive), :math:`1, 1 - \prod_k(1 - \alpha_k)` (disjunctive) or
        :math:`1, \alpha_1, \dots, \alpha_{K^*}` (additive).
    """
    n_rows, n_required = alpha.shape
    if structure == "saturated":
        return np.stack(
            [alpha[:, list(subset)].prod(axis=1) for subset in _subsets(n_required)], axis=1
        )
    if structure == "conjunctive":
        return np.stack([np.ones(n_rows), alpha.prod(axis=1)], axis=1)
    if structure == "disjunctive":
        return np.stack([np.ones(n_rows), 1 - (1 - alpha).prod(axis=1)], axis=1)
    return np.column_stack([np.ones(n_rows), alpha])


def compile_design(spec: Model) -> Design:
    """Build the design arrays of a model specification."""
    free = set(spec.free_items)
    rows: list[tuple[str, str | None]] = []
    source: list[int] = []
    item_group: list[int] = []
    for j, name in enumerate(spec.item_names):
        if name in free:
            rows += [(name, group) for group in spec.group_names]
            source += [j] * len(spec.group_names)
            item_group += list(range(len(spec.group_names)))
        else:
            rows.append((name, None))
            source.append(j)
            item_group.append(-1)
    item_models = [spec.items[j][1] for j in source]
    Q = spec.q_matrix[source]
    J, K = Q.shape
    patterns = attribute_patterns(K)
    L = patterns.shape[0]
    columns: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    reduced: list[np.ndarray] = []
    param_names: list[tuple[str, ...]] = []
    structures: list[str] = []
    for j, item_model in enumerate(item_models):
        required = np.flatnonzero(Q[j])
        n_required = len(required)
        alpha = patterns[:, required]
        names = [spec.attribute_names[k] for k in required]
        reduced_index = (alpha @ (2 ** np.arange(n_required - 1, -1, -1))).astype(int)
        # With a single required attribute every structure is the same two-group model.
        structure = item_model.structure if n_required > 1 else "saturated"
        design = structure_columns(alpha, structure)
        if structure == "saturated":
            subsets = _subsets(n_required)
            labels = ["intercept"] + [":".join(names[i] for i in s) for s in subsets[1:]]
            group = reduced_index
        elif structure == "conjunctive":
            labels = ["intercept", ":".join(names)]
            group = design[:, 1].astype(int)
        elif structure == "disjunctive":
            labels = ["intercept", "|".join(names)]
            group = design[:, 1].astype(int)
        else:  # additive
            labels = ["intercept", *names]
            group = reduced_index
        columns.append(design)
        groups.append(group)
        reduced.append(reduced_index)
        param_names.append(tuple(labels))
        structures.append(structure)

    P = max(design.shape[1] for design in columns)
    G = max(int(group.max()) + 1 for group in groups)
    M = np.zeros((J, L, P))
    M_pinv = np.zeros((J, P, L))
    mask = np.zeros((J, P), dtype=bool)
    H = np.zeros((J, L, G))
    for j, (design, group) in enumerate(zip(columns, groups, strict=True)):
        n_params = design.shape[1]
        M[j, :, :n_params] = design
        M_pinv[j, :n_params, :] = np.linalg.pinv(design)
        mask[j, :n_params] = True
        H[j, np.arange(L), group] = 1.0

    links = tuple(item_model.link for item_model in item_models)
    return Design(
        patterns=patterns,
        M=M,
        M_pinv=M_pinv,
        mask=mask,
        H=H,
        closed_form=np.array([structure != "additive" for structure in structures]),
        link_id=np.array([LINK_IDS[link] for link in links]),
        reduced=np.stack(reduced),
        n_required=Q.sum(axis=1),
        param_names=tuple(param_names),
        links=links,
        structures=tuple(structures),
        **_compile_latent(spec, patterns),
        item_rows=tuple(rows),
        item_source=np.array(source, dtype=int),
        item_group=np.array(item_group, dtype=int),
        group_names=spec.group_names,
    )


HIGHER_ORDER_BOUNDS = (-6.0, 6.0)
"""Range of the quadrature grid of the higher-order ability."""


def _compile_latent(spec: Model, patterns: np.ndarray) -> dict[str, Any]:
    """Build the arrays of the latent distribution and the attribute hierarchy."""
    L, K = patterns.shape
    names = spec.attribute_names
    class_mask = np.ones(L, dtype=bool)
    for prerequisite, attribute in spec.prerequisites:
        class_mask &= patterns[:, names.index(attribute)] <= patterns[:, names.index(prerequisite)]

    latent = spec.latent
    latent_design = np.zeros((L, 0))
    param_names: tuple[str, ...] = ()
    start = np.zeros(0)
    nodes, log_weights = np.zeros(1), np.zeros(1)
    if isinstance(latent, Independent | LogLinear):
        kind = "log_linear"
        max_order = 1 if isinstance(latent, Independent) else latent.max_order
        subsets = [
            subset
            for size in range(1, max_order + 1)
            for subset in itertools.combinations(range(K), size)
        ]
        latent_design = np.stack([patterns[:, list(s)].prod(axis=1) for s in subsets], axis=1)
        param_names = tuple(":".join(names[k] for k in subset) for subset in subsets)
        start = np.zeros(len(subsets))
    elif isinstance(latent, HigherOrder):
        kind = f"higher_order_{latent.slopes}"
        intercepts = tuple(f"intercept[{name}]" for name in names)
        slopes: tuple[str, ...] = {
            "free": tuple(f"slope[{name}]" for name in names),
            "equal": ("slope",),
            "fixed": (),
        }[latent.slopes]
        param_names = intercepts + slopes
        start = np.concatenate([np.zeros(K), np.ones(len(slopes))])
        nodes = np.linspace(*HIGHER_ORDER_BOUNDS, latent.n_points)
        log_density = -0.5 * nodes**2
        log_weights = log_density - np.log(np.exp(log_density).sum())
    else:
        kind = "saturated"
    return {
        "class_mask": class_mask,
        "latent_kind": kind,
        "latent_design": latent_design,
        "latent_param_names": param_names,
        "latent_start": start,
        "nodes": nodes,
        "log_weights": log_weights,
    }


def _apply_link(probability: float, link: str) -> float:
    if link == "logit":
        return float(np.log(probability) - np.log1p(-probability))
    if link == "log":
        return float(np.log(probability))
    return float(probability)


def starting_delta(design: Design, *, low: Any = 0.2, high: Any = 0.8) -> np.ndarray:
    """Return item parameters interpolating between two success probabilities.

    Examinees mastering none / all of the required attributes succeed with probability
    ``low`` / ``high``; partial mastery is interpolated additively on the link scale. Used for
    EM starting values and for simulation from guessing and slip values.

    Parameters
    ----------
    design : Design
        Compiled design.
    low, high : float or array-like of shape (J,)
        Success probabilities without any / with all required attributes.

    Returns
    -------
    ndarray, shape (J, P)
    """
    J = design.mask.shape[0]
    low = np.broadcast_to(np.asarray(low, dtype=float), (J,))
    high = np.broadcast_to(np.asarray(high, dtype=float), (J,))
    delta = np.zeros(design.mask.shape)
    for j in range(J):
        lower = _apply_link(low[j], design.links[j])
        upper = _apply_link(high[j], design.links[j])
        delta[j, 0] = lower
        if design.structures[j] in ("conjunctive", "disjunctive"):
            delta[j, 1] = upper - lower
        else:
            n_required = int(design.n_required[j])
            delta[j, 1 : n_required + 1] = (upper - lower) / n_required
    return delta
