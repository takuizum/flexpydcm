r"""Compile a :class:`~flexpydcm.Model` into padded design arrays (NumPy, built once per fit).

Every item model is written as

.. math::

    P(X_j = 1 \mid \alpha_c) = g_j^{-1}\bigl(M_j[c, :]\,\delta_j\bigr)

where :math:`M_j` is an (L, P) design matrix over all :math:`L = \prod_k M_k` attribute patterns
(:math:`L = 2^K` for binary attributes). Items
are padded to a common number of parameters P and groups G so that estimation is vectorised
over items.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from flexpydcm.errors import SpecificationError
from flexpydcm.items import ItemModel, OptionGroups
from flexpydcm.latent import BayesNet, HigherOrder, Independent, LogLinear, Tetrachoric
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


def attribute_patterns(levels: int | tuple[int, ...]) -> np.ndarray:
    """Return all attribute patterns in counting order.

    Parameters
    ----------
    levels : int or tuple of int
        Number of binary attributes K, or the number of levels :math:`M_k` of every attribute.

    Returns
    -------
    ndarray of float, shape (prod M_k, K)
        Rows ``000, 001, 010, ...`` (``00, 01, 02, 10, ...`` with three levels); the first
        attribute changes slowest.
    """
    sizes = (2,) * levels if isinstance(levels, int) else levels
    rows = list(itertools.product(*(range(m) for m in sizes)))
    return np.array(rows, dtype=float).reshape(len(rows), len(sizes))


def pattern_labels(patterns: np.ndarray) -> list[str]:
    """Return patterns as strings such as ``"101"``."""
    return ["".join(str(int(value)) for value in row) for row in patterns]


@dataclass(frozen=True, eq=False)
class Design:
    r"""Padded design arrays of a model.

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
    reduced_labels : tuple of tuple of str
        Labels of the reduced patterns of every item: the indicators :math:`1\{\alpha_k \ge
        q_{jk}\}` of the required attributes (their levels for :class:`GDM` and
        :class:`SPCDM` items).
    n_required : ndarray of int, shape (J,)
        Number of required attributes per item.
    param_names : tuple of tuple of str
        Parameter names per item.
    links, structures : tuple of str
        Link and effective structure per item.
    class_mask : ndarray of bool, shape (L,)
        ``True`` for patterns permitted by the attribute hierarchy.
    latent_kind : str
        Kernel of the latent distribution: ``"saturated"``, ``"log_linear"``,
        ``"higher_order_free"`` / ``"_equal"`` / ``"_fixed"``, ``"bayes_net"``,
        ``"tetrachoric_unstructured"`` or ``"tetrachoric_one_factor_free"`` / ``"_equal"``.
    latent_design : ndarray, shape (L, n_columns)
        Design matrix of the log-linear model; for the higher-order model the indicators
        :math:`1\{\alpha_{ck} \ge m\}` of its steps; for the Bayesian network its signed
        design (no columns for other kinds).
    latent_param_names : tuple of str
        Names of the latent parameters (empty for the saturated distribution).
    latent_report_names : tuple of str
        Names of the parameters reported in ``FitResult.latent``: the latent parameters, or
        for the tetrachoric model the thresholds and the correlations or loadings that they
        map to (see :func:`flexpydcm._core.latent_report`).
    latent_start : ndarray, shape (n_latent_params,)
        Starting values of the latent parameters.
    nodes, log_weights : ndarray, shape (n_points,)
        Quadrature grid of the higher-order ability or of the factor of the one-factor
        tetrachoric model; Gauss-Legendre points on (0, 1) for the unstructured tetrachoric
        model (a single node for other kinds).
    item_rows : tuple of (str, str or None)
        Item name and group of every design row. An item freed across groups has one row per
        group (a *virtual item* answered only by that group); a shared item has one row with
        group ``None``.
    item_source : ndarray of int, shape (J,)
        Column of the response data behind every design row.
    item_step : ndarray of int, shape (J,)
        Step :math:`h` of every design row: the row is the binary response
        :math:`1\{X \ge h\}`, observed when :math:`X \ge h - 1` (1 for binary items; see
        :meth:`Model.sequential`).
    sequential : bool
        Whether the model is sequential (tables then have a ``step`` column).
    option_sets : tuple of tuple of tuple of int
        For a step of a multiple-choice item (structure ``"grouped"``, see
        :meth:`Model.mc_dina`), the option positions coded for each of its groups; empty for
        other rows.
    item_group : ndarray of int, shape (J,)
        Group index of every design row, ``-1`` for shared items.
    group_names : tuple of str
        Groups of a multiple-group model (empty for a single population).
    entry_column : ndarray of int, shape (J, P)
        Free parameter :math:`\phi_f` behind every item parameter, ``-1`` for a fixed or
        padded one. Equal parameters share a column.
    item_offset : ndarray, shape (J, P)
        Values of the fixed item parameters (0 elsewhere), so that
        :math:`\delta = A\phi + b` with :attr:`item_map` :math:`A` and this :math:`b`.
    free_entries : ndarray of int, shape (F, 2)
        (design row, parameter) of the first item parameter of every free parameter.
    constrained : ndarray of bool, shape (J,)
        Items with a fixed parameter or a parameter equal to another item's.
    monotone : ndarray of bool, shape (J,)
        Items whose success probabilities are constrained to be monotone.
    component_names : tuple of str
        Components of a mixture model (see :meth:`Model.with_mixture`); empty otherwise. The
        latent classes are then the pairs (component, pattern), component-major: ``patterns``,
        ``class_mask`` and the class axes of ``M``, ``H`` and ``reduced`` repeat the arrays
        of one population for every component, and the rows of an item freed across groups
        are its virtual items in every component.
    relevance : ndarray of float, shape (J, L), optional
        For a mixture model, 1 where a design row applies to a class: a virtual item only in
        the classes of its component, a shared item in all. ``None`` (all 1) otherwise.
    level_effects : ndarray of bool, shape (J,)
        Items with effects of the levels of the required attributes (:class:`SPCDM`,
        :class:`FAM`).
    level_shares : ndarray, shape (J, L, K)
        For those items, the position of every class's level of every required attribute
        between the baseline (0) and the highest level (1), used for starting values; 0
        elsewhere.
    lower_sets, upper_sets : ndarray, shape (J, S, G)
        Indicators of the lower and upper sets of the partial order of every monotone item's
        groups (one row per set; rows of zeros pad). A group :math:`g` is below :math:`h`
        when every required attribute has at most the level (or the indicator) in
        :math:`g` that it has in :math:`h`. ``S`` is 0 when no item is monotone.
    shared_latent : ndarray of int, shape (n_groups, n_latent), or None
        Free parameter behind every latent parameter of every group when the groups share some
        (:meth:`flexpydcm.Model.with_common_ability`); -1 for a parameter fixed at 0. ``None``
        when every group has its own.
    """

    patterns: np.ndarray
    M: np.ndarray
    M_pinv: np.ndarray
    mask: np.ndarray
    H: np.ndarray
    closed_form: np.ndarray
    link_id: np.ndarray
    reduced: np.ndarray
    reduced_labels: tuple[tuple[str, ...], ...]
    n_required: np.ndarray
    param_names: tuple[tuple[str, ...], ...]
    links: tuple[str, ...]
    structures: tuple[str, ...]
    class_mask: np.ndarray
    latent_kind: str
    latent_design: np.ndarray
    latent_param_names: tuple[str, ...]
    latent_report_names: tuple[str, ...]
    latent_start: np.ndarray
    nodes: np.ndarray
    log_weights: np.ndarray
    item_rows: tuple[tuple[str, str | None], ...]
    item_source: np.ndarray
    item_step: np.ndarray
    sequential: bool
    option_sets: tuple[tuple[tuple[int, ...], ...], ...]
    item_group: np.ndarray
    group_names: tuple[str, ...]
    entry_column: np.ndarray
    item_offset: np.ndarray
    free_entries: np.ndarray
    constrained: np.ndarray
    monotone: np.ndarray
    lower_sets: np.ndarray
    upper_sets: np.ndarray
    level_effects: np.ndarray
    level_shares: np.ndarray
    component_names: tuple[str, ...] = ()
    relevance: np.ndarray | None = None
    shared_latent: np.ndarray | None = None

    @property
    def n_components(self) -> int:
        """Number of mixture components (1 without a mixture)."""
        return max(1, len(self.component_names))

    @property
    def n_patterns(self) -> int:
        """Number of attribute patterns (classes per mixture component)."""
        return int(self.patterns.shape[0]) // self.n_components

    @property
    def item_relevance(self) -> np.ndarray:
        """Return :attr:`relevance`, or ones of shape (J, L) without a mixture."""
        if self.relevance is None:
            return np.ones(self.M.shape[:2])
        return self.relevance

    @property
    def n_free_item_params(self) -> int:
        """Number of free item parameters :math:`F`."""
        return len(self.free_entries)

    @property
    def has_constraints(self) -> bool:
        """Whether any item parameter is fixed or equal to another."""
        return bool(self.constrained.any())

    @property
    def item_map(self) -> np.ndarray:
        r"""Matrix :math:`A`, shape (J * P, F), with :math:`\delta = A\phi + b` (flattened)."""
        columns = self.entry_column.ravel()
        item_map = np.zeros((columns.size, self.n_free_item_params))
        rows = np.flatnonzero(columns >= 0)
        item_map[rows, columns[rows]] = 1.0
        return item_map

    @property
    def n_groups(self) -> int:
        """Number of groups (1 for a single population)."""
        return max(1, len(self.group_names))

    @property
    def n_latent_params(self) -> int:
        """Number of parameters of the latent distribution of one group."""
        if self.latent_kind == "saturated":
            return int(self.class_mask.sum()) - 1
        return len(self.latent_param_names)

    @property
    def n_free_latent_params(self) -> int:
        """Number of free parameters of the latent distributions of all groups."""
        if self.shared_latent is None:
            return self.n_groups * self.n_latent_params
        return int(self.shared_latent.max()) + 1

    @property
    def latent_entry(self) -> np.ndarray:
        """Free parameter behind every latent parameter, (n_groups, n_latent); -1 if fixed at 0.

        Not for the saturated distribution, whose kernel parameters are log proportions.
        """
        if self.shared_latent is not None:
            return self.shared_latent
        return np.arange(self.n_free_latent_params).reshape(self.n_groups, -1)

    @property
    def free_latent_entries(self) -> tuple[np.ndarray, np.ndarray]:
        """Group and position of the first latent parameter with every free value."""
        entry = self.latent_entry
        _, first = np.unique(
            np.where(entry < 0, entry.max(initial=0) + 1, entry), return_index=True
        )
        rows, columns = np.unravel_index(first[: self.n_free_latent_params], entry.shape)
        return rows, columns

    @property
    def free_latent_labels(self) -> list[tuple[str | None, str]]:
        """Group (``None`` if shared, or without groups) and name of every free latent parameter."""
        entry = self.latent_entry
        groups = self.group_names or (None,)
        return [
            (
                None if (entry == entry[g, p]).sum() > 1 else groups[g],
                self.latent_param_names[p],
            )
            for g, p in zip(*self.free_latent_entries, strict=True)
        ]

    @property
    def latent_map(self) -> np.ndarray | None:
        """Matrix from the free to all latent parameters, (n_groups, n_latent, F), if shared."""
        if self.shared_latent is None:
            return None
        latent_map: np.ndarray = (
            self.shared_latent[:, :, None] == np.arange(self.n_free_latent_params)
        ).astype(float)
        return latent_map

    def n_options(self, row: int) -> int:
        """Return the number of options of the multiple-choice item of a row (0 otherwise)."""
        if not self.option_sets[row]:
            return 0
        return int(self.item_step[self.item_source == self.item_source[row]].max()) + 1

    def reduced_patterns(self, item: int) -> tuple[list[str], np.ndarray]:
        """Return the reduced pattern labels of an item and one latent class for each."""
        labels = list(self.reduced_labels[item])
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


def level_sets(n_levels: int, required: int, rule: str) -> list[tuple[int, ...]]:
    r"""Return the sets of levels that share an effect, for one required attribute.

    Level 0 is the baseline. With ``"ignore"`` every level :math:`1, \dots, M - 1` has its own
    effect (sp-CDM, fA-M). With ``"maximum"`` the levels from :math:`q` up share the effect of
    level :math:`q` (max-fA-M, de la Torre, Qiu & Santos, 2025, Eq. 10). With ``"minimum"``
    the levels below :math:`q` share the baseline and every level from :math:`q` up has its own
    effect (min-fA-M, Eq. 9).

    Parameters
    ----------
    n_levels : int
        Number of levels :math:`M` of the attribute.
    required : int
        Required level :math:`q \ge 1`.
    rule : {"ignore", "minimum", "maximum"}

    Returns
    -------
    list of tuple of int
        The sets, each with an indicator :math:`I[\alpha \in \text{set}]` in the design.
    """
    if rule == "maximum":
        return [(m,) for m in range(1, required)] + [tuple(range(required, n_levels))]
    if rule == "minimum":
        return [(m,) for m in range(required, n_levels)]
    return [(m,) for m in range(1, n_levels)]


def level_columns(
    levels: np.ndarray, sets: list[list[tuple[int, ...]]], *, interactions: bool = True
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    r"""Return the design matrix of level effects over the levels of the required attributes.

    The columns are :math:`\prod_{k \in S} I[\alpha_k \in s_k]` for every subset :math:`S`
    of the required attributes (by size, then lexicographically; only the subsets of up to one
    attribute without interactions) and every choice of a set of levels :math:`s_k` of each
    attribute in :math:`S` (the last attribute changes fastest); the empty subset is the
    intercept. With every level in a set of its own and the interactions, these are the
    columns of the sp-CDM (de la Torre, Qiu & Santos, 2025, Eq. 1); without the interactions,
    of the fA-M (Eq. 8).

    Parameters
    ----------
    levels : ndarray, shape (n_rows, K*)
        Levels of the required attributes.
    sets : list of list of tuple of int
        Sets of levels of every required attribute (see :func:`level_sets`).
    interactions : bool
        Whether to include the products over two or more attributes.

    Returns
    -------
    design : ndarray, shape (n_rows, n_params)
    effects : list of tuple of int
        Set of every attribute in the column, counted from 1 (0 for the attributes outside its
        subset).
    """
    n_rows, n_required = levels.shape
    columns: list[np.ndarray] = []
    effects: list[tuple[int, ...]] = []
    subsets = _subsets(n_required)
    if not interactions:
        subsets = [subset for subset in subsets if len(subset) <= 1]
    for subset in subsets:
        for chosen in itertools.product(*(range(len(sets[k])) for k in subset)):
            column = np.ones(n_rows)
            effect = [0] * n_required
            for k, s in zip(subset, chosen, strict=True):
                column = column * np.isin(levels[:, k], sets[k][s])
                effect[k] = s + 1
            columns.append(column)
            effects.append(tuple(effect))
    return np.stack(columns, axis=1), effects


def level_label(name: str, n_levels: int, levels: tuple[int, ...]) -> str:
    """Name of the indicator of a set of levels: ``A``, ``A=1`` or ``A>=2``."""
    if n_levels == 2:
        return name
    if len(levels) == 1:
        return f"{name}={levels[0]}"
    return f"{name}>={levels[0]}"


@dataclass(frozen=True)
class ItemColumns:
    """Design of one item over the attribute patterns (see :func:`item_columns`)."""

    design: np.ndarray
    group: np.ndarray
    reduced: np.ndarray
    reduced_labels: tuple[str, ...]
    param_names: tuple[str, ...]
    structure: str
    radix: tuple[int, ...]
    shares: np.ndarray


def item_columns(
    item_model: ItemModel,
    required_levels: np.ndarray,
    attribute_names: tuple[str, ...],
    levels: tuple[int, ...],
    patterns: np.ndarray,
) -> ItemColumns:
    """Return the design matrix of an item model for one row of the Q-matrix.

    Parameters
    ----------
    item_model : ItemModel
    required_levels : ndarray of int, shape (K,)
        Row of the Q-matrix.
    attribute_names : tuple of str
    levels : tuple of int
        Number of levels of every attribute.
    patterns : ndarray, shape (L, K)
        Attribute patterns.

    Returns
    -------
    ItemColumns
        ``design``, shape (L, P), and ``param_names`` of its columns; ``group`` and
        ``reduced``, the group that shares a success probability and the reduced pattern of
        every attribute pattern; ``radix``, the numbers of levels that the reduced patterns
        distinguish; the effective ``structure``; ``shares``, see :attr:`Design.level_shares`.
    """
    L = patterns.shape[0]
    required = np.flatnonzero(required_levels)
    n_required = len(required)
    shares = np.zeros((L, len(attribute_names)))
    capped = (
        item_model.uses_levels
        and not item_model.level_effects
        and getattr(item_model, "required_level", "ignore") == "maximum"
    )
    if item_model.uses_levels:
        alpha = patterns[:, required]
        radix = [levels[k] for k in required]
    else:  # mastery of the required level (pG-DINA; Chen & de la Torre, 2013)
        alpha = (patterns[:, required] >= required_levels[required]).astype(float)
        radix = [2] * n_required
    names = [
        f"{attribute_names[k]}>={int(required_levels[k])}"
        if levels[k] > 2 and not item_model.uses_levels
        else f"min({attribute_names[k]},{int(required_levels[k])})"
        if capped and required_levels[k] < levels[k] - 1
        else attribute_names[k]
        for k in required
    ]
    place = np.cumprod([1, *radix[:0:-1]])[::-1]
    reduced_index = (alpha @ place).astype(int) if n_required else np.zeros(L, dtype=int)
    reduced_labels = tuple(pattern_labels(attribute_patterns(tuple(radix))))
    if isinstance(item_model, OptionGroups):
        group = np.asarray(item_model.assignment)[reduced_index]
        return ItemColumns(
            design=np.eye(len(item_model.labels))[group],
            group=group,
            reduced=reduced_index,
            reduced_labels=reduced_labels,
            param_names=item_model.labels,
            structure="grouped",
            radix=tuple(radix),
            shares=shares,
        )
    # With a single required binary attribute (or mastery indicator) every structure is
    # the same two-group model; GDM on a polytomous attribute stays additive (the closed
    # form of the saturated structure needs one parameter per group).
    two_groups = n_required == 1 and max(radix) == 2
    structure = "saturated" if n_required == 0 or two_groups else item_model.structure
    # GDM-PA: the levels above the required one count as the required one.
    effective = np.minimum(alpha, required_levels[required]) if capped else alpha
    design = structure_columns(effective, structure)
    if item_model.level_effects:  # sp-CDM and fA-M: effects of the levels
        rule = getattr(item_model, "required_level", "ignore")
        sets = [level_sets(radix[i], int(required_levels[k]), rule) for i, k in enumerate(required)]
        design, effects = level_columns(
            alpha, sets, interactions=item_model.structure == "saturated"
        )
        labels = ["intercept"] + [
            ":".join(
                level_label(names[i], radix[i], sets[i][s - 1]) for i, s in enumerate(effect) if s
            )
            for effect in effects[1:]
        ]
        group = reduced_index
        # Starting values: the mean over the attributes of the lowest level of the set
        # an attribute is in, relative to the highest level (0 at the baseline).
        for i, k in enumerate(required):
            for levels_in_set in sets[i]:
                inside = np.isin(alpha[:, i], levels_in_set)
                shares[inside, k] = levels_in_set[0] / (radix[i] - 1)
    elif structure == "saturated":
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
    return ItemColumns(
        design=design,
        group=group,
        reduced=reduced_index,
        reduced_labels=reduced_labels,
        param_names=tuple(labels),
        structure=structure,
        radix=tuple(radix),
        shares=shares,
    )


def compile_design(spec: Model) -> Design:
    """Build the design arrays of a model specification."""
    free = set(spec.free_items)
    rows: list[tuple[str, str | None]] = []
    source: list[int] = []
    item_group: list[int] = []
    for j, name in enumerate(spec.item_names):
        if name in free:
            rows += [(name, group) for group in spec.free_group_names]
            source += [j] * len(spec.free_group_names)
            item_group += list(range(len(spec.free_group_names)))
        else:
            rows.append((name, None))
            source.append(j)
            item_group.append(-1)
    item_models = [spec.items[j][1] for j in source]
    Q = spec.q_matrix[source]
    column = {name: j for j, name in enumerate(spec.response_items)}
    steps = np.asarray(spec.steps or [1] * len(spec.items), dtype=int)[source]
    J = Q.shape[0]
    patterns = attribute_patterns(spec.levels)
    L = patterns.shape[0]
    items = [
        item_columns(item_model, Q[j], spec.attribute_names, spec.levels, patterns)
        for j, item_model in enumerate(item_models)
    ]
    columns = [item.design for item in items]
    groups = [item.group for item in items]
    param_names = [item.param_names for item in items]
    structures = [item.structure for item in items]

    latent = _compile_latent(spec, patterns)
    permitted = latent["class_mask"]
    for j, design in enumerate(columns):
        keep = identified_columns(design[permitted])
        if not keep.all():
            columns[j] = design[:, keep]
            param_names[j] = tuple(np.asarray(param_names[j], dtype=object)[keep])

    P = max(design.shape[1] for design in columns)
    G = max(int(group.max()) + 1 for group in groups)
    M = np.zeros((J, L, P))
    M_pinv = np.zeros((J, P, L))
    mask = np.zeros((J, P), dtype=bool)
    H = np.zeros((J, L, G))
    for j, (design, group) in enumerate(zip(columns, groups, strict=True)):
        n_params = design.shape[1]
        M[j, :, :n_params] = design
        # Over the permitted classes only: the others carry no persons (attribute hierarchy).
        M_pinv[j, :n_params] = _scatter(np.linalg.pinv(design[permitted]), permitted)
        mask[j, :n_params] = True
        H[j, np.arange(L), group] = 1.0

    links = tuple(item_model.link for item_model in item_models)
    constraints = _compile_constraints(spec, rows, tuple(param_names), mask)
    monotone = _compile_monotone(
        item_models, rows, structures, [item.radix for item in items], G, constraints["constrained"]
    )
    compiled = Design(
        patterns=patterns,
        M=M,
        M_pinv=M_pinv,
        mask=mask,
        H=H,
        closed_form=np.array([structure != "additive" for structure in structures]),
        link_id=np.array([LINK_IDS[link] for link in links]),
        reduced=np.stack([item.reduced for item in items]),
        reduced_labels=tuple(item.reduced_labels for item in items),
        n_required=(Q > 0).sum(axis=1),
        param_names=tuple(param_names),
        links=links,
        structures=tuple(structures),
        **latent,
        item_rows=tuple(rows),
        item_source=np.array([column[spec.item_names[j]] for j in source], dtype=int),
        item_step=steps,
        sequential=spec.is_sequential,
        option_sets=tuple(
            model.option_sets if isinstance(model, OptionGroups) else () for model in item_models
        ),
        item_group=np.array(item_group, dtype=int),
        group_names=spec.group_names,
        **constraints,
        **monotone,
        level_effects=np.array([model.level_effects for model in item_models], dtype=bool),
        level_shares=np.stack([item.shares for item in items]),
    )
    return _expand_mixture(compiled, spec.components) if spec.components else compiled


MIXTURE_START_TILT = 1.0
"""Spread of the log-odds of mastery between the components at the default start."""


def _expand_mixture(design: Design, components: tuple[str, ...]) -> Design:
    r"""Turn a single-population design into the design of a mixture of ``components``.

    The classes become the pairs (component :math:`g`, pattern :math:`c`), component-major.
    The class axes of the item arrays repeat for every component (the pseudo-inverse of
    :math:`G` stacked copies of :math:`M_j` is :math:`G^{-1}` times the copies of its
    pseudo-inverse); a virtual item of component :math:`g` applies only to the classes of
    :math:`g` (``relevance``). The saturated distribution over the pairs is
    :math:`\omega_g\pi_{c \mid g}`; another distribution becomes the kind
    ``"mixture_<kind>"``, whose parameters are the log-odds :math:`\log(\omega_g / \omega_1)`
    followed by the parameters of every component (see :func:`flexpydcm._core.latent_log_probs`).

    The default start tilts the components apart, since EM cannot separate components that
    start equal: component :math:`g` has the log-odds of mastery shifted by
    :math:`t_g`, evenly spaced in :math:`[-1, 1]` times :data:`MIXTURE_START_TILT`.
    """
    G = len(components)
    L = design.patterns.shape[0]
    component = np.repeat(np.arange(G), L)
    relevance = np.where(
        design.item_group[:, None] < 0, 1.0, (design.item_group[:, None] == component).astype(float)
    )
    tilts = MIXTURE_START_TILT * np.linspace(-1, 1, G)
    kind = design.latent_kind
    if kind == "saturated":
        mastery = design.patterns.sum(axis=1)
        start = np.concatenate(
            [_log_proportions(design.class_mask, t * mastery) - np.log(G) for t in tilts]
        )
        latent: dict[str, Any] = {
            "latent_kind": kind,
            "latent_param_names": (),
            "latent_report_names": (),
            "latent_start": start,
        }
    else:
        names = tuple(f"log(omega[{c}]/omega[{components[0]}])" for c in components[1:]) + tuple(
            f"{name}[{c}]" for c in components for name in design.latent_param_names
        )
        latent = {
            "latent_kind": f"mixture_{kind}",
            "latent_param_names": names,
            "latent_report_names": names,
            "latent_start": np.concatenate(
                [np.zeros(G - 1)] + [design.latent_start + 0.5 * t for t in tilts]
            ),
        }
    return replace(
        design,
        patterns=np.tile(design.patterns, (G, 1)),
        M=np.tile(design.M, (1, G, 1)),
        M_pinv=np.tile(design.M_pinv, (1, 1, G)) / G,
        H=np.tile(design.H, (1, G, 1)),
        reduced=np.tile(design.reduced, (1, G)),
        class_mask=np.tile(design.class_mask, G),
        latent_design=np.tile(design.latent_design, (G, 1)),
        component_names=components,
        relevance=relevance,
        **latent,
    )


def _log_proportions(class_mask: np.ndarray, log_weights: np.ndarray) -> np.ndarray:
    """Log of ``exp(log_weights)`` normalised over the permitted classes (-inf elsewhere)."""
    weights = np.where(class_mask, np.exp(log_weights - log_weights.max()), 0.0)
    with np.errstate(divide="ignore"):
        log_probs: np.ndarray = np.log(weights / weights.sum())
    return log_probs


def _scatter(values: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Place ``values`` in the ``True`` columns of a zero matrix with ``len(columns)`` columns."""
    out = np.zeros((values.shape[0], len(columns)))
    out[:, columns] = values
    return out


def identified_columns(design: np.ndarray) -> np.ndarray:
    r"""Columns of an item's design matrix that the permitted classes identify.

    Under an attribute hierarchy some reduced patterns of an item occur only in forbidden
    classes, and the rows of the permitted classes need not have full column rank: the
    parameters then are not identified (for a G-DINA item requiring :math:`\alpha_1` and
    :math:`\alpha_2`, with :math:`\alpha_2` a prerequisite of :math:`\alpha_1`, the main
    effect of :math:`\alpha_1` and the interaction are equal over the patterns 00, 01 and 11).
    The intercept is kept, then the other columns from the last (highest-order interaction)
    to the first as long as they are linearly independent of those kept, so that the kept
    columns span the same space with full column rank. Without a hierarchy every column is kept.

    Parameters
    ----------
    design : ndarray, shape (n_permitted_classes, n_params)
        Design matrix of the item over the permitted classes.

    Returns
    -------
    ndarray of bool, shape (n_params,)
    """
    n_params = design.shape[1]
    rank = np.linalg.matrix_rank(design)
    keep = np.zeros(n_params, dtype=bool)
    if rank == n_params:
        keep[:] = True
        return keep
    kept_rank = 0
    for p in [0, *range(n_params - 1, 0, -1)]:
        trial = keep.copy()
        trial[p] = True
        trial_rank = np.linalg.matrix_rank(design[:, trial])
        if trial_rank > kept_rank:
            keep, kept_rank = trial, trial_rank
    return keep


MAX_MONOTONE_SETS = 252
"""Largest number of lower sets of a monotone saturated item: four binary attributes have 168,
two attributes with 5 levels 252 (five binary attributes would have 7581 and three with 3
levels 980). The M-step works on all pairs of a lower and an upper set."""


def _lower_sets(radix: int | tuple[int, ...]) -> np.ndarray | None:
    """All lower sets of the reduced patterns under the componentwise order of the levels.

    A lower set of a product of chains is a sequence of nested lower sets of the later
    attributes, one per level of the first attribute (its sections). Patterns are indexed as
    in :attr:`Design.reduced`: the first required attribute changes slowest.

    Parameters
    ----------
    radix : int or tuple of int
        Number of binary attributes, or the number of levels of every required attribute.

    Returns
    -------
    ndarray of bool, shape (n_sets, prod radix), or None
        ``None`` if there are more than :data:`MAX_MONOTONE_SETS`.
    """
    levels = (2,) * radix if isinstance(radix, int) else radix
    sections = np.array([[False], [True]])  # of no attributes: one pattern
    for n_levels in reversed(levels):
        nested: list[tuple[int, ...]] = [(s,) for s in range(len(sections))]
        for _ in range(n_levels - 1):
            nested = [
                (*chain, s)
                for chain in nested
                for s in range(len(sections))
                if not (sections[s] & ~sections[chain[-1]]).any()
            ]
            if len(nested) > MAX_MONOTONE_SETS:
                return None
        sections = np.array([np.concatenate([sections[s] for s in chain]) for chain in nested])
    return sections


def _compile_monotone(
    item_models: list[Any],
    rows: list[tuple[str, str | None]],
    structures: list[str],
    radices: list[tuple[int, ...]],
    n_groups: int,
    constrained: np.ndarray,
) -> dict[str, Any]:
    """Order sets of the monotone items (see :class:`Design`)."""
    J = len(item_models)
    monotone = np.array([bool(model.monotone) for model in item_models])
    sets: list[np.ndarray | None] = [None] * J
    for j in map(int, np.flatnonzero(monotone)):
        name = rows[j][0]
        if constrained[j]:
            raise SpecificationError(
                f"Item {name!r} cannot be monotone and have fixed or equal parameters yet."
            )
        if structures[j] == "additive":  # no sets: fit_gibbs bounds the coefficients; EM raises
            continue
        if structures[j] == "saturated":
            sets[j] = _lower_sets(radices[j])
            if sets[j] is None:
                levels = " x ".join(map(str, radices[j]))
                raise SpecificationError(
                    f"monotone=True is available for saturated items with at most 4 required "
                    f"attributes (fewer when they have more than two levels, for example two "
                    f"with 5 or 4 levels each); {name!r} has {levels} reduced patterns."
                )
        else:  # conjunctive / disjunctive: group 0 (not all / none) below group 1
            sets[j] = _lower_sets(1)
    n_sets = max((len(lower) for lower in sets if lower is not None), default=0)
    lower_sets = np.zeros((J, n_sets, n_groups))
    upper_sets = np.zeros((J, n_sets, n_groups))
    for j, lower in enumerate(sets):
        if lower is None:
            continue
        width = lower.shape[1]
        lower_sets[j, : len(lower), :width] = lower
        upper_sets[j, : len(lower), :width] = ~lower  # complements of lower sets
    return {"monotone": monotone, "lower_sets": lower_sets, "upper_sets": upper_sets}


def _compile_constraints(
    spec: Model,
    rows: list[tuple[str, str | None]],
    param_names: tuple[tuple[str, ...], ...],
    mask: np.ndarray,
) -> dict[str, Any]:
    r"""Map the free item parameters :math:`\phi` to the padded item parameters.

    Without constraints every real item parameter is its own free parameter, in the row order
    of ``FitResult.parameters``. A fixed parameter gets no column and its value in the offset;
    equal parameters share the column of the first of them.
    """
    J, P = mask.shape
    row_of = {name: j for j, (name, _) in enumerate(rows)}  # constrained items have one row

    def entry(item: str, param: str) -> tuple[int, int]:
        j = row_of[item]
        if param not in param_names[j]:
            hint = (
                " Parameters that only classes forbidden by the attribute hierarchy use are left "
                "out, as they are not identified."
                if spec.prerequisites
                else ""
            )
            raise SpecificationError(
                f"Item {item!r} has no parameter {param!r}; available: "
                f"{', '.join(param_names[j])}.{hint}"
            )
        return j, param_names[j].index(param)

    offset = np.zeros((J, P))
    fixed = np.zeros((J, P), dtype=bool)
    for item, param, value in spec.fixed:
        j, p = entry(item, param)
        offset[j, p] = value
        fixed[j, p] = True
    # Equal parameters: union of the tied entries, represented by the first in row order.
    parent = {(j, p): (j, p) for j, p in zip(*np.nonzero(mask), strict=True)}

    def root(key: tuple[int, int]) -> tuple[int, int]:
        while parent[key] != key:
            key = parent[key]
        return key

    for items, params in spec.equal_items:
        for param in params:
            keys = sorted(entry(item, param) for item in items)
            for key in keys:
                if fixed[key]:
                    raise SpecificationError(
                        f"Parameter {param!r} of item {rows[key[0]][0]!r} is both fixed and "
                        "equal to other items."
                    )
                parent[root(key)] = root(keys[0])
    entry_column = np.full((J, P), -1)
    first: dict[tuple[int, int], int] = {}
    free_entries: list[tuple[int, int]] = []
    for j, p in sorted(parent):
        if fixed[j, p]:
            continue
        representative = root((j, p))
        if representative not in first:
            first[representative] = len(free_entries)
            free_entries.append((j, p))
        entry_column[j, p] = first[representative]
    constrained = np.array([name in spec.constrained_items for name, _ in rows])
    return {
        "entry_column": entry_column,
        "item_offset": offset,
        "free_entries": np.array(free_entries, dtype=int).reshape(-1, 2),
        "constrained": constrained,
    }


HIGHER_ORDER_BOUNDS = (-6.0, 6.0)
"""Range of the quadrature grid of the higher-order ability."""


def _bayes_net_design(
    spec: Model, latent: BayesNet, patterns: np.ndarray, class_mask: np.ndarray
) -> tuple[np.ndarray, tuple[str, ...]]:
    r"""Return the signed design of the conditional probabilities of a Bayesian network.

    Column ``e`` is the probability :math:`p_{k,u}` of mastering attribute :math:`k` given the
    pattern :math:`u` of its parents; entry ``(c, e)`` is +1 if class :math:`c` has that parent
    pattern and masters :math:`k`, -1 if it has the pattern and does not, and 0 otherwise, so
    that :math:`\log\pi_c = \sum_e |D_{ce}|\log\sigma(D_{ce}\,\mathrm{logit}\,p_e)`.
    Probabilities given a pattern that lacks a prerequisite of :math:`k` (``with_hierarchy``)
    are fixed at 0 and get no column; classes that would use them are not permitted. So do the
    probabilities given a parent pattern that no permitted class has (they are not identified).
    """
    names = spec.attribute_names
    parents = latent.parents(names)
    prerequisites = {(first, second) for first, _, second, _ in spec.hierarchy_steps}
    columns, labels = [], []
    for k, pa in enumerate(parents):
        for u in itertools.product((0, 1), repeat=len(pa)):
            if any(value == 0 and (p, k) in prerequisites for p, value in zip(pa, u, strict=True)):
                continue
            has_pattern = np.all(patterns[:, list(pa)] == np.array(u, dtype=int), axis=1)
            if not (has_pattern & class_mask).any():
                continue
            columns.append(np.where(has_pattern, 2 * patterns[:, k] - 1, 0))
            condition = ",".join(f"{names[p]}={value}" for p, value in zip(pa, u, strict=True))
            labels.append(f"{names[k]}|{condition}" if pa else names[k])
    return np.stack(columns, axis=1).astype(float), tuple(labels)


ABILITY_PARAMETERS = ("mean", "log(sd)")
"""Parameters of the ability of a group (:meth:`flexpydcm.Model.with_common_ability`)."""


def _share_structure(spec: Model, latent: HigherOrder, n_shared: int) -> np.ndarray:
    """Free parameter of every latent parameter when the groups share the attributes' ones.

    The columns are the ``n_shared`` intercepts and slopes, the mean and the log standard
    deviation of the ability. The free parameters are the shared ones, then those of every group
    but the reference; with fixed slopes the standard deviations are fixed at 1.
    """
    n_free = 1 if latent.slopes == "fixed" else 2
    entry = np.full((len(spec.group_names), n_shared + 2), -1)
    entry[:, :n_shared] = np.arange(n_shared)
    others = [g for g, name in enumerate(spec.group_names) if name != spec.ability_reference]
    for position, g in enumerate(others):
        entry[g, n_shared : n_shared + n_free] = n_shared + n_free * position + np.arange(n_free)
    return entry


def _compile_latent(spec: Model, patterns: np.ndarray) -> dict[str, Any]:
    """Build the arrays of the latent distribution and the attribute hierarchy."""
    L, K = patterns.shape
    names = spec.attribute_names
    class_mask = np.ones(L, dtype=bool)
    for first, m, second, n in spec.hierarchy_steps:
        class_mask &= (patterns[:, second] < n) | (patterns[:, first] >= m)
    for k, name in enumerate(names):
        lost = sorted(set(patterns[:, k]) - set(patterns[class_mask, k]))
        if lost:  # a cycle through two levels of one attribute
            raise SpecificationError(
                f"The attribute hierarchy permits no pattern with level {int(lost[0])} of {name!r}."
            )

    latent = spec.latent
    latent_design = np.zeros((L, 0))
    param_names: tuple[str, ...] = ()
    report_names: tuple[str, ...] = ()
    start = np.zeros(0)
    nodes, log_weights = np.zeros(1), np.zeros(1)
    shared_latent = None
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
        common = spec.ability_reference is not None
        kind = f"{'common_ability' if common else 'higher_order'}_{latent.slopes}"
        # One step d_km per attribute and level m >= 1 (the intercept of a binary attribute);
        # column (k, m) of the design is 1 for the classes with alpha_k >= m.
        steps = [(k, m) for k in range(K) for m in range(1, int(patterns[:, k].max()) + 1)]
        latent_design = np.stack([patterns[:, k] >= m for k, m in steps], axis=1).astype(float)
        intercepts = tuple(
            f"intercept[{names[k]}]" if patterns[:, k].max() == 1 else f"intercept[{names[k]}={m}]"
            for k, m in steps
        )
        slopes: tuple[str, ...] = {
            "free": tuple(f"slope[{name}]" for name in names),
            "equal": ("slope",),
            "fixed": (),
        }[latent.slopes]
        param_names = intercepts + slopes
        start = np.concatenate([np.zeros(len(steps)), np.ones(len(slopes))])
        if common:
            shared_latent = _share_structure(spec, latent, len(param_names))
            param_names += ABILITY_PARAMETERS
            start = np.append(start, [0.0, 0.0])
        nodes = np.linspace(*HIGHER_ORDER_BOUNDS, latent.n_points)
        log_density = -0.5 * nodes**2
        log_weights = log_density - np.log(np.exp(log_density).sum())
    elif isinstance(latent, BayesNet):
        kind = "bayes_net"
        latent_design, param_names = _bayes_net_design(spec, latent, patterns, class_mask)
        start = np.zeros(len(param_names))
    elif isinstance(latent, Tetrachoric) and latent.structure == "unstructured":
        kind = "tetrachoric_unstructured"
        pairs = list(itertools.combinations(range(K), 2))
        # Off-diagonal entries of the lower triangular factor before its rows are normalised.
        param_names = tuple(f"threshold[{name}]" for name in names) + tuple(
            f"chol[{names[j]},{names[i]}]" for i, j in pairs
        )
        report_names = tuple(f"threshold[{name}]" for name in names) + tuple(
            f"corr[{names[i]},{names[j]}]" for i, j in pairs
        )
        start = np.zeros(len(param_names))
        x, w = np.polynomial.legendre.leggauss(latent.points)
        nodes, log_weights = (x + 1) / 2, np.log(w / 2)
    elif isinstance(latent, Tetrachoric):
        kind = f"tetrachoric_one_factor_{latent.loadings}"
        equal = latent.loadings == "equal"
        param_names = tuple(f"intercept[{name}]" for name in names) + (
            ("slope",) if equal else tuple(f"slope[{name}]" for name in names)
        )
        report_names = tuple(f"threshold[{name}]" for name in names) + (
            ("loading",) if equal else tuple(f"loading[{name}]" for name in names)
        )
        start = np.concatenate([np.zeros(K), np.ones(1 if equal else K)])
        nodes = np.linspace(*HIGHER_ORDER_BOUNDS, latent.points)
        log_density = -0.5 * nodes**2
        log_weights = log_density - np.log(np.exp(log_density).sum())
    else:
        kind = "saturated"
    return {
        "class_mask": class_mask,
        "latent_kind": kind,
        "latent_design": latent_design,
        "latent_param_names": param_names,
        "latent_report_names": report_names if kind.startswith("tetrachoric") else param_names,
        "latent_start": start,
        "nodes": nodes,
        "log_weights": log_weights,
        "shared_latent": shared_latent,
    }


def apply_link(probability: float, link: str) -> float:
    if link == "logit":
        return float(np.log(probability) - np.log1p(-probability))
    if link == "log":
        return float(np.log(probability))
    return float(probability)


def starting_delta(design: Design, *, low: Any = 0.2, high: Any = 0.8) -> np.ndarray:
    r"""Return item parameters interpolating between two success probabilities.

    Examinees mastering none / all of the required attributes succeed with probability
    ``low`` / ``high``; partial mastery is interpolated additively on the link scale (for an
    :class:`SPCDM` or :class:`FAM` item, in proportion to the mean of the levels relative to
    the highest, see :attr:`Design.level_shares`). Used for EM starting values and for
    simulation from guessing and slip values.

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
        lower = apply_link(low[j], design.links[j])
        upper = apply_link(high[j], design.links[j])
        if design.structures[j] == "grouped":
            delta[j, : len(design.option_sets[j])] = option_step_probs(
                design.option_sets[j], int(design.item_step[j]), design.n_options(j)
            )
            continue
        if design.level_effects[j]:
            n_required = max(int(design.n_required[j]), 1)
            eta = lower + (upper - lower) * design.level_shares[j].sum(axis=1) / n_required
            n_params = int(design.mask[j].sum())
            delta[j, :n_params] = design.M_pinv[j, :n_params] @ eta
            continue
        delta[j, 0] = lower
        if design.structures[j] in ("conjunctive", "disjunctive"):
            delta[j, 1] = upper - lower
        else:
            n_required = int(design.n_required[j])
            # The largest sum of the effects' columns: n_required, or the sum of the highest
            # levels for GDM.
            reach = float(design.M[j, :, 1 : n_required + 1].sum(axis=1).max())
            delta[j, 1 : n_required + 1] = (upper - lower) / max(reach, 1.0)
    return delta


def option_step_probs(
    option_sets: tuple[tuple[int, ...], ...], step: int, n_options: int, coded: float = 0.6
) -> np.ndarray:
    r"""Return the success probabilities of a multiple-choice step, one per group.

    A group chooses its coded options with total probability ``coded`` and every other option
    with an equal share of the rest (uniformly when no or every option is coded); the step
    probability is :math:`P(X \ge h) / P(X \ge h - 1)` over the option positions. The default
    ``coded`` gives the starting values of the estimation.
    """
    start = np.zeros(len(option_sets))
    for g, options in enumerate(option_sets):
        probs: np.ndarray = np.full(n_options, 1 / n_options, dtype=float)
        if 0 < len(options) < n_options:
            probs[:] = (1 - coded) / (n_options - len(options))
            probs[list(options)] = coded / len(options)
        start[g] = float(probs[step:].sum()) / float(probs[step - 1 :].sum())
    return start
