"""Model specification (Spec layer)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from flexpydcm._polars import q_to_pandas
from flexpydcm.errors import SpecificationError
from flexpydcm.items import ItemModel, OptionGroups, OptionUtilities, check_item_model
from flexpydcm.latent import (
    MAX_TETRACHORIC_ATTRIBUTES,
    BayesNet,
    HigherOrder,
    Independent,
    LatentSpec,
    LogLinear,
    Saturated,
    Tetrachoric,
)

TransitionKind = Literal["unrestricted", "independent"]

__all__ = ["Model"]


@dataclass(frozen=True, eq=False)
class Model:
    """Immutable specification of a diagnostic classification model.

    Build it with :meth:`Model.uniform` or :meth:`Model.from_items` rather than directly.

    Parameters
    ----------
    items : tuple of (str, ItemModel)
        Item names and their models, in Q-matrix row order.
    q_matrix : ndarray of int, shape (n_items, n_attributes)
        Binary Q-matrix; entry ``1`` means the item requires the attribute.
    attribute_names : tuple of str
        Attribute names, in Q-matrix column order.
    latent : LatentSpec
        Distribution of the attribute patterns (see :meth:`with_latent`).
    prerequisites : tuple of (str, str)
        Attribute hierarchy as (prerequisite, attribute) pairs, each an attribute name or
        ``"name>=level"`` (see :meth:`with_hierarchy`).
    groups : tuple of (str, LatentSpec) or None
        Groups of a multiple-group model and their latent distributions (see
        :meth:`with_groups`); ``None`` for a single population.
    free_items : tuple of str
        Items whose parameters are estimated separately in every group (see
        :meth:`free_across_groups`); the other items are shared by all groups.
    fixed : tuple of (str, str, float)
        Item parameters fixed at a value, as (item, parameter, value) (see :meth:`fix`).
    equal_items : tuple of (tuple of str, tuple of str)
        Parameters made equal across items, as (items, parameters) (see
        :meth:`equal_across_items`).
    steps : tuple of int
        Step of every Q-matrix row of a sequential model for polytomous responses (see
        :meth:`sequential`); the rows of an item with responses ``0, ..., H`` are its steps
        ``1, ..., H`` and share its name in ``items``. Empty for binary items.
    options : tuple of tuple of int
        Response codes of the options of every item of an MC-DINA model (see
        :meth:`mc_dina`), in :attr:`response_items` order; empty otherwise.
    times : tuple of str
        Time points of a longitudinal (hidden Markov) model (see :meth:`longitudinal`); empty
        for a single time point.
    components : tuple of str
        Latent groups of a mixture model (see :meth:`with_mixture`); empty otherwise.
    cluster_classes : tuple of str
        Latent classes of the clusters of a multilevel model (see :meth:`with_clusters`);
        empty otherwise.
    invariant : bool
        Whether the item parameters of a longitudinal model are the same at every time point.
    no_forgetting : tuple of str
        Attributes of a longitudinal model that are never lost once mastered.
    transition_kind : {"unrestricted", "independent"}
        Transition matrices of a longitudinal model: unrestricted, or the product of the
        transitions of the attributes.
    homogeneous : bool
        Whether a longitudinal model has the same transition matrix between every pair of
        consecutive time points.
    attribute_levels : tuple of int
        Number of levels :math:`M_k` of every attribute (``0, ..., M_k - 1``); empty for
        binary attributes. A Q-matrix entry is the level the item requires (see
        :meth:`uniform`).
    covariate_names : tuple of str
        Person covariates that explain the attribute patterns (see :meth:`with_covariates`);
        empty when the latent distribution is shared by all persons.
    ability_reference : str or None
        Group whose ability is N(0, 1) when all groups share the higher-order structure (see
        :meth:`with_common_ability`); ``None`` when every group has its own.
    """

    items: tuple[tuple[str, ItemModel], ...]
    q_matrix: np.ndarray
    attribute_names: tuple[str, ...]
    latent: LatentSpec = field(default_factory=Saturated)
    prerequisites: tuple[tuple[str, str], ...] = ()
    groups: tuple[tuple[str, LatentSpec], ...] | None = None
    free_items: tuple[str, ...] = ()
    fixed: tuple[tuple[str, str, float], ...] = ()
    equal_items: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    steps: tuple[int, ...] = ()
    options: tuple[tuple[int, ...], ...] = ()
    times: tuple[str, ...] = ()
    invariant: bool = True
    attribute_levels: tuple[int, ...] = ()
    no_forgetting: tuple[str, ...] = ()
    transition_kind: TransitionKind = "unrestricted"
    homogeneous: bool = False
    components: tuple[str, ...] = ()
    covariate_names: tuple[str, ...] = ()
    cluster_classes: tuple[str, ...] = ()
    ability_reference: str | None = None

    def __post_init__(self) -> None:
        """Validate the specification."""
        q = self.q_matrix
        if q.ndim != 2 or (q < 0).any() or (q != np.round(q)).any():
            raise SpecificationError(
                "q_matrix must be an (items × attributes) matrix of required levels (0, 1, ...)."
            )
        if q.shape != (len(self.items), len(self.attribute_names)):
            raise SpecificationError(
                f"q_matrix has shape {q.shape}, but the model has {len(self.items)} items and "
                f"{len(self.attribute_names)} attributes."
            )
        self._validate_levels()
        if self.times:  # first: the checks of the steps need cross-sectional item names
            self._validate_times()
        if self.steps:
            self._validate_steps()
        elif len(set(self.item_names)) != len(self.items):
            raise SpecificationError("Item names must be unique.")
        if self.options and (
            not self.steps or [len(codes) - 1 for codes in self.options] != list(self.max_scores)
        ):
            raise SpecificationError("options must list the options of every item; use mc_dina().")
        if len(set(self.attribute_names)) != len(self.attribute_names):
            raise SpecificationError("Attribute names must be unique.")
        empty = [name for name, row in zip(self.item_names, q, strict=True) if row.sum() == 0]
        if empty:
            raise SpecificationError(
                f"Every item must require at least one attribute; none for {', '.join(empty)}."
            )
        unused = [self.attribute_names[k] for k in np.flatnonzero(q.sum(axis=0) == 0)]
        if unused:
            raise SpecificationError(
                f"Every attribute must be required by at least one item; no item requires "
                f"{', '.join(unused)}, so it is not identified. Drop it from the q_matrix."
            )
        for name, item_model in self.items:
            if not isinstance(item_model, ItemModel):
                raise SpecificationError(
                    f"Item {name!r} needs an ItemModel instance such as GDINA(), "
                    f"got {item_model!r}."
                )
            check_item_model(item_model)  # a subclass may not have run __post_init__
        if not isinstance(self.latent, LatentSpec):
            raise SpecificationError(
                f"latent needs a LatentSpec instance such as Saturated(), got {self.latent!r}."
            )
        if isinstance(self.latent, LogLinear) and self.latent.max_order > self.n_attributes:
            raise SpecificationError(
                f"max_order={self.latent.max_order} exceeds the {self.n_attributes} attributes."
            )
        if (
            isinstance(self.latent, HigherOrder)
            and self.latent.slopes == "free"
            and self.n_attributes < 3
        ):
            raise SpecificationError(
                "HigherOrder(slopes='free') needs at least three attributes; "
                "use slopes='equal' or 'fixed'."
            )
        if isinstance(self.latent, Tetrachoric):
            self._validate_tetrachoric(self.latent)
        for first, _, second, _ in self.hierarchy_steps:
            if first == second:
                raise SpecificationError(
                    f"{self.attribute_names[first]!r} cannot be its own prerequisite."
                )
        if isinstance(self.latent, BayesNet):
            self._validate_bayes_net(self.latent)
        self._validate_groups()
        if self.ability_reference is not None:
            self._validate_common_ability(self.ability_reference)
        if self.components:
            self._validate_mixture()
        if self.cluster_classes:
            self._validate_clusters()
        if self.covariate_names:
            self._validate_covariates()
        constrained = self.constrained_items
        missing = sorted(constrained - set(self.item_names))
        if missing:
            raise SpecificationError(f"Unknown items: {', '.join(missing)}.")
        both = sorted(constrained & set(self.free_items))
        if both:
            raise SpecificationError(
                f"Items freed across groups cannot have fixed or equal parameters yet: "
                f"{', '.join(both)}."
            )

    def _validate_tetrachoric(self, latent: Tetrachoric) -> None:
        K = self.n_attributes
        if latent.structure == "unstructured" and not 2 <= K <= MAX_TETRACHORIC_ATTRIBUTES:
            raise SpecificationError(
                f"Tetrachoric(structure='unstructured') needs 2 to "
                f"{MAX_TETRACHORIC_ATTRIBUTES} attributes, got {K}; use structure='one_factor'."
            )
        if latent.structure == "one_factor" and latent.loadings == "free" and K < 3:
            raise SpecificationError(
                "Tetrachoric(structure='one_factor', loadings='free') needs at least three "
                "attributes; use loadings='equal' or structure='unstructured'."
            )

    def _validate_steps(self) -> None:
        if len(self.steps) != len(self.items):
            raise SpecificationError(
                f"steps has {len(self.steps)} entries, but the q_matrix has {len(self.items)} rows."
            )
        for name in self.response_items:
            pairs = zip(self.item_names, self.steps, strict=True)
            steps = sorted(step for row, step in pairs if row == name)
            if steps != list(range(1, len(steps) + 1)):
                raise SpecificationError(
                    f"The steps of item {name!r} must be 1, 2, ..., H once each; got {steps}."
                )
        if self.fixed or self.equal_items or (self.free_items and self.options):
            raise SpecificationError(
                "Fixed, equal and group-specific item parameters are not available for "
                f"{self.polytomous_kind} yet."
            )

    def _validate_levels(self) -> None:
        levels = self.levels
        if len(levels) != len(self.attribute_names) or any(
            not isinstance(m, int) or m < 2 for m in levels
        ):
            raise SpecificationError(
                f"attribute_levels must give an integer >= 2 for each of the "
                f"{len(self.attribute_names)} attributes."
            )
        too_high = [
            name
            for name, column, m in zip(self.attribute_names, self.q_matrix.T, levels, strict=True)
            if column.max(initial=0) > m - 1
        ]
        if too_high:
            if not self.attribute_levels:
                raise SpecificationError(
                    "q_matrix must be binary for binary attributes; for polytomous attributes "
                    f"give attribute_levels (entries above 1 for {', '.join(too_high)})."
                )
            raise SpecificationError(
                f"A required level exceeds the highest level of {', '.join(too_high)}."
            )
        if self.has_polytomous_attributes and (
            self.steps
            or self.fixed
            or self.equal_items
            or self.times
            or not isinstance(self.latent, Saturated | HigherOrder)
        ):
            raise SpecificationError(
                "Polytomous attributes are available for models of binary items with the "
                "saturated or higher-order attribute distribution and no fixed or equal "
                "parameters yet."
            )

    def _validate_times(self) -> None:
        if len(self.times) < 2 or len(set(self.times)) != len(self.times):
            raise SpecificationError("times must name at least two distinct time points.")
        if not isinstance(self.invariant, bool):
            raise SpecificationError(f"invariant must be True or False, got {self.invariant!r}.")
        if not isinstance(self.homogeneous, bool):
            raise SpecificationError(
                f"homogeneous must be True or False, got {self.homogeneous!r}."
            )
        if self.transition_kind not in get_args(TransitionKind):
            raise SpecificationError(
                f"Unknown transitions={self.transition_kind!r}; use 'unrestricted' or "
                "'independent'."
            )
        unknown = [name for name in self.no_forgetting if name not in self.attribute_names]
        if unknown:
            raise SpecificationError(f"no_forgetting names unknown attributes: {unknown}.")
        if (
            self.steps
            or self.groups is not None
            or self.fixed
            or self.equal_items
            or self.prerequisites
            or not isinstance(self.latent, Saturated)
        ):
            raise SpecificationError(
                "A longitudinal model needs a single-population model of binary items with the "
                "saturated attribute distribution and no hierarchy, fixed or equal parameters."
            )

    def _validate_mixture(self) -> None:
        if len(self.components) < 2 or len(set(self.components)) != len(self.components):
            raise SpecificationError("with_mixture() needs at least two distinct components.")
        unsupported = [
            feature
            for feature, used in [
                ("observed groups (with_groups)", self.groups is not None),
                ("multilevel models", bool(self.cluster_classes)),
                ("covariates", bool(self.covariate_names)),
                (
                    f"the {type(self.latent).__name__} structural model",
                    isinstance(self.latent, Tetrachoric | BayesNet),
                ),
                ("longitudinal models", bool(self.times)),
                ("polytomous attributes", bool(self.attribute_levels)),
                (f"{self.polytomous_kind}", bool(self.steps)),
            ]
            if used
        ]
        if unsupported:
            raise SpecificationError(
                f"Mixture models are not available with {', '.join(unsupported)} yet."
            )

    def _validate_bayes_net(self, latent: BayesNet) -> None:
        parents = latent.parents(self.attribute_names)
        names = self.attribute_names
        for first, _, second, _ in self.hierarchy_steps:
            if first not in parents[second]:
                raise SpecificationError(
                    f"With BayesNet, every prerequisite must be a parent of its attribute: add "
                    f"the edge ({names[first]!r}, {names[second]!r})."
                )

    def _validate_covariates(self) -> None:
        names = self.covariate_names
        if len(set(names)) != len(names):
            raise SpecificationError("Covariate names must be unique.")
        if not isinstance(self.latent, Saturated | Independent | LogLinear | HigherOrder):
            raise SpecificationError(
                f"Covariates are available for the Saturated, Independent, LogLinear and "
                f"HigherOrder latent distributions, got {type(self.latent).__name__}."
            )
        if (
            self.groups is not None
            or self.prerequisites
            or self.times
            or self.has_polytomous_attributes
            or self.cluster_classes
            or self.components
        ):
            raise SpecificationError(
                "Covariates are available for single-population, single-level, cross-sectional "
                "models of binary attributes without an attribute hierarchy yet."
            )

    def _validate_clusters(self) -> None:
        if len(self.cluster_classes) < 2 or len(set(self.cluster_classes)) != len(
            self.cluster_classes
        ):
            raise SpecificationError("with_clusters() needs at least two distinct classes.")
        unsupported = [
            feature
            for feature, used in [
                ("observed groups (with_groups)", self.groups is not None),
                ("longitudinal models", bool(self.times)),
                ("polytomous attributes", bool(self.attribute_levels)),
                (f"{self.polytomous_kind}", bool(self.steps)),
            ]
            if used
        ]
        if unsupported:
            raise SpecificationError(
                f"Multilevel models are not available with {', '.join(unsupported)} yet."
            )

    def _validate_groups(self) -> None:
        if self.groups is None:
            if self.free_items and not self.components:
                raise SpecificationError(
                    "free_across_groups() needs groups or mixture components; use "
                    "with_groups() or with_mixture()."
                )
            return
        names = [name for name, _ in self.groups]
        if len(names) < 2:
            raise SpecificationError("with_groups() needs at least two groups.")
        if len(set(names)) != len(names):
            raise SpecificationError("Group names must be unique.")
        for name, dist in self.groups:
            if not isinstance(dist, LatentSpec):
                raise SpecificationError(
                    f"Group {name!r} needs a LatentSpec instance such as Saturated(), got {dist!r}."
                )
        if any(dist != self.latent for _, dist in self.groups):
            raise SpecificationError(
                "Every group must have the same latent distribution, for example "
                "with_groups(g1=Saturated(), g2=Saturated()); the proportions are still "
                "estimated separately in each group."
            )
        unknown = [name for name in self.free_items if name not in self.item_names]
        if unknown:
            raise SpecificationError(f"Unknown items: {', '.join(unknown)}.")

    def _validate_common_ability(self, reference: str) -> None:
        if self.groups is None:
            raise SpecificationError("with_common_ability() needs groups; use with_groups() first.")
        if not isinstance(self.latent, HigherOrder):
            raise SpecificationError(
                f"with_common_ability() needs the HigherOrder latent distribution in every group, "
                f"got {type(self.latent).__name__}."
            )
        if self.prerequisites:
            raise SpecificationError(
                "with_common_ability() is not available with an attribute hierarchy yet."
            )
        if reference not in self.group_names:
            raise SpecificationError(
                f"Unknown reference group {reference!r}; the groups are "
                f"{', '.join(self.group_names)}."
            )
        slopes, n_groups = self.latent.slopes, len(self.groups)
        n_params = sum(self.levels) - self.n_attributes + n_groups - 1
        if slopes != "fixed":
            n_params += (self.n_attributes if slopes == "free" else 1) + n_groups - 1
        if n_params > n_groups * (self.n_classes - 1):
            raise SpecificationError(
                f"with_common_ability() with slopes={slopes!r} has {n_params} structural "
                f"parameters, more than the {n_groups * (self.n_classes - 1)} class proportions of "
                "the groups can identify; use more attributes or slopes='fixed'."
            )

    @classmethod
    def uniform(
        cls,
        item_model: ItemModel,
        *,
        q_matrix: Any,
        items: Iterable[Any] | None = None,
        attribute_names: Iterable[Any] | None = None,
        attribute_levels: int | Iterable[int] | None = None,
    ) -> Model:
        r"""Use the same item model for every item.

        Parameters
        ----------
        item_model : ItemModel
            For example ``GDINA()`` or ``DINA()``.
        q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
            Binary Q-matrix; with polytomous attributes, the level :math:`q_{jk}` of every
            attribute the item requires (0: not required). The index and columns of a
            DataFrame give the item and attribute names.
        items : iterable of str, optional
            Item names; default: the Q-matrix index, or ``item1, item2, ...`` for an array.
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns, or ``A1, A2, ...`` for an array.
        attribute_levels : int or iterable of int, optional
            Number of levels :math:`M_k` of the attributes, one for all or one per attribute
            (default 2: binary). With polytomous attributes, the G-DINA family uses the
            indicators :math:`1\{\alpha_k \ge q_{jk}\}` of the required attributes
            (pG-DINA; Chen & de la Torre, 2013), :class:`SPCDM` an effect for every level
            (sp-CDM; de la Torre, Qiu & Santos, 2025), :class:`FAM` its main effects, and
            :class:`GDM` the levels themselves.

        Returns
        -------
        Model
        """
        q, item_names, attributes = _resolve_q_matrix(q_matrix, items, attribute_names)
        return cls(
            tuple((name, item_model) for name in item_names),
            q,
            attributes,
            attribute_levels=_resolve_levels(attribute_levels, len(attributes)),
        )

    @classmethod
    def from_items(
        cls,
        items: Mapping[str, ItemModel],
        *,
        q_matrix: Any,
        attribute_names: Iterable[Any] | None = None,
        attribute_levels: int | Iterable[int] | None = None,
    ) -> Model:
        """Give each item its own model.

        Parameters
        ----------
        items : mapping of str to ItemModel
            Item names and models. For an array ``q_matrix`` the order must be the row order;
            for a DataFrame the rows are matched by name.
        q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
            Binary Q-matrix, or required levels with polytomous attributes (see
            :meth:`uniform`).
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns, or ``A1, A2, ...`` for an array.
        attribute_levels : int or iterable of int, optional
            Number of levels of the attributes (see :meth:`uniform`).

        Returns
        -------
        Model
        """
        names = [str(name) for name in items]
        q_matrix = q_to_pandas(q_matrix, items=names)
        if isinstance(q_matrix, pd.DataFrame):
            missing = [name for name in names if name not in q_matrix.index.astype(str)]
            if missing or len(names) != len(q_matrix):
                raise SpecificationError(
                    "The items and the q_matrix index must contain the same names."
                )
            q_matrix = q_matrix.set_axis(q_matrix.index.astype(str)).loc[names]
        q, _, attributes = _resolve_q_matrix(q_matrix, names, attribute_names)
        return cls(
            tuple(zip(names, items.values(), strict=True)),
            q,
            attributes,
            attribute_levels=_resolve_levels(attribute_levels, len(attributes)),
        )

    @classmethod
    def sequential(
        cls,
        item_model: ItemModel | Mapping[str, ItemModel],
        *,
        q_matrix: pd.DataFrame,
        attribute_names: Iterable[Any] | None = None,
    ) -> Model:
        r"""Model polytomous responses ``0, 1, ..., H`` by the sequential G-DINA model.

        An item with responses :math:`0, \dots, H_j` is solved in :math:`H_j` steps; step
        :math:`h` succeeds with the processing function

        .. math::

            S_{jh}(\alpha) = P(X_j \ge h \mid X_j \ge h - 1, \alpha),

        an item model with its own row of the Q-matrix, so that

        .. math::

            P(X_j = h \mid \alpha) = \bigl[1 - S_{j,h+1}(\alpha)\bigr]
            \prod_{x=1}^{h} S_{jx}(\alpha), \qquad S_{j,H_j+1} = 0

        (Ma & de la Torre, 2016). The likelihood is that of binary *virtual items*, one per
        step, with response :math:`1\{X_j \ge h\}` observed only when :math:`X_j \ge h - 1`.
        Items with one step are binary items.

        Parameters
        ----------
        item_model : ItemModel or mapping of str to ItemModel
            One model for every step, or a model per item (used for all its steps).
        q_matrix : DataFrame, shape (n_steps, n_attributes)
            Binary Q-matrix with one row per step and a two-level index (item, step); the
            steps of an item are numbered ``1, ..., H``. The columns give the attribute names.
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns.

        Returns
        -------
        Model

        Examples
        --------
        >>> q = pd.DataFrame(
        ...     [[1, 0], [0, 1], [1, 1]],
        ...     index=pd.MultiIndex.from_tuples([("q1", 1), ("q1", 2), ("q2", 1)]),
        ...     columns=["A1", "A2"],
        ... )
        >>> spec = Model.sequential(GDINA(), q_matrix=q)  # doctest: +SKIP
        """
        q_matrix = q_to_pandas(q_matrix, levels=2)
        if not isinstance(q_matrix, pd.DataFrame) or q_matrix.index.nlevels != 2:
            raise SpecificationError(
                "q_matrix of a sequential model must be a DataFrame indexed by (item, step)."
            )
        rows = [str(item) for item in q_matrix.index.get_level_values(0)]
        try:
            steps = tuple(int(step) for step in q_matrix.index.get_level_values(1))
        except (TypeError, ValueError) as error:
            raise SpecificationError("The steps in the q_matrix index must be integers.") from error
        q, _, attributes = _resolve_q_matrix(q_matrix.reset_index(drop=True), rows, attribute_names)
        if isinstance(item_model, ItemModel):
            models = [item_model] * len(rows)
        else:
            chosen = {str(name): model for name, model in item_model.items()}
            if set(chosen) != set(rows):
                raise SpecificationError(
                    "The items and the q_matrix index must contain the same names."
                )
            models = [chosen[name] for name in rows]
        return cls(tuple(zip(rows, models, strict=True)), q, attributes, steps=steps)

    @classmethod
    def mc_dina(
        cls, *, q_matrix: pd.DataFrame, attribute_names: Iterable[Any] | None = None
    ) -> Model:
        r"""Model multiple-choice responses by the MC-DINA model (de la Torre, 2009).

        Every option :math:`h` of item :math:`j` has a q-vector :math:`q_{jh}` (zero for an
        option not coded to any attribute). The *key* is the option whose q-vector contains
        those of all other options; its attributes :math:`\alpha^*_j` are the item's required
        attributes. A reduced pattern :math:`\alpha^*` is coded to the options whose q-vector
        equals it; failing that, to the options with a non-zero q-vector
        :math:`q_{jh} \preceq \alpha^*`; failing that, to the options with a zero q-vector
        (the coding of R CDM's ``mcdina``). Patterns coded to the same options form a group
        :math:`g`, and every group has its own probabilities of the options:

        .. math::

            P(X_j = h \mid \alpha) = p_{j g(\alpha^*) h}, \qquad \sum_h p_{jgh} = 1.

        The model is estimated through the sequential form of these multinomial probabilities,
        whose steps are binary items with one free success probability per group.

        Parameters
        ----------
        q_matrix : DataFrame, shape (n_options, n_attributes)
            Binary Q-matrix with one row for every option of every item and a two-level index
            (item, option). The options are integer response codes; every response code of an
            item must have a row. The columns give the attribute names.
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns.

        Returns
        -------
        Model

        Examples
        --------
        >>> q = pd.DataFrame(
        ...     [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1]],
        ...     index=pd.MultiIndex.from_tuples(
        ...         [("q1", 1), ("q1", 2), ("q1", 3), ("q2", 1), ("q2", 2)]
        ...     ),
        ...     columns=["A1", "A2"],
        ... )
        >>> spec = Model.mc_dina(q_matrix=q)  # doctest: +SKIP
        """
        rows, models, q_rows, steps, options = [], [], [], [], []
        mc_items, attributes = _multiple_choice_items(q_matrix, attribute_names, "MC-DINA")
        for item, item_codes, vectors, key in mc_items:
            model = _option_groups(vectors[:, key == 1], item_codes)
            n_steps = len(item_codes) - 1
            rows += [item] * n_steps
            models += [model] * n_steps
            q_rows += [key] * n_steps
            steps += list(range(1, n_steps + 1))
            options.append(item_codes)
        return cls(
            tuple(zip(rows, models, strict=True)),
            np.array(q_rows, dtype=int),
            attributes,
            steps=tuple(steps),
            options=tuple(options),
        )

    @classmethod
    def mc_rdina(
        cls,
        *,
        q_matrix: pd.DataFrame,
        attribute_names: Iterable[Any] | None = None,
        order: Literal["key_first", "presentation"] = "key_first",
        distractor_discrimination: Literal["free", "equal"]
        | Mapping[Any, Literal["free", "equal"]] = "free",
    ) -> Model:
        r"""Model multiple-choice responses by the MC-rDINA model with option utilities.

        The MC-rDINA model of DeCarlo (2025), the MC-DINA model (de la Torre, 2009) with item
        parameters on the logit scale, for items whose distractors are not coded to
        attributes. The q-vectors of the options are given as for :meth:`mc_dina`: the key
        :math:`h^\star_j` has the item's required attributes and every distractor a zero
        q-vector. With the indicator :math:`\xi_j(\alpha) = \prod_k \alpha_k^{q_{jh^\star k}}`
        every option has the utility

        .. math::

            u_{jh}(\alpha) = b_{jh} + d_{jh}\,\xi_j(\alpha), \qquad u_{jh^\star} \equiv 0,

        relative to the key (the reference option; DeCarlo, 2025, eq. 9 without coded
        distractors). The options are taken in the order :math:`o_{j1}, \dots, o_{jH_j}`, and
        option :math:`o_{jt}` is chosen with probability :math:`\sigma(\psi_{jt})` by a person
        who has not chosen the options before it:

        .. math::

            \psi_{jt}(\alpha) = u_{j o_{jt}}(\alpha) - u_{j o_{j,t+1}}(\alpha) + c_t,
            \qquad c_t = -\log(H_j - t),

            P(X_j = o_{js} \mid \alpha) = \sigma(\psi_{js}) \prod_{t < s}
            \bigl(1 - \sigma(\psi_{jt})\bigr), \qquad \sigma(\psi_{jH_j}) \equiv 1.

        The offsets :math:`c_t` make the options equally likely when all utilities are 0.
        The utilities enter the branches of stick-breaking (Linderman, Johnson & Adams, 2015)
        as differences of consecutive options, so their posterior is normal under Pólya-Gamma
        augmentation: :func:`~flexpydcm.fit` estimates the model by :class:`~flexpydcm.VB` only,
        and :func:`~flexpydcm.experimental.fit_gibbs` (experimental) draws from its posterior.

        DeCarlo (2025) takes the option probabilities as the softmax of the utilities. The two
        forms give the same family of option probabilities in the settings allowed here, so
        this is DeCarlo's model in other coordinates:

        * ``"free"`` effects (any ``order``): both leave the option probabilities of masters
          and non-masters of the key's attributes free, which is the MC-DINA model without
          coded distractors. :math:`b_{jh}` and :math:`d_{jh}` differ from DeCarlo's; his
          are :math:`\log P(h \mid \xi) / P(h^\star \mid \xi)` at :math:`\xi = 0` and the
          change of this log-ratio from :math:`\xi = 0` to :math:`1`.
        * ``"equal"`` effects with the key first: the key's attributes enter only the first
          branch, as :math:`-d_j\,\xi_j`, and the distractors' ratios do not depend on them,
          as in the softmax form. :math:`d_j` is DeCarlo's; the intercepts are another
          parameterization of his, both being fixed by the option probabilities of the
          non-masters (his are :math:`\log P(h \mid \xi = 0) / P(h^\star \mid \xi = 0)`).

        Coded distractors, partial equality constraints on the :math:`d_{jh}` and equal
        effects with the key not first would make the two forms different restrictions, so
        they are not allowed. Masters of the key's attributes choose the key more often than
        non-masters when :math:`d_{jh} < 0`: with ``order="key_first"`` the key is chosen
        with probability :math:`\sigma(c_1 - u_{j o_{j2}})`, so monotonicity holds exactly
        when :math:`d_{j o_{j2}} \le 0`. It is not enforced (see
        :attr:`UtilityVBFitResult.monotonicity`).

        Parameters
        ----------
        q_matrix : DataFrame, shape (n_options, n_attributes)
            Binary Q-matrix with one row for every option of every item and a two-level index
            (item, option), as for :meth:`mc_dina`; only the key's row may be non-zero. The
            option codes are integers in the order the options are presented.
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns.
        order : {"key_first", "presentation"}
            Stick-breaking order: the key first and the distractors in presentation order, or
            all options in presentation order (ascending option codes).
        distractor_discrimination : {"free", "equal"} or mapping
            ``"free"``: every distractor has its own :math:`d_{jh}`. ``"equal"``: all
            distractors share one :math:`d_j`, so that the key's attributes change the
            choice of the key but not the relative choice of the distractors (the "affects
            correct" model of DeCarlo, 2025, and the multiple-choice signal detection model of
            DeCarlo, 2021); it needs the key first in stick-breaking order. A mapping sets
            this per item (e.g. ``{"q1": "equal"}``); items not in it are free.

        Returns
        -------
        Model
            :attr:`options` lists the option codes of every item in stick-breaking order.

        References
        ----------
        DeCarlo, L. T. (2021). A signal detection model for multiple-choice exams. *Applied
        Psychological Measurement*, 45(6), 423-440.

        DeCarlo, L. T. (2025). On a reparameterization of the MC-DINA model. *Applied
        Psychological Measurement*. https://doi.org/10.1177/01466216251324938

        de la Torre, J. (2009). A cognitive diagnosis model for cognitively based
        multiple-choice options. *Applied Psychological Measurement*, 33(3), 163-183.

        Linderman, S. W., Johnson, M. J., & Adams, R. P. (2015). Dependent multinomial models
        made easy: Stick-breaking with the Pólya-gamma augmentation. *Advances in Neural
        Information Processing Systems*, 28.
        """
        if order not in ("key_first", "presentation"):
            raise SpecificationError(f"Unknown order={order!r}; use 'key_first' or 'presentation'.")
        rows, models, q_rows, steps, options = [], [], [], [], []
        mc_items, attributes = _multiple_choice_items(q_matrix, attribute_names, "MC-rDINA")
        if isinstance(distractor_discrimination, Mapping):
            unknown = set(distractor_discrimination) - {item for item, *_ in mc_items}
            if unknown:
                raise SpecificationError(
                    f"distractor_discrimination names items that are not in the Q-matrix: "
                    f"{sorted(map(str, unknown))}."
                )
            per_item = dict(distractor_discrimination)
        elif isinstance(distractor_discrimination, str):
            per_item = {item: distractor_discrimination for item, *_ in mc_items}
        else:
            raise SpecificationError(
                "distractor_discrimination must be 'free', 'equal' or a mapping from items to "
                f"'free' or 'equal'; got {distractor_discrimination!r}."
            )
        for item, item_codes, vectors, key in mc_items:
            keys = [h for h in range(len(item_codes)) if (vectors[h] == key).all()]
            if len(keys) != 1:
                raise SpecificationError(
                    f"Exactly one option of item {item!r} (the key) must have the item's "
                    f"required attributes in an MC-rDINA model; {len(keys)} options have them."
                )
            key_position = keys[0]
            coded = [
                item_codes[h]
                for h in range(len(item_codes))
                if h != key_position and vectors[h].any()
            ]
            if coded:
                raise SpecificationError(
                    f"The distractors {coded} of item {item!r} are coded to attributes. The "
                    "stick-breaking MC-rDINA model is DeCarlo's (2025) softmax model only "
                    "without coded distractors; use Model.mc_dina() for this item."
                )
            positions = list(range(len(item_codes)))
            if order == "key_first":
                positions = [key_position] + [h for h in positions if h != key_position]
            ordered = tuple(item_codes[h] for h in positions)
            model = _option_utilities(
                vectors[positions][:, key == 1],
                ordered,
                _discrimination_groups(
                    item, len(ordered), positions.index(key_position), per_item.get(item, "free")
                ),
            )
            n_steps = len(item_codes) - 1
            rows += [item] * n_steps
            models += [model] * n_steps
            q_rows += [key] * n_steps
            steps += list(range(1, n_steps + 1))
            options.append(tuple(item_codes[h] for h in positions))
        return cls(
            tuple(zip(rows, models, strict=True)),
            np.array(q_rows, dtype=int),
            attributes,
            steps=tuple(steps),
            options=tuple(options),
        )

    def longitudinal(
        self,
        *,
        times: int | Iterable[Any],
        invariant: bool = True,
        no_forgetting: bool | Iterable[str] = False,
        transitions: TransitionKind = "unrestricted",
        homogeneous: bool = False,
    ) -> Model:
        r"""Return the hidden Markov model of this model observed at several time points.

        The attribute pattern :math:`\alpha_{it}` of person :math:`i` at time :math:`t` follows
        a first-order Markov chain with initial class proportions :math:`\pi_c` and a
        transition matrix per pair of consecutive time points,
        :math:`\tau^{(t)}_{cc'} = P(\alpha_{i,t+1} = c' \mid \alpha_{it} = c)`; given the
        patterns, the responses at every time point follow this model's items:

        .. math::

            L_i = \sum_{c_1, \dots, c_T} \pi_{c_1} \prod_{t=1}^{T-1} \tau^{(t)}_{c_t c_{t+1}}
            \prod_{t=1}^{T} \prod_j P_{jc_t}^{x_{ijt}} (1 - P_{jc_t})^{1 - x_{ijt}}

        (Li, Cohen, Bottge & Templin, 2016; Wang, Yang, Culpepper & Douglas, 2018), computed by
        the forward algorithm. With two time points this is the transition DCM of Madison &
        Bradshaw (2018): the joint distribution of the two patterns is unrestricted.

        The transitions can be restricted (Chen, Culpepper, Wang & Douglas, 2018; Madison &
        Bradshaw, 2018):

        * ``no_forgetting``: an attribute :math:`k` once mastered stays mastered,
          :math:`\tau^{(t)}_{cc'} = 0` when :math:`\alpha_{ck} = 1` and
          :math:`\alpha_{c'k} = 0` (structural zeros).
        * ``transitions="independent"``: the attributes change independently,

          .. math::

              \tau^{(t)}_{cc'} = \prod_k P^{(t)}_k(\alpha_{c'k} \mid \alpha_{ck}),

          with a learning probability :math:`P_k(0 \to 1)` and a forgetting probability
          :math:`P_k(1 \to 0)` per attribute (none with ``no_forgetting``).
        * ``homogeneous``: :math:`\tau^{(1)} = \dots = \tau^{(T-1)}`.

        All keep the M-step of EM closed form.

        Parameters
        ----------
        times : int or iterable of str
            Number of time points (named ``"t1", "t2", ...``) or their names, in order.
        invariant : bool, default True
            Use the same item parameters at every time point (measurement invariance);
            otherwise every item has its own parameters at every time point.
        no_forgetting : bool or iterable of str, default False
            Attributes that are never lost (``True``: all attributes).
        transitions : {"unrestricted", "independent"}, default "unrestricted"
            Unrestricted transition matrices, or attributes that change independently.
        homogeneous : bool, default False
            Use the same transition matrix between all consecutive time points.

        Returns
        -------
        Model
            The response data have one column per item and time point, named
            ``f"{item}_{time}"`` (see :attr:`response_items`); a person may miss a time point.

        Raises
        ------
        SpecificationError
            For multiple-group, sequential or MC-DINA models, an attribute hierarchy, a
            structured attribute distribution, or fixed or equal item parameters.
        """
        if self.times:
            raise SpecificationError("The model is already longitudinal.")
        labels = (
            tuple(f"t{t + 1}" for t in range(times))
            if isinstance(times, int)
            else tuple(str(time) for time in times)
        )
        if no_forgetting is True:
            kept = self.attribute_names
        elif no_forgetting is False:
            kept = ()
        else:
            kept = tuple(str(name) for name in no_forgetting)
        return replace(
            self,
            times=labels,
            invariant=invariant,
            no_forgetting=kept,
            transition_kind=transitions,
            homogeneous=homogeneous,
        )

    def measurement_model(self) -> Model:
        """Return the cross-sectional model of the item parameters of a longitudinal model.

        With invariant item parameters it is the model of one time point; otherwise its items
        are the items at every time point, named like the data columns.
        """
        if not self.times:
            return self
        cross = replace(self, no_forgetting=(), transition_kind="unrestricted", homogeneous=False)
        if self.invariant:
            return replace(cross, times=())
        items = tuple(
            (f"{name}_{time}", model) for time in self.times for name, model in self.items
        )
        return replace(
            cross,
            items=items,
            q_matrix=np.tile(self.q_matrix, (len(self.times), 1)),
            times=(),
        )

    def _cross_sectional_only(self, feature: str) -> None:
        if self.times:
            raise SpecificationError(f"{feature} is not available for longitudinal models yet.")

    def with_latent(self, dist: LatentSpec) -> Model:
        """Return a model with another distribution of the attribute patterns.

        Parameters
        ----------
        dist : LatentSpec
            ``Saturated()``, ``Independent()``, ``LogLinear(max_order=...)``,
            ``HigherOrder(slopes=...)`` or ``Tetrachoric(structure=...)``.

        Returns
        -------
        Model

        Raises
        ------
        SpecificationError
            If the model has groups; give their distributions to :meth:`with_groups`.
        """
        self._cross_sectional_only("with_latent()")
        if self.groups is not None:
            raise SpecificationError("This model has groups; set latents with with_groups().")
        return replace(self, latent=dist)

    def with_mixture(self, n_components: int, *, names: Sequence[str] | None = None) -> Model:
        r"""Return a mixture model: persons belong to unobserved groups (components).

        Person :math:`i` belongs to component :math:`z_i = g` with probability
        :math:`\omega_g`; within a component the model holds with its own distribution of the
        attribute patterns and, for the items freed with :meth:`free_across_groups`, its own
        item parameters:

        .. math::

            L_i = \sum_{g=1}^G \omega_g \sum_c \pi_{c \mid g} \prod_j
            \bigl(P^{(g)}_{jc}\bigr)^{x_{ij}}\bigl(1 - P^{(g)}_{jc}\bigr)^{1 - x_{ij}},

        with :math:`P^{(g)}_{jc} = P_{jc}` for shared items (the mixture DCM of von Davier,
        2007, 2010). It is a model of :math:`G \times L` latent classes :math:`(g, c)`, so EM,
        the closed-form M-steps and the standard errors are those of a single population.
        The components can be relabelled without changing the likelihood: fit several starts
        (``EM(n_starts=...)``); ``fit`` orders the components by decreasing :math:`\omega_g`.

        Parameters
        ----------
        n_components : int
            Number of components :math:`G \ge 2`.
        names : sequence of str, optional
            Component names (default ``"c1"``, ``"c2"``, ...).

        Returns
        -------
        Model
        """
        if not isinstance(n_components, int) or n_components < 2:
            raise SpecificationError("n_components must be an integer >= 2.")
        labels = (
            tuple(f"c{g + 1}" for g in range(n_components))
            if names is None
            else tuple(str(name) for name in names)
        )
        if len(labels) != n_components:
            raise SpecificationError(f"names must give {n_components} component names.")
        return replace(self, components=labels)

    @property
    def free_group_names(self) -> tuple[str, ...]:
        """Groups or mixture components that items freed across groups are estimated in."""
        return self.components or self.group_names

    def with_clusters(self, n_classes: int, *, names: Sequence[str] | None = None) -> Model:
        r"""Return a multilevel model: persons are nested in clusters (schools, classes).

        Every cluster :math:`s` belongs to one of ``n_classes`` latent cluster classes
        :math:`w` with probability :math:`\omega_w`, and the attribute patterns of its persons
        follow the distribution of its class, :math:`\pi_{c \mid w}`; the item parameters are
        shared (measurement invariance). The likelihood of a cluster is

        .. math::

            L_s = \sum_{w=1}^W \omega_w \prod_{i \in s} \sum_c \pi_{c \mid w}
            \prod_j P_{jc}^{x_{ij}}(1 - P_{jc})^{1 - x_{ij}},

        the nonparametric random-effects latent class model of Vermunt (2003) with a DCM
        within the classes. Give every person's cluster with ``fit(..., cluster=...)``. The
        cluster classes can be relabelled without changing the likelihood: fit several starts
        (``EM(n_starts=...)``); ``fit`` orders them by decreasing :math:`\omega_w`.

        Parameters
        ----------
        n_classes : int
            Number of cluster classes :math:`W \ge 2`.
        names : sequence of str, optional
            Names of the cluster classes (default ``"w1"``, ``"w2"``, ...).

        Returns
        -------
        Model
        """
        if not isinstance(n_classes, int) or n_classes < 2:
            raise SpecificationError("n_classes must be an integer >= 2.")
        labels = (
            tuple(f"w{k + 1}" for k in range(n_classes))
            if names is None
            else tuple(str(name) for name in names)
        )
        if len(labels) != n_classes:
            raise SpecificationError(f"names must give {n_classes} cluster class names.")
        return replace(self, cluster_classes=labels)

    def with_groups(self, **latents: LatentSpec) -> Model:
        r"""Return a multiple-group model; the keyword order defines the groups.

        Each person belongs to one group (``fit(..., group=...)``). The class proportions are
        estimated separately in every group; the item parameters are shared by all groups
        (measurement invariance) unless freed with :meth:`free_across_groups`. Person
        :math:`i` in group :math:`g(i)` has the marginal likelihood

        .. math::

            L_i = \sum_c \pi^{(g(i))}_c \prod_j \bigl(P^{(g(i))}_{jc}\bigr)^{x_{ij}}
            \bigl(1 - P^{(g(i))}_{jc}\bigr)^{1 - x_{ij}}

        with :math:`P^{(g)}_{jc} = P_{jc}` for shared items (de la Torre & Lee, 2010; George &
        Robitzsch, 2014).

        Parameters
        ----------
        **latents : LatentSpec
            One distribution per group, by group name, for example
            ``with_groups(grade4=Saturated(), grade5=Saturated())``. At least two groups; all
            must currently be the same distribution. Its parameters are separate in every group;
            :meth:`with_common_ability` shares those of ``HigherOrder``.

        Returns
        -------
        Model
        """
        self._cross_sectional_only("with_groups()")
        groups = tuple((str(name), dist) for name, dist in latents.items())
        first = groups[0][1] if groups else self.latent
        return replace(self, groups=groups, latent=first)

    def with_common_ability(self, *, reference: str | None = None) -> Model:
        r"""Return a multiple-group model that measures the ability on one scale in all groups.

        For groups (:meth:`with_groups`) with the :class:`~flexpydcm.HigherOrder` distribution.
        The intercepts and slopes of the attributes are the same in every group, and the groups
        differ in the mean and the standard deviation of the ability,

        .. math::

            P(\alpha_{ik} = 1 \mid \theta_i) = \sigma(a_k\theta_i + d_k), \qquad
            \theta_i \sim N(\mu_{g(i)}, \sigma^2_{g(i)}),

        the multiple-group model of item response theory (Bock & Zimowski, 1997) applied to the
        attributes of the higher-order model (de la Torre & Douglas, 2004). The scale is set by
        the reference group, with :math:`\mu = 0` and :math:`\sigma = 1`. With
        ``HigherOrder(slopes="fixed")`` the slopes of 1 set the unit already, and
        :math:`\sigma_g = 1` in every group: only the means are estimated. Polytomous attributes
        share the intercepts :math:`d_{km}` of all their levels.

        Without this method every group has its own :math:`a_k` and :math:`d_k` and an ability
        with mean 0 and standard deviation 1, so that the abilities of the groups are not
        comparable until :func:`~flexpydcm.link_abilities` links them.
        :func:`~flexpydcm.lr_test` of the two fits tests whether the attributes relate to the
        ability in the same way in all groups. The means and standard deviations are in
        :attr:`FitResult.ability <flexpydcm.FitResult.ability>`.

        Not available with an attribute hierarchy yet.

        Parameters
        ----------
        reference : str, optional
            The group with the N(0, 1) ability (default: the first group).

        Returns
        -------
        Model

        References
        ----------
        Bock, R. D., & Zimowski, M. F. (1997). Multiple group IRT. In W. J. van der Linden &
        R. K. Hambleton (Eds.), *Handbook of modern item response theory* (pp. 433-448).
        Springer.

        de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive
        diagnosis. *Psychometrika, 69*(3), 333-353.
        """
        if self.groups is None:
            raise SpecificationError("with_common_ability() needs groups; use with_groups() first.")
        chosen = self.group_names[0] if reference is None else str(reference)
        return replace(self, ability_reference=chosen)

    def with_covariates(self, names: Iterable[str]) -> Model:
        r"""Return a model whose attribute patterns are regressed on person covariates.

        The class proportions :math:`\pi_{ic}` differ between persons through the covariates
        :math:`x_i \in \mathbb{R}^p` (their values are given to :func:`~flexpydcm.fit` with
        ``covariates=``), a latent class regression (Dayton & Macready, 1988;
        Bandeen-Roche, Miglioretti, Zeger & Rathouz, 1997). With :math:`z_i = (1, x_i)`, the
        form follows the latent distribution:

        - :class:`~flexpydcm.Saturated`: a multinomial logit with the pattern of no mastered
          attribute, :math:`c = 0`, as the reference class,

          .. math::

              \log\frac{\pi_{ic}}{\pi_{i0}} = z_i^\top\beta_c, \qquad \beta_0 = 0,

          with :math:`(L - 1)(p + 1)` parameters.
        - :class:`~flexpydcm.LogLinear` and :class:`~flexpydcm.Independent`: the main effects
          depend on the covariates and the interactions do not,

          .. math::

              \log\pi_{ic} = \sum_k \alpha_{ck}\,z_i^\top\gamma_k
              + \sum_{k<k'} \lambda_{kk'}\alpha_{ck}\alpha_{ck'} + \dots - \log Z_i,

          so that ``Independent`` is a logistic regression of every attribute on :math:`x_i`.
        - :class:`~flexpydcm.HigherOrder`: a latent regression of the continuous ability,

          .. math::

              \theta_i \mid x_i \sim N(x_i^\top\gamma, 1), \qquad
              P(\alpha_{ik} = 1 \mid \theta_i) = \sigma(a_k\theta_i + d_k),

          without intercept (it would be confounded with the :math:`d_k`) and with the
          residual variance fixed at 1 (confounded with the slopes); :math:`p` parameters
          more than ``HigherOrder``. The quadrature grid moves to every person's mean. One
          ability cannot carry covariate effects of opposite signs on different attributes;
          the likelihood then grows towards slopes 0 and :math:`|\gamma| \to \infty` (the limit
          is ``Independent`` with covariates), and :func:`~flexpydcm.fit` warns that
          :math:`\gamma` diverges.

        The covariates enter as given (no centring or scaling). Covariates are not available
        with groups, an attribute hierarchy, polytomous attributes, longitudinal models or
        :class:`~flexpydcm.VB` yet.

        Parameters
        ----------
        names : iterable of str
            Columns of the ``covariates`` table given to :func:`~flexpydcm.fit`, numeric.

        Returns
        -------
        Model
        """
        self._cross_sectional_only("with_covariates()")
        chosen = tuple(str(name) for name in names)
        if not chosen:
            raise SpecificationError("with_covariates() needs at least one covariate.")
        return replace(self, covariate_names=chosen)

    @property
    def has_covariates(self) -> bool:
        """Whether the latent distribution depends on person covariates."""
        return bool(self.covariate_names)

    def free_across_groups(self, *, items: Iterable[str]) -> Model:
        """Return a model whose ``items`` have separate parameters in every group.

        An item of a sequential model (:meth:`sequential`) is freed with all its steps.

        Parameters
        ----------
        items : iterable of str
            Items to free; added to those freed before.

        Returns
        -------
        Model
        """
        self._cross_sectional_only("free_across_groups()")
        if self.options:
            raise SpecificationError(
                f"free_across_groups() is not available for {self.polytomous_kind} yet."
            )
        chosen = {str(name) for name in items} | set(self.free_items)
        unknown = sorted(chosen - set(self.item_names))
        if unknown:
            raise SpecificationError(f"Unknown items: {', '.join(unknown)}.")
        return replace(self, free_items=tuple(n for n in self.response_items if n in chosen))

    def with_hierarchy(self, prerequisites: Iterable[tuple[str, str]]) -> Model:
        r"""Return a model whose attribute patterns respect an attribute hierarchy.

        Patterns that master an attribute without all of its prerequisites get probability
        zero (GDINA's ``att.str``; Leighton, Gierl & Hunka, 2004).

        For polytomous attributes a prerequisite is a relation between levels: a pair with the
        levels :math:`m` and :math:`n` permits only the patterns with

        .. math::

            \alpha_{cl} \ge n \implies \alpha_{ck} \ge m .

        An attribute with M levels is equivalent to :math:`M - 1` binary attributes
        :math:`1\{\alpha_k \ge m\}` in a linear hierarchy (de la Torre, Qiu & Santos, 2025), so
        that this is the usual hierarchy among these binary attributes. The papers do not
        define prerequisites between two polytomous attributes; this definition is
        flexpydcm's.

        Parameters
        ----------
        prerequisites : iterable of (str, str)
            Pairs ``(prerequisite, attribute)``: ``attribute`` can only be mastered when
            ``prerequisite`` is. A linear hierarchy A1 → A2 → A3 is
            ``[("A1", "A2"), ("A2", "A3")]``. ``"A1>=2"`` names a level of a polytomous
            attribute, and an attribute name alone means level 1 or higher:
            ``("A1>=2", "A2")`` permits level 1 of A2 only from level 2 of A1. For a level of
            A2 that never exceeds the level of A1 (with three levels) give
            ``[("A1", "A2"), ("A1>=2", "A2>=2")]``.

        Returns
        -------
        Model

        References
        ----------
        - Leighton, J. P., Gierl, M. J., & Hunka, S. M. (2004). The attribute hierarchy method
          for cognitive assessment. *Journal of Educational Measurement, 41*, 205-237.
        - de la Torre, J., Qiu, X.-L., & Santos, K. C. (2025). The generalized cognitive
          diagnosis model framework for polytomous attributes. *Psychometrika*.
          doi:10.1017/psy.2024.16
        """
        self._cross_sectional_only("with_hierarchy()")
        pairs = tuple((str(first), str(second)) for first, second in prerequisites)
        return replace(self, prerequisites=pairs)

    def fix(self, *, item: str, **values: float) -> Model:
        """Return a model with parameters of ``item`` fixed at given values.

        Parameters are named as in ``FitResult.parameters``: ``intercept``, an attribute name
        for a main effect and names joined by ``:`` for an interaction (``|`` for the DINO
        parameter), on the scale of the item's link. Names that are not Python identifiers go
        through a dictionary, e.g. ``fix(item="q3", **{"A1:A2": 0.5})``. The names are checked
        when the model is fitted, since they follow from the Q-matrix and the item model.

        Parameters
        ----------
        item : str
            Item name.
        **values : float
            Parameter values by name.

        Returns
        -------
        Model
        """
        self._binary_only("fix()")
        item = str(item)
        if item not in self.item_names:
            raise SpecificationError(f"Cannot fix unknown item {item!r}.")
        if not values:
            raise SpecificationError("fix() needs at least one parameter value.")
        new = {(i, p): v for i, p, v in self.fixed}
        for param, value in values.items():
            if not math.isfinite(float(value)):
                raise SpecificationError(f"Fixed value of {item!r} {param!r} must be finite.")
            new[(item, str(param))] = float(value)
        return replace(self, fixed=tuple((i, p, v) for (i, p), v in new.items()))

    def equal_across_items(self, *, items: Iterable[str] | None, params: Iterable[str]) -> Model:
        """Return a model where each of ``params`` is one common parameter of ``items``.

        For example ``equal_across_items(items=None, params=["intercept"])`` gives every DINA
        item the same guessing parameter. Each name in ``params`` is a separate common
        parameter, and every selected item must have it (names as in :meth:`fix`; checked when
        the model is fitted). A parameter cannot be both fixed and equal to others. The items
        connected by such constraints are estimated jointly.

        Parameters
        ----------
        items : iterable of str, or None
            At least two items (``None`` selects every item).
        params : iterable of str
            Parameter names.

        Returns
        -------
        Model
        """
        self._binary_only("equal_across_items()")
        chosen = self.item_names if items is None else tuple(str(name) for name in items)
        unknown = [name for name in chosen if name not in self.item_names]
        if unknown:
            raise SpecificationError(f"Unknown items: {', '.join(unknown)}.")
        if len(set(chosen)) < 2:
            raise SpecificationError("equal_across_items() needs at least two items.")
        if isinstance(params, str):
            raise SpecificationError("params must be an iterable of parameter names, not a str.")
        names = tuple(dict.fromkeys(str(param) for param in params))
        if not names:
            raise SpecificationError("equal_across_items() needs at least one parameter.")
        return replace(self, equal_items=(*self.equal_items, (tuple(dict.fromkeys(chosen)), names)))

    def parameter_table(self) -> pd.DataFrame:
        r"""Return the table of all parameters, to edit and pass to ``fit(..., table=...)``.

        One row per item parameter and, with ``item == "__latent__"``, per parameter of the
        latent distribution. The index names the rows: ``item.param`` as in
        :meth:`FitResult.free_parameter_names`, ``latent.param`` for the latent distribution
        (and ``item.step2.param``, ``group.item.param``, ``group.latent.param``). Edit it with
        pandas:

        - ``value``: the value of a fixed parameter, the starting value of a free one, on the
          scale of the item's link. For :class:`Saturated` the latent rows are the proportions
          of the permitted attribute patterns (rescaled to sum to 1).
        - ``free``: ``False`` fixes the parameter at ``value``, as :meth:`fix`. The latent
          distribution is always free.
        - ``free_id``: number of the free parameter (``-1`` if fixed). Rows of different items
          with the same number are one common parameter, as with :meth:`equal_across_items`.
          Newly freed rows may keep ``-1``.
        - ``prior``: a :class:`BetaPrior` or ``None``. As ``EM(item_prior=...)`` it applies to
          every success probability of the item, so all rows of an item need the same one. It is
          ignored for an item whose parameters are all fixed.
        - ``lower``, ``upper``: the range that valid probabilities allow, for information; they
          cannot be changed.

        ``item``, ``param`` (and ``step``, ``group``, ``component``) identify the rows, which can
        be reordered but not added or removed. :meth:`FitResult.parameter_table` returns the same
        table with the estimates as values.

        Returns
        -------
        DataFrame
            Values are the default starting values of :class:`EM`. Not available for
            longitudinal, multilevel and MC-rDINA models or with covariates.
        """
        from flexpydcm._parameter_table import model_table

        return model_table(self)

    def _binary_only(self, feature: str) -> None:
        self._cross_sectional_only(feature)
        if self.steps:
            raise SpecificationError(f"{feature} is not available for {self.polytomous_kind} yet.")

    @property
    def polytomous_kind(self) -> str:
        """Name the kind of polytomous model, for error messages.

        ``"MC-DINA models"``, ``"MC-rDINA models"`` or ``"sequential models"``.
        """
        if self.is_mc_rdina:
            return "MC-rDINA models"
        return "MC-DINA models" if self.options else "sequential models"

    @property
    def is_mc(self) -> bool:
        """Whether the model is an MC-DINA or MC-rDINA model (see :meth:`mc_dina`)."""
        return bool(self.options)

    @property
    def is_mc_rdina(self) -> bool:
        """Whether the model is an MC-rDINA model (see :meth:`mc_rdina`)."""
        return any(isinstance(model, OptionUtilities) for _, model in self.items)

    @property
    def constrained_items(self) -> set[str]:
        """Items with a fixed parameter or a parameter equal to another item's."""
        return {item for item, _, _ in self.fixed} | {
            item for chosen, _ in self.equal_items for item in chosen
        }

    @property
    def item_names(self) -> tuple[str, ...]:
        """Item names in Q-matrix row order (repeated for the steps of a sequential item)."""
        return tuple(name for name, _ in self.items)

    @property
    def response_items(self) -> tuple[str, ...]:
        """Items of the response data (one per item, also for a sequential model).

        A longitudinal model has one column per item and time point, ``f"{item}_{time}"``,
        time by time.
        """
        items = tuple(dict.fromkeys(self.item_names))
        if self.times:
            return tuple(f"{item}_{time}" for time in self.times for item in items)
        return items

    @property
    def is_longitudinal(self) -> bool:
        """Whether the model is a longitudinal (hidden Markov) model (see :meth:`longitudinal`)."""
        return bool(self.times)

    @property
    def is_sequential(self) -> bool:
        """Whether the model has polytomous items (see :meth:`sequential`)."""
        return bool(self.steps)

    @property
    def max_scores(self) -> tuple[int, ...]:
        """Highest response of every item in :attr:`response_items` (1 for binary items)."""
        if not self.steps:
            return (1,) * len(self.response_items)
        counts = dict.fromkeys(self.response_items, 0)
        for name in self.item_names:
            counts[name] += 1
        return tuple(counts.values())

    @property
    def group_names(self) -> tuple[str, ...]:
        """Group names of a multiple-group model (empty for a single population)."""
        return () if self.groups is None else tuple(name for name, _ in self.groups)

    @property
    def n_items(self) -> int:
        """Number of items (columns of the response data)."""
        return len(self.response_items)

    @property
    def n_attributes(self) -> int:
        """Number of attributes."""
        return len(self.attribute_names)

    @property
    def n_classes(self) -> int:
        r"""Number of latent classes (attribute patterns), :math:`\prod_k M_k`."""
        return math.prod(self.levels)

    @property
    def levels(self) -> tuple[int, ...]:
        """Number of levels of every attribute (2 for binary attributes)."""
        return self.attribute_levels or (2,) * len(self.attribute_names)

    @property
    def hierarchy_steps(self) -> tuple[tuple[int, int, int, int], ...]:
        r"""The attribute hierarchy as (k, m, l, n) with attribute indices and levels.

        Each entry permits only the patterns with :math:`\alpha_l \ge n \implies
        \alpha_k \ge m` (see :meth:`with_hierarchy`).
        """
        return tuple(
            (*self._attribute_step(first), *self._attribute_step(second))
            for first, second in self.prerequisites
        )

    def _attribute_step(self, label: str) -> tuple[int, int]:
        """Read ``"A1"`` or ``"A1>=2"`` as an attribute index and a level."""
        names = self.attribute_names
        if label in names:
            return names.index(label), 1
        name, separator, level = label.rpartition(">=")
        name, level = name.strip(), level.strip()
        if not separator or name not in names:
            raise SpecificationError(f"Unknown attribute in the hierarchy: {label}.")
        k = names.index(name)
        if not (level.isascii() and level.isdigit() and 1 <= int(level) < self.levels[k]):
            raise SpecificationError(
                f"{label!r} in the hierarchy needs a level from 1 to {self.levels[k] - 1}."
            )
        return k, int(level)

    @property
    def has_polytomous_attributes(self) -> bool:
        """Whether an attribute has more than two levels."""
        return any(m > 2 for m in self.levels)


def _resolve_q_matrix(
    q_matrix: Any, items: Iterable[Any] | None, attribute_names: Iterable[Any] | None
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Return the Q-matrix as an integer array with item and attribute names."""
    if items is not None:
        items = list(items)
    q_matrix = q_to_pandas(q_matrix, items=items)
    frame = q_matrix if isinstance(q_matrix, pd.DataFrame) else None
    try:
        q = np.asarray(q_matrix, dtype=float)
    except (TypeError, ValueError) as error:
        raise SpecificationError("q_matrix must be numeric.") from error
    if q.ndim != 2 or (q < 0).any() or (q != np.round(q)).any():
        raise SpecificationError(
            "q_matrix must be an (items × attributes) matrix of required levels (0, 1, ...)."
        )
    if items is not None:
        item_names = tuple(str(name) for name in items)
    elif frame is not None:
        item_names = tuple(str(name) for name in frame.index)
    else:
        item_names = tuple(f"item{j + 1}" for j in range(q.shape[0]))
    if attribute_names is not None:
        attributes = tuple(str(name) for name in attribute_names)
    elif frame is not None:
        attributes = tuple(str(name) for name in frame.columns)
    else:
        attributes = tuple(f"A{k + 1}" for k in range(q.shape[1]))
    return q.astype(int), item_names, attributes


def _multiple_choice_items(
    q_matrix: Any, attribute_names: Iterable[Any] | None, model_name: str
) -> tuple[list[tuple[str, tuple[int, ...], np.ndarray, np.ndarray]], tuple[str, ...]]:
    """Validate the Q-matrix of a multiple-choice model and split it by item.

    Returns, for every item in order of appearance, its name, its option codes (ascending),
    the q-vectors of its options in that order and the key's q-vector; and the attribute
    names.
    """
    q_matrix = q_to_pandas(q_matrix, levels=2)
    if not isinstance(q_matrix, pd.DataFrame) or q_matrix.index.nlevels != 2:
        raise SpecificationError(
            f"q_matrix of an {model_name} model must be a DataFrame indexed by (item, option)."
        )
    names = [str(item) for item in q_matrix.index.get_level_values(0)]
    try:
        codes = [int(option) for option in q_matrix.index.get_level_values(1)]
    except (TypeError, ValueError) as error:
        raise SpecificationError("The options in the q_matrix index must be integers.") from error
    q, _, attributes = _resolve_q_matrix(q_matrix.reset_index(drop=True), names, attribute_names)
    items = []
    for item in dict.fromkeys(names):
        chosen = sorted(
            (code, i)
            for i, (name, code) in enumerate(zip(names, codes, strict=True))
            if name == item
        )
        item_codes = tuple(code for code, _ in chosen)
        if len(set(item_codes)) != len(item_codes) or len(item_codes) < 2:
            raise SpecificationError(f"Item {item!r} needs at least two options, each listed once.")
        vectors = q[[i for _, i in chosen]]
        key = vectors.max(axis=0)
        if not key.any() or not (vectors == key).all(axis=1).any():
            raise SpecificationError(
                f"One option of item {item!r} (the key) must have a non-zero q-vector that "
                "contains the q-vectors of all its other options."
            )
        items.append((item, item_codes, vectors, key))
    return items, attributes


def _discrimination_groups(
    item: Any, n_options: int, key: int, setting: Any
) -> tuple[tuple[int, ...], ...]:
    """Return the distractors sharing an effect of the key's indicator, as positions.

    Parameters
    ----------
    item : str
        Item name, for error messages.
    n_options : int
        Number of options of the item.
    key : int
        Position of the key in stick-breaking order.
    setting : {"free", "equal"}
        The item's entry of ``distractor_discrimination`` (see :meth:`Model.mc_rdina`).
    """
    distractors = [h for h in range(n_options) if h != key]
    if setting == "free":
        return tuple((h,) for h in distractors)
    if setting == "equal":
        if key != 0:
            raise SpecificationError(
                f"distractor_discrimination='equal' for item {item!r} needs the key first in "
                "stick-breaking order (order='key_first'); otherwise the model is not "
                "DeCarlo's (2025) 'affects correct' model."
            )
        return (tuple(distractors),)
    raise SpecificationError(
        f"Unknown distractor_discrimination {setting!r} for item {item!r}; use 'free' or 'equal'."
    )


def _option_utilities(
    vectors: np.ndarray,
    codes: tuple[int, ...],
    discrimination_groups: tuple[tuple[int, ...], ...],
) -> OptionUtilities:
    """Return the groups of the reduced patterns of an MC-rDINA item.

    Parameters
    ----------
    vectors : ndarray, shape (n_options, K*)
        q-vectors of the options over the key's attributes, in stick-breaking order; only
        the key's is non-zero.
    codes : tuple of int
        Response codes of the options, in stick-breaking order.
    discrimination_groups : tuple of tuple of int
        Distractors (positions) sharing one effect of the key's indicator.
    """
    n_required = vectors.shape[1]
    key = int(np.flatnonzero(vectors.all(axis=1))[0])
    indicators = [
        int(all((g >> (n_required - 1 - k)) & 1 for k in range(n_required)))
        for g in range(2**n_required)
    ]
    return OptionUtilities(
        assignment=tuple(indicators),
        labels=("none", str(codes[key])),
        option_sets=((), (key,)),
        n_options=len(codes),
        key=key,
        discrimination_groups=discrimination_groups,
    )


def _option_groups(vectors: np.ndarray, codes: tuple[int, ...]) -> OptionGroups:
    """Return the groups of the reduced patterns of a multiple-choice item.

    Parameters
    ----------
    vectors : ndarray, shape (n_options, K*)
        q-vectors of the options over the key's attributes.
    codes : tuple of int
        Response codes of the options.
    """
    n_required = vectors.shape[1]
    patterns = np.array(
        [[(g >> (n_required - 1 - k)) & 1 for k in range(n_required)] for g in range(2**n_required)]
    )
    coded = vectors.any(axis=1)
    sets = []
    for alpha in patterns:
        options = np.flatnonzero((vectors == alpha).all(axis=1))
        if not len(options):
            options = np.flatnonzero(coded & (vectors <= alpha).all(axis=1))
        if not len(options):
            options = np.flatnonzero(~coded)
        sets.append(tuple(int(h) for h in options))
    unique = sorted(set(sets))
    return OptionGroups(
        assignment=tuple(unique.index(options) for options in sets),
        labels=tuple(",".join(str(codes[h]) for h in options) or "none" for options in unique),
        option_sets=tuple(unique),
        n_options=len(codes),
    )


def _resolve_levels(levels: int | Iterable[int] | None, n_attributes: int) -> tuple[int, ...]:
    """Return the number of levels per attribute (empty for binary attributes)."""
    if levels is None:
        return ()
    if isinstance(levels, int | np.integer):
        values = (int(levels),) * n_attributes
    else:
        try:
            values = tuple(int(m) for m in levels)
        except (TypeError, ValueError) as error:
            raise SpecificationError("attribute_levels must be integers.") from error
    return () if all(m == 2 for m in values) else values
