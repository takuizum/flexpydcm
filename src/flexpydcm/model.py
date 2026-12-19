"""Model specification (Spec layer)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd

from flexpydcm.errors import SpecificationError
from flexpydcm.items import ItemModel, OptionGroups, OptionUtilities
from flexpydcm.latent import HigherOrder, LatentSpec, LogLinear, Saturated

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
        Attribute hierarchy as (prerequisite, attribute) pairs (see :meth:`with_hierarchy`).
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
    invariant : bool
        Whether the item parameters of a longitudinal model are the same at every time point.
    attribute_levels : tuple of int
        Number of levels :math:`M_k` of every attribute (``0, ..., M_k - 1``); empty for
        binary attributes. A Q-matrix entry is the level the item requires (see
        :meth:`uniform`).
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
        for prerequisite, attribute in self.prerequisites:
            unknown = {prerequisite, attribute} - set(self.attribute_names)
            if unknown:
                raise SpecificationError(
                    f"Unknown attribute in the hierarchy: {', '.join(sorted(unknown))}."
                )
            if prerequisite == attribute:
                raise SpecificationError(f"{attribute!r} cannot be its own prerequisite.")
        self._validate_groups()
        if self.times:
            self._validate_times()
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
        if self.has_polytomous_attributes:
            if (
                self.steps
                or self.groups is not None
                or self.fixed
                or self.equal_items
                or self.prerequisites
                or self.times
                or not isinstance(self.latent, Saturated)
            ):
                raise SpecificationError(
                    "Polytomous attributes are available for single-population models of binary "
                    "items with the saturated attribute distribution and no hierarchy, fixed or "
                    "equal parameters yet."
                )
            monotone = [name for name, model in self.items if model.monotone]
            if monotone:
                raise SpecificationError(
                    f"monotone=True is not available with polytomous attributes yet "
                    f"({', '.join(monotone)})."
                )

    def _validate_times(self) -> None:
        if len(self.times) < 2 or len(set(self.times)) != len(self.times):
            raise SpecificationError("times must name at least two distinct time points.")
        if not isinstance(self.invariant, bool):
            raise SpecificationError(f"invariant must be True or False, got {self.invariant!r}.")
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

    def _validate_groups(self) -> None:
        if self.groups is None:
            if self.free_items:
                raise SpecificationError("free_across_groups() needs groups; use with_groups().")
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
            (pG-DINA; Chen & de la Torre, 2013), and :class:`GDM` the levels themselves.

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
        | Mapping[Any, Literal["free", "equal"] | Iterable[Iterable[int]]] = "free",
    ) -> Model:
        r"""Model multiple-choice responses by the MC-rDINA model with option utilities.

        A stick-breaking counterpart of the MC-rDINA model of DeCarlo (2025), the MC-DINA
        model (de la Torre, 2009) with item parameters on the logit scale. The q-vectors of
        the options are
        given as for :meth:`mc_dina`: the key :math:`h^\star_j` has the item's required
        attributes, and a *coded* distractor :math:`h` a non-zero q-vector
        :math:`q_{jh} \preceq q_{jh^\star}`. With the indicators
        :math:`\xi_j(\alpha) = \prod_k \alpha_k^{q_{jh^\star k}}` and
        :math:`\xi_{jh}(\alpha) = \prod_k \alpha_k^{q_{jhk}}`, every option has the utility

        .. math::

            u_{jh}(\alpha) = b_{jh} + d_{jh}\,\xi_j(\alpha) + d'_{jh}\,\xi_{jh}(\alpha),
            \qquad u_{jh^\star} \equiv 0,

        relative to the key (the reference option); :math:`d'_{jh}` exists for coded
        distractors only (DeCarlo, 2025, eq. 9). The options are taken in the order
        :math:`o_{j1}, \dots, o_{jH_j}`, and option :math:`o_{jt}` is chosen with
        probability :math:`\sigma(\psi_{jt})` by a person who has not chosen the options
        before it:

        .. math::

            \psi_{jt}(\alpha) = u_{j o_{jt}}(\alpha) - u_{j o_{j,t+1}}(\alpha) + c_t,
            \qquad c_t = -\log(H_j - t),

            P(X_j = o_{js} \mid \alpha) = \sigma(\psi_{js}) \prod_{t < s}
            \bigl(1 - \sigma(\psi_{jt})\bigr), \qquad \sigma(\psi_{jH_j}) \equiv 1.

        The offsets :math:`c_t` make the options equally likely when all utilities are 0.
        DeCarlo (2025) takes the option probabilities as the softmax of the utilities; here
        the utilities enter the branches of stick-breaking (Linderman, Johnson & Adams, 2015)
        as differences of consecutive options, which keeps their posterior normal under
        Pólya-Gamma augmentation. The two give the same option probabilities with free or
        equal effects :math:`d_{jh}` and no coded distractors (then both are the MC-DINA
        model, or its "affects correct" restriction); with coded distractors or partial
        constraints on the :math:`d_{jh}` they are different restrictions. For example, with
        ``order="key_first"`` the key's probability depends on the utility of option
        :math:`o_{j2}` only, so the effect :math:`d'_{jh}` of a coded distractor placed later
        does not change it.
        Masters of the key's attributes choose the key more often than non-masters when
        :math:`d_{jh} < 0`: with ``order="key_first"`` the key is chosen with probability
        :math:`\sigma(c_1 - u_{j o_{j2}})`, so monotonicity holds exactly when
        :math:`d_{j o_{j2}} \le 0`. It is not enforced (see :attr:`UtilityVBFitResult
        .monotonicity`). With ``distractor_discrimination="free"`` and no coded distractors
        the model has the likelihood of the MC-DINA model; the stick-breaking form makes the
        utilities' posterior normal under Pólya-Gamma augmentation, and the model is
        estimated by :class:`~flexpydcm.VB` only.

        Parameters
        ----------
        q_matrix : DataFrame, shape (n_options, n_attributes)
            Binary Q-matrix with one row for every option of every item and a two-level index
            (item, option), as for :meth:`mc_dina`. The option codes are integers in the
            order the options are presented.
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
            DeCarlo, 2021). A mapping sets this per item: an item maps to ``"free"``,
            ``"equal"`` or a list of groups of distractor codes, the distractors of every
            group sharing one effect (e.g. ``{"q1": [[2, 3]]}``: options 2 and 3 of item
            ``"q1"`` share one :math:`d`, option 4 keeps its own). Distractors in no group,
            and items not in the mapping, are free. In the stick-breaking form, equal effects
            of two consecutive options :math:`o_{jt}, o_{j,t+1}` make branch :math:`t`
            independent of the key's attributes; unlike in the softmax form, the ratio of
            their probabilities may still change with them when a later option has its own
            effect, and what a group restricts depends on ``order``. This is the linear constraint
            :math:`\theta_j = A_j\phi_j` on the item's parameters with free :math:`\phi_j`:
            the branch design becomes :math:`A_j^\top x_{jt}`, so the posterior of
            :math:`\phi_j` stays normal.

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
                f"'free', 'equal' or groups of distractor codes; got {distractor_discrimination!r}."
            )
        for item, item_codes, vectors, key in mc_items:
            keys = [h for h in range(len(item_codes)) if (vectors[h] == key).all()]
            if len(keys) != 1:
                raise SpecificationError(
                    f"Exactly one option of item {item!r} (the key) must have the item's "
                    f"required attributes in an MC-rDINA model; {len(keys)} options have them."
                )
            key_position = keys[0]
            positions = list(range(len(item_codes)))
            if order == "key_first":
                positions = [key_position] + [h for h in positions if h != key_position]
            ordered = tuple(item_codes[h] for h in positions)
            model = _option_utilities(
                vectors[positions][:, key == 1],
                ordered,
                _discrimination_groups(
                    item, ordered, positions.index(key_position), per_item.get(item, "free")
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

    def longitudinal(self, *, times: int | Iterable[Any], invariant: bool = True) -> Model:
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

        Parameters
        ----------
        times : int or iterable of str
            Number of time points (named ``"t1", "t2", ...``) or their names, in order.
        invariant : bool, default True
            Use the same item parameters at every time point (measurement invariance);
            otherwise every item has its own parameters at every time point.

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
        return replace(self, times=labels, invariant=invariant)

    def measurement_model(self) -> Model:
        """Return the cross-sectional model of the item parameters of a longitudinal model.

        With invariant item parameters it is the model of one time point; otherwise its items
        are the items at every time point, named like the data columns.
        """
        if not self.times:
            return self
        if self.invariant:
            return replace(self, times=())
        items = tuple(
            (f"{name}_{time}", model) for time in self.times for name, model in self.items
        )
        return replace(
            self, items=items, q_matrix=np.tile(self.q_matrix, (len(self.times), 1)), times=()
        )

    def _cross_sectional_only(self, feature: str) -> None:
        if self.times:
            raise SpecificationError(f"{feature} is not available for longitudinal models yet.")

    def with_latent(self, dist: LatentSpec) -> Model:
        """Return a model with another distribution of the attribute patterns.

        Parameters
        ----------
        dist : LatentSpec
            ``Saturated()``, ``Independent()``, ``LogLinear(max_order=...)`` or
            ``HigherOrder(slopes=...)``.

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
            must currently be the same distribution.

        Returns
        -------
        Model
        """
        self._cross_sectional_only("with_groups()")
        groups = tuple((str(name), dist) for name, dist in latents.items())
        first = groups[0][1] if groups else self.latent
        return replace(self, groups=groups, latent=first)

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
        """Return a model whose attribute patterns respect an attribute hierarchy.

        Patterns that master an attribute without all of its prerequisites get probability
        zero (GDINA's ``att.str``).

        Parameters
        ----------
        prerequisites : iterable of (str, str)
            Pairs ``(prerequisite, attribute)``: ``attribute`` can only be mastered when
            ``prerequisite`` is. A linear hierarchy A1 → A2 → A3 is
            ``[("A1", "A2"), ("A2", "A3")]``.

        Returns
        -------
        Model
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
    def has_polytomous_attributes(self) -> bool:
        """Whether an attribute has more than two levels."""
        return any(m > 2 for m in self.levels)


def _resolve_q_matrix(
    q_matrix: Any, items: Iterable[Any] | None, attribute_names: Iterable[Any] | None
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Return the Q-matrix as an integer array with item and attribute names."""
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
    item: Any, codes: tuple[int, ...], key: int, setting: Any
) -> tuple[tuple[int, ...], ...]:
    """Return the distractors sharing an effect of the key's indicator, as positions.

    Parameters
    ----------
    item : str
        Item name, for error messages.
    codes : tuple of int
        Response codes of the options, in stick-breaking order.
    key : int
        Position of the key in ``codes``.
    setting : {"free", "equal"} or iterable of iterable of int
        The item's entry of ``distractor_discrimination`` (see :meth:`Model.mc_rdina`).
    """
    distractors = [h for h in range(len(codes)) if h != key]
    if isinstance(setting, str):
        if setting == "free":
            return tuple((h,) for h in distractors)
        if setting == "equal":
            return (tuple(distractors),)
        raise SpecificationError(
            f"Unknown distractor_discrimination {setting!r} for item {item!r}; use 'free', "
            "'equal' or groups of distractor codes."
        )
    try:
        groups = [[int(code) for code in group] for group in setting]
    except (TypeError, ValueError) as error:
        raise SpecificationError(
            f"distractor_discrimination of item {item!r} must be 'free', 'equal' or a list of "
            f"groups of distractor codes, e.g. [[2, 3]]; got {setting!r}."
        ) from error
    listed = [code for group in groups for code in group]
    if len(listed) != len(set(listed)):
        raise SpecificationError(
            f"A distractor of item {item!r} is in more than one group of distractor_discrimination."
        )
    distractor_codes = [codes[h] for h in distractors]
    wrong = [code for code in listed if code not in distractor_codes]
    if wrong:
        raise SpecificationError(
            f"distractor_discrimination of item {item!r} lists {wrong}, which are not its "
            f"distractors {sorted(distractor_codes)}."
        )
    position = {code: h for h, code in enumerate(codes)}
    grouped = [sorted(position[code] for code in group) for group in groups if group]
    grouped += [[h] for h in distractors if codes[h] not in listed]
    return tuple(tuple(group) for group in sorted(grouped))


def _option_utilities(
    vectors: np.ndarray,
    codes: tuple[int, ...],
    discrimination_groups: tuple[tuple[int, ...], ...],
) -> OptionUtilities:
    """Return the groups of the reduced patterns of an MC-rDINA item.

    Parameters
    ----------
    vectors : ndarray, shape (n_options, K*)
        q-vectors of the options over the key's attributes, in stick-breaking order.
    codes : tuple of int
        Response codes of the options, in stick-breaking order.
    discrimination_groups : tuple of tuple of int
        Distractors (positions) sharing one effect of the key's indicator.
    """
    n_required = vectors.shape[1]
    patterns = np.array(
        [[(g >> (n_required - 1 - k)) & 1 for k in range(n_required)] for g in range(2**n_required)]
    )
    key = int(np.flatnonzero(vectors.all(axis=1))[0])
    coded = tuple(int(h) for h in np.flatnonzero(vectors.any(axis=1)) if h != key)
    indicators = [
        tuple(int((vectors[h] <= alpha).all()) for h in (key, *coded)) for alpha in patterns
    ]
    unique = sorted(set(indicators))
    return OptionUtilities(
        assignment=tuple(unique.index(features) for features in indicators),
        labels=tuple(
            ",".join(str(codes[h]) for h, on in zip((key, *coded), features, strict=True) if on)
            or "none"
            for features in unique
        ),
        option_sets=tuple(
            tuple(h for h, on in zip((key, *coded), features, strict=True) if on)
            for features in unique
        ),
        n_options=len(codes),
        key=key,
        coded=coded,
        features=tuple(unique),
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
