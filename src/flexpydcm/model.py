"""Model specification (Spec layer)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from flexpydcm.errors import SpecificationError
from flexpydcm.items import ItemModel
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
    """

    items: tuple[tuple[str, ItemModel], ...]
    q_matrix: np.ndarray
    attribute_names: tuple[str, ...]
    latent: LatentSpec = field(default_factory=Saturated)
    prerequisites: tuple[tuple[str, str], ...] = ()
    groups: tuple[tuple[str, LatentSpec], ...] | None = None
    free_items: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the specification."""
        q = self.q_matrix
        if q.ndim != 2 or not np.isin(q, (0, 1)).all():
            raise SpecificationError("q_matrix must be a binary (items × attributes) matrix.")
        if q.shape != (len(self.items), len(self.attribute_names)):
            raise SpecificationError(
                f"q_matrix has shape {q.shape}, but the model has {len(self.items)} items and "
                f"{len(self.attribute_names)} attributes."
            )
        if len(set(self.item_names)) != len(self.items):
            raise SpecificationError("Item names must be unique.")
        if len(set(self.attribute_names)) != len(self.attribute_names):
            raise SpecificationError("Attribute names must be unique.")
        empty = [name for name, row in zip(self.item_names, q, strict=True) if row.sum() == 0]
        if empty:
            raise SpecificationError(
                f"Every item must require at least one attribute; none for {', '.join(empty)}."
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
    ) -> Model:
        """Use the same item model for every item.

        Parameters
        ----------
        item_model : ItemModel
            For example ``GDINA()`` or ``DINA()``.
        q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
            Binary Q-matrix. The index and columns of a DataFrame give the item and attribute
            names.
        items : iterable of str, optional
            Item names; default: the Q-matrix index, or ``item1, item2, ...`` for an array.
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns, or ``A1, A2, ...`` for an array.

        Returns
        -------
        Model
        """
        q, item_names, attributes = _resolve_q_matrix(q_matrix, items, attribute_names)
        return cls(tuple((name, item_model) for name in item_names), q, attributes)

    @classmethod
    def from_items(
        cls,
        items: Mapping[str, ItemModel],
        *,
        q_matrix: Any,
        attribute_names: Iterable[Any] | None = None,
    ) -> Model:
        """Give each item its own model.

        Parameters
        ----------
        items : mapping of str to ItemModel
            Item names and models. For an array ``q_matrix`` the order must be the row order;
            for a DataFrame the rows are matched by name.
        q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
            Binary Q-matrix.
        attribute_names : iterable of str, optional
            Attribute names; default: the Q-matrix columns, or ``A1, A2, ...`` for an array.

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
        return cls(tuple(zip(names, items.values(), strict=True)), q, attributes)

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
        groups = tuple((str(name), dist) for name, dist in latents.items())
        first = groups[0][1] if groups else self.latent
        return replace(self, groups=groups, latent=first)

    def free_across_groups(self, *, items: Iterable[str]) -> Model:
        """Return a model whose ``items`` have separate parameters in every group.

        Parameters
        ----------
        items : iterable of str
            Items to free; added to those freed before.

        Returns
        -------
        Model
        """
        chosen = {str(name) for name in items} | set(self.free_items)
        unknown = sorted(chosen - set(self.item_names))
        if unknown:
            raise SpecificationError(f"Unknown items: {', '.join(unknown)}.")
        return replace(self, free_items=tuple(n for n in self.item_names if n in chosen))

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
        pairs = tuple((str(first), str(second)) for first, second in prerequisites)
        return replace(self, prerequisites=pairs)

    @property
    def item_names(self) -> tuple[str, ...]:
        """Item names in Q-matrix row order."""
        return tuple(name for name, _ in self.items)

    @property
    def group_names(self) -> tuple[str, ...]:
        """Group names of a multiple-group model (empty for a single population)."""
        return () if self.groups is None else tuple(name for name, _ in self.groups)

    @property
    def n_items(self) -> int:
        """Number of items."""
        return len(self.items)

    @property
    def n_attributes(self) -> int:
        """Number of attributes."""
        return len(self.attribute_names)

    @property
    def n_classes(self) -> int:
        """Number of latent classes (attribute patterns), ``2 ** n_attributes``."""
        return int(2**self.n_attributes)


def _resolve_q_matrix(
    q_matrix: Any, items: Iterable[Any] | None, attribute_names: Iterable[Any] | None
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Return the Q-matrix as an integer array with item and attribute names."""
    frame = q_matrix if isinstance(q_matrix, pd.DataFrame) else None
    try:
        q = np.asarray(q_matrix, dtype=float)
    except (TypeError, ValueError) as error:
        raise SpecificationError("q_matrix must be numeric.") from error
    if q.ndim != 2 or not np.isin(q, (0, 1)).all():
        raise SpecificationError("q_matrix must be a binary (items × attributes) matrix.")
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
