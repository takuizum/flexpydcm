r"""Item models (Spec layer).

Every item model is a special case of the G-DINA framework (de la Torre, 2011): for an item
that requires the attributes :math:`\alpha^*_j`,

.. math::

    g\bigl(P(X_j = 1 \mid \alpha^*_j)\bigr)
        = \delta_{j0} + \sum_k \delta_{jk}\alpha_k + \sum_{k<k'} \delta_{jkk'}\alpha_k\alpha_{k'}
          + \dots

with a link :math:`g` and a subset of the effects, called the *structure* here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal, get_args

from flexpydcm.errors import SpecificationError

__all__ = ["ACDM", "DINA", "DINO", "GDINA", "LLM", "RRUM", "ItemModel", "Link", "Structure"]

Link = Literal["identity", "logit", "log"]
Structure = Literal["saturated", "conjunctive", "disjunctive", "additive", "grouped"]


@dataclass(frozen=True)
class ItemModel:
    """Base class of item models.

    Subclasses define ``structure`` (which effects of the required attributes enter the
    model) and ``link`` (the scale on which the effects are additive).
    """

    structure: ClassVar[Structure]
    link: ClassVar[Link]
    uses_levels: ClassVar[bool] = False
    monotone: bool = field(default=False, kw_only=True)
    r"""Constrain the success probability not to decrease when more of the required attributes
    are mastered: :math:`\alpha^*_j \preceq \alpha'^*_j \Rightarrow P_j(\alpha^*_j) \le
    P_j(\alpha'^*_j)` (R GDINA's ``mono.constraint``). Available for :class:`GDINA` (items
    with at most four required attributes), :class:`DINA` and :class:`DINO`, estimated by
    :class:`~flexpydcm.EM`."""

    def __post_init__(self) -> None:
        """Validate the monotonicity flag."""
        if not isinstance(self.monotone, bool):
            raise SpecificationError(f"monotone must be True or False, got {self.monotone!r}.")
        if self.monotone and self.structure == "additive":
            raise SpecificationError(
                f"monotone=True is not available for {type(self).__name__} yet; use GDINA, DINA "
                "or DINO."
            )


@dataclass(frozen=True)
class GDINA(ItemModel):
    """Saturated G-DINA model: all main effects and interactions (de la Torre, 2011).

    Parameters
    ----------
    link : {"identity", "logit", "log"}
        Link function. The three links give the same fit and differ only in the scale of the
        reported parameters; ``"logit"`` is the saturated log-linear CDM.
    """

    structure: ClassVar[Structure] = "saturated"
    link: Link = "identity"  # type: ignore[misc]

    def __post_init__(self) -> None:
        """Validate the link and the monotonicity flag."""
        super().__post_init__()
        if self.link not in get_args(Link):
            raise SpecificationError(
                f"Unknown link {self.link!r}; use one of {', '.join(get_args(Link))}."
            )


@dataclass(frozen=True)
class DINA(ItemModel):
    """DINA model: success requires all required attributes (Junker & Sijtsma, 2001)."""

    structure: ClassVar[Structure] = "conjunctive"
    link: ClassVar[Link] = "identity"


@dataclass(frozen=True)
class DINO(ItemModel):
    """DINO model: any one required attribute suffices (Templin & Henson, 2006)."""

    structure: ClassVar[Structure] = "disjunctive"
    link: ClassVar[Link] = "identity"


@dataclass(frozen=True)
class ACDM(ItemModel):
    """Additive CDM: main effects on the probability scale (de la Torre, 2011)."""

    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "identity"


@dataclass(frozen=True)
class LLM(ItemModel):
    """Linear logistic model: main effects on the logit scale (Maris, 1999)."""

    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "logit"


@dataclass(frozen=True)
class GDM(ItemModel):
    r"""General diagnostic model: main effects of the attribute levels on the logit scale.

    .. math::

        \operatorname{logit} P(X_j = 1 \mid \alpha) = \delta_{j0}
            + \sum_{k : q_{jk} > 0} \delta_{jk}\,\alpha_k

    with the levels :math:`\alpha_k \in \{0, \dots, M_k - 1\}` of the required attributes
    (von Davier, 2008). The 2PL-type GDM with equally spaced levels; on binary attributes it is
    the :class:`LLM`. Unlike the G-DINA family, the level a Q-matrix entry asks for does not
    matter: an entry above 0 includes the attribute.
    """

    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "logit"
    uses_levels: ClassVar[bool] = True


@dataclass(frozen=True)
class RRUM(ItemModel):
    """Reduced RUM: main effects on the log scale (Hartz, 2002)."""

    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "log"


@dataclass(frozen=True)
class OptionGroups(ItemModel):
    """Steps of a multiple-choice item (internal; built by :meth:`Model.mc_dina`).

    The success probability is a free parameter for every group of reduced attribute
    patterns; the groups come from the q-vectors of the options (de la Torre, 2009).

    Parameters
    ----------
    assignment : tuple of int
        Group of every reduced pattern, in binary counting order over the required attributes.
    labels : tuple of str
        Group names (the options coded for the group, e.g. ``"2,3"``).
    option_sets : tuple of tuple of int
        Positions (``0, ..., H - 1``) of the options coded for every group.
    n_options : int
        Number of options of the item.
    """

    structure: ClassVar[Structure] = "grouped"
    link: ClassVar[Link] = "identity"
    assignment: tuple[int, ...] = ()
    labels: tuple[str, ...] = ()
    option_sets: tuple[tuple[int, ...], ...] = ()
    n_options: int = 0


@dataclass(frozen=True)
class OptionUtilities(OptionGroups):
    r"""Branches of a multiple-choice item of the MC-rDINA model (internal).

    Built by :meth:`Model.mc_rdina`. The groups are the distinct values of the attribute
    indicators of the item: the key's
    :math:`\xi_j(\alpha)` and those of the coded distractors :math:`\xi_{jh}(\alpha)`. The
    options are in stick-breaking order (the order of :attr:`Model.options`).

    Parameters
    ----------
    key : int
        Position of the key in stick-breaking order.
    coded : tuple of int
        Positions of the distractors with a non-zero q-vector, in stick-breaking order.
    features : tuple of tuple of int
        Indicators of every group: the key's, then those of ``coded``.
    discrimination_groups : tuple of tuple of int
        Distractors (positions in stick-breaking order) that share one effect of the key's
        indicator, one tuple per effect, ordered by their first distractor; every distractor
        is in exactly one.
    """

    key: int = 0
    coded: tuple[int, ...] = ()
    features: tuple[tuple[int, ...], ...] = ()
    discrimination_groups: tuple[tuple[int, ...], ...] = ()
