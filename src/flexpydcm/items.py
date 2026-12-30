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

__all__ = [
    "ACDM",
    "DINA",
    "DINO",
    "FAM",
    "GDINA",
    "LLM",
    "RRUM",
    "SPCDM",
    "ItemModel",
    "Link",
    "RequiredLevel",
    "Structure",
]

Link = Literal["identity", "logit", "log"]
Structure = Literal["saturated", "conjunctive", "disjunctive", "additive", "grouped"]
RequiredLevel = Literal["ignore", "minimum", "maximum"]


@dataclass(frozen=True)
class ItemModel:
    """Base class of item models.

    Subclasses define ``structure`` (which effects of the required attributes enter the
    model) and ``link`` (the scale on which the effects are additive). A subclass of your own
    that defines the two is used like a built-in model; ``structure`` is ``"saturated"``,
    ``"conjunctive"``, ``"disjunctive"`` or ``"additive"`` and ``link`` is ``"identity"``,
    ``"logit"`` or ``"log"``. Its other methods and fields are not read.
    """

    structure: ClassVar[Structure]
    link: ClassVar[Link]
    uses_levels: ClassVar[bool] = False
    level_effects: ClassVar[bool] = False
    monotone: bool = field(default=False, kw_only=True)
    r"""Constrain the success probability not to decrease when more of the required attributes
    are mastered: :math:`\alpha^*_j \preceq \alpha'^*_j \Rightarrow P_j(\alpha^*_j) \le
    P_j(\alpha'^*_j)` (R GDINA's ``mono.constraint``). For polytomous attributes
    :math:`\preceq` compares every attribute: for the pG-DINA (:class:`GDINA`, :class:`DINA`,
    :class:`DINO`) the indicators :math:`1\{\alpha_k \ge q_{jk}\}`, for :class:`SPCDM` the
    levels, so that the probability does not decrease when a level rises. Available for
    :class:`GDINA` and :class:`SPCDM` (items with at most four required binary attributes, or
    for example two attributes with up to five levels), :class:`DINA`, :class:`DINO` and
    subclasses with their structures, estimated by :class:`~flexpydcm.EM`, and for :class:`LLM`
    (every main effect is at least 0), only by :func:`~flexpydcm.experimental.fit_gibbs`."""

    def __post_init__(self) -> None:
        """Validate the class variables and the monotonicity flag."""
        check_item_model(self)
        if not isinstance(self.monotone, bool):
            raise SpecificationError(f"monotone must be True or False, got {self.monotone!r}.")
        additive_logit = self.link == "logit" and not self.uses_levels
        if self.monotone and self.structure == "additive" and not additive_logit:
            raise SpecificationError(
                f"monotone=True is not available for {type(self).__name__} yet; use GDINA, "
                "SPCDM, DINA or DINO, or LLM with experimental.fit_gibbs()."
            )


def check_item_model(model: ItemModel) -> None:
    """Raise unless the design compiler can build ``model`` (user subclasses included).

    Without this check an unknown structure is compiled as an additive one and an unknown link
    raises a bare ``KeyError``.

    Raises
    ------
    SpecificationError
        If ``structure`` or ``link`` is missing or unknown, or ``uses_levels`` and
        ``level_effects`` are combined with a structure that cannot take them.
    """
    name = type(model).__name__
    structure = getattr(model, "structure", None)
    link = getattr(model, "link", None)
    if structure is None or link is None:
        raise SpecificationError(
            f"{name} must define the class variables structure and link; ItemModel itself is "
            "a base class (use GDINA(), DINA(), ...)."
        )
    allowed = [s for s in get_args(Structure) if s != "grouped"]
    if structure not in allowed and not (
        structure == "grouped" and isinstance(model, OptionGroups)
    ):
        raise SpecificationError(
            f"Unknown structure {structure!r} of {name}; use one of {', '.join(allowed)}. New "
            "design matrices and response functions cannot be added by a subclass yet."
        )
    if link not in get_args(Link):
        raise SpecificationError(f"Unknown link {link!r}; use one of {', '.join(get_args(Link))}.")
    # Attribute levels give one group per level pattern: the additive structure can take that,
    # and the saturated one only with an effect for every level.
    levels_ok = (
        (structure == "additive" or (structure == "saturated" and model.level_effects))
        if model.uses_levels
        else not model.level_effects
    )
    if not levels_ok:
        raise SpecificationError(
            f"{name} combines uses_levels={model.uses_levels}, "
            f"level_effects={model.level_effects} and structure {structure!r}, which is not "
            "supported; leave uses_levels and level_effects False, or subclass GDM, FAM or SPCDM."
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
class SPCDM(ItemModel):
    r"""Saturated polytomous-attribute CDM (sp-CDM): an effect for every level of the attributes.

    .. math::

        g\bigl(P(X_j = 1 \mid \alpha)\bigr) = \delta_{j0}
            + \sum_{k}\sum_{m=1}^{M_k-1}\delta_{jkm}\,I[\alpha_k = m]
            + \sum_{k<k'}\sum_{m=1}^{M_k-1}\sum_{m'=1}^{M_{k'}-1}
              \delta_{jkmk'm'}\,I[\alpha_k = m]\,I[\alpha_{k'} = m'] + \dots
            + \sum_{m_1, \dots, m_{K^*_j}}\delta_{j1m_1\dots K^*_jm_{K^*_j}}
              \prod_{k} I[\alpha_k = m_k]

    over the attributes :math:`k` the item requires, with levels :math:`\alpha_k \in \{0,
    \dots, M_k - 1\}` and level 0 as the baseline (de la Torre, Qiu & Santos, 2025, Eqs. 1-3).
    An item has :math:`\prod_k M_k` parameters, one per combination of the levels of its
    required attributes: unlike the pG-DINA (:class:`GDINA` on polytomous attributes), every
    level may change the success probability. The level a Q-matrix entry asks for does not
    matter: an entry above 0 includes the attribute. On binary attributes the sp-CDM is the
    :class:`GDINA` model.

    Parameters
    ----------
    link : {"identity", "logit", "log"}
        Link function :math:`g`. The three links give the same fit and differ only in the scale
        of the reported parameters.
    """

    structure: ClassVar[Structure] = "saturated"
    uses_levels: ClassVar[bool] = True
    level_effects: ClassVar[bool] = True
    link: Link = "identity"  # type: ignore[misc]

    def __post_init__(self) -> None:
        """Validate the link and the monotonicity flag."""
        super().__post_init__()
        if self.link not in get_args(Link):
            raise SpecificationError(
                f"Unknown link {self.link!r}; use one of {', '.join(get_args(Link))}."
            )


@dataclass(frozen=True)
class FAM(ItemModel):
    r"""Fully additive model for polytomous attributes (fA-M): main effects of the levels.

    .. math::

        g\bigl(P(X_j = 1 \mid \alpha)\bigr) = \delta_{j0}
            + \sum_{k}\sum_{m=1}^{M_k-1}\delta_{jkm}\,I[\alpha_k = m]

    over the attributes :math:`k` the item requires, with level 0 as the baseline: the
    :class:`SPCDM` without interactions (Yakar et al., 2021; de la Torre, Qiu & Santos, 2025,
    Eq. 8). With the identity link it is the fA-M; with the logit link the logit sp-CDM without
    interactions (the paper's GDM-PA, Table 2); with the log link the log sp-CDM without
    interactions, the RUM for polytomous attributes (RUM-PA; Templin, 2004; the paper's
    Eq. 19). On binary attributes the three are :class:`ACDM`, :class:`LLM` and :class:`RRUM`.

    ``required_level`` uses the level :math:`q_{jk}` the Q-matrix asks for:

    * ``"ignore"`` (default): every level has its own effect; an entry above 0 only includes
      the attribute (:math:`K^*_j(M-1) + 1` parameters with :math:`M` levels).
    * ``"maximum"``: the levels from :math:`q_{jk}` up share the effect of :math:`q_{jk}`
      (max-fA-M, Eq. 10; :math:`\sum_k q_{jk} + 1` parameters):
      :math:`\sum_{m=1}^{q_{jk}-1}\delta_{jkm} I[\alpha_k = m] + \delta_{jkq_{jk}}
      I[\alpha_k \ge q_{jk}]`.
    * ``"minimum"``: the levels below :math:`q_{jk}` share the baseline and the levels from
      :math:`q_{jk}` up have their own effects (min-fA-M, Eq. 9; :math:`\sum_k (M - q_{jk}) + 1`
      parameters): :math:`\sum_{m=q_{jk}}^{M-1}\delta_{jkm} I[\alpha_k = m]`. The paper
      counts :math:`\sum_k (M - q_{jk} + 1) + 1`; this reading follows its text ("those
      that are lower than :math:`q_k` will have equal success probability") and its Figure 1,
      where equal effects from :math:`q_{jk}` up give the additive model of the indicators
      :math:`I[\alpha_k \ge q_{jk}]` (pA-CDM, the :class:`ACDM` on polytomous attributes).

    Parameters
    ----------
    link : {"identity", "logit", "log"}
        Link function :math:`g`.
    required_level : {"ignore", "maximum", "minimum"}
        How the required level :math:`q_{jk}` enters (see above).
    """

    structure: ClassVar[Structure] = "additive"
    uses_levels: ClassVar[bool] = True
    level_effects: ClassVar[bool] = True
    link: Link = "identity"  # type: ignore[misc]
    required_level: RequiredLevel = "ignore"

    def __post_init__(self) -> None:
        """Validate the link and the use of the required level."""
        super().__post_init__()
        if self.link not in get_args(Link):
            raise SpecificationError(
                f"Unknown link {self.link!r}; use one of {', '.join(get_args(Link))}."
            )
        if self.required_level not in get_args(RequiredLevel):
            raise SpecificationError(
                f"Unknown required_level {self.required_level!r}; use one of "
                f"{', '.join(get_args(RequiredLevel))}."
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
    """Linear logistic model: main effects on the logit scale (Maris, 1999).

    With ``monotone=True`` no main effect is negative; only
    :func:`~flexpydcm.experimental.fit_gibbs` estimates it.
    """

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
    the :class:`LLM`.

    ``required_level`` uses the level :math:`q_{jk}` the Q-matrix asks for:

    * ``"ignore"`` (default): an entry above 0 only includes the attribute, as above.
    * ``"maximum"``: the levels above :math:`q_{jk}` count as :math:`q_{jk}`, the GDM for
      polytomous attributes (GDM-PA; de la Torre, Qiu & Santos, 2025, Eqs. 12-14):

      .. math::

          \operatorname{logit} P(X_j = 1 \mid \alpha) = \delta_{j0}
              + \sum_{k : q_{jk} > 0} \delta_{jk}\,\min(q_{jk}, \alpha_k).

      With :math:`q_{jk} = M_k - 1` it is the GDM above. (The paper's Table 2 also calls the
      logit sp-CDM without interactions GDM-PA; that model is :class:`FAM` with the logit
      link.)

    Parameters
    ----------
    required_level : {"ignore", "maximum"}
        How the required level :math:`q_{jk}` enters (see above).
    """

    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "logit"
    uses_levels: ClassVar[bool] = True
    required_level: Literal["ignore", "maximum"] = "ignore"

    def __post_init__(self) -> None:
        """Validate the use of the required level."""
        super().__post_init__()
        if self.required_level not in ("ignore", "maximum"):
            raise SpecificationError(
                f"Unknown required_level {self.required_level!r} for GDM; use 'ignore' or "
                "'maximum'."
            )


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

    Built by :meth:`Model.mc_rdina`. The distractors are not coded to attributes, so there
    are two groups: non-masters (0) and masters (1) of the key's attributes,
    :math:`\xi_j(\alpha) = 0, 1`. The options are in stick-breaking order (the order of
    :attr:`Model.options`).

    Parameters
    ----------
    key : int
        Position of the key in stick-breaking order.
    discrimination_groups : tuple of tuple of int
        Distractors (positions in stick-breaking order) that share one effect of the key's
        indicator: one per distractor (free) or one with all of them (equal).
    """

    key: int = 0
    discrimination_groups: tuple[tuple[int, ...], ...] = ()
