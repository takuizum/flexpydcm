r"""Distributions of the attribute patterns, the structural model (Spec layer).

A latent distribution gives the proportion :math:`\pi_c` of every attribute pattern
:math:`\alpha_c`. An attribute hierarchy (:meth:`flexpydcm.Model.with_hierarchy`) restricts any
of them to the permissible patterns.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from flexpydcm.errors import SpecificationError

__all__ = [
    "BayesNet",
    "HigherOrder",
    "Independent",
    "LatentSpec",
    "LoadingConstraint",
    "LogLinear",
    "Saturated",
    "SlopeConstraint",
    "Tetrachoric",
    "TetrachoricStructure",
]

SlopeConstraint = Literal["free", "equal", "fixed"]
TetrachoricStructure = Literal["unstructured", "one_factor"]
LoadingConstraint = Literal["free", "equal"]

MAX_TETRACHORIC_ATTRIBUTES = 5
"""Most attributes of the unstructured tetrachoric model (its integrals nest K // 2 deep)."""


@dataclass(frozen=True)
class LatentSpec:
    """Base class of latent distributions."""


@dataclass(frozen=True)
class Saturated(LatentSpec):
    """One free proportion per attribute pattern (the default)."""


@dataclass(frozen=True)
class Independent(LatentSpec):
    r"""Independent attributes, :math:`\pi_c = \prod_k p_k^{\alpha_{ck}}(1-p_k)^{1-\alpha_{ck}}`.

    One parameter per attribute, reported as the log-odds of mastery.
    """


@dataclass(frozen=True)
class LogLinear(LatentSpec):
    r"""Log-linear model of the attribute patterns (Xu & von Davier, 2008).

    .. math::

        \log \pi_c = \sum_k \lambda_k\alpha_{ck} + \sum_{k<k'} \lambda_{kk'}\alpha_{ck}\alpha_{ck'}
                     + \dots - \log Z

    Parameters
    ----------
    max_order : int
        Highest interaction order. ``1`` is :class:`Independent`; the number of attributes gives
        :class:`Saturated`.
    """

    max_order: int = 2

    def __post_init__(self) -> None:
        """Validate the order."""
        if self.max_order < 1:
            raise SpecificationError(f"max_order must be >= 1, got {self.max_order}.")


@dataclass(frozen=True)
class HigherOrder(LatentSpec):
    r"""Higher-order model: attributes depend on a continuous ability (de la Torre & Douglas, 2004).

    .. math::

        P(\alpha_k = 1 \mid \theta) = \operatorname{logit}^{-1}(a_k\theta + d_k), \qquad
        \theta \sim N(0, 1),

    with the attributes independent given :math:`\theta`, which is integrated out on an
    equally spaced grid on :math:`[-6, 6]`.

    A polytomous attribute with levels :math:`0, \dots, M_k - 1` (``attribute_levels``) has
    adjacent-category logits, as in the partial-mastery higher-order model of Zhan, Wang & Li
    (2020),

    .. math::

        \log\frac{P(\alpha_k = m \mid \theta)}{P(\alpha_k = m - 1 \mid \theta)}
        = a_k\theta + d_{km}, \qquad m = 1, \dots, M_k - 1,

    with one intercept :math:`d_{km}` per level above 0 (reported as ``intercept[A=m]``) and
    the same slope for all its levels; with two levels this is the binary model above.

    Parameters
    ----------
    slopes : {"free", "equal", "fixed"}
        ``"free"``: one slope per attribute (needs at least three attributes); ``"equal"``: a
        common slope; ``"fixed"``: all slopes are 1 (Rasch).
    n_points : int
        Number of quadrature points.
    """

    slopes: SlopeConstraint = "free"
    n_points: int = 41

    def __post_init__(self) -> None:
        """Validate settings."""
        if self.slopes not in get_args(SlopeConstraint):
            raise SpecificationError(
                f"Unknown slopes={self.slopes!r}; use 'free', 'equal' or 'fixed'."
            )
        if self.n_points < 3:
            raise SpecificationError(f"n_points must be >= 3, got {self.n_points}.")


@dataclass(frozen=True)
class BayesNet(LatentSpec):
    r"""Bayesian network of the attributes: a DAG with conditional probability tables.

    With :math:`\mathrm{pa}(k)` the parents of attribute :math:`k` in the directed acyclic graph
    given by ``edges``,

    .. math::

        \pi_c = \prod_{k=1}^K p_{k,u_k(c)}^{\alpha_{ck}}\,\bigl(1 - p_{k,u_k(c)}\bigr)^{1 -
        \alpha_{ck}}, \qquad p_{k,u} = P(\alpha_k = 1 \mid \alpha_{\mathrm{pa}(k)} = u),

    where :math:`u_k(c)` is the pattern of the parents of :math:`k` in class :math:`c`
    (Almond, DiBello, Moulder & Zapata-Rivera, 2007; Almond, Mislevy, Steinberg, Yan &
    Williamson, 2015). Every attribute has one free probability per pattern of its parents
    (:math:`\sum_k 2^{|\mathrm{pa}(k)|}` parameters), estimated as its logit; the maximum of
    the expected complete-data log-likelihood is closed form,
    :math:`\hat p_{k,u} = \sum_{c:\,\alpha_{ck} = 1,\,u_k(c) = u}\bar n_c \big/
    \sum_{c:\,u_k(c) = u}\bar n_c`.

    Without edges the attributes are independent (:class:`Independent`); a complete DAG
    gives the saturated distribution. Unlike a hierarchy
    (:meth:`flexpydcm.Model.with_hierarchy`), the network lets a few persons master an
    attribute without its parents (a soft hierarchy). Combined with a hierarchy, every
    prerequisite must be a parent of its attribute: the probabilities of mastery given a
    pattern that lacks a prerequisite are then fixed at 0 and not counted.

    ``FitResult.latent`` reports :math:`p_{k,u}` (rows ``A2|A1=1``; ``A1`` for an attribute
    without parents) with standard errors by the delta method.

    Parameters
    ----------
    edges : sequence of (str, str)
        The arcs (parent, child) between attribute names, in the direction of
        ``with_hierarchy``'s (prerequisite, attribute). Empty for independent attributes.
    """

    edges: tuple[tuple[str, str], ...] = ()

    def __init__(self, edges: Iterable[tuple[str, str]] = ()) -> None:
        pairs = tuple((str(parent), str(child)) for parent, child in edges)
        object.__setattr__(self, "edges", pairs)
        if len(set(pairs)) != len(pairs):
            raise SpecificationError("BayesNet edges must not repeat.")
        for parent, child in pairs:
            if parent == child:
                raise SpecificationError(f"{child!r} cannot be its own parent.")

    def parents(self, attribute_names: Sequence[str]) -> tuple[tuple[int, ...], ...]:
        """Return the indices of the parents of every attribute, in attribute order.

        Raises
        ------
        SpecificationError
            If an edge names an unknown attribute or the graph has a cycle.
        """
        unknown = sorted({name for edge in self.edges for name in edge} - set(attribute_names))
        if unknown:
            raise SpecificationError(f"Unknown attribute in BayesNet edges: {', '.join(unknown)}.")
        index = {name: k for k, name in enumerate(attribute_names)}
        parents = [
            tuple(sorted(index[p] for p, c in self.edges if c == name)) for name in attribute_names
        ]
        state = [0] * len(attribute_names)  # 0 unseen, 1 on the path, 2 done

        def visit(k: int) -> None:
            if state[k] == 1:
                raise SpecificationError(
                    f"BayesNet edges form a cycle through {attribute_names[k]!r}."
                )
            if state[k] == 0:
                state[k] = 1
                for parent in parents[k]:
                    visit(parent)
                state[k] = 2

        for k in range(len(attribute_names)):
            visit(k)
        return tuple(parents)


@dataclass(frozen=True)
class Tetrachoric(LatentSpec):
    r"""Tetrachoric model: attributes are dichotomised normal variables.

    Attribute :math:`k` is mastered when a latent normal variable exceeds a threshold,

    .. math::

        \alpha_k = 1\{z_k > \kappa_k\}, \qquad z \sim N_K(0, R),

    where :math:`R` is a correlation matrix, so :math:`\pi_c` is the probability of an orthant
    of the multivariate normal distribution (Hartz, 2002; Templin, Henson, Templin & Roussos,
    2008). ``res.latent`` reports the thresholds :math:`\kappa_k` (``threshold[A]``;
    :math:`P(\alpha_k = 1) = \Phi(-\kappa_k)`) and the correlations or loadings, with standard
    errors by the delta method.

    Parameters
    ----------
    structure : {"unstructured", "one_factor"}
        ``"unstructured"``: :math:`R` is any correlation matrix (``corr[A,B]``); 2 to 5
        attributes. :math:`\pi_c` is computed by Plackett's (1954) identity, which writes an
        orthant probability as integrals over the correlations of lower-dimensional ones,
        evaluated with Gauss-Legendre rules after Genz's (2004) substitution
        :math:`\rho = \sin\vartheta`. ``"one_factor"``: :math:`R = \lambda\lambda^\top +
        \operatorname{diag}(1 - \lambda_k^2)` (``loading[A]``), the higher-order model with a
        probit link, :math:`P(\alpha_k = 1 \mid \theta) = \Phi\bigl((\lambda_k\theta -
        \kappa_k) / \sqrt{1 - \lambda_k^2}\bigr)`, integrated on an equally spaced grid on
        :math:`[-6, 6]`.
    loadings : {"free", "equal"}
        For ``structure="one_factor"``: one loading per attribute (needs at least three
        attributes) or a common loading.
    n_points : int, optional
        Gauss-Legendre points per integral (``"unstructured"``, default 24) or grid points of
        the factor (``"one_factor"``, default 41).
    """

    structure: TetrachoricStructure = "unstructured"
    loadings: LoadingConstraint = "free"
    n_points: int | None = None

    def __post_init__(self) -> None:
        """Validate settings."""
        if self.structure not in get_args(TetrachoricStructure):
            raise SpecificationError(
                f"Unknown structure={self.structure!r}; use 'unstructured' or 'one_factor'."
            )
        if self.loadings not in get_args(LoadingConstraint):
            raise SpecificationError(f"Unknown loadings={self.loadings!r}; use 'free' or 'equal'.")
        if self.structure == "unstructured" and self.loadings != "free":
            raise SpecificationError("loadings applies to structure='one_factor' only.")
        if self.n_points is not None and self.n_points < 3:
            raise SpecificationError(f"n_points must be >= 3, got {self.n_points}.")

    @property
    def points(self) -> int:
        """Number of quadrature points used."""
        if self.n_points is not None:
            return self.n_points
        return 24 if self.structure == "unstructured" else 41
