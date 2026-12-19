r"""Distributions of the attribute patterns, the structural model (Spec layer).

A latent distribution gives the proportion :math:`\pi_c` of every attribute pattern
:math:`\alpha_c`. An attribute hierarchy (:meth:`flexpydcm.Model.with_hierarchy`) restricts any
of them to the permissible patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from flexpydcm.errors import SpecificationError

__all__ = ["HigherOrder", "Independent", "LatentSpec", "LogLinear", "Saturated", "SlopeConstraint"]

SlopeConstraint = Literal["free", "equal", "fixed"]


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
