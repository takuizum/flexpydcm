"""Prior distributions for Bayesian estimation."""

from __future__ import annotations

from dataclasses import dataclass

from flexpydcm.errors import SpecificationError

__all__ = ["BetaPrior", "DirichletPrior"]


@dataclass(frozen=True)
class BetaPrior:
    r"""Beta prior :math:`\mathrm{Beta}(a, b)` on an item success probability.

    Parameters
    ----------
    a, b : float
        Shape parameters; ``BetaPrior(1, 1)`` is uniform.
    """

    a: float = 1.0
    b: float = 1.0

    def __post_init__(self) -> None:
        """Validate the shape parameters."""
        if not (self.a > 0 and self.b > 0):
            raise SpecificationError(f"a and b must be positive, got a={self.a}, b={self.b}.")


@dataclass(frozen=True)
class DirichletPrior:
    r"""Symmetric Dirichlet prior on a vector of probabilities.

    Used for the latent class proportions and for the option probabilities of an MC-DINA
    model (see :class:`flexpydcm.VB`).

    Parameters
    ----------
    concentration : float
        Concentration of every class (or option); ``1`` is uniform on the simplex. Values
        below 1 shrink the proportions of unneeded classes towards zero.
    """

    concentration: float = 1.0

    def __post_init__(self) -> None:
        """Validate the concentration."""
        if not self.concentration > 0:
            raise SpecificationError(f"concentration must be positive, got {self.concentration}.")
