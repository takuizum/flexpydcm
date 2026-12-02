"""Exception and warning classes raised by flexpydcm.

All errors raised intentionally by the library derive from :class:`FlexpydcmError`, and all
warnings from :class:`FlexpydcmWarning`, so callers can catch them as a family.
"""

from __future__ import annotations

__all__ = [
    "ConvergenceWarning",
    "FlexpydcmError",
    "FlexpydcmWarning",
    "PrecisionError",
    "SpecificationError",
]


class FlexpydcmError(Exception):
    """Base class for all errors raised by flexpydcm."""


class SpecificationError(FlexpydcmError, ValueError):
    """The model specification is inconsistent with itself, the data or the estimation method.

    Examples: a Q-matrix row without any attribute, or a response column that is not an item of
    the model. Raised before estimation starts.
    """


class PrecisionError(FlexpydcmError, RuntimeError):
    """64-bit floating point is not enabled in JAX.

    flexpydcm requires ``jax_enable_x64``. It never changes this global setting on the user's
    behalf.
    """


class FlexpydcmWarning(UserWarning):
    """Base class for all warnings emitted by flexpydcm."""


class ConvergenceWarning(FlexpydcmWarning):
    """Estimation stopped without meeting the convergence criterion (``max_iter`` reached)."""
