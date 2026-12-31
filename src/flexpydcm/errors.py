"""Exception and warning classes raised by flexpydcm.

All errors raised intentionally by the library derive from :class:`FlexpydcmError`, and all
warnings from :class:`FlexpydcmWarning`, so callers can catch them as a family.
"""

from __future__ import annotations

__all__ = [
    "ConvergenceWarning",
    "FlexpydcmError",
    "FlexpydcmWarning",
    "IdentificationWarning",
    "MissingDependencyError",
    "PrecisionError",
    "SpecificationError",
    "UnsupportedResultError",
]


class FlexpydcmError(Exception):
    """Base class for all errors raised by flexpydcm."""


class SpecificationError(FlexpydcmError, ValueError):
    """The model specification is inconsistent with itself, the data or the estimation method.

    Examples: a Q-matrix row without any attribute, or a response column that is not an item of
    the model. Raised before estimation starts.
    """


class UnsupportedResultError(SpecificationError, AttributeError):
    """The requested method or attribute does not exist for this kind of result.

    Raised when a method or attribute of :class:`~flexpydcm.FitResult` is accessed on the result
    of another method or model, such as ``m2`` on a :class:`~flexpydcm.VBFitResult`. The message
    says why and, where possible, what to use instead. Also an ``AttributeError``, so that
    ``hasattr()`` returns ``False``.
    """


class PrecisionError(FlexpydcmError, RuntimeError):
    """64-bit floating point is not enabled in JAX.

    flexpydcm requires ``jax_enable_x64``. It never changes this global setting on the user's
    behalf.
    """


class MissingDependencyError(FlexpydcmError, ImportError):
    """An optional dependency is not installed.

    matplotlib for :mod:`flexpydcm.plotting`, or ArviZ for the ``to_inference_data()`` methods
    of :mod:`flexpydcm.experimental`, which exports this same class.
    """


class FlexpydcmWarning(UserWarning):
    """Base class for all warnings emitted by flexpydcm."""


class ConvergenceWarning(FlexpydcmWarning):
    """Estimation stopped without meeting the convergence criterion (``max_iter`` reached)."""


class IdentificationWarning(FlexpydcmWarning):
    """Some parameters of a fit seem not to be identified or diverge.

    Their standard errors cannot be computed (the information matrix is not positive definite,
    also when an estimate is at the boundary) or the estimates of the structural model are
    extreme on their logit or log scale.
    """
