"""Warning and error classes of the experimental estimators."""

from __future__ import annotations

from flexpydcm.errors import FlexpydcmError, FlexpydcmWarning

__all__ = ["ExperimentalWarning", "MissingDependencyError"]


class ExperimentalWarning(FlexpydcmWarning):
    """A function of :mod:`flexpydcm.experimental` was called.

    Its API may change without a deprecation period.
    """


class MissingDependencyError(FlexpydcmError, ImportError):
    """An optional dependency that the called function needs is not installed."""
