"""Warning classes of the experimental estimators."""

from __future__ import annotations

from flexpydcm.errors import FlexpydcmWarning

__all__ = ["ExperimentalWarning"]


class ExperimentalWarning(FlexpydcmWarning):
    """A function of :mod:`flexpydcm.experimental` was called.

    Its API may change without a deprecation period.
    """
