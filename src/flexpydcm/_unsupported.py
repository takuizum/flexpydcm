"""Explain what a result lacks compared with :class:`~flexpydcm.FitResult`.

A result class that inherits :class:`ExplainsUnsupported` and lists its missing members in
``_unsupported`` raises :class:`~flexpydcm.errors.UnsupportedResultError`, with the reason and
what to use instead, when one of them is accessed. The error is an ``AttributeError`` too, so the
members stay absent for ``hasattr()``, ``getattr(result, name, default)`` and ``dir()``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from flexpydcm.errors import UnsupportedResultError

__all__ = [
    "LONGITUDINAL_EM",
    "LONGITUDINAL_VB",
    "MULTILEVEL",
    "UTILITY_VB",
    "VB_RESULT",
    "ExplainsUnsupported",
]

LIKELIHOOD = ("aic", "bic", "deviance", "loglik", "n_params")
"""The maximised log-likelihood and the criteria computed from it."""
COVARIANCE = ("free_parameter_names", "free_parameters", "parameter_table", "se_method", "vcov")
"""The free parameters and their covariance matrix."""
INFERENCE = (
    "bootstrap",
    "dif",
    "item_fit",
    "item_model_tests",
    "item_pair_fit",
    "lagrange",
    "m2",
    "profile_ci",
    "validate_q_matrix",
    "wald",
)
"""Tests and fit statistics of the maximum likelihood estimates."""
SINGLE_WAVE = (
    *INFERENCE,
    "ability",
    "category_probs",
    "classification_accuracy",
    "component_membership",
    "discrimination",
    "free_parameter_names",
    "free_parameters",
    "groups",
    "is_weighted",
    "mixture_probs",
    "parameter_table",
    "person_fit",
    "prior_class_probs",
    "reliability",
)
"""Members that neither the longitudinal nor the multilevel results have."""

_NO_LIKELIHOOD = (
    "VB maximises a lower bound of the log marginal likelihood instead of the likelihood; "
    "compare models by elbo"
)
_NO_COVARIANCE = (
    "VB gives posterior standard deviations instead of a covariance matrix of the estimates; "
    "see the sd column of {table}"
)
_NEEDS_ML = "it is based on maximum likelihood estimates"
_USE_EM = ", or fit the model with method=EM()"


def _vb(*, table: str, em: str) -> dict[str, str]:
    """Return the reasons shared by the VB results; ``em`` ends those that EM can help with."""
    return {
        **dict.fromkeys(LIKELIHOOD, _NO_LIKELIHOOD + em),
        **dict.fromkeys(COVARIANCE, _NO_COVARIANCE.format(table=table) + em),
        "starts": "VB records no multi-start table",
    }


_SATURATED = {
    "ability": "VB estimates the saturated distribution only, without a continuous ability",
    "latent": "VB estimates the saturated distribution only; the class proportions are in classes",
    "prior_class_probs": "VB does not support covariates; the class proportions are in classes",
}

VB_RESULT: Mapping[str, str] = {
    **_vb(table="parameters and item_probabilities", em=_USE_EM),
    **_SATURATED,
    **dict.fromkeys(INFERENCE, f"{_NEEDS_ML}; fit the model with method=EM()"),
}
"""Reasons for :class:`~flexpydcm.VBFitResult`."""

UTILITY_VB: Mapping[str, str] = {
    **_vb(table="parameters", em=""),
    **_SATURATED,
    **dict.fromkeys(INFERENCE, f"{_NEEDS_ML}, and the MC-rDINA model is estimated by VB only"),
}
"""Reasons for :class:`~flexpydcm.UtilityVBFitResult`; EM does not estimate the MC-rDINA model."""

_LONGITUDINAL = {
    **dict.fromkeys(SINGLE_WAVE, "it does not support longitudinal models yet"),
    "class_probs": "the class proportions are in initial_probs and, per time point, in classes",
    "latent": "the class distribution is in initial_probs and transition_probs",
}

LONGITUDINAL_EM: Mapping[str, str] = {
    **_LONGITUDINAL,
    "item_probabilities": "the success probabilities are in item_class_probs",
}
"""Reasons for :class:`~flexpydcm.LongitudinalFitResult`."""

LONGITUDINAL_VB: Mapping[str, str] = {
    **_LONGITUDINAL,
    **{
        name: reason
        for name, reason in _vb(table="item_probabilities and transitions", em=_USE_EM).items()
        if name not in SINGLE_WAVE
    },
    "parameters": (
        "VB gives the posterior of the success probabilities; see item_probabilities" + _USE_EM
    ),
}
"""Reasons for :class:`~flexpydcm.LongitudinalVBFitResult`."""

MULTILEVEL: Mapping[str, str] = {
    **dict.fromkeys(SINGLE_WAVE, "it does not support multilevel models yet"),
    "component_membership": "the posterior of the cluster classes is in cluster_membership",
    "history": "EM(track=True) does not support multilevel models yet",
    "item_probabilities": "the success probabilities are in item_class_probs",
    "mixture_probs": "the proportions of the cluster classes are in cluster_classes",
    "score": (
        "new persons cannot be scored with a multilevel model yet; the fitted persons are in scores"
    ),
}
"""Reasons for :class:`~flexpydcm.MultilevelFitResult`."""


class ExplainsUnsupported:
    """Raise an explanation for the members of ``FitResult`` that this result does not have."""

    _unsupported: ClassVar[Mapping[str, str]] = {}

    # Hidden from type checkers, which would otherwise accept every attribute name.
    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Explain a known missing member; called only when normal lookup has failed."""
            kind = type(self)
            if name in kind._unsupported and not hasattr(kind, name):
                raise UnsupportedResultError(
                    f"{kind.__name__} has no {name}: {kind._unsupported[name]}."
                )
            # Look it up again for Python's own message, or the error raised by a property.
            return object.__getattribute__(self, name)
