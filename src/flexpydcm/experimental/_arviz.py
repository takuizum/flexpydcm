"""Conversion of a :class:`~flexpydcm.experimental.GibbsResult` to ArviZ.

ArviZ is the optional extra ``flexpydcm[arviz]`` and is imported here only when a conversion is
asked for. ArviZ 0.x keeps the groups in ``az.InferenceData``, ArviZ 1.x in ``xarray.DataTree``;
both are built from the same ``xarray.Dataset`` per group.
"""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np

from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm.experimental._warnings import MissingDependencyError

if TYPE_CHECKING:
    from flexpydcm.experimental.gibbs import GibbsResult
    from flexpydcm.experimental.gibbs_general_q import GeneralQMatrixGibbsResult
    from flexpydcm.experimental.gibbs_mc_sdt import MCSDTGibbsResult
    from flexpydcm.experimental.gibbs_q import QMatrixGibbsResult

__all__ = [
    "DIMS",
    "general_q_matrix_to_inference_data",
    "mc_sdt_to_inference_data",
    "q_matrix_to_inference_data",
    "to_inference_data",
]

DIMS: dict[str, tuple[str, ...]] = {
    "guessing": ("item",),
    "slip": ("item",),
    "item_params": ("item", "param"),
    "success_probs": ("item", "group"),
    "option_probs": ("item", "group", "option"),
    "class_probs": ("class",),
    "initial_probs": ("class",),
    "transition_probs": ("interval", "class", "to_class"),
    "learning_probs": ("interval", "attribute"),
    "forgetting_probs": ("interval", "attribute"),
    "attribute_probs": ("attribute",),
    "attribute_intercepts": ("attribute",),
    "attribute_slopes": ("attribute",),
}
"""Dimensions of every entry of ``GibbsResult.draws`` after (chain, draw); ``attribute_probs`` of a
longitudinal model has ``time`` before ``attribute``."""


def _import_arviz() -> Any:
    """Import and return ArviZ, or raise a clear error when it is missing."""
    try:
        import arviz
    except ImportError as error:
        raise MissingDependencyError(
            "GibbsResult.to_inference_data() needs ArviZ, which is not installed; install it with "
            '`uv add "flexpydcm[arviz]"` (or `pip install "flexpydcm[arviz]"`).'
        ) from error
    return arviz


def to_inference_data(result: GibbsResult) -> Any:
    """Build the ArviZ groups of ``result`` (see :meth:`GibbsResult.to_inference_data`)."""
    arviz = _import_arviz()
    import xarray as xr

    from flexpydcm import __version__

    items_spec, times = result.spec.measurement_model(), result.spec.times
    coords: dict[str, Any] = {
        "chain": np.arange(result.n_chains),
        "draw": np.arange(result.n_draws),
        "item": list(items_spec.response_items),
        "class": pattern_labels(result.patterns),
        "to_class": pattern_labels(result.patterns),
        "time": list(times),
        "interval": [f"{before}->{after}" for before, after in pairwise(times)],
        "attribute": list(result.spec.attribute_names),
        "person": np.asarray(result.person_index),
    }
    priors = result.priors
    attrs: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "inference_library": "flexpydcm",
        "inference_library_version": __version__,
        **result.settings,
        "prior_guessing_a": float(priors.guessing.a),
        "prior_guessing_b": float(priors.guessing.b),
        "prior_slip_a": float(priors.slip.a),
        "prior_slip_b": float(priors.slip.b),
        "prior_success_a": float(priors.success.a),
        "prior_success_b": float(priors.success.b),
        "prior_intercept_mean": float(priors.intercept.mean),
        "prior_intercept_sd": float(priors.intercept.sd),
        "prior_effects_mean": float(priors.effects.mean),
        "prior_effects_sd": float(priors.effects.sd),
        "prior_options_concentration": float(priors.options.concentration),
        "prior_class_concentration": float(priors.class_probs.concentration),
        "prior_transitions_concentration": float(priors.transitions.concentration),
        "prior_learning_a": float(priors.learning.a),
        "prior_learning_b": float(priors.learning.b),
        "prior_forgetting_a": float(priors.forgetting.a),
        "prior_forgetting_b": float(priors.forgetting.b),
        "prior_attribute_intercepts_mean": float(priors.attribute_intercepts.mean),
        "prior_attribute_intercepts_sd": float(priors.attribute_intercepts.sd),
        "prior_attribute_slopes_mean": float(priors.attribute_slopes.mean),
        "prior_attribute_slopes_sd": float(priors.attribute_slopes.sd),
    }

    def dataset(variables: dict[str, tuple[tuple[str, ...], np.ndarray]]) -> Any:
        used = {dim for dims, _ in variables.values() for dim in dims}
        return xr.Dataset(
            variables,
            coords={dim: value for dim, value in coords.items() if dim in used},
            attrs=dict(attrs),
        )

    dims: tuple[str, ...]
    posterior: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        name: (("chain", "draw", *DIMS[name]), values) for name, values in result.draws.items()
    }
    if times:
        dims = ("chain", "draw", "time", "attribute")
        posterior["attribute_probs"] = (dims, result.draws["attribute_probs"])
    if result.classes is not None:
        dims = ("chain", "draw", "person", *(("time",) if times else ()))
        posterior["classes"] = (dims, result.classes)
    # A multiple-choice item has a row of the Q-matrix, that of its key, per step.
    first = [items_spec.item_names.index(item) for item in items_spec.response_items]
    first_rows = items_spec.q_matrix[first]
    constant: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "q_matrix": (("item", "attribute"), first_rows)
    }
    labels: tuple[tuple[str, str, tuple[tuple[Any, ...], ...]], ...] = (
        ("group_labels", "group", result.group_labels),
        ("param_names", "param", result.param_names),
        ("option_codes", "option", result.option_codes),
    )
    for name, dim, rows in labels:
        if rows:
            width = max(map(len, rows))
            padded = [[*map(str, row), *[""] * (width - len(row))] for row in rows]
            constant[name] = (("item", dim), np.array(padded))
    groups = {
        "posterior": dataset(posterior),
        "sample_stats": dataset({"loglik": (("chain", "draw"), result.loglik)}),
        "constant_data": dataset(constant),
    }
    return _container(arviz, groups)


def _container(arviz: Any, groups: dict[str, Any]) -> Any:
    """Collect the groups in the container of the installed ArviZ version."""
    if int(str(arviz.__version__).split(".")[0]) >= 1:
        import xarray as xr

        return xr.DataTree.from_dict(groups)
    return arviz.InferenceData(**groups)


def mc_sdt_to_inference_data(result: MCSDTGibbsResult) -> Any:
    """Build the ArviZ groups of an MC-SDT ``result``."""
    arviz = _import_arviz()
    import xarray as xr

    from flexpydcm import __version__

    dims = {
        "item_params": ("item", "param"),
        "option_probs": ("item", "knowledge", "option"),
        "abilities": ("person",),
    }
    coords = {
        "chain": np.arange(result.n_chains),
        "draw": np.arange(result.n_draws),
        "item": list(result.items),
        "knowledge": [0, 1],
        "person": np.asarray(result.person_index),
    }
    attrs: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "inference_library": "flexpydcm",
        "inference_library_version": __version__,
        **result.settings,
        "prior_intercept_mean": float(result.intercept_prior.mean),
        "prior_intercept_sd": float(result.intercept_prior.sd),
        "prior_discrimination_mean": float(result.discrimination_prior.mean),
        "prior_discrimination_sd": float(result.discrimination_prior.sd),
        "prior_ability_a": float(result.ability_prior.a),
        "prior_ability_b": float(result.ability_prior.b),
    }

    def dataset(variables: dict[str, tuple[tuple[str, ...], np.ndarray]]) -> Any:
        used = {dim for dims, _ in variables.values() for dim in dims}
        kept = {dim: value for dim, value in coords.items() if dim in used}
        return xr.Dataset(variables, coords=kept, attrs=dict(attrs))

    constant: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for name, dim, rows in (
        ("param_names", "param", result.param_names),
        ("option_codes", "option", result.options),
    ):
        width = max(map(len, rows))
        padded = [[*map(str, row), *[""] * (width - len(row))] for row in rows]
        constant[name] = (("item", dim), np.array(padded))
    return _container(
        arviz,
        {
            "posterior": dataset(
                {
                    name: (("chain", "draw", *dims[name]), values)
                    for name, values in result.draws.items()
                }
            ),
            "sample_stats": dataset({"loglik": (("chain", "draw"), result.loglik)}),
            "constant_data": dataset(constant),
        },
    )


def q_matrix_to_inference_data(result: QMatrixGibbsResult) -> Any:
    """Build the ArviZ groups of a ``result`` with an unknown Q-matrix."""
    settings = {
        "item_model": str(result.item_model),
        "constraint": result.constraint,
        "prior_guessing_a": float(result.guessing_prior.a),
        "prior_guessing_b": float(result.guessing_prior.b),
        "prior_slip_a": float(result.slip_prior.a),
        "prior_slip_b": float(result.slip_prior.b),
        "prior_class_concentration": float(result.class_prior.concentration),
    }
    return _q_matrix_container(result, {}, {}, settings)


def general_q_matrix_to_inference_data(result: GeneralQMatrixGibbsResult) -> Any:
    """Build the ArviZ groups of a ``result`` of the saturated probit model."""
    settings = {
        "prior_effect_sd": float(result.effect_prior.sd),
        "prior_inclusion_a": float(result.inclusion_prior.a),
        "prior_inclusion_b": float(result.inclusion_prior.b),
        "prior_class_concentration": float(result.class_prior.concentration),
    }
    return _q_matrix_container(
        result,
        {"item_params": ("item", "effect"), "inclusion_prob": ()},
        {"effect": ["intercept", *result.effect_probs.columns]},
        settings,
    )


def _q_matrix_container(
    result: QMatrixGibbsResult | GeneralQMatrixGibbsResult,
    dims: dict[str, tuple[str, ...]],
    coords: dict[str, list[str]],
    settings: dict[str, Any],
) -> Any:
    """Build the groups, with further ``dims`` and ``coords`` of the draws."""
    arviz = _import_arviz()
    import xarray as xr

    from flexpydcm import __version__

    dims = {**DIMS, "q_matrix": ("item", "attribute"), **dims}
    patterns = attribute_patterns(result.q_matrix.shape[1])
    items: dict[str, Any] = {
        "item": list(result.q_matrix.index),
        "attribute": list(result.q_matrix.columns),
    }
    draws = {
        "chain": np.arange(result.n_chains),
        "draw": np.arange(result.n_draws),
    }
    attrs: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "inference_library": "flexpydcm",
        "inference_library_version": __version__,
        **result.settings,
        **settings,
    }
    posterior = {
        name: (("chain", "draw", *dims[name]), values) for name, values in result.draws.items()
    }
    return _container(
        arviz,
        {
            "posterior": xr.Dataset(
                posterior,
                coords={**draws, **items, **coords, "class": pattern_labels(patterns)},
                attrs=dict(attrs),
            ),
            "sample_stats": xr.Dataset(
                {"loglik": (("chain", "draw"), result.loglik)}, coords=draws, attrs=dict(attrs)
            ),
            "constant_data": xr.Dataset(
                {"q_matrix": (("item", "attribute"), result.q_matrix.to_numpy())},
                coords=items,
                attrs=dict(attrs),
            ),
        },
    )
