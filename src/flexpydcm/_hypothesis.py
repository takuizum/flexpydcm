r"""Names of the free parameters and Wald tests of hypotheses about them (Shell layer).

The layer behind :meth:`flexpydcm.FitResult.free_parameter_names` and
:meth:`flexpydcm.FitResult.wald`. The tests of :mod:`flexpydcm._wald` (reduced item models) and
:mod:`flexpydcm._dif` are Wald tests of particular hypotheses; here the user states the
hypothesis.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from flexpydcm._design import Design, pattern_labels
from flexpydcm._wald import usable_covariance
from flexpydcm.errors import SpecificationError

if TYPE_CHECKING:
    from flexpydcm.result import FitResult

__all__ = [
    "LOG_ODDS_LIMIT",
    "accepted_names",
    "free_parameter_names",
    "item_parameter_names",
    "items_at_bound",
    "wald_test",
]

LOG_ODDS_LIMIT = 20.0
"""Absolute log-odds of a latent class (or logit of the latent distribution) taken as a
probability at 0 or 1; the limit beyond which :func:`flexpydcm.fit` warns of divergence."""

RANK_TOLERANCE = 1e-9
"""Relative tolerance of the ranks of the scaled Jacobian and covariance."""


def item_parameter_names(design: Design) -> list[list[str]]:
    """Name the item parameters of every design row, free or not.

    ``item.param``, with the step of a sequential or multiple-choice item after the item
    (``item.step2.param``) and the group (mixture component) of an item freed across groups
    first (``group.item.param``).
    """
    names = []
    for j, (item, group) in enumerate(design.item_rows):
        prefix = item if group is None else f"{group}.{item}"
        if design.sequential:
            prefix += f".step{int(design.item_step[j])}"
        names.append([f"{prefix}.{param}" for param in design.param_names[j]])
    return names


def _latent_names(result: FitResult) -> list[str]:
    """Name the parameters of the latent distribution, in the order of ``vcov``."""
    parameterization = result._parameterization
    design = parameterization.design
    if parameterization.covariates is not None:
        return [f"latent.{name}" for name in parameterization.covariates.parameter_names]
    if parameterization.saturated:
        labels = pattern_labels(design.patterns)
        if design.component_names:
            components = np.repeat(design.component_names, design.n_patterns)
            labels = [f"{x}[{g}]" for x, g in zip(labels, components, strict=True)]
        blocks = [
            [f"log({labels[c]}/{labels[reference]})" for c in others]
            for reference, others in zip(
                parameterization.references, parameterization.others, strict=True
            )
        ]
    else:
        return [
            f"latent.{name}" if group is None else f"{group}.latent.{name}"
            for group, name in design.free_latent_labels
        ]
    if design.group_names:
        return [
            f"{group}.latent.{name}"
            for group, block in zip(design.group_names, blocks, strict=True)
            for name in block
        ]
    return [f"latent.{name}" for name in blocks[0]]


def free_parameter_names(result: FitResult) -> list[str]:
    """Name every free parameter, in the order of ``vcov`` (see ``FitResult``)."""
    item_names = item_parameter_names(result._design)
    return [item_names[j][p] for j, p in result._design.free_entries] + _latent_names(result)


def accepted_names(result: FitResult) -> dict[str, int]:
    """Map every accepted name to the position of its free parameter.

    The names of :func:`free_parameter_names` and, for equal parameters, the name of every item
    parameter that shares the value.

    Raises
    ------
    SpecificationError
        If two parameters have the same name (item or group names that contain a dot).
    """
    design = result._design
    names = [
        (name, int(design.entry_column[j, p]))
        for j, row in enumerate(item_parameter_names(design))
        for p, name in enumerate(row)
        if design.entry_column[j, p] >= 0
    ]
    offset = design.n_free_item_params
    names += [(name, offset + k) for k, name in enumerate(_latent_names(result))]
    lookup = dict(names)
    if len(lookup) < len(names):
        counts = Counter(name for name, _ in names)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        raise SpecificationError(
            f"The parameter names {', '.join(repeated)} are ambiguous; rename the items or "
            "groups, or give the hypothesis as a matrix."
        )
    return lookup


class _Parameters(dict[str, jax.Array]):
    """Free parameters by name; an unknown name raises a :class:`SpecificationError`."""

    def __missing__(self, name: str) -> jax.Array:
        raise SpecificationError(_unknown(name))


def _unknown(name: object) -> str:
    return f"Unknown free parameter {name!r}; see FitResult.free_parameter_names()."


def _linear_rows(hypothesis: Any, result: FitResult, n_free: int) -> np.ndarray:
    """Return the matrix of a linear hypothesis given by names or as an array."""
    if isinstance(hypothesis, Mapping):
        hypothesis = [hypothesis]
    if (
        isinstance(hypothesis, Sequence)
        and len(hypothesis)
        and all(isinstance(row, Mapping) for row in hypothesis)
    ):
        lookup = accepted_names(result)
        matrix = np.zeros((len(hypothesis), n_free))
        for r, row in enumerate(hypothesis):
            for name, coefficient in row.items():
                if name not in lookup:
                    raise SpecificationError(_unknown(name))
                matrix[r, lookup[name]] += float(coefficient)
        return matrix
    try:
        matrix = np.atleast_2d(np.asarray(hypothesis, dtype=float))
    except (TypeError, ValueError) as error:
        raise SpecificationError(
            "hypothesis must be a matrix, a mapping {name: coefficient}, a list of such "
            "mappings, or a function of the parameters."
        ) from error
    if matrix.ndim != 2 or matrix.shape[1] != n_free or not matrix.shape[0]:
        raise SpecificationError(
            f"A hypothesis matrix needs {n_free} columns, one per free parameter in the order "
            f"of FitResult.free_parameter_names(); got shape {matrix.shape}."
        )
    return matrix


def items_at_bound(result: FitResult) -> np.ndarray:
    """Whether a success probability of every design row is at the bound of the EM, (J,).

    Only the classes that the row applies to and the attribute hierarchy permits count.
    """
    design = result._design
    bound = result._method.probability_bound
    margin = 1e-6 * bound
    probabilities = result.item_class_probs
    at_bound = (probabilities <= bound + margin) | (probabilities >= 1 - bound - margin)
    at_bound = at_bound & design.class_mask & (design.item_relevance > 0)
    return np.asarray(at_bound.any(axis=1))


def _boundary_parameters(result: FitResult, involved: np.ndarray) -> list[str]:
    """Names of the involved parameters whose estimates are at the boundary."""
    design = result._design
    names = free_parameter_names(result)
    n_items = design.n_free_item_params
    at_bound = np.zeros(len(names), dtype=bool)
    columns = design.entry_column[items_at_bound(result)]
    at_bound[columns[columns >= 0]] = True
    if result._parameterization.covariates is None:
        estimates = result.free_parameters["estimate"].to_numpy(dtype=float)
        at_bound[n_items:] = np.abs(estimates[n_items:]) > LOG_ODDS_LIMIT
    return [names[k] for k in np.flatnonzero(at_bound & involved)]


def wald_test(
    result: FitResult,
    hypothesis: Any | Callable[[Mapping[str, jax.Array]], Any],
    rhs: Any,
) -> tuple[float, int, float, str | None]:
    r"""Wald test of :math:`g(\theta) = c` (see :meth:`flexpydcm.FitResult.wald`).

    Returns
    -------
    x2, df, p
        ``x2`` and ``p`` are NaN when the statistic is not valid.
    reason : str or None
        Why the statistic is not valid.
    """
    if result._method.fixed_mastery is not None:
        raise SpecificationError(
            "wald() is not available for fits with EM(fixed_mastery=...), which have no standard "
            "errors."
        )
    if result.vcov is None:
        raise SpecificationError(
            "wald() needs the covariance of the estimates; fit with se='hessian', 'opg' or "
            "'sandwich'."
        )
    theta = result.free_parameters["estimate"].to_numpy(dtype=float)
    n_free = len(theta)
    if callable(hypothesis):
        lookup = accepted_names(result)

        def restriction(values: jax.Array) -> jax.Array:
            parameters = _Parameters({name: values[k] for name, k in lookup.items()})
            return jnp.ravel(jnp.asarray(hypothesis(parameters), dtype=float))

        point = jnp.asarray(theta)
        value = np.asarray(restriction(point))
        if not value.size:
            raise SpecificationError("The hypothesis function returned no value.")
        jacobian = np.asarray(jax.jacobian(restriction)(point))
    else:
        jacobian = _linear_rows(hypothesis, result, n_free)
        value = jacobian @ theta
    df = len(value)
    try:
        target = np.zeros(df) if rhs is None else np.asarray(rhs, dtype=float)
    except (TypeError, ValueError) as error:
        raise SpecificationError("rhs must be a number or a 1-D array of numbers.") from error
    if target.ndim > 1 or (target.ndim == 1 and target.size != df):
        raise SpecificationError(
            f"rhs must be a number or have {df} values, got shape {target.shape}."
        )
    if not np.isfinite(target).all():
        raise SpecificationError("rhs must be finite.")
    if not (np.isfinite(value).all() and np.isfinite(jacobian).all()):
        raise SpecificationError("The hypothesis or its derivative is not finite at the estimates.")
    norms = np.linalg.norm(jacobian, axis=1, keepdims=True)
    if (
        not norms.all()
        or np.linalg.matrix_rank(jacobian / norms, tol=RANK_TOLERANCE * np.sqrt(df)) < df
    ):
        raise SpecificationError(
            "The hypothesis has a redundant restriction: a row is zero at the estimates or "
            "depends linearly on the others."
        )

    involved = (jacobian != 0).any(axis=0)
    boundary = _boundary_parameters(result, involved)
    if boundary:
        more = f" and {len(boundary) - 5} more" if len(boundary) > 5 else ""
        reason = (
            f"it involves parameters estimated at the boundary ({', '.join(boundary[:5])}{more}):"
            " a success probability at the bound of the EM or a latent class with proportion 0"
        )
        return np.nan, df, np.nan, reason
    G = jacobian[:, involved]
    block = result.vcov[np.ix_(involved, involved)]
    invalid = "the covariance of its parameters is not positive definite"
    if not usable_covariance(block) or not (np.diag(block) > 0).all():
        return np.nan, df, np.nan, invalid
    middle = G @ block @ G.T
    scale = np.sqrt(np.maximum(np.diag(middle), 0.0))
    if not scale.all():
        return np.nan, df, np.nan, invalid
    correlation = middle / np.outer(scale, scale)
    if np.linalg.eigvalsh(0.5 * (correlation + correlation.T)).min() <= RANK_TOLERANCE:
        return np.nan, df, np.nan, invalid
    z = (value - target) / scale
    x2 = float(z @ np.linalg.solve(correlation, z))
    return x2, df, float(stats.chi2.sf(x2, df)), None
