r"""Profile-likelihood confidence intervals (Shell layer).

The layer behind :meth:`flexpydcm.FitResult.profile_ci`. For a scalar parameter :math:`\psi` with
the other parameters :math:`\eta`, the profile log-likelihood is
:math:`\ell_p(\psi) = \max_\eta \ell(\psi, \eta)`, and the interval inverts the likelihood ratio
test of :math:`H_0: \psi = v`:

.. math::

    \{v : D(v) \le \chi^2_{1, 1 - \alpha}\}, \qquad
    D(v) = 2\,\{\ell(\hat\psi, \hat\eta) - \ell_p(v)\}

(Venzon & Moolgavkar, 1988). :math:`\ell_p(v)` is the maximum of an EM fit with :math:`\psi` fixed:
as with :meth:`flexpydcm.Model.fix` for an item parameter and with ``EM(fixed_mastery=...)`` for a
mastery proportion. These fits call the kernel directly, because :func:`flexpydcm.fit` cannot fix a
parameter in one group only nor a mastery proportion at 0 or 1, and to prepare the data once.
The end points are the roots of :math:`\sqrt{D(v)} = \sqrt{\chi^2_{1, 1 - \alpha}}`, which is
nearly linear in :math:`v`, by Brent's method.

The values an item parameter can take are limited, because every success probability of the item is
in :math:`[\epsilon, 1 - \epsilon]` (``EM(probability_bound=...)``). On the link scale these are
linear constraints on :math:`\delta_j`, so the range of :math:`v` and valid starting values at
:math:`v` are solutions of linear programs.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import optimize, stats

from flexpydcm import _core
from flexpydcm._data import person_index, prepare_groups, prepare_responses
from flexpydcm._hypothesis import accepted_names, item_parameter_names
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem, is_complete
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.latent import Saturated

if TYPE_CHECKING:
    from flexpydcm.result import FitResult

__all__ = ["profile_ci"]

_em = jax.jit(
    _core.em,
    static_argnames=("n_newton", "latent_kind", "complete", "constrained", "monotone", "squarem"),
)

PROFILE_TOLERANCE = 1e-8
"""Largest EM tolerance of the fits behind a profile likelihood."""

PROFILE_MAX_ITER = 10_000
"""Smallest iteration limit of these fits."""

ROOT_TOLERANCE = 1e-6
"""Absolute tolerance of the end points."""

ABOVE_MAXIMUM_TOLERANCE = 1e-3
"""Excess of a restricted fit over the maximum (deviance units) taken as another maximum."""

LINK_MARGIN = 1e-6
"""Distance kept from the probability bounds on the link scale (above the solver's tolerance)."""


class _ProfileError(Exception):
    """A profile that cannot be computed; the message says why."""


@dataclass(frozen=True, eq=False)
class _Target:
    """A parameter to profile.

    Attributes
    ----------
    estimate : float
    limits : tuple of float
        Range of the parameter, reported when an interval reaches it.
    reachable : tuple of float
        The range in which restricted models are fitted, just inside ``limits``.
    step : float
        First distance from the estimate to try.
    fit : callable
        ``fit(value)`` maximises the likelihood with the parameter fixed.
    """

    estimate: float
    limits: tuple[float, float]
    reachable: tuple[float, float]
    step: float
    fit: Callable[[float], _core.EMOutput]


@dataclass(frozen=True, eq=False)
class _FeasibleItems:
    r"""Free parameters :math:`\phi` that keep the success probabilities inside the bounds.

    ``matrix @ phi + offset`` are the distinct link values of the items that share constraints
    with the profiled one, and must be in ``[lower, upper]``.
    """

    matrix: np.ndarray
    offset: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def of(cls, result: FitResult, column: int) -> _FeasibleItems:
        design = result._design
        J, L, P = design.M.shape
        rows = design.constrained | (design.entry_column == column).any(axis=1)
        item_map = np.asarray(design.item_map).reshape(J, P, -1)
        matrix = np.einsum("jlp,jpf->jlf", design.M[rows], item_map[rows])
        offset = np.einsum("jlp,jp->jl", design.M[rows], design.item_offset[rows])
        bound = result._method.probability_bound
        link_id = jnp.asarray(design.link_id)[rows]
        limits = [
            np.repeat(np.asarray(_core._link(jnp.full(link_id.shape, p), link_id)), L)
            for p in (bound, 1 - bound)
        ]
        table = np.column_stack([matrix.reshape(rows.sum() * L, -1), offset.ravel(), *limits])
        table = np.unique(table, axis=0)
        return cls(table[:, :-3], table[:, -3], table[:, -2], table[:, -1])

    def _constraints(self, margin: float) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.vstack([self.matrix, -self.matrix]),
            np.concatenate([self.upper - margin - self.offset, self.offset - self.lower - margin]),
        )

    def range(self, column: int, margin: float) -> tuple[float, float]:
        """Return the smallest and largest valid value of one free parameter."""
        A, b = self._constraints(margin)
        cost = np.zeros(A.shape[1])
        cost[column] = 1.0
        ends = []
        for sign in (1.0, -1.0):
            solution = optimize.linprog(sign * cost, A_ub=A, b_ub=b, bounds=(None, None))
            if solution.status != 0:
                raise _ProfileError("its range could not be determined")
            ends.append(float(solution.x[column]))
        return ends[0], ends[1]

    def nearest(self, column: int, value: float, phi: np.ndarray) -> np.ndarray:
        """Return valid parameters with one of them at ``value``, near ``phi`` on the link scale.

        Minimises the sum of the absolute changes of the link values.
        """
        A, b = self._constraints(LINK_MARGIN)
        n_rows, n_params = self.matrix.shape
        identity = np.eye(n_rows)
        target = self.matrix @ phi
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_params
        bounds[column] = (value, value)
        solution = optimize.linprog(
            np.concatenate([np.zeros(n_params), np.ones(n_rows)]),
            A_ub=np.block(
                [
                    [A, np.zeros((len(A), n_rows))],
                    [self.matrix, -identity],
                    [-self.matrix, -identity],
                ]
            ),
            b_ub=np.concatenate([b, target, -target]),
            bounds=bounds + [(0, None)] * n_rows,
        )
        if solution.status != 0:
            raise _ProfileError(f"no valid starting values were found at {value:g}")
        # Parameters of the other items are not in the constraints and keep their values.
        used = (self.matrix != 0).any(axis=0)
        used[column] = True
        return np.where(used, solution.x[:n_params], phi)


@dataclass(frozen=True, eq=False)
class _Maximizer:
    """EM fits of the model with one parameter fixed, all started from the same estimates."""

    result: FitResult
    problem: _core.Problem
    delta: np.ndarray
    latent: np.ndarray
    max_iter: int

    def run(
        self,
        problem: _core.Problem | None = None,
        delta: np.ndarray | None = None,
        *,
        latent: np.ndarray | None = None,
        constrained: bool | None = None,
        mastery: tuple[jax.Array, jax.Array] | None = None,
    ) -> _core.EMOutput:
        """Maximise the likelihood; the arguments replace those of the model."""
        design, method = self.result._design, self.result._method
        out: _core.EMOutput = _em(
            self.problem if problem is None else problem,
            jnp.asarray(self.delta if delta is None else delta),
            jnp.asarray(self.latent if latent is None else latent),
            tol=min(method.tol, PROFILE_TOLERANCE),
            max_iter=self.max_iter,
            bound=method.probability_bound,
            n_newton=method.m_step_newton_steps,
            latent_kind=design.latent_kind,
            complete=is_complete(self.problem),
            constrained=design.has_constraints if constrained is None else constrained,
            monotone=bool(design.monotone.any()),
            # Without it EM is slow where a class is nearly empty; same criterion and maximum.
            squarem=not design.monotone.any(),
            mastery=mastery,
        )
        return out

    def item_parameter(self, column: int, se: float) -> _Target:
        r"""Profile a free item parameter (all the equal ones together).

        As in the design of a fixed parameter, :math:`\delta = A\phi + b` loses the column of
        the parameter, whose value goes to :math:`b`.
        """
        design = self.result._design
        phi = self.delta[design.free_entries[:, 0], design.free_entries[:, 1]]
        feasible = _FeasibleItems.of(self.result, column)
        limits, reachable = (feasible.range(column, margin) for margin in (0.0, LINK_MARGIN))
        entry = design.item_map[:, column].reshape(design.item_offset.shape)
        restricted = self.problem._replace(
            item_map=jnp.asarray(np.delete(design.item_map, column, axis=1)),
            constrained=jnp.asarray(design.constrained | entry.any(axis=1)),
        )

        def fit(value: float) -> _core.EMOutput:
            start = feasible.nearest(column, value, phi)
            delta = (design.item_map @ start).reshape(entry.shape) + design.item_offset
            offset = jnp.asarray(design.item_offset + value * entry)
            return self.run(restricted._replace(item_offset=offset), delta, constrained=True)

        step = se if np.isfinite(se) and se > 0 else 0.02 * (limits[1] - limits[0])
        return _Target(float(phi[column]), limits, reachable, step, fit)

    def mastery(self, attribute: str) -> _Target:
        """Profile the mastery proportion of an attribute."""
        k = self.result.spec.attribute_names.index(attribute)
        in_set = np.asarray(self.result._design.patterns)[:, k] == 1
        estimate = float(np.exp(self.latent[0])[in_set].sum())
        indicator = jnp.asarray(in_set, dtype=float)

        def fit(value: float) -> _core.EMOutput:
            if value in (0.0, 1.0):
                # The likelihood at the limit is that of the model without the empty classes.
                kept = self.result._design.class_mask & (in_set == bool(value))
                start = np.where(kept, self.latent, -np.inf)
                start -= np.log(np.exp(start).sum())
                return self.run(self.problem._replace(class_mask=jnp.asarray(kept)), latent=start)
            constraint = indicator, jnp.asarray(value)
            rescaled = np.asarray(_core.fix_mastery(jnp.asarray(self.latent), *constraint))
            return self.run(latent=rescaled, mastery=constraint)

        step = math.sqrt(max(estimate * (1 - estimate), 1e-4) / self.result.n_persons)
        return _Target(estimate, (0.0, 1.0), (0.0, 1.0), step, fit)


def _end_point(target: _Target, side: int, loglik: float, critical: float) -> tuple[float, bool]:
    """End point below (``side=0``) or above (``side=1``) the estimate, and whether at the limit."""
    direction = 2 * side - 1
    room = direction * (target.reachable[side] - target.estimate)
    if room <= 0:
        return target.limits[side], True
    root_critical = math.sqrt(critical)

    def excess(distance: float) -> float:
        value = target.estimate + direction * distance
        if distance == room:  # exactly, whatever the rounding
            value = target.reachable[side]
        restricted = target.fit(value)
        if not restricted.converged:
            raise _ProfileError(
                f"EM with the parameter fixed at {value:.4g} did not converge in "
                f"{int(restricted.n_iter)} iterations"
            )
        deviance = 2 * (loglik - float(restricted.loglik))
        if deviance < -ABOVE_MAXIMUM_TOLERANCE:
            raise _ProfileError(
                f"the fit with the parameter fixed at {value:.4g} has a larger log-likelihood "
                f"({float(restricted.loglik):.4f}) than the estimates ({loglik:.4f}), which are a "
                "local maximum; fit with EM(n_starts=...)"
            )
        return math.sqrt(max(deviance, 0.0)) - root_critical

    inner, outer = 0.0, min(room, root_critical * target.step)
    while (value := excess(outer)) < 0:
        if outer == room:
            return target.limits[side], True
        # sqrt(D) is nearly proportional to the distance.
        growth = root_critical / max(value + root_critical, root_critical / 4)
        inner, outer = outer, min(room, outer * max(1.05 * growth, 1.2))
    cached = {0.0: -root_critical, outer: value}
    root = optimize.brentq(
        lambda distance: cached[distance] if distance in cached else excess(distance),
        inner,
        outer,
        xtol=ROOT_TOLERANCE,
        rtol=1e-10,
    )
    return target.estimate + direction * float(root), False


def _mastery_names(result: FitResult) -> dict[str, str]:
    """Map ``mastery.<attribute>`` to the attributes whose mastery proportion can be fixed."""
    spec = result.spec
    if (
        spec.groups is not None
        or spec.has_polytomous_attributes
        or not isinstance(spec.latent, Saturated)
    ):
        return {}
    permitted = np.asarray(result._design.patterns)[np.asarray(result._design.class_mask)]
    return {
        f"mastery.{attribute}": attribute
        for k, attribute in enumerate(spec.attribute_names)
        if len(np.unique(permitted[:, k])) == 2
    }


def _check_supported(result: FitResult) -> None:
    spec, method = result.spec, result._method
    for unsupported, what in [
        (bool(spec.steps), spec.polytomous_kind if spec.steps else ""),
        (bool(spec.components), "mixture models"),
        (spec.has_covariates, "models with covariates"),
        (method.item_prior is not None, "fits with EM(item_prior=...)"),
        (method.class_prior is not None, "fits with EM(class_prior=...)"),
        (method.fixed_mastery is not None, "fits with EM(fixed_mastery=...)"),
    ]:
        if unsupported:
            raise SpecificationError(f"profile_ci() is not available for {what} yet.")


def _fitted_problem(
    result: FitResult, data: Any, group: Any, item_names: Sequence[str] | None
) -> _core.Problem:
    """Prepare ``data``; raise unless its log-likelihood at the estimates is that of the fit."""
    responses, observed, _ = prepare_responses(result.spec, data, item_names=item_names)
    group_index = prepare_groups(result.spec, group, responses.shape[0], index=person_index(data))
    problem = build_problem(result._design, responses, observed, group_index)
    parameterization = result._parameterization
    loglik = float(
        parameterization.log_likelihood(
            jnp.asarray(parameterization.pack(result._delta, result._latent_params)),
            problem,
            result._method.probability_bound,
            complete=is_complete(problem),
        )
    )
    if responses.shape[0] != result.n_persons or not np.isclose(
        loglik, result.loglik, rtol=1e-8, atol=1e-6
    ):
        raise SpecificationError(
            "data (or group) are not those the model was fitted to: the log-likelihood at the "
            f"estimates is {loglik:.6f}, but the fit has {result.loglik:.6f}."
        )
    return problem


def profile_ci(
    result: FitResult,
    data: Any,
    *,
    parameters: Sequence[str] | None = None,
    level: float = 0.95,
    group: Any = None,
    item_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Profile-likelihood intervals (see :meth:`flexpydcm.FitResult.profile_ci`)."""
    check_x64()
    _check_supported(result)
    if isinstance(level, bool) or not isinstance(level, int | float) or not 0 < level < 1:
        raise SpecificationError(f"level must be a number in (0, 1), got {level!r}.")
    design = result._design
    lookup = accepted_names(result)
    n_items = design.n_free_item_params
    mastery = _mastery_names(result)
    if clash := sorted(set(lookup) & set(mastery)):
        raise SpecificationError(f"The parameter names {', '.join(clash)} are ambiguous.")
    models = dict(result.spec.items)
    monotone = np.array([models[item].monotone for item, _ in design.item_rows])
    names = item_parameter_names(design)
    profiled = [names[j][p] for j, p in design.free_entries if not monotone[j]] + list(mastery)
    if isinstance(parameters, str):
        raise SpecificationError("parameters must be a sequence of names, not a str.")
    chosen = profiled if parameters is None else [str(name) for name in parameters]
    for name in chosen:
        if name in mastery:
            continue
        # Both the log-odds of free_parameter_names() and the proportions of parameter_table().
        in_latent = "latent" in name.split(".")[:2]
        if lookup.get(name, n_items if in_latent else -1) >= n_items:
            raise SpecificationError(
                f"profile_ci() cannot fix the latent parameter {name!r}; only item parameters and "
                "mastery proportions ('mastery.<attribute>') are available."
            )
        if name not in lookup:
            raise SpecificationError(
                f"Unknown parameter {name!r}; use the item parameters of "
                "FitResult.free_parameter_names() or 'mastery.<attribute>'"
                + (f" ({', '.join(mastery)})." if mastery else ", which this model does not have.")
            )
        column = lookup[name]
        if monotone[design.free_entries[column][0]]:
            raise SpecificationError(
                f"profile_ci() cannot fix {name!r}: it is not available for monotone items yet."
            )
    problem = _fitted_problem(result, data, group, item_names)
    max_iter = max(result._method.max_iter, PROFILE_MAX_ITER)
    latent = np.asarray(result._latent_params).reshape(design.n_groups, -1)
    # The maximum itself, with the tolerance of the restricted fits.
    best = _Maximizer(result, problem, result._delta, latent, max_iter).run()
    maximizer = _Maximizer(
        result, problem, np.asarray(best.delta), np.asarray(best.latent_params), max_iter
    )
    critical = float(stats.chi2.ppf(level, 1))
    se = np.full(design.n_free_item_params, np.nan)
    if result.vcov is not None:
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(result.vcov)[: len(se)])

    rows: dict[str | int, tuple[float, float, float, bool, bool]] = {}
    failures = []
    keys: list[str | int] = [name if name in mastery else lookup[name] for name in chosen]
    for name, key in zip(chosen, keys, strict=True):
        if key in rows:
            continue
        estimate = np.nan
        try:
            if not best.converged:
                raise _ProfileError(
                    f"EM from the estimates did not converge in {max_iter} iterations"
                )
            target = (
                maximizer.mastery(mastery[key])
                if isinstance(key, str)
                else maximizer.item_parameter(key, se[key])
            )
            estimate = target.estimate
            (lower, lower_at), (upper, upper_at) = (
                _end_point(target, side, float(best.loglik), critical) for side in (0, 1)
            )
            rows[key] = estimate, lower, upper, lower_at, upper_at
        except _ProfileError as error:
            failures.append(f"{name}: {error}")
            rows[key] = estimate, np.nan, np.nan, False, False
    if failures:
        warnings.warn(
            f"The profile-likelihood intervals of {len(failures)} parameters are NaN "
            f"({'; '.join(failures[:3])}{'; ...' if len(failures) > 3 else ''}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    frame = pd.DataFrame(
        [rows[key] for key in keys],
        columns=["estimate", "lower", "upper", "lower_at_bound", "upper_at_bound"],
    )
    frame.insert(0, "parameter", chosen)
    return frame
