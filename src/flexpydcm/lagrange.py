r"""Lagrange multiplier (score) tests of releasing constraints (Shell layer).

The layer behind :meth:`flexpydcm.FitResult.lagrange`. All constraints to be tested are released
at once in a larger model with free parameters :math:`\theta`, in which the fitted model is the
linear restriction

.. math::

    \theta = B\psi + b

of its own free parameters :math:`\psi`: a fixed parameter is a constant :math:`b`, equal
parameters (over items, or over the groups for a shared item) are copies of one :math:`\psi`, and
a reduced item model is a subspace of the saturated model with the same link. The score
:math:`s = \nabla\ell` and the information :math:`I` of the larger model are evaluated once, at
the restricted estimates. Test :math:`t` releases some directions :math:`X_t` outside the span
of :math:`B`; with the blocks :math:`I_{BB} = B^\top I B`, :math:`I_{XB} = X_t^\top I B`, ...

.. math::

    u = X_t^\top s - I_{XB} I_{BB}^{-1} B^\top s, \qquad
    V = I_{XX} - I_{XB} I_{BB}^{-1} I_{BX}, \qquad
    LM_t = u^\top V^{-1} u \sim \chi^2_{\operatorname{rank} X_t}

(Rao, 1948). At the restricted maximum :math:`B^\top s = 0` and :math:`LM_t` is
:math:`s_t^\top I_t^{-1} s_t` of the model with only these directions released; the second term
of :math:`u` removes to first order what is left of :math:`B^\top s` when EM stops (Neyman's
:math:`C(\alpha)` form). One Newton step from the restricted estimates,

.. math::

    \Delta = X_t V^{-1} u + B I_{BB}^{-1}\bigl(B^\top s - I_{BX} V^{-1} u\bigr),

gives the expected change of the parameters (Saris, Satorra & Sörbom, 1987).

Two estimates of the information are available. The restricted estimates do not maximise the
larger likelihood, so when the constraint is clearly wrong the observed information
:math:`-\nabla^2\ell` need not be positive definite there and :math:`V` can be too small, which
inflates :math:`LM_t`, or indefinite (Freedman, 2007; Morgan, Palmer & Ridout, 2007). The outer
product of the persons' scores is positive semidefinite everywhere and is the default.

After a fit with priors (``EM(item_prior=..., class_prior=...)``) the estimates maximise the log
posterior :math:`\ell + \log p`, so :math:`s` is its gradient, and :math:`-\nabla^2\log p` is
added to either information.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm import _core, _se
from flexpydcm._data import person_index, prepare_groups, prepare_responses
from flexpydcm._design import Design, compile_design
from flexpydcm._hypothesis import item_parameter_names, items_at_bound
from flexpydcm._padjust import PAdjust, adjust_p, check_p_adjust
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem, is_complete
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.items import GDINA
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior

if TYPE_CHECKING:
    from flexpydcm.result import FitResult

__all__ = [
    "Information",
    "Release",
    "ReleasedModel",
    "lagrange",
    "release_constraints",
    "score_and_information",
]

Release = Literal["fixed", "equal", "group", "item_model"]
Information = Literal["hessian", "opg"]

RANK_TOLERANCE = 1e-9
"""Relative tolerance of ranks and of the eigenvalues of scaled information matrices."""
NEGATIVE_TOLERANCE = 1e-6
"""Scaled eigenvalue of the information of the fitted model below minus this is negative."""


@dataclass(frozen=True, eq=False)
class ReleasedModel:
    r"""The model with every tested constraint released, at the restricted estimates.

    Attributes
    ----------
    spec : Model
        Specification of the larger model.
    parameterization : FreeParameterization
        Its free parameters :math:`\theta`.
    theta : ndarray, shape (n_free,)
        The restricted estimates :math:`B\hat\psi + b`.
    basis : ndarray, shape (n_free, n_restricted)
        :math:`B`.
    restricted_row : ndarray of int
        Row of the fitted model's design behind every design row of the larger model.
    """

    spec: Model
    parameterization: FreeParameterization
    theta: np.ndarray
    basis: np.ndarray
    restricted_row: np.ndarray

    @property
    def design(self) -> Design:
        """Compiled design of the larger model."""
        return self.parameterization.design

    def columns(self, row: int) -> list[int]:
        r"""Return the positions in :math:`\theta` of the item parameters of a design row."""
        columns = self.design.entry_column[row]
        return [int(k) for k in columns[columns >= 0]]


@dataclass(frozen=True)
class _Test:
    """One test: its label, the released positions in theta and the restricted rows it is about."""

    label: str
    positions: tuple[int, ...]
    rows: tuple[int, ...]


def _row_key(design: Design, row: int) -> tuple[str, int]:
    return design.item_rows[row][0], int(design.item_step[row])


def _testable_item_models(result: FitResult) -> list[int]:
    """Q-matrix rows with a reduced item model that is a special case of the G-DINA model."""
    design = result._design
    reduced = {
        _row_key(design, row)
        for row, structure in enumerate(design.structures)
        if structure in ("conjunctive", "disjunctive", "additive")
    }
    spec = result.spec
    steps = spec.steps or (1,) * len(spec.items)
    return [
        j
        for j, (name, model) in enumerate(spec.items)
        if (name, steps[j]) in reduced
        and not model.uses_levels
        and name not in spec.constrained_items
    ]


def release_constraints(result: FitResult, spec: Model) -> ReleasedModel:
    """Embed the estimates of ``result`` in the larger model ``spec``.

    Parameters
    ----------
    result : FitResult
        The restricted fit.
    spec : Model
        Its specification with constraints released: no fixed or equal parameters, more items
        freed across groups, or saturated item models (with the same links). The latent
        distribution is the same.
    """
    restricted = result._design
    design = compile_design(spec)
    row_of = {
        (*_row_key(restricted, row), restricted.item_rows[row][1]): row
        for row in range(len(restricted.item_rows))
    }
    permitted = design.class_mask
    n_items = design.n_free_item_params
    n_restricted_items = restricted.n_free_item_params
    n_latent = design.n_free_latent_params
    basis = np.zeros((n_items + n_latent, n_restricted_items + n_latent))
    basis[n_items:, n_restricted_items:] = np.eye(n_latent)
    item_map = restricted.item_map.reshape(*restricted.mask.shape, -1)
    delta = np.zeros(design.mask.shape)
    source = np.zeros(len(design.item_rows), dtype=int)
    for row, (_, group) in enumerate(design.item_rows):
        key = _row_key(design, row)
        old = row_of[(*key, group)] if (*key, group) in row_of else row_of[(*key, None)]
        source[row] = old
        n_new, n_old = int(design.mask[row].sum()), int(restricted.mask[old].sum())
        M_new = design.M[row][permitted][:, :n_new]
        M_old = restricted.M[old][permitted][:, :n_old]
        transform = (
            np.eye(n_new)
            if M_new.shape == M_old.shape and np.array_equal(M_new, M_old)
            else np.round(np.linalg.pinv(M_new) @ M_old, 12)
        )
        if not np.allclose(M_new @ transform, M_old, atol=1e-9):
            raise SpecificationError(
                f"The model of item {key[0]!r} is not a special case of the released model."
            )
        delta[row, :n_new] = transform @ result._delta[old, :n_old]
        basis[design.entry_column[row, :n_new], :n_restricted_items] = (
            transform @ item_map[old, :n_old]
        )
    latent = np.atleast_2d(result._latent_params)
    parameterization = FreeParameterization.from_estimates(design, latent)
    return ReleasedModel(
        spec=spec,
        parameterization=parameterization,
        theta=parameterization.pack(delta, latent),
        basis=basis,
        restricted_row=source,
    )


def _constrained_entries(design: Design) -> dict[str, tuple[int, int]]:
    """Map the names of fixed and equal parameters to (design row, parameter)."""
    columns = design.entry_column
    counts = np.bincount(columns[columns >= 0], minlength=design.n_free_item_params)
    return {
        name: (j, p)
        for j, row in enumerate(item_parameter_names(design))
        for p, name in enumerate(row)
        if columns[j, p] < 0 or counts[columns[j, p]] > 1
    }


def _select(items: Sequence[str] | None, available: list[str], what: str) -> list[str]:
    """Return the requested items, or all available ones."""
    available = list(dict.fromkeys(available))
    if items is None:
        if not available:
            raise SpecificationError(f"The model has no {what} to release.")
        return available
    if isinstance(items, str):
        raise SpecificationError("items must be a sequence of item names, not a str.")
    selected = list(dict.fromkeys(str(name) for name in items))
    wrong = [name for name in selected if name not in available]
    if wrong or not selected:
        raise SpecificationError(f"These items have no {what} to release: {', '.join(wrong)}.")
    return selected


def _tied_rows(design: Design, entries: list[tuple[int, int]]) -> tuple[int, ...]:
    """Design rows that have one of the parameters, or a parameter equal to one of them."""
    rows = {j for j, _ in entries}
    for j, p in entries:
        if design.entry_column[j, p] >= 0:
            rows |= set(np.nonzero(design.entry_column == design.entry_column[j, p])[0].tolist())
    return tuple(sorted(rows))


def _parameter_tests(
    result: FitResult,
    release: Literal["fixed", "equal"] | Sequence[str | Sequence[str]],
    items: Sequence[str] | None,
) -> tuple[ReleasedModel, list[_Test]]:
    """Prepare the tests of fixed and equal parameters."""
    restricted = result._design
    entries = _constrained_entries(restricted)
    if isinstance(release, str):
        fixed = release == "fixed"
        of_kind = {
            name: entry
            for name, entry in entries.items()
            if (restricted.entry_column[entry] < 0) == fixed
        }
        names = [restricted.item_rows[j][0] for j, _ in of_kind.values()]
        selected = _select(items, names, "fixed parameters" if fixed else "equal parameters")
        tests = [
            [name] for name, (j, _) in of_kind.items() if restricted.item_rows[j][0] in selected
        ]
    else:
        if items is not None:
            raise SpecificationError(
                "items selects among the constraints of a kind; leave it out when release lists "
                "parameters."
            )
        tests = [
            [test] if isinstance(test, str) else [str(name) for name in test] for test in release
        ]
        if not tests or not all(tests):
            raise SpecificationError("release must list one or more parameters.")
        unknown = sorted({name for test in tests for name in test if name not in entries})
        if unknown:
            raise SpecificationError(
                f"Not a fixed or equal item parameter: {', '.join(unknown)}. The model has "
                f"{', '.join(entries) or 'none'}."
            )
        if any(len(set(test)) < len(test) for test in tests):
            raise SpecificationError("A test lists the same parameter twice.")
    released = release_constraints(result, replace(result.spec, fixed=(), equal_items=()))
    position = {
        (int(old), p): int(released.design.entry_column[row, p])
        for row, old in enumerate(released.restricted_row)
        for p in range(int(released.design.mask[row].sum()))
    }
    return released, [
        _Test(
            label=", ".join(test),
            positions=tuple(position[entries[name]] for name in test),
            rows=_tied_rows(restricted, [entries[name] for name in test]),
        )
        for test in tests
    ]


def _item_tests(released: ReleasedModel, labels: dict[tuple[str, int], str]) -> list[_Test]:
    """One test per label, releasing all parameters of the design rows with that label."""
    rows: dict[str, list[int]] = {label: [] for label in labels.values()}
    for row in range(len(released.design.item_rows)):
        label = labels.get(_row_key(released.design, row))
        if label is not None:
            rows[label].append(row)
    return [
        _Test(
            label=label,
            positions=tuple(k for row in members for k in released.columns(row)),
            rows=tuple(sorted({int(released.restricted_row[row]) for row in members})),
        )
        for label, members in rows.items()
    ]


def _group_tests(
    result: FitResult, items: Sequence[str] | None
) -> tuple[ReleasedModel, list[_Test]]:
    """Prepare the tests of items shared across groups."""
    spec = result.spec
    if not spec.group_names:
        raise SpecificationError(
            "release='group' needs a multiple-group fit; use Model.with_groups()."
        )
    excluded = set(spec.free_items) | spec.constrained_items
    shared = [name for name in spec.response_items if name not in excluded]
    selected = _select(items, shared, "parameters shared across groups")
    released = release_constraints(
        result, replace(spec, fixed=(), equal_items=()).free_across_groups(items=selected)
    )
    keys = {_row_key(released.design, row) for row in range(len(released.design.item_rows))}
    return released, _item_tests(
        released, {key: key[0] for key in sorted(keys) if key[0] in selected}
    )


def _item_model_tests(
    result: FitResult, items: Sequence[str] | None
) -> tuple[ReleasedModel, list[_Test]]:
    """Prepare the tests of item models against the saturated model with the same link."""
    spec = result.spec
    testable = _testable_item_models(result)
    names = spec.item_names
    selected = _select(items, [names[j] for j in testable], "reduced item model")
    rows = [j for j in testable if names[j] in selected]
    models = tuple(
        (name, GDINA(link=model.link) if j in rows else model)
        for j, (name, model) in enumerate(spec.items)
    )
    released = release_constraints(result, replace(spec, items=models, fixed=(), equal_items=()))
    labels = {
        (names[j], spec.steps[j] if spec.steps else 1): (
            f"{names[j]}.step{spec.steps[j]}" if spec.steps else names[j]
        )
        for j in rows
    }
    return released, _item_tests(released, labels)


def _fixed_at_bound(result: FitResult) -> np.ndarray:
    r"""Directions :math:`N` of the fitted parameters that keep the estimates at the bound.

    A success probability at the bound of the EM is an active constraint, where the score does
    not vanish: it is held fixed while the other parameters respond to the released ones. The
    columns of :math:`N` span the parameters :math:`\psi` whose probabilities at the bound do
    not change.
    """
    design = result._design
    n_items = design.n_free_item_params
    n_params = result.n_params
    bound = result._method.probability_bound
    margin = 1e-6 * bound
    probabilities = result.item_class_probs
    at_bound = (probabilities <= bound + margin) | (probabilities >= 1 - bound - margin)
    item_map = design.item_map.reshape(*design.mask.shape, -1)
    active = [
        design.M[j, c] @ item_map[j]
        for j in range(len(probabilities))
        for c in np.flatnonzero(at_bound[j] & design.class_mask)
    ]
    if not active:
        return np.eye(n_params)
    rows = np.stack(active)
    touched = np.flatnonzero((rows != 0).any(axis=0))
    if not len(touched):  # every probability at the bound is fixed by the model
        return np.eye(n_params)
    _, singular, vt = np.linalg.svd(rows[:, touched], full_matrices=True)
    rank = int((singular > RANK_TOLERANCE * singular[0]).sum())
    free = np.setdiff1d(np.arange(n_params), touched)
    directions = np.zeros((n_params, len(free) + len(touched) - rank))
    directions[free, np.arange(len(free))] = 1.0
    directions[touched, len(free) :] = vt[rank:].T
    assert touched.max() < n_items
    return directions


def _inverse(information: np.ndarray) -> np.ndarray | None:
    """Pseudo-inverse of a positive semidefinite information matrix, or None if it is not.

    The matrix is scaled to a unit diagonal first. Parameters without information (the log-odds
    of a class estimated empty) are left out.
    """
    diagonal = np.diag(information)
    largest = float(diagonal.max(initial=0.0))
    if not np.isfinite(information).all() or (diagonal < -NEGATIVE_TOLERANCE * largest).any():
        return None
    scale = np.where(diagonal > 1e-14 * largest, np.sqrt(np.maximum(diagonal, 0.0)), np.inf)
    scaled = information / np.outer(scale, scale)
    values, vectors = np.linalg.eigh(0.5 * (scaled + scaled.T))
    if values.size and values.min() < -NEGATIVE_TOLERANCE * max(1.0, float(values.max())):
        return None
    keep = values > RANK_TOLERANCE
    root = vectors[:, keep] / np.sqrt(values[keep]) / scale[:, None]
    inverse: np.ndarray = root @ root.T
    return inverse


def released_directions(basis: np.ndarray, positions: Sequence[int]) -> np.ndarray:
    """Orthonormal directions that the released parameters add to the span of ``basis``."""
    orthonormal, _ = np.linalg.qr(basis)
    units = np.zeros((len(basis), len(positions)))
    units[list(positions), np.arange(len(positions))] = 1.0
    residual = units - orthonormal @ (orthonormal.T @ units)
    u, singular, _ = np.linalg.svd(residual, full_matrices=False)
    directions: np.ndarray = u[:, singular > RANK_TOLERANCE]
    return directions


def score_statistic(
    score: np.ndarray, information: np.ndarray, basis: np.ndarray, directions: np.ndarray
) -> tuple[float, np.ndarray]:
    r"""Return :math:`LM` and the expected change :math:`\Delta` (see the module docstring).

    Both are NaN when the information of the fitted model is not positive semidefinite or
    :math:`V` is not positive definite.
    """
    invalid = np.nan, np.full(len(score), np.nan)
    crossed = information @ directions
    inverse = _inverse(basis.T @ information @ basis)
    if inverse is None:
        return invalid
    restricted_score = basis.T @ score
    cross = basis.T @ crossed  # I_BX
    u = directions.T @ score - cross.T @ inverse @ restricted_score
    total = directions.T @ crossed
    V = total - cross.T @ inverse @ cross
    V = 0.5 * (V + V.T)
    diagonal = np.diag(total)
    if not (np.isfinite(V).all() and (diagonal > 0).all()):
        return invalid
    scale = np.sqrt(diagonal)
    if np.linalg.eigvalsh(V / np.outer(scale, scale)).min() <= RANK_TOLERANCE:
        return invalid
    step = np.linalg.solve(V, u)
    change = directions @ step + basis @ (inverse @ (restricted_score - cross @ step))
    return float(u @ step), change


def _item_pseudo_counts(
    result: FitResult, released: ReleasedModel, tests: list[_Test], release: object
) -> np.ndarray | None:
    """Beta pseudo-counts (a - 1, b - 1) of the rows of the larger model, or None without any.

    Raises
    ------
    SpecificationError
        If an item with a prior is freed across groups or gets another model: it would have more
        success probabilities, and the prior of the fit does not say which prior they have.
    """
    prior = result._method.item_prior
    if prior is None:
        return None
    names = [name for name, _ in result._design.item_rows]
    counts = np.zeros((len(names), 2))
    for j, name in enumerate(names):
        beta = prior if isinstance(prior, BetaPrior) else prior.get(name)
        if beta is not None:
            counts[j] = beta.a - 1, beta.b - 1
    if release in ("group", "item_model"):
        rows = {row for test in tests for row in test.rows}
        informative = sorted({names[row] for row in rows if counts[row].any()})
        if informative:
            raise SpecificationError(
                f"lagrange(release={release!r}) cannot test items with a prior "
                f"({', '.join(informative)}): the prior does not determine the prior of the "
                "released parameters. Fit without item_prior, or leave these items out with items=."
            )
    return counts[released.restricted_row] if counts.any() else None


def score_and_information(
    parameterization: FreeParameterization,
    problem: _core.Problem,
    theta: np.ndarray,
    kind: Information,
    *,
    item_pseudo_counts: np.ndarray | None = None,
    class_pseudo_count: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Score :math:`\nabla\ell(\theta)` and information of the log-likelihood at ``theta``.

    The information is the observed information :math:`-\nabla^2\ell` or the outer product
    :math:`\sum_i s_i s_i^\top` of the persons' scores. As for the standard errors, the success
    probabilities are not clipped to the bound of the EM while differentiating.

    With pseudo-counts of Beta item priors (one row per design row) or of a Dirichlet class prior
    (:math:`\alpha - 1`), :math:`\ell` is replaced by the log posterior: its gradient, and the
    information plus the negative Hessian of the log prior.
    """
    point = jnp.asarray(theta)

    def log_prior(values: jax.Array) -> jax.Array:
        delta, log_class_probs = parameterization.unpack(values, problem)
        total = jnp.zeros(())
        if item_pseudo_counts is not None:
            total += _core.item_log_prior(delta, problem, jnp.asarray(item_pseudo_counts))
        if class_pseudo_count is not None:
            total += _core.class_log_prior(
                log_class_probs, problem, jnp.asarray(class_pseudo_count)
            )
        return total

    has_prior = item_pseudo_counts is not None or class_pseudo_count is not None
    prior_score, prior_information = np.zeros(len(theta)), np.zeros((len(theta),) * 2)
    if has_prior:
        prior_score = np.asarray(jax.jit(jax.grad(log_prior))(point))
        prior_information = -np.asarray(jax.jit(jax.hessian(log_prior))(point))
    complete = is_complete(problem)
    n_values = int(problem.X.shape[0] * problem.M.shape[1])
    if kind == "opg":
        scores = _se.person_scores(
            lambda values: parameterization.person_log_likelihoods(
                values, problem, 0.0, complete=complete
            ),
            point,
            n_values=n_values,
        )
        return scores.sum(axis=0) + prior_score, scores.T @ scores + prior_information

    def log_likelihood(values: jax.Array) -> jax.Array:
        return parameterization.log_likelihood(values, problem, 0.0, complete=complete)

    score = np.asarray(jax.jit(jax.grad(log_likelihood))(point))
    information = _se.observed_information(log_likelihood, point, n_values=n_values)
    information = information + prior_information
    return score + prior_score, 0.5 * (information + information.T)


def lagrange(
    result: FitResult,
    data: Any,
    *,
    release: Release | Sequence[str | Sequence[str]],
    items: Sequence[str] | None = None,
    group: Any = None,
    item_names: Sequence[str] | None = None,
    information: Information = "opg",
    p_adjust: PAdjust = "holm",
) -> pd.DataFrame:
    """Lagrange multiplier tests (see :meth:`flexpydcm.FitResult.lagrange`)."""
    check_x64()
    check_p_adjust(p_adjust)
    spec = result.spec
    if information not in get_args(Information):
        raise SpecificationError(f"Unknown information={information!r}; use 'hessian' or 'opg'.")
    for unsupported, what in [
        (spec.is_mc, spec.polytomous_kind),
        (bool(spec.components), "mixture models"),
        (spec.has_covariates, "models with covariates"),
        (any(model.monotone for _, model in spec.items), "monotone items"),
    ]:
        if unsupported:
            raise SpecificationError(f"lagrange() is not available for {what} yet.")
    if result._method.fixed_mastery is not None:
        raise SpecificationError(
            "lagrange() is not available for fits with EM(fixed_mastery=...) yet."
        )
    if isinstance(release, str) and release not in get_args(Release):
        raise SpecificationError(
            f"Unknown release={release!r}; use 'fixed', 'equal', 'group', 'item_model' or a list "
            "of parameter names."
        )
    if release == "group":
        released, tests = _group_tests(result, items)
    elif release == "item_model":
        released, tests = _item_model_tests(result, items)
    else:
        released, tests = _parameter_tests(result, release, items)
    pseudo_counts = _item_pseudo_counts(result, released, tests, release)

    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    group_index = prepare_groups(spec, group, responses.shape[0], index=person_index(data))
    problem = build_problem(released.design, responses, observed, group_index)
    complete = is_complete(problem)
    parameterization = released.parameterization
    loglik = float(
        parameterization.log_likelihood(
            jnp.asarray(released.theta),
            problem,
            result._method.probability_bound,
            complete=complete,
        )
    )
    if responses.shape[0] != result.n_persons or not np.isclose(
        loglik, result.loglik, rtol=1e-8, atol=1e-6
    ):
        raise SpecificationError(
            "data (or group) are not those the model was fitted to: the log-likelihood at the "
            f"estimates is {loglik:.6f}, but the fit has {result.loglik:.6f}."
        )

    class_prior = result._method.class_prior
    score, matrix = score_and_information(
        released.parameterization,
        problem,
        released.theta,
        information,
        item_pseudo_counts=pseudo_counts,
        class_pseudo_count=None if class_prior is None else class_prior.concentration - 1,
    )

    names = [
        name for row in item_parameter_names(released.design) for name in row
    ]  # the larger model has no fixed or equal parameters: one name per item parameter
    at_bound = items_at_bound(result)
    basis = released.basis @ _fixed_at_bound(result)
    rows = []
    invalid = []
    for test in tests:
        directions = released_directions(released.basis, test.positions)
        x2, change = score_statistic(score, matrix, basis, directions)
        if at_bound[list(test.rows)].any():
            x2, change = np.nan, np.full(len(change), np.nan)
        if np.isnan(x2):
            invalid.append(test.label)
        df = directions.shape[1]
        rows.append(
            {
                "released": test.label,
                "x2": x2,
                "df": df,
                "p": float(stats.chi2.sf(x2, df)),
                "expected_change": {names[k]: float(change[k]) for k in test.positions},
            }
        )
    table = pd.DataFrame(rows)
    table.insert(4, "adj_p", adjust_p(table["p"].to_numpy(dtype=float), p_adjust))
    if invalid:
        more = f" and {len(invalid) - 5} more" if len(invalid) > 5 else ""
        warnings.warn(
            f"The score statistics are not valid for {', '.join(invalid[:5])}{more}: a success "
            "probability of the item is at the bound of the EM, or the information matrix is not "
            "positive definite there (the released parameters may not be identified); x2 and p "
            "are NaN. "
            + ("Try information='opg', or fit" if information == "hessian" else "Fit")
            + " the released model and use lr_test() for them.",
            FlexpydcmWarning,
            stacklevel=3,
        )
    return table
