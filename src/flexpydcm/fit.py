"""Estimation entry point."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal, get_args, overload

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core
from flexpydcm._data import expand_responses, prepare_groups, prepare_responses
from flexpydcm._design import Design, compile_design, starting_delta
from flexpydcm._longitudinal import fit_longitudinal
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.latent import Saturated
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.result import FitResult, VBFitResult, option_parameter_frame, parameter_frame

__all__ = ["fit"]

SEMethod = Literal["hessian", "opg", "sandwich"]

VB_START_WEIGHT = 10.0
"""Pseudo-observations behind the starting values of the Beta posteriors."""

_em = jax.jit(
    _core.em,
    static_argnames=("n_newton", "latent_kind", "complete", "constrained", "monotone"),
)
_cavi = jax.jit(_core.cavi, static_argnames=("complete",))


@overload
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = ...,
    item_names: Sequence[str] | None = ...,
    method: EM | None = ...,
    se: SEMethod | None = ...,
) -> FitResult: ...
@overload
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = ...,
    item_names: Sequence[str] | None = ...,
    method: VB,
    se: SEMethod | None = ...,
) -> VBFitResult: ...
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = None,
    item_names: Sequence[str] | None = None,
    method: EM | VB | None = None,
    se: SEMethod | None = "hessian",
) -> FitResult | VBFitResult:
    r"""Estimate a diagnostic classification model.

    With :class:`EM` (the default) the item parameters and the latent distribution are
    estimated by marginal maximum likelihood. With :class:`VB` their posterior is approximated
    by mean-field variational Bayes.

    Parameters
    ----------
    spec : Model
        Model specification.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing (MAR). Columns must be exactly the model's items.
    group : array-like of shape (n_persons,), optional
        Group of every person, for a model with :meth:`Model.with_groups` (required there and
        not allowed otherwise).
    item_names : sequence of str, optional
        Column names when ``data`` is an array (default: the model's item order).
    method : EM or VB, optional
        Estimation method and its settings (default ``EM()``).
    se : {"hessian", "opg", "sandwich"} or None
        Covariance of the item and latent parameters for :class:`EM`, kept as
        :attr:`FitResult.vcov` and giving the standard errors, or ``None`` to skip.
        ``"hessian"`` inverts the observed information, ``"opg"`` the outer product of the
        per-person scores (R GDINA's default for Wald tests) and ``"sandwich"`` combines both,
        robust to misspecification; all by automatic differentiation of the marginal
        log-likelihood. Ignored for :class:`VB`, which reports posterior standard deviations.

    Returns
    -------
    FitResult or VBFitResult
        :class:`FitResult` for :class:`EM`, :class:`VBFitResult` for :class:`VB`; a
        :class:`LongitudinalFitResult` for a longitudinal model (:meth:`Model.longitudinal`,
        EM only).

    Raises
    ------
    PrecisionError
        If JAX is not configured for 64-bit floating point.
    SpecificationError
        If the specification, data or method settings are invalid, before estimation starts.

    Warns
    -----
    ConvergenceWarning
        If ``max_iter`` is reached before convergence.
    """
    check_x64()
    if se is not None and se not in get_args(SEMethod):
        raise SpecificationError(f"Unknown se={se!r}; use 'hessian', 'opg', 'sandwich' or None.")
    method = EM() if method is None else method
    if not isinstance(method, EM | VB):
        raise SpecificationError(f"method must be EM or VB, got {type(method).__name__}.")

    if spec.is_longitudinal:
        if isinstance(method, VB):
            raise SpecificationError("VB does not support longitudinal models yet; use EM.")
        if group is not None:
            raise SpecificationError("group is given, but the model has no groups.")
        longitudinal = fit_longitudinal(spec, data, method=method, se=se, item_names=item_names)
        if not longitudinal.converged:
            warnings.warn(
                f"EM did not converge in {method.max_iter} iterations (tol={method.tol}).",
                ConvergenceWarning,
                stacklevel=2,
            )
        return longitudinal  # type: ignore[return-value]
    if isinstance(method, VB) and spec.groups is not None:
        raise SpecificationError("VB does not support multiple-group models; use EM.")
    if isinstance(method, VB) and spec.constrained_items:
        raise SpecificationError("VB does not support fixed or equal item parameters; use EM.")
    if isinstance(method, VB) and spec.is_sequential:
        raise SpecificationError(f"VB does not support {spec.polytomous_kind} yet; use EM.")
    if isinstance(method, VB) and spec.has_polytomous_attributes:
        raise SpecificationError("VB does not support polytomous attributes yet; use EM.")
    if isinstance(method, VB) and any(model.monotone for _, model in spec.items):
        raise SpecificationError("VB does not support monotone=True yet; use EM.")
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    group_index = prepare_groups(spec, group, responses.shape[0])
    design = compile_design(spec)
    if not design.class_mask.any():
        raise SpecificationError("The attribute hierarchy permits no attribute pattern.")
    problem = build_problem(design, responses, observed, group_index)
    result = (
        _fit_em(spec, design, problem, method, se)
        if isinstance(method, EM)
        else _fit_vb(spec, design, problem, method)
    )
    if not result.converged:
        warnings.warn(
            f"{type(method).__name__} did not converge in {method.max_iter} iterations "
            f"(tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=2,
        )
    return result


def build_problem(
    design: Design,
    responses: np.ndarray,
    observed: np.ndarray,
    group_index: np.ndarray | None = None,
) -> _core.Problem:
    """Bundle the data and the design arrays for the jit kernels.

    ``responses`` and ``observed`` are in model item order; they are mapped to the design
    rows (see :func:`flexpydcm._data.expand_responses`). ``group_index`` is every person's
    group (default: all in one population).
    """
    if group_index is None:
        group_index = np.zeros(responses.shape[0], dtype=int)
    responses, observed = expand_responses(design, responses, observed, group_index)
    return _core.Problem(
        X=jnp.asarray(responses),
        W=jnp.asarray(observed),
        M=jnp.asarray(design.M),
        M_pinv=jnp.asarray(design.M_pinv),
        H=jnp.asarray(design.H),
        mask=jnp.asarray(design.mask),
        link_id=jnp.asarray(design.link_id),
        closed_form=jnp.asarray(design.closed_form),
        patterns=jnp.asarray(design.patterns),
        class_mask=jnp.asarray(design.class_mask),
        latent_design=jnp.asarray(design.latent_design),
        nodes=jnp.asarray(design.nodes),
        log_weights=jnp.asarray(design.log_weights),
        group=jnp.asarray(group_index),
        item_map=jnp.asarray(design.item_map),
        item_offset=jnp.asarray(design.item_offset),
        constrained=jnp.asarray(design.constrained),
        monotone=jnp.asarray(design.monotone),
        lower_sets=jnp.asarray(design.lower_sets),
        upper_sets=jnp.asarray(design.upper_sets),
    )


def _is_complete(problem: _core.Problem) -> bool:
    """Return whether no response is missing, which enables the faster E-step."""
    return bool(np.asarray(problem.W).all())


def _fit_em(
    spec: Model, design: Design, problem: _core.Problem, method: EM, se: SEMethod | None
) -> FitResult:
    if design.latent_kind == "saturated":
        with np.errstate(divide="ignore"):
            latent_start = np.log(design.class_mask / design.class_mask.sum())
    else:
        latent_start = design.latent_start
    delta0 = starting_delta(design)
    if design.has_constraints:
        delta0 = _constrained_start(design, delta0, method.probability_bound)
    out = _em(
        problem,
        jnp.asarray(delta0),
        jnp.asarray(np.tile(latent_start, (design.n_groups, 1))),
        tol=method.tol,
        max_iter=method.max_iter,
        bound=method.probability_bound,
        n_newton=method.m_step_newton_steps,
        latent_kind=design.latent_kind,
        complete=_is_complete(problem),
        constrained=design.has_constraints,
        monotone=bool(design.monotone.any()),
    )
    delta = np.asarray(out.delta)
    latent_params = np.asarray(out.latent_params)  # (n_groups, n_latent)
    log_class_probs = np.asarray(out.log_class_probs)  # (n_groups, L)
    item_class_probs = np.asarray(out.item_class_probs)
    parameterization = FreeParameterization.from_estimates(design, latent_params)
    theta = parameterization.pack(delta, latent_params)
    vcov = None if se is None else covariance(parameterization, problem, theta, se)
    delta_se, latent_se = _standard_errors(parameterization, vcov)
    latent = _latent_frame(design, latent_params, latent_se)
    if not design.group_names:
        latent_params, log_class_probs = latent_params[0], log_class_probs[0]
    return FitResult(
        spec=spec,
        item_class_probs=item_class_probs,
        class_probs=np.exp(log_class_probs),
        posterior=np.asarray(out.posterior),
        n_persons=int(problem.X.shape[0]),
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        parameters=(
            option_parameter_frame(spec, design, delta, vcov)
            if spec.is_mc
            else parameter_frame(design, {"estimate": delta, "se": delta_se})
        ),
        latent=latent,
        loglik=float(out.loglik),
        vcov=vcov,
        se_method=se,
        free_parameters=parameterization.frame(theta),
        _design=design,
        _parameterization=parameterization,
        _delta=delta,
        _latent_params=latent_params,
        _method=method,
        _expected_logs=(np.log(item_class_probs), np.log1p(-item_class_probs), log_class_probs),
    )


def _constrained_start(design: Design, delta0: np.ndarray, bound: float) -> np.ndarray:
    r"""Return starting values that satisfy the fixed and equal constraints.

    The free parameters are fitted by least squares to the unconstrained starting values on
    the link scale, :math:`\min_\phi \sum_j \lVert M_j(\delta_j(\phi) - \delta^{(0)}_j)
    \rVert^2`, so that the success probabilities of the other patterns stay near their
    defaults when a parameter is fixed.

    Raises
    ------
    SpecificationError
        If a success probability is still outside the bounds (e.g. a fixed value that no
        other parameter values can make valid with the identity link).
    """
    J, L, P = design.M.shape
    blocks = np.zeros((J * L, J * P))
    for j in range(J):
        blocks[j * L : (j + 1) * L, j * P : (j + 1) * P] = design.M[j]
    target = blocks @ (delta0 - design.item_offset).ravel()
    phi = np.linalg.lstsq(blocks @ design.item_map, target, rcond=None)[0]
    delta: np.ndarray = (design.item_map @ phi).reshape(J, P) + design.item_offset
    probabilities = np.asarray(
        _core._inverse_link(
            jnp.einsum("jlp,jp->jl", design.M, delta), jnp.asarray(design.link_id)[:, None]
        )
    )
    outside = ~((probabilities >= bound) & (probabilities <= 1 - bound)).all(axis=1)
    if (outside & design.constrained).any():
        names = sorted(
            {design.item_rows[j][0] for j in np.flatnonzero(outside & design.constrained)}
        )
        raise SpecificationError(
            f"No valid starting values satisfy the fixed and equal parameters of "
            f"{', '.join(names)}: a success probability is outside (0, 1). Check the fixed "
            "values."
        )
    return delta


SCORE_BATCH = 32
"""Parameters whose score columns are computed together (bounds the memory to a few N x L)."""


def covariance(
    parameterization: FreeParameterization,
    problem: _core.Problem,
    theta: np.ndarray,
    kind: SEMethod,
) -> np.ndarray:
    r"""Return the asymptotic covariance of the free parameters.

    With the observed information :math:`H = -\nabla^2_\theta \ell(\hat\theta)` and the
    outer product of the per-person scores
    :math:`I = \sum_i s_i s_i^\top`, :math:`s_i = \nabla_\theta \log L_i(\hat\theta)`:

    .. math::

        V_{\text{hessian}} = H^{+}, \qquad V_{\text{opg}} = I^{+}, \qquad
        V_{\text{sandwich}} = H^{+} I H^{+}

    (White, 1982; for DCMs Philipp, Strobl, de la Torre & Zeileis, 2018; Liu, Xin, Andersson
    & Tian, 2019), with Moore-Penrose inverses. The derivatives are taken by automatic
    differentiation for the free parameters :math:`\theta` of
    :class:`~flexpydcm._params.FreeParameterization`. The success probabilities are not
    clipped to the probability bound of :class:`EM` while differentiating, so that a parameter whose
    probability sits at the bound is treated as an interior point (as R GDINA does) instead
    of losing its derivative; its standard error then ignores the bound.
    """
    complete = _is_complete(problem)
    bound = 0.0
    estimate = jnp.asarray(theta)
    if kind in ("hessian", "sandwich"):

        def negative_loglik(values: jax.Array) -> jax.Array:
            return -parameterization.log_likelihood(values, problem, bound, complete=complete)

        hessian_inverse = np.linalg.pinv(
            np.asarray(jax.hessian(negative_loglik)(estimate)), hermitian=True
        )
        if kind == "hessian":
            return hessian_inverse
    scores = _scores(parameterization, problem, estimate, bound, complete)
    outer = scores.T @ scores
    if kind == "opg":
        return np.linalg.pinv(outer, hermitian=True)
    sandwich = hessian_inverse @ outer @ hessian_inverse
    return np.asarray(0.5 * (sandwich + sandwich.T), dtype=float)


def _scores(
    parameterization: FreeParameterization,
    problem: _core.Problem,
    theta: jax.Array,
    bound: float,
    complete: bool,
) -> np.ndarray:
    """Per-person scores, shape (n_persons, n_free_params), by forward-mode derivatives."""

    def person_logliks(values: jax.Array) -> jax.Array:
        return parameterization.person_log_likelihoods(values, problem, bound, complete=complete)

    @jax.jit
    def columns(point: jax.Array) -> jax.Array:
        directions = jnp.eye(point.shape[0])
        derivatives: jax.Array = jax.lax.map(
            lambda direction: jax.jvp(person_logliks, (point,), (direction,))[1],
            directions,
            batch_size=SCORE_BATCH,
        )
        return derivatives

    return np.asarray(columns(theta)).T


def _latent_frame(design: Design, latent_params: np.ndarray, latent_se: np.ndarray) -> pd.DataFrame:
    """Table of the latent parameters (one row per group and parameter; empty if saturated)."""
    columns: dict[str, Any] = {}
    if design.group_names:
        columns["group"] = pd.Series(dtype=str)
    if design.latent_kind == "saturated":
        return pd.DataFrame(
            {**columns, "param": pd.Series(dtype=str), "estimate": [], "se": []}
        ).astype({"estimate": float, "se": float})
    n_params = len(design.latent_param_names)
    if design.group_names:
        columns["group"] = np.repeat(design.group_names, n_params)
    return pd.DataFrame(
        {
            **columns,
            "param": list(design.latent_param_names) * design.n_groups,
            "estimate": np.ravel(latent_params),
            "se": np.ravel(latent_se),
        }
    )


def _standard_errors(
    parameterization: FreeParameterization, vcov: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Split the square roots of the variances into padded item and latent arrays.

    Non-positive variances give NaN. The saturated log-odds are not reported (empty array);
    the latent array has one row per group.
    """
    design = parameterization.design
    n_items = parameterization.n_item_params
    if vcov is None:
        se_values = np.full(parameterization.n_params, np.nan)
    else:
        variance = np.diag(vcov)
        se_values = np.sqrt(np.where(variance > 0, variance, np.nan))
    columns = design.entry_column
    delta_se = np.full(columns.shape, np.nan)  # fixed (and padded) item parameters stay NaN
    delta_se[columns >= 0] = se_values[:n_items][columns[columns >= 0]]
    latent_se = (
        np.full((design.n_groups, 0), np.nan)
        if parameterization.saturated
        else se_values[n_items:].reshape(design.n_groups, -1)
    )
    return delta_se, latent_se


def _fit_vb(spec: Model, design: Design, problem: _core.Problem, method: VB) -> VBFitResult:
    if not design.closed_form.all():
        unsupported = sorted(
            {
                type(item_model).__name__
                for (_, item_model), conjugate in zip(spec.items, design.closed_form, strict=True)
                if not conjugate
            }
        )
        raise SpecificationError(
            f"VB supports GDINA, DINA and DINO items only, got {', '.join(unsupported)}."
        )
    if not isinstance(spec.latent, Saturated):
        raise SpecificationError(
            f"VB supports the Saturated latent distribution only, got {type(spec.latent).__name__}."
        )
    n_persons = int(problem.X.shape[0])
    class_mask = design.class_mask
    prior_dirichlet = np.where(class_mask, float(method.class_prior.concentration), 0.0)

    # Start at the EM starting values, held with the weight of a few observations.
    start_probs = np.asarray(
        _core.item_probabilities(
            jnp.asarray(starting_delta(design)), problem.M, problem.link_id, 0.0
        )
    )
    start = np.einsum("jl,jlg->jg", start_probs, design.H) / np.maximum(design.H.sum(axis=1), 1)
    out = _cavi(
        problem,
        jnp.asarray(1 + VB_START_WEIGHT * start),
        jnp.asarray(1 + VB_START_WEIGHT * (1 - start)),
        jnp.asarray(prior_dirichlet + class_mask * n_persons / class_mask.sum()),
        prior_a=float(method.item_prior.a),
        prior_b=float(method.item_prior.b),
        prior_dirichlet=jnp.asarray(prior_dirichlet),
        tol=method.tol,
        max_iter=method.max_iter,
        complete=_is_complete(problem),
    )
    beta_a, beta_b = np.asarray(out.beta_a), np.asarray(out.beta_b)
    dirichlet = np.asarray(out.dirichlet)
    expected_logs = _core.expected_logs(
        out.beta_a, out.beta_b, out.dirichlet, problem.H, problem.class_mask
    )
    return VBFitResult(
        spec=spec,
        item_class_probs=np.einsum("jg,jlg->jl", beta_a / (beta_a + beta_b), design.H),
        class_probs=dirichlet / dirichlet.sum(),
        posterior=np.asarray(out.posterior),
        n_persons=n_persons,
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        elbo=float(out.elbo),
        beta_a=beta_a,
        beta_b=beta_b,
        dirichlet=dirichlet,
        _design=design,
        _expected_logs=(
            np.asarray(expected_logs[0]),
            np.asarray(expected_logs[1]),
            np.asarray(expected_logs[2]),
        ),
    )
