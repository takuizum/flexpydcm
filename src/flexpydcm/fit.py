"""Estimation entry point."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core
from flexpydcm._data import prepare_responses
from flexpydcm._design import Design, compile_design, starting_delta
from flexpydcm._precision import check_x64
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.latent import Saturated
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.result import FitResult, VBFitResult, parameter_frame

__all__ = ["fit"]

SEMethod = Literal["hessian"]

VB_START_WEIGHT = 10.0
"""Pseudo-observations behind the starting values of the Beta posteriors."""

_em = jax.jit(_core.em, static_argnames=("n_newton", "latent_kind", "complete"))
_cavi = jax.jit(_core.cavi, static_argnames=("complete",))


@overload
def fit(
    spec: Model,
    data: Any,
    *,
    item_names: Sequence[str] | None = ...,
    method: EM | None = ...,
    se: SEMethod | None = ...,
) -> FitResult: ...
@overload
def fit(
    spec: Model,
    data: Any,
    *,
    item_names: Sequence[str] | None = ...,
    method: VB,
    se: SEMethod | None = ...,
) -> VBFitResult: ...
def fit(
    spec: Model,
    data: Any,
    *,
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
    item_names : sequence of str, optional
        Column names when ``data`` is an array (default: the model's item order).
    method : EM or VB, optional
        Estimation method and its settings (default ``EM()``).
    se : {"hessian"} or None
        Standard-error method for :class:`EM`, or ``None`` to skip. ``"hessian"`` inverts the
        observed information of the item and latent parameters, obtained by automatic
        differentiation of the marginal log-likelihood. Ignored for :class:`VB`, which reports
        posterior standard deviations.

    Returns
    -------
    FitResult or VBFitResult
        :class:`FitResult` for :class:`EM`, :class:`VBFitResult` for :class:`VB`.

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
    if se not in (None, "hessian"):
        raise SpecificationError(f"Unknown se={se!r}; use 'hessian' or None.")
    method = EM() if method is None else method
    if not isinstance(method, EM | VB):
        raise SpecificationError(f"method must be EM or VB, got {type(method).__name__}.")

    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    design = compile_design(spec)
    if not design.class_mask.any():
        raise SpecificationError("The attribute hierarchy permits no attribute pattern.")
    problem = build_problem(design, responses, observed)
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


def build_problem(design: Design, responses: np.ndarray, observed: np.ndarray) -> _core.Problem:
    """Bundle the data and the design arrays for the jit kernels."""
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
    out = _em(
        problem,
        jnp.asarray(starting_delta(design)),
        jnp.asarray(latent_start),
        tol=method.tol,
        max_iter=method.max_iter,
        bound=method.probability_bound,
        n_newton=method.m_step_newton_steps,
        latent_kind=design.latent_kind,
        complete=_is_complete(problem),
    )
    delta = np.asarray(out.delta)
    latent_params = np.asarray(out.latent_params)
    log_class_probs = np.asarray(out.log_class_probs)
    item_class_probs = np.asarray(out.item_class_probs)
    delta_se = np.full(delta.shape, np.nan)
    latent_se = np.full(len(design.latent_param_names), np.nan)
    if se is not None:
        delta_se, latent_se = _hessian_standard_errors(
            design, problem, delta, latent_params, method
        )
    if design.latent_kind == "saturated":
        latent = pd.DataFrame({"param": [], "estimate": [], "se": []}).astype(
            {"param": str, "estimate": float, "se": float}
        )
    else:
        latent = pd.DataFrame(
            {"param": design.latent_param_names, "estimate": latent_params, "se": latent_se}
        )
    return FitResult(
        spec=spec,
        item_class_probs=item_class_probs,
        class_probs=np.exp(log_class_probs),
        posterior=np.asarray(out.posterior),
        n_persons=int(problem.X.shape[0]),
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        parameters=parameter_frame(spec, design, {"estimate": delta, "se": delta_se}),
        latent=latent,
        loglik=float(out.loglik),
        _design=design,
        _expected_logs=(np.log(item_class_probs), np.log1p(-item_class_probs), log_class_probs),
    )


def _hessian_standard_errors(
    design: Design,
    problem: _core.Problem,
    delta: np.ndarray,
    latent_params: np.ndarray,
    method: EM,
) -> tuple[np.ndarray, np.ndarray]:
    """Return standard errors of the item and latent parameters from the observed information.

    The information is the Hessian of the negative marginal log-likelihood with respect to the
    free item parameters and the latent parameters (for the saturated distribution: the
    log-odds of the permitted classes against the largest class, which are not reported).
    Parameters at a probability bound carry no information and get unreliable (possibly NaN)
    standard errors.
    """
    free = np.nonzero(design.mask)
    n_free = len(free[0])
    complete = _is_complete(problem)
    saturated = design.latent_kind == "saturated"
    n_classes = len(design.class_mask)
    if saturated:
        reference = int(np.argmax(latent_params))
        others = np.array(
            [c for c in np.flatnonzero(design.class_mask) if c != reference], dtype=int
        )
        floor = np.log(_core.MIN_CLASS_PROBABILITY)
        latent_estimate = np.maximum(latent_params[others], floor) - latent_params[reference]
    else:
        latent_estimate = latent_params
    estimate = jnp.concatenate([jnp.asarray(delta[free]), jnp.asarray(latent_estimate)])

    def negative_loglik(theta: jax.Array) -> jax.Array:
        item_params = jnp.zeros(design.mask.shape).at[free].set(theta[:n_free])
        if saturated:
            log_odds = jnp.zeros(n_classes).at[others].set(theta[n_free:])
            log_class_probs = jax.nn.log_softmax(jnp.where(problem.class_mask, log_odds, -jnp.inf))
        else:
            log_class_probs = _core.latent_log_probs(design.latent_kind, theta[n_free:], problem)
        return -_core.marginal_loglik(
            item_params, log_class_probs, problem, method.probability_bound, complete=complete
        )

    information = np.asarray(jax.hessian(negative_loglik)(estimate))
    variance = np.diag(np.linalg.pinv(information, hermitian=True))
    se_values = np.sqrt(np.where(variance > 0, variance, np.nan))
    delta_se = np.full(design.mask.shape, np.nan)
    delta_se[free] = se_values[:n_free]
    latent_se = np.full(0, np.nan) if saturated else se_values[n_free:]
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
