"""Estimation entry point."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, get_args, overload

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm import _core, _progress, _se, _verbose
from flexpydcm._covariates import (
    INTERCEPT,
    CovariateDesign,
    covariate_design,
    covariate_frame,
    prepare_covariates,
)
from flexpydcm._data import person_index, prepare_groups, prepare_responses, prepare_weights
from flexpydcm._design import Design, compile_design, starting_delta
from flexpydcm._history import History, em_history, history_arrays, join_history, vb_history
from flexpydcm._logit_vb import fit_logit_items, needs_logit_vb
from flexpydcm._longitudinal import (
    LongitudinalFitResult,
    LongitudinalVBFitResult,
    fit_longitudinal,
    fit_longitudinal_vb,
    free_parameter_labels,
)
from flexpydcm._mc_rdina import fit_mc_rdina
from flexpydcm._mixture import order_components
from flexpydcm._multilevel import fit_multilevel
from flexpydcm._parameter_table import apply_table
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm._problem import (
    build_problem,
    check_conjugate,
    is_complete,
    vb_item_priors,
    vb_item_start,
)
from flexpydcm._report import run_reported, stage
from flexpydcm._se import SEMethod
from flexpydcm._starts import StartingValues, constrained_start, multi_start, random_start
from flexpydcm._tables import option_parameter_frame, parameter_frame
from flexpydcm.errors import (
    ConvergenceWarning,
    FlexpydcmWarning,
    IdentificationWarning,
    SpecificationError,
)
from flexpydcm.latent import Saturated
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior
from flexpydcm.result import FitResult, VBFitResult

__all__ = ["fit"]

_em = jax.jit(
    _core.em,
    static_argnames=(
        "n_newton",
        "latent_kind",
        "complete",
        "constrained",
        "monotone",
        "on_iteration",
        "history_size",
        "squarem",
    ),
)
_regression_em = jax.jit(
    _core.regression_em,
    static_argnames=(
        "n_newton",
        "latent_kind",
        "complete",
        "constrained",
        "monotone",
        "on_iteration",
    ),
)
_cavi = jax.jit(_core.cavi, static_argnames=("complete", "on_iteration", "history_size"))


@overload
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = ...,
    covariates: Any = ...,
    cluster: Any = ...,
    weights: Any = ...,
    table: pd.DataFrame | None = ...,
    item_names: Sequence[str] | None = ...,
    method: EM | None = ...,
    se: SEMethod | None = ...,
    progress: bool = ...,
    verbose: bool | int = ...,
) -> FitResult: ...
@overload
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = ...,
    covariates: Any = ...,
    cluster: Any = ...,
    weights: Any = ...,
    table: pd.DataFrame | None = ...,
    item_names: Sequence[str] | None = ...,
    method: VB,
    se: SEMethod | None = ...,
    progress: bool = ...,
    verbose: bool | int = ...,
) -> VBFitResult: ...
@_verbose.reports
def fit(
    spec: Model,
    data: Any,
    *,
    group: Any = None,
    covariates: Any = None,
    cluster: Any = None,
    weights: Any = None,
    table: pd.DataFrame | None = None,
    item_names: Sequence[str] | None = None,
    method: EM | VB | None = None,
    se: SEMethod | None = "hessian",
    progress: bool = False,
    verbose: bool | int = False,
) -> FitResult | VBFitResult:
    r"""Estimate a diagnostic classification model.

    With :class:`EM` (the default) the item parameters and the latent distribution are
    estimated by marginal maximum likelihood. With :class:`VB` their posterior is approximated
    by mean-field variational Bayes (``GDINA``, ``DINA`` and ``DINO`` items or an MC-DINA
    model, with the saturated attribute distribution, or a longitudinal model). The MC-rDINA
    model (:meth:`Model.mc_rdina`) is estimated by :class:`VB` only.

    Parameters
    ----------
    spec : Model
        Model specification.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing (MAR). Columns must be exactly the model's items.
    group : array-like of shape (n_persons,), optional
        Group of every person, for a model with :meth:`Model.with_groups` (required there and
        not allowed otherwise). When ``data`` is a DataFrame, a pandas ``group``, ``cluster`` or
        ``weights`` must have the same index in the same order; arrays and lists are matched
        by position.
    covariates : DataFrame, optional
        Person covariates of a model with :meth:`Model.with_covariates` (required there and
        not allowed otherwise): one row per person, in the order of ``data`` (with the same
        index when ``data`` is a DataFrame), and a numeric column for every covariate of the
        model. Their coefficients are in :attr:`FitResult.latent`.
    cluster : array-like of shape (n_persons,), optional
        Cluster (school, class) of every person, for a multilevel model
        (:meth:`Model.with_clusters`; required there and not allowed otherwise).
    weights : array-like of shape (n_persons,), optional
        Sampling (survey) weights, one finite non-negative number per person in the order of
        ``data``. The estimates maximise the weighted marginal log-likelihood
        :math:`\sum_i w_i \log L_i`. The weights are used as given (not rescaled): ``loglik``,
        AIC and BIC are on the scale of the weights, and BIC uses :math:`\log\sum_i w_i`.
        Persons with weight 0 do not enter the estimation or ``n_persons``; they keep their row
        in ``posterior``. Integer weights are equivalent to repeating rows. Use
        ``se="sandwich"`` with sampling weights. :class:`EM` only, and not for covariates,
        multilevel or longitudinal models. Statistics whose reference distribution assumes
        unweighted data are not available for the result (see the user guide).
    table : DataFrame, optional
        Edited parameter table (:meth:`Model.parameter_table` or
        :meth:`FitResult.parameter_table`): fixed values, equal parameters, item priors and
        starting values. It replaces the fixed and equal parameters of ``spec``, and the
        result's ``spec`` has those of the table. :class:`EM` only, and not together with
        ``EM(init=...)``; priors go in the table or in ``EM(item_prior=...)``, not in both.
    item_names : sequence of str, optional
        Column names when ``data`` is an array (default: the model's item order).
    method : EM or VB, optional
        Estimation method and its settings (default ``EM()``).
    se : {"hessian", "opg", "sandwich"} or None
        Covariance of the item and latent parameters for :class:`EM`, kept as
        :attr:`FitResult.vcov` and giving the standard errors, or ``None`` to skip.
        ``"hessian"`` inverts the observed information, ``"opg"`` the outer product of the
        per-person scores (R GDINA's ``SE.type = 3``) and ``"sandwich"`` combines both,
        robust to misspecification; all by automatic differentiation of the marginal
        log-likelihood. With ``weights``, ``"sandwich"`` is the design-based covariance
        :math:`H^{+}(\sum_i w_i^2 s_i s_i^\top)H^{+}` (Binder, 1983), with :math:`H` the
        information of the weighted log-likelihood and :math:`s_i` the score of person
        :math:`i`; ``"hessian"`` and ``"opg"`` are valid for frequency weights only.
        Ignored for :class:`VB`, which reports posterior standard deviations.
    progress : bool, default False
        If ``True``, show the iteration, the log-likelihood (the evidence lower bound for
        :class:`VB`) and the largest parameter change on ``sys.stderr`` while fitting (one line,
        rewritten in place), then a summary line, and a line while the standard errors are
        computed. With ``n_starts > 1`` the line shows the start that is running. Off a
        terminal only the summary lines are written; setting the environment variable
        ``FLEXPYDCM_PROGRESS`` to ``0`` turns the output off. The estimates are the same either
        way.
    verbose : bool or int, default False
        ``True`` or ``1`` logs one record per stage (the problem size, every run's convergence,
        the starts, the standard errors) and ``2`` one record per iteration and per start, to
        the ``flexpydcm`` logger. Without a handler configured for the logger the records go
        to ``sys.stderr`` for the duration of the call; with one they go there, at any
        level. ``False`` or ``0`` reports nothing. Independent of ``progress``.

    Returns
    -------
    FitResult or VBFitResult
        :class:`FitResult` for :class:`EM`, :class:`VBFitResult` for :class:`VB`; a
        :class:`LongitudinalFitResult` or :class:`LongitudinalVBFitResult` for a longitudinal
        model (:meth:`Model.longitudinal`); a :class:`MultilevelFitResult` for a multilevel
        model (:meth:`Model.with_clusters`); a :class:`UtilityVBFitResult` for an MC-rDINA
        model (:meth:`Model.mc_rdina`); a :class:`LogitVBFitResult` for :class:`VB` with
        normal priors on the logit scale (:class:`LLM` items, or ``logit_prior="normal"``).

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
    IdentificationWarning
        If the EM fit has free parameters whose standard errors cannot be computed (the
        information matrix is not positive definite, because they are not identified or an
        estimate is at the boundary; the rows and columns of parameters that are not identified
        are 0 in ``vcov``), or structural parameters
        of :class:`~flexpydcm.HigherOrder` or :class:`~flexpydcm.LogLinear` beyond
        :math:`\pm 20` on their logit or log scale (diverging towards the boundary).
        ``converged`` only says that the EM stopped. Without standard errors (``se=None``,
        :class:`VB`) parameters that are not identified are not found; check the Q-matrix with
        :func:`~flexpydcm.check_identifiability`.
    FlexpydcmWarning
        If ``weights`` is used with ``se="hessian"`` or ``"opg"``, which are valid variance
        estimates only when the weights are frequencies (repeated rows).

    References
    ----------
    Binder, D. A. (1983). On the variances of asymptotically normal estimators from complex
    surveys. *International Statistical Review*, 51(3), 279-292.
    """
    check_x64()
    _progress.check_progress(progress)
    if se is not None and se not in get_args(SEMethod):
        raise SpecificationError(f"Unknown se={se!r}; use 'hessian', 'opg', 'sandwich' or None.")
    method = EM() if method is None else method
    if not isinstance(method, EM | VB):
        raise SpecificationError(f"method must be EM or VB, got {type(method).__name__}.")
    if table is not None:
        spec, method = apply_table(spec, table, method)

    if isinstance(method, VB) and any(model.monotone for _, model in spec.items):
        raise SpecificationError(
            "VB does not support monotone=True yet; use EM, or experimental.fit_gibbs() for LLM."
        )
    if spec.has_covariates and isinstance(method, VB):
        raise SpecificationError("VB does not support covariates yet; use EM.")
    if spec.has_covariates and method.track:
        raise SpecificationError("EM(track=True) does not support covariates yet.")
    if isinstance(method, EM):
        uses_squarem(spec, method)  # rejects EM(squarem=True) where it is not supported
    if isinstance(method, EM):
        _check_em_options(spec, method, se)
    if weights is not None:
        _check_weighted_model(spec, method)
    if spec.is_longitudinal:
        if group is not None:
            raise SpecificationError("group is given, but the model has no groups.")
        longitudinal: LongitudinalFitResult | LongitudinalVBFitResult
        if isinstance(method, VB):
            longitudinal = fit_longitudinal_vb(
                spec, data, method=method, item_names=item_names, progress=progress
            )
        else:
            longitudinal = fit_longitudinal(
                spec, data, method=method, se=se, item_names=item_names, progress=progress
            )
        if not longitudinal.converged:
            warnings.warn(
                f"{type(method).__name__} did not converge in {method.max_iter} iterations "
                f"(tol={method.tol}).",
                ConvergenceWarning,
                stacklevel=3,
            )
        if isinstance(longitudinal, LongitudinalFitResult):
            _warn_longitudinal_identification(longitudinal)
        return longitudinal  # type: ignore[return-value]
    if spec.is_mc_rdina and not isinstance(method, VB):
        raise SpecificationError("The MC-rDINA model is estimated by VB only; use method=VB().")
    if isinstance(method, VB) and spec.components:
        raise SpecificationError("VB does not support mixture models yet; use EM.")
    if spec.components and method.track:
        raise SpecificationError("EM(track=True) does not support mixture models yet.")
    if spec.cluster_classes:
        if isinstance(method, VB):
            raise SpecificationError("VB does not support multilevel models yet; use EM.")
        if method.track:
            raise SpecificationError("EM(track=True) does not support multilevel models yet.")
        if group is not None:
            raise SpecificationError("group is given, but the model has no groups.")
        multilevel = fit_multilevel(
            spec,
            data,
            cluster=cluster,
            method=method,
            se=se,
            item_names=item_names,
            progress=progress,
        )
        if not multilevel.converged:
            warnings.warn(
                f"EM did not converge in {method.max_iter} iterations (tol={method.tol}).",
                ConvergenceWarning,
                stacklevel=3,
            )
        if multilevel.vcov is not None:
            n_missing = int((~(np.diag(multilevel.vcov) > 0)).sum())
            if n_missing:
                warnings.warn(
                    f"The standard errors of {n_missing} of {multilevel.n_params} free parameters "
                    "cannot be computed: the information matrix is not positive definite there. "
                    "They may not be identified (see check_identifiability()), or an estimate is "
                    "at the boundary (a probability at the bound, a proportion near 0).",
                    IdentificationWarning,
                    stacklevel=3,
                )
        return multilevel  # type: ignore[return-value]
    if cluster is not None:
        raise SpecificationError(
            "cluster is given, but the model is not multilevel; use with_clusters()."
        )
    if spec.is_mc_rdina:
        assert isinstance(method, VB)
        if method.track:
            raise SpecificationError("VB(track=True) does not support the MC-rDINA model yet.")
        if group is not None:
            raise SpecificationError("group is given, but the model has no groups.")
        if covariates is not None:
            raise SpecificationError("covariates is given, but the model has no covariates.")
        utility = fit_mc_rdina(spec, data, method=method, item_names=item_names, progress=progress)
        if not utility.converged:
            warnings.warn(
                f"VB did not converge in {method.max_iter} iterations (tol={method.tol}).",
                ConvergenceWarning,
                stacklevel=3,
            )
        return utility  # type: ignore[return-value]
    if isinstance(method, VB) and spec.groups is not None and spec.is_mc:
        raise SpecificationError("VB does not support multiple-group MC-DINA models yet; use EM.")
    if isinstance(method, VB) and spec.constrained_items:
        raise SpecificationError("VB does not support fixed or equal item parameters; use EM.")
    if isinstance(method, VB) and spec.is_sequential and not spec.is_mc:
        raise SpecificationError(f"VB does not support {spec.polytomous_kind} yet; use EM.")
    if isinstance(method, VB) and spec.has_polytomous_attributes:
        raise SpecificationError("VB does not support polytomous attributes yet; use EM.")
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    group_index = prepare_groups(spec, group, responses.shape[0], index=person_index(data))
    person_weight = (
        None
        if weights is None
        else prepare_weights(weights, group_index, spec.group_names, index=person_index(data))
    )
    # Persons with weight 0 do not enter the estimation.
    used = slice(None) if person_weight is None else person_weight > 0
    covariate_matrix = prepare_covariates(
        spec,
        covariates,
        responses.shape[0],
        index=person_index(data),
    )
    design = compile_design(spec)
    if not design.class_mask.any():
        raise SpecificationError("The attribute hierarchy permits no attribute pattern.")
    covariate = covariate_design(spec, design) if spec.has_covariates else None
    problem = build_problem(
        design,
        responses[used],
        observed[used],
        group_index[used],
        person_weight=None if person_weight is None else person_weight[used],
        regression=None if covariate is None else covariate.regression(covariate_matrix),
    )
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"fit: {problem.X.shape[0]} persons"
            + ("" if person_weight is None else f" (sum of weights {person_weight.sum():.6g})")
            + f", {len(spec.items)} items, "
            f"{len(spec.attribute_names)} attributes, {int(design.class_mask.sum())} classes, "
            f"{type(method).__name__}" + (f", se={se}" if isinstance(method, EM) else "")
        )
    result = (
        _fit_em(spec, design, problem, method, se, progress=progress, covariate=covariate)
        if isinstance(method, EM)
        else _fit_vb(spec, design, problem, method, progress=progress)
    )
    if isinstance(result, FitResult) and person_weight is not None:
        result = replace(result, _weights=person_weight)
        if not (person_weight > 0).all():  # one row per person of the data
            posterior = result._posterior(
                responses, observed, uniform_prior=False, group_index=group_index
            )
            result = replace(result, posterior=posterior)
        if se in ("hessian", "opg"):
            warnings.warn(
                f"se={se!r} with weights= inverts the information of the weighted log-likelihood. "
                "That is a valid variance estimate only when the weights are frequencies "
                "(repeated rows); with sampling weights use se='sandwich' (design-based).",
                FlexpydcmWarning,
                stacklevel=3,
            )
    if not result.converged:
        warnings.warn(
            f"{type(method).__name__} did not converge in {method.max_iter} iterations "
            f"(tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    if isinstance(result, FitResult):
        _warn_identification(result, covariate_matrix.std(axis=0) if spec.has_covariates else None)
        _warn_common_ability(result)
    return result


def _check_weighted_model(spec: Model, method: EM | VB) -> None:
    """Reject ``weights=`` for the estimators that do not take sampling weights (yet)."""
    unsupported = [
        (isinstance(method, VB), "VB"),
        (spec.is_longitudinal, "longitudinal models"),
        (bool(spec.cluster_classes), "multilevel models"),
        (spec.has_covariates, "covariates"),
    ]
    for unsupported_now, what in unsupported:
        if unsupported_now:
            raise SpecificationError(f"fit(..., weights=...) does not support {what} yet.")


def uses_squarem(spec: Model, method: EM) -> bool:
    """Whether EM is accelerated by SQUAREM: by default for every model that supports it.

    Raises
    ------
    SpecificationError
        If ``EM(squarem=True)`` asks for it and the model does not support it (yet).
    """
    if method.squarem is False:
        return False
    unsupported = [
        (any(model.monotone for _, model in spec.items), "monotone items"),
        (bool(spec.components), "mixture models"),
        (bool(spec.cluster_classes), "multilevel models"),
        (spec.is_longitudinal, "longitudinal models"),
        (spec.has_covariates, "covariates"),
    ]
    for unsupported_now, what in unsupported:
        if unsupported_now and method.squarem:
            raise SpecificationError(f"EM(squarem=True) does not support {what} yet; use EM().")
    return not any(unsupported_now for unsupported_now, _ in unsupported)


DIVERGENCE_LIMIT = 20.0
"""Absolute value of a structural parameter (logit or log scale) taken as diverging."""


def _parameter_labels(table: pd.DataFrame, limit: int = 5) -> str:
    """Name the first ``limit`` rows of a free-parameter table, e.g. ``item3: A1``."""
    labels = [
        f"{row.item}: {row.param}" if row.block == "item" else str(row.param)
        for row in table.head(limit).itertuples()
    ]
    if "group" in table.columns:
        labels = [
            f"{label} ({group})" if isinstance(group, str) else label
            for label, group in zip(labels, table["group"].head(limit), strict=True)
        ]
    more = len(table) - limit
    return ", ".join(labels) + (f" and {more} more" if more > 0 else "")


MIN_ABILITY_SD = 0.01
"""Standard deviation of the ability of a group taken as 0."""


def _warn_common_ability(result: FitResult) -> None:
    """Warn when the data do not determine the mean and the SD of the ability of the groups.

    They are identified by the slopes: with all slopes 0 the attributes do not depend on the
    ability. A Wald test that does not reject this at the 5% level gives the warning, and so does
    a standard deviation at 0, the boundary, where its standard error is not valid.
    """
    design = result._design
    if design.shared_latent is None:
        return
    ability = result.ability
    at_zero = ability["group"][ability["sd"] < MIN_ABILITY_SD]
    if len(at_zero):
        warnings.warn(
            f"The standard deviation of the ability is estimated at 0 in {', '.join(at_zero)}: "
            "the attributes of these persons are almost independent, and the standard errors of "
            "FitResult.ability are not valid.",
            IdentificationWarning,
            stacklevel=4,
        )
    n_steps = design.latent_design.shape[1]
    n_slopes = len(result.latent) - n_steps
    if result.vcov is None or n_slopes == 0:
        return
    slopes = result.latent["estimate"].to_numpy()[n_steps:]
    start = result._parameterization.n_item_params + n_steps
    vcov = result.vcov[start : start + n_slopes, start : start + n_slopes]
    if not (np.linalg.eigvalsh(vcov) > 0).all():
        return  # reported as parameters without standard errors
    p = float(stats.chi2.sf(slopes @ np.linalg.solve(vcov, slopes), n_slopes))
    if p > 0.05:
        warnings.warn(
            f"The slopes of the attributes are not distinguishable from 0 (Wald test, p={p:.2f}): "
            "the data hardly determine the means and standard deviations in FitResult.ability.",
            IdentificationWarning,
            stacklevel=4,
        )


def _warn_identification(result: FitResult, covariate_scales: np.ndarray | None = None) -> None:
    """Warn about parameters without standard errors and diverging structural parameters."""
    free = result.free_parameters
    if result.vcov is not None:
        unidentified = free[~(np.diag(result.vcov) > 0)]
        if len(unidentified):
            warnings.warn(
                f"The standard errors of {len(unidentified)} of {len(free)} free parameters "
                "cannot be computed: the information matrix is not positive definite there "
                f"({_parameter_labels(unidentified)}). They may not be identified (see "
                "check_identifiability()), or an estimate is at the boundary (a probability at "
                "the bound, a class proportion near 0); see FitResult.parameters, latent and "
                "classes.",
                IdentificationWarning,
                stacklevel=4,
            )
    kind = result._design.latent_kind
    if kind != "saturated":
        latent = free[free["block"] == "latent"]
        scale = np.ones(len(latent))
        covariate = result._covariates
        if covariate is not None and covariate_scales is not None:
            # A coefficient of a covariate moves the logit (or the ability) by its estimate
            # times the covariate: compare its effect over one standard deviation.
            _, covariates = covariate.labels
            names = (INTERCEPT, *covariate.covariate_names)
            scale = np.array(
                [
                    1.0 if name in (None, INTERCEPT) else covariate_scales[names.index(name)]
                    for name in covariates
                ]
            )
        diverging = latent[(latent["estimate"].abs() * scale) > DIVERGENCE_LIMIT]
        scaled = "; covariate coefficients times the covariate's SD" if covariate else ""
        if len(diverging):
            warnings.warn(
                f"{len(diverging)} structural parameters are beyond ±{DIVERGENCE_LIMIT:g} "
                f"({_parameter_labels(diverging)}{scaled}): they diverge, and the model may not "
                "be identified by these data. Simplify the structural model.",
                IdentificationWarning,
                stacklevel=4,
            )


def _check_em_options(spec: Model, method: EM, se: SEMethod | None) -> None:
    """Reject ``EM(item_prior=..., init=..., fixed_mastery=...)`` where they do not apply."""
    options = [
        (method.item_prior is not None, "item_prior"),
        (method.class_prior is not None, "class_prior"),
        (method.init is not None, "init"),
        (method.fixed_mastery is not None, "fixed_mastery"),
    ]
    for given, name in options:
        if not given:
            continue
        for unsupported, what in (
            (spec.is_longitudinal, "longitudinal models"),
            (bool(spec.cluster_classes), "multilevel models"),
            (spec.has_covariates, "covariates"),
        ):
            if unsupported:
                raise SpecificationError(f"EM({name}=...) does not support {what} yet.")
    if method.item_prior is not None and spec.is_mc:
        raise SpecificationError("EM(item_prior=...) does not support MC-DINA models yet.")
    latents = [spec.latent] + [latent for _, latent in spec.groups or ()]
    if method.class_prior is not None and (
        spec.components or not all(isinstance(latent, Saturated) for latent in latents)
    ):
        raise SpecificationError(
            "EM(class_prior=...) needs the saturated distribution (in every group)."
        )
    if method.fixed_mastery is not None:
        (attribute,) = method.fixed_mastery
        if attribute not in spec.attribute_names:
            raise SpecificationError(
                f"fixed_mastery names {attribute!r}, which is not an attribute "
                f"({list(spec.attribute_names)})."
            )
        if (
            spec.groups is not None
            or spec.components
            or spec.has_polytomous_attributes
            or not isinstance(spec.latent, Saturated)
        ):
            raise SpecificationError(
                "EM(fixed_mastery=...) needs a single group with the saturated distribution and "
                "binary attributes."
            )
        if se is not None:
            raise SpecificationError(
                "EM(fixed_mastery=...) gives no standard errors yet; pass se=None."
            )


def _item_pseudo_counts(spec: Model, design: Design, method: EM) -> jax.Array | None:
    """Return the Beta prior pseudo-counts (a - 1, b - 1) of every design row, or ``None``."""
    prior = method.item_prior
    if prior is None:
        return None
    names = [row[0] for row in design.item_rows]
    if isinstance(prior, BetaPrior):
        priors: dict[str, BetaPrior] = dict.fromkeys(names, prior)
    else:
        unknown = sorted(set(prior) - set(names))
        if unknown:
            raise SpecificationError(f"item_prior names unknown items: {unknown}.")
        priors = dict(prior)
    counts = np.zeros((len(names), 2))
    for j, name in enumerate(names):
        if name not in priors:
            continue
        if not design.closed_form[j] or design.constrained[j]:
            raise SpecificationError(
                f"EM(item_prior=...) needs items with a closed-form M-step (G-DINA, DINA, DINO) "
                f"without fixed or equal parameters; {name!r} is not one."
            )
        counts[j] = priors[name].a - 1, priors[name].b - 1
    return jnp.asarray(counts)


def _mastery_constraint(
    spec: Model, design: Design, method: EM
) -> tuple[jax.Array, jax.Array] | None:
    """Return ``(in_set, p)`` of ``EM(fixed_mastery=...)`` (see :func:`_core.fix_mastery`)."""
    if method.fixed_mastery is None:
        return None
    ((attribute, value),) = method.fixed_mastery.items()
    k = spec.attribute_names.index(attribute)
    in_set = np.asarray(design.patterns)[:, k] == 1
    permitted = np.asarray(design.class_mask)
    if not (in_set & permitted).any() or not (~in_set & permitted).any():
        raise SpecificationError(
            f"fixed_mastery: the attribute hierarchy leaves {attribute!r} always or never "
            "mastered, so its mastery proportion cannot be fixed."
        )
    return jnp.asarray(in_set, dtype=float), jnp.asarray(float(value))


def _initial_values(design: Design, init: Any, bound: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the item and latent parameters of ``EM(init=...)`` for this design."""
    if isinstance(init, StartingValues):
        delta, latent = init.delta, init.latent
        if design.has_constraints:
            delta = constrained_start(design, delta, bound)
        return delta, latent
    if not isinstance(init, FitResult):
        raise SpecificationError(
            f"EM(init=...) needs a FitResult of an EM fit, got {type(init).__name__}."
        )
    other = init._design
    same = (
        other.item_rows == design.item_rows
        and other.param_names == design.param_names
        and other.latent_kind == design.latent_kind
        and np.array_equal(other.patterns, design.patterns)
        and np.array_equal(other.class_mask, design.class_mask)
        and other.group_names == design.group_names
        and np.array_equal(other.latent_entry, design.latent_entry)
        and other.component_names == design.component_names
        and init._covariates is None
    )
    if not same:
        raise SpecificationError(
            "EM(init=...) needs the fit of a model with the same items, parameters, attributes, "
            "groups and structural model."
        )
    delta = np.asarray(init._delta, dtype=float)
    latent = np.asarray(init._latent_params, dtype=float).reshape(design.n_groups, -1)
    if design.has_constraints:
        # Fixed and equal parameters of this model, the rest from the earlier fit.
        delta = constrained_start(design, delta, bound)
    return delta, latent


def _labels(labels: list[str], limit: int = 5) -> str:
    """Join the first ``limit`` labels, e.g. ``a, b and 3 more``."""
    more = len(labels) - limit
    return ", ".join(labels[:limit]) + (f" and {more} more" if more > 0 else "")


def _warn_longitudinal_identification(result: LongitudinalFitResult) -> None:
    """Warn about parameters of a longitudinal fit without SEs and diverging log-odds.

    The checks of :func:`_warn_identification` for the hidden Markov model: the log-odds of the
    initial classes and of the transitions (or the logits of learning and forgetting) beyond
    :data:`DIVERGENCE_LIMIT` put a probability at 0, where the likelihood has no maximum and the
    standard errors can look small rather than missing (#93).
    """
    labels, structural = free_parameter_labels(result)
    if result.vcov is not None:
        variance = np.diag(result.vcov)
        unidentified = [label for label, v in zip(labels, variance, strict=True) if not v > 0]
        if unidentified:
            warnings.warn(
                f"The standard errors of {len(unidentified)} of {len(labels)} free parameters "
                "cannot be computed: the information matrix is not positive definite there "
                f"({_labels(unidentified)}). They may not be identified, or an estimate is at "
                "the boundary (a probability at the bound or near 0); see "
                "LongitudinalFitResult.parameters, initial_probs and transition_probs.",
                IdentificationWarning,
                stacklevel=4,
            )
    structural_labels = labels[len(labels) - len(structural) :]
    diverging = [
        label
        for label, value in zip(structural_labels, structural, strict=True)
        if abs(value) > DIVERGENCE_LIMIT
    ]
    if diverging:
        warnings.warn(
            f"{len(diverging)} initial or transition log-odds are beyond ±{DIVERGENCE_LIMIT:g} "
            f"({_labels(diverging)}): these probabilities are at 0, where the likelihood has "
            "no maximum, and their standard errors are not valid. The data may not identify "
            "them; restrict the transitions (Model.longitudinal(transitions=..., "
            "no_forgetting=..., homogeneous=True)) or check with more persons or starts.",
            IdentificationWarning,
            stacklevel=4,
        )


def _fit_em(
    spec: Model,
    design: Design,
    problem: _core.Problem,
    method: EM,
    se: SEMethod | None,
    *,
    progress: bool = False,
    covariate: CovariateDesign | None = None,
) -> FitResult:
    if design.latent_kind == "saturated" and not design.component_names:
        with np.errstate(divide="ignore"):
            latent_start = np.log(design.class_mask / design.class_mask.sum())
    else:
        latent_start = design.latent_start
    latent0 = np.tile(latent_start, (design.n_groups, 1))
    if method.init is None:
        delta0 = starting_delta(design)
        if design.has_constraints:
            delta0 = constrained_start(design, delta0, method.probability_bound)
    else:
        # The default start is not used, so it need not satisfy the constraints.
        delta0, latent0 = _initial_values(design, method.init, method.probability_bound)
    squarem = uses_squarem(spec, method)
    pseudo_counts = _item_pseudo_counts(spec, design, method)
    class_pseudo = (
        None if method.class_prior is None else jnp.asarray(method.class_prior.concentration - 1.0)
    )
    mastery = _mastery_constraint(spec, design, method)
    if mastery is not None:
        latent0 = np.asarray(_core.fix_mastery(jnp.asarray(latent0), *mastery))

    def run(
        delta: Any, latent_params: Any, max_iter: int, on_iteration: Any = None
    ) -> _core.EMOutput:
        settings: dict[str, Any] = {
            "tol": method.tol,
            "max_iter": max_iter,
            "bound": method.probability_bound,
            "n_newton": method.m_step_newton_steps,
            "complete": is_complete(problem),
            "constrained": design.has_constraints,
            "monotone": bool(design.monotone.any()),
            "on_iteration": on_iteration,
        }
        out: _core.EMOutput
        if covariate is None:
            settings["item_pseudo_counts"] = pseudo_counts
            settings["class_pseudo_count"] = class_pseudo
            settings["mastery"] = mastery
        if covariate is not None:
            out = _regression_em(
                problem,
                jnp.asarray(delta),
                jnp.asarray(latent_params),
                latent_kind=covariate.kind,
                **settings,
            )
        else:
            out = _em(
                problem,
                jnp.asarray(delta),
                jnp.asarray(latent_params),
                latent_kind=design.latent_kind,
                history_size=max_iter + 1 if method.track else 0,
                squarem=squarem,
                **settings,
            )
        return out

    group_latent0 = latent0

    def draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        delta, latent = random_start(design, rng, delta0, group_latent0, method.probability_bound)
        if mastery is not None:
            latent = np.asarray(_core.fix_mastery(jnp.asarray(latent), *mastery))
        return (delta, latent) if covariate is None else (delta, covariate.start(latent[0]))

    if covariate is not None:
        latent0 = covariate.start(latent0[0])

    starts = None
    if method.n_starts == 1:
        out = run_reported(
            "EM",
            lambda on_iteration: run(delta0, latent0, method.max_iter, on_iteration),
            objective="log-lik",
            value_of=lambda out: out.loglik,
            max_iter=method.max_iter,
            tol=method.tol,
            progress=progress,
        )
        screen = out
    else:
        out, starts, screen = multi_start(
            method,
            lambda start, max_iter: run(start[0], start[1], max_iter),
            (delta0, latent0),
            draw,
            lambda screen: (screen.delta, screen.latent_params),
            # With priors the starts are compared by the log posterior that EM maximises.
            objective=lambda out: out.loglik if out.log_posterior is None else out.log_posterior,
            progress=progress,
        )
    if design.component_names:
        ordered = run(
            *order_components(
                design,
                np.asarray(out.delta),
                np.asarray(out.latent_params),
                np.asarray(out.log_class_probs)[0],
            ),
            0,
        )
        out = ordered._replace(n_iter=out.n_iter, converged=out.converged)
    history = None
    if method.track:
        arrays = history_arrays(screen, squarem=squarem)
        if screen is not out:
            arrays = join_history(arrays, history_arrays(out, squarem=squarem))
        history = em_history(design, problem, arrays, method.probability_bound, mc=spec.is_mc)
    delta = np.asarray(out.delta)
    latent_params = _orient_ability(design, np.asarray(out.latent_params))  # (n_groups, n_latent)
    log_class_probs = np.asarray(out.log_class_probs)  # (n_groups, L)
    item_class_probs = np.asarray(out.item_class_probs)
    log_p, log_1mp = _core.log_item_probs(jnp.asarray(item_class_probs), problem)
    parameterization = (
        FreeParameterization.from_estimates(design, latent_params)
        if covariate is None
        else FreeParameterization.with_covariates(design, covariate)
    )
    theta = parameterization.pack(delta, latent_params)
    if se is None:
        vcov = None
    else:
        with stage(f"Standard errors ({se})", progress=progress):
            vcov = covariance(
                parameterization,
                problem,
                theta,
                se,
                pseudo_counts=pseudo_counts,
                class_pseudo_count=class_pseudo,
            )
    delta_se, latent_se = _standard_errors(parameterization, vcov)
    if covariate is not None:
        latent = covariate_frame(covariate, latent_params, latent_se[0])
        # The class proportions of the sample: the mean of the persons' proportions.
        with np.errstate(divide="ignore"):
            log_class_probs = np.log(np.exp(log_class_probs).mean(axis=0))
    else:
        latent = _latent_frame(
            design, *_reported_latent(design, latent_params, latent_se, vcov, parameterization)
        )
        if not design.group_names:
            latent_params, log_class_probs = latent_params[0], log_class_probs[0]
    return FitResult(
        spec=spec,
        item_class_probs=item_class_probs,
        class_probs=np.exp(log_class_probs),
        posterior=np.asarray(out.posterior),
        n_persons=int(problem.X.shape[0]),
        n_iter=int(out.n_iter) if starts is None else int(starts["n_iter"].sum()),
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
        starts=starts,
        history=history,
        _design=design,
        _parameterization=parameterization,
        _delta=delta,
        _latent_params=latent_params,
        _covariates=covariate,
        _method=method,
        _refit=fit,
        _expected_logs=(np.asarray(log_p), np.asarray(log_1mp), log_class_probs),
        _n_fixed_latent=0 if mastery is None else 1,
    )


def _orient_ability(design: Design, latent_params: np.ndarray) -> np.ndarray:
    """Make the slopes of a common ability positive on the whole, so that a high mean is high.

    Changing the signs of the slopes and of the means of the ability gives the same model.
    """
    n_steps = design.latent_design.shape[1]
    if design.shared_latent is None or latent_params[0, n_steps:-2].sum() >= 0:
        return latent_params
    mirrored = latent_params.copy()
    mirrored[:, n_steps:-1] *= -1
    return mirrored


def covariance(
    parameterization: FreeParameterization,
    problem: _core.Problem,
    theta: np.ndarray,
    kind: SEMethod,
    *,
    pseudo_counts: jax.Array | None = None,
    class_pseudo_count: jax.Array | None = None,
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

    With Beta item priors or a Dirichlet class prior (``pseudo_counts``,
    ``class_pseudo_count``; see :class:`EM`) :math:`H` is the negative Hessian of the log
    posterior :math:`\ell(\theta) + \log p(\theta)` at the mode; the scores stay those of the
    likelihood.

    With sampling weights (``problem.person_weight``) :math:`\ell` is the weighted
    log-likelihood, and the outer product has the weights :math:`w_i^2` for ``"sandwich"``, the
    design-based covariance of Binder (1983), and :math:`w_i` for ``"opg"`` (see
    :mod:`flexpydcm._se`).
    """
    complete = is_complete(problem)

    def objective(values: jax.Array) -> jax.Array:
        loglik = parameterization.log_likelihood(values, problem, 0.0, complete=complete)
        delta, log_class_probs = parameterization.unpack(values, problem)
        if pseudo_counts is not None:
            loglik = loglik + _core.item_log_prior(delta, problem, pseudo_counts)
        if class_pseudo_count is not None:
            loglik = loglik + _core.class_log_prior(log_class_probs, problem, class_pseudo_count)
        return loglik

    return _se.covariance(
        objective,
        lambda values: parameterization.person_log_likelihoods(
            values, problem, 0.0, complete=complete
        ),
        theta,
        kind,
        n_values=_largest_array(problem),
        weights=None if problem.person_weight is None else np.asarray(problem.person_weight),
    )


def _scores(
    parameterization: FreeParameterization,
    problem: _core.Problem,
    theta: jax.Array,
    bound: float,
    complete: bool,
) -> np.ndarray:
    """Per-person scores, shape (n_persons, n_free_params), by forward-mode derivatives."""
    return _se.person_scores(
        lambda values: parameterization.person_log_likelihoods(
            values, problem, bound, complete=complete
        ),
        theta,
        n_values=_largest_array(problem),
    )


def _largest_array(problem: _core.Problem) -> int:
    """Size of the largest intermediate array of the likelihood (see :func:`_se.batch_size`).

    Persons x classes, times the quadrature points when the higher-order ability is regressed
    on covariates (every person has its own grid).
    """
    n_values = int(problem.X.shape[0] * problem.M.shape[1])
    if problem.regression is not None and problem.regression.effects.shape[1] == 0:
        n_values *= int(problem.nodes.shape[0])
    return n_values


def _reported_latent(
    design: Design,
    latent_params: np.ndarray,
    latent_se: np.ndarray,
    vcov: np.ndarray | None,
    parameterization: FreeParameterization,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reported latent estimates and standard errors, one row per group.

    The tetrachoric models report thresholds and correlations or loadings
    (:func:`flexpydcm._core.latent_report`), with standard errors by the delta method; other
    kinds report their parameters as they are.
    """
    kind = design.latent_kind
    if not kind.startswith("tetrachoric"):
        return latent_params, latent_se
    K = design.patterns.shape[1]
    n_latent = latent_params.shape[1]
    offset = parameterization.n_item_params

    def report(params: Any) -> Any:
        return _core.latent_report(kind, params, K)

    estimates = np.stack([np.asarray(report(jnp.asarray(row))) for row in latent_params])
    se = np.full(estimates.shape, np.nan)
    if vcov is not None:
        for g, row in enumerate(latent_params):
            block = vcov[
                offset + g * n_latent : offset + (g + 1) * n_latent,
                offset + g * n_latent : offset + (g + 1) * n_latent,
            ]
            if np.isfinite(latent_se[g]).all():
                jacobian = np.asarray(jax.jacfwd(report)(jnp.asarray(row)))
                variance = np.diag(jacobian @ block @ jacobian.T)
                se[g] = np.sqrt(np.where(variance > 0, variance, np.nan))
    return estimates, se


def _latent_frame(design: Design, latent_params: np.ndarray, latent_se: np.ndarray) -> pd.DataFrame:
    """Table of the latent parameters (one row per group and parameter; empty if saturated).

    A Bayesian network reports its conditional probabilities rather than their logits.
    """
    columns: dict[str, Any] = {}
    if design.group_names:
        columns["group"] = pd.Series(dtype=str)
    if design.latent_kind == "saturated":
        return pd.DataFrame(
            {**columns, "param": pd.Series(dtype=str), "estimate": [], "se": []}
        ).astype({"estimate": float, "se": float})
    if design.shared_latent is not None:
        # The mean and standard deviation of the groups are in FitResult.ability.
        shared = [name for group, name in design.free_latent_labels if group is None]
        return pd.DataFrame(
            {
                "param": shared,
                "estimate": latent_params[0, : len(shared)],
                "se": latent_se[0, : len(shared)],
            }
        )
    if design.latent_kind == "bayes_net":
        # Report the conditional probabilities; the delta method scales the logit SEs.
        latent_params = 1 / (1 + np.exp(-latent_params))
        latent_se = latent_params * (1 - latent_params) * latent_se
    n_params = len(design.latent_report_names)
    if design.group_names:
        columns["group"] = np.repeat(design.group_names, n_params)
    return pd.DataFrame(
        {
            **columns,
            "param": list(design.latent_report_names) * design.n_groups,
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
    if parameterization.saturated:
        latent_se = np.full((design.n_groups, 0), np.nan)
    elif parameterization.covariates is not None:
        latent_se = se_values[n_items:][None, :]
    else:
        entry = design.latent_entry
        latent_se = np.where(entry < 0, np.nan, se_values[n_items:][entry])
    return delta_se, latent_se


def with_covariance(result: FitResult, vcov: np.ndarray) -> FitResult:
    """Return the result with another covariance of the free parameters and its standard errors.

    For binary and sequential items without covariates.
    """
    design, parameterization = result._design, result._parameterization
    delta_se, latent_se = _standard_errors(parameterization, vcov)
    latent_params = np.atleast_2d(result._latent_params)
    reported = _reported_latent(design, latent_params, latent_se, vcov, parameterization)
    return replace(
        result,
        parameters=parameter_frame(design, {"estimate": result._delta, "se": delta_se}),
        latent=_latent_frame(design, *reported),
        vcov=vcov,
    )


def _fit_vb(
    spec: Model, design: Design, problem: _core.Problem, method: VB, *, progress: bool = False
) -> VBFitResult:
    if needs_logit_vb(design, method):
        return fit_logit_items(spec, design, problem, method, progress=progress)  # type: ignore[return-value]
    check_conjugate(spec.items, design, "GDINA, DINA, DINO and LLM items and MC-DINA models")
    if not isinstance(spec.latent, Saturated):
        raise SpecificationError(
            f"VB supports the Saturated latent distribution only, got {type(spec.latent).__name__}."
        )
    n_persons = int(problem.X.shape[0])
    class_mask = design.class_mask
    # One row per group (one row for a single population).
    group_sizes = np.bincount(np.asarray(problem.group), minlength=design.n_groups)
    prior_dirichlet = np.tile(
        np.where(class_mask, float(method.class_prior.concentration), 0.0), (design.n_groups, 1)
    )
    uniform = class_mask / class_mask.sum()
    prior_a, prior_b = vb_item_priors(design, method)
    beta_a0, beta_b0 = vb_item_start(design, problem)
    out = run_reported(
        "VB",
        lambda on_iteration: _cavi(
            problem,
            jnp.asarray(beta_a0),
            jnp.asarray(beta_b0),
            jnp.asarray(prior_dirichlet + group_sizes[:, None] * uniform),
            prior_a=jnp.asarray(prior_a),
            prior_b=jnp.asarray(prior_b),
            prior_dirichlet=jnp.asarray(prior_dirichlet),
            tol=method.tol,
            max_iter=method.max_iter,
            complete=is_complete(problem),
            on_iteration=on_iteration,
            history_size=method.max_iter + 1 if method.track else 0,
        ),
        objective="ELBO",
        value_of=lambda out: out.elbo,
        max_iter=method.max_iter,
        tol=method.tol,
        progress=progress,
    )
    history: History | None = vb_history(design, history_arrays(out)) if method.track else None
    beta_a, beta_b = np.asarray(out.beta_a), np.asarray(out.beta_b)
    dirichlet = np.asarray(out.dirichlet)
    if not design.group_names:
        dirichlet = dirichlet[0]
    expected_logs = _core.expected_logs(
        out.beta_a, out.beta_b, jnp.asarray(dirichlet), problem.H, problem.class_mask
    )
    return VBFitResult(
        spec=spec,
        item_class_probs=np.einsum("jg,jlg->jl", beta_a / (beta_a + beta_b), design.H),
        class_probs=dirichlet / dirichlet.sum(axis=-1, keepdims=True),
        posterior=np.asarray(out.posterior),
        n_persons=n_persons,
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        elbo=float(out.elbo),
        beta_a=beta_a,
        beta_b=beta_b,
        dirichlet=dirichlet,
        history=history,
        _design=design,
        _expected_logs=(
            np.asarray(expected_logs[0]),
            np.asarray(expected_logs[1]),
            np.asarray(expected_logs[2]),
        ),
    )
