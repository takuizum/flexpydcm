r"""Multilevel DCMs: persons nested in clusters with latent cluster classes.

Every cluster :math:`s` belongs to a cluster class :math:`w` with probability :math:`\omega_w`
and the attribute patterns of its persons follow :math:`\pi_{c \mid w}` (Vermunt, 2003; see
:meth:`flexpydcm.Model.with_clusters`). The kernels are
:func:`flexpydcm._core.em_multilevel` and :func:`flexpydcm._core.multilevel_e_step`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core, _se
from flexpydcm._data import check_person_index, person_index, prepare_responses
from flexpydcm._design import Design, compile_design, pattern_labels, starting_delta
from flexpydcm._json import JSONResult
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem, is_complete
from flexpydcm._report import run_reported, stage
from flexpydcm._se import SEMethod
from flexpydcm._starts import multi_start, random_start
from flexpydcm._tables import parameter_frame
from flexpydcm._unsupported import MULTILEVEL, ExplainsUnsupported
from flexpydcm.errors import SpecificationError
from flexpydcm.method import EM
from flexpydcm.model import Model

__all__ = ["MultilevelFitResult"]

CLUSTER_START_TILT = 1.0
"""Spread of the default starts of the cluster classes: the log proportions of class
:math:`w` tilt by :math:`t_w` times the number of mastered attributes, :math:`t_w` evenly
from :math:`-1` to :math:`1`. Equal starts are a fixed point of EM that never separates."""


def prepare_clusters(
    cluster: Any, n_persons: int, *, index: pd.Index | None = None
) -> tuple[np.ndarray, pd.Index]:
    """Return the cluster index of every person and the cluster labels (in order of appearance).

    Raises
    ------
    SpecificationError
        If ``cluster`` is missing, has the wrong length or missing labels, or is a pandas object
        with other row labels than the responses (``index``).
    """
    if cluster is None:
        raise SpecificationError(
            "The model is multilevel (with_clusters); give every person's cluster with cluster=."
        )
    labels = pd.Series(np.asarray(cluster, dtype=object).ravel())
    if len(labels) != n_persons:
        raise SpecificationError(
            f"cluster has {len(labels)} entries, but the data have {n_persons} persons."
        )
    check_person_index(cluster, index, "cluster")
    if labels.isna().any():
        raise SpecificationError("cluster must not contain missing labels.")
    codes, names = pd.factorize(labels, sort=False)
    return codes.astype(int), pd.Index(names)


class _Parameterization:
    r"""Free parameters: item and within-class latent parameters, then :math:`\log\omega`.

    The first part is that of a multiple-group model whose groups are the cluster classes
    (:class:`~flexpydcm._params.FreeParameterization`); the last ``W - 1`` entries are
    :math:`\log(\omega_w / \omega_1)`, :math:`w = 2, \dots, W`.
    """

    def __init__(self, design: Design, latent_params: np.ndarray) -> None:
        self.inner = FreeParameterization.from_estimates(design, latent_params)
        self.n_classes = design.n_groups

    @property
    def n_params(self) -> int:
        return self.inner.n_params + self.n_classes - 1

    def pack(
        self, delta: np.ndarray, latent_params: np.ndarray, log_omega: np.ndarray
    ) -> np.ndarray:
        return np.concatenate([self.inner.pack(delta, latent_params), log_omega[1:] - log_omega[0]])

    def unpack(self, theta: jax.Array, problem: _core.Problem) -> tuple[jax.Array, ...]:
        n_inner = self.inner.n_params
        delta, log_class_probs = self.inner.unpack(theta[:n_inner], problem)
        log_omega = jax.nn.log_softmax(jnp.concatenate([jnp.zeros(1), theta[n_inner:]]))
        return delta, log_class_probs, log_omega


def _cluster_logliks(
    parameterization: _Parameterization,
    theta: jax.Array,
    problem: _core.Problem,
    cluster: jax.Array,
    n_clusters: int,
    bound: float,
    complete: bool,
) -> jax.Array:
    """Log-likelihood of every cluster, shape (n_clusters,), as a function of ``theta``."""
    delta, log_class_probs, log_omega = parameterization.unpack(theta, problem)
    P = _core.item_probabilities(delta, problem.M, problem.link_id, bound)
    return _core.multilevel_e_step(
        jnp.log(P),
        jnp.log1p(-P),
        log_class_probs,
        log_omega,
        problem.X,
        problem.W,
        cluster,
        n_clusters,
        complete=complete,
    )[2]


_em_multilevel = jax.jit(
    _core.em_multilevel,
    static_argnames=(
        "n_clusters",
        "n_newton",
        "latent_kind",
        "complete",
        "constrained",
        "monotone",
        "on_iteration",
    ),
)


def _class_design(spec: Model) -> Design:
    """Compile the within-class model, with the cluster classes as its groups."""
    return replace(compile_design(spec), group_names=spec.cluster_classes)


def _default_latent(design: Design, n_classes: int) -> np.ndarray:
    tilts = np.linspace(-CLUSTER_START_TILT, CLUSTER_START_TILT, n_classes)
    mastery = design.patterns.sum(axis=1)
    if design.latent_kind == "saturated":
        weights = np.where(design.class_mask, np.exp(np.outer(tilts, mastery)), 0.0)
        with np.errstate(divide="ignore"):
            latent: np.ndarray = np.log(weights / weights.sum(axis=1, keepdims=True))
        return latent
    return np.asarray(design.latent_start)[None, :] + 0.5 * tilts[:, None]


def fit_multilevel(
    spec: Model,
    data: Any,
    *,
    cluster: Any,
    method: EM,
    se: SEMethod | None,
    item_names: Any = None,
    progress: bool = False,
) -> MultilevelFitResult:
    """Fit a multilevel model by EM (see :meth:`flexpydcm.Model.with_clusters`)."""
    check_x64()
    if spec.constrained_items:
        raise SpecificationError(
            "Multilevel models do not support fixed or equal item parameters yet."
        )
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    codes, cluster_names = prepare_clusters(cluster, responses.shape[0], index=person_index(data))
    n_clusters = len(cluster_names)
    design = _class_design(spec)
    if not design.class_mask.any():
        raise SpecificationError("The attribute hierarchy permits no attribute pattern.")
    problem = build_problem(design, responses, observed, np.zeros(responses.shape[0], dtype=int))
    complete = is_complete(problem)
    cluster_index = jnp.asarray(codes)
    W = len(spec.cluster_classes)
    delta0 = starting_delta(design)
    latent0 = _default_latent(design, W)
    omega0 = np.full(W, -np.log(W))

    def run(start: tuple[Any, Any, Any], max_iter: int, on_iteration: Any = None) -> Any:
        return _em_multilevel(
            problem,
            *(jnp.asarray(values) for values in start),
            cluster_index,
            n_clusters=n_clusters,
            tol=method.tol,
            max_iter=max_iter,
            bound=method.probability_bound,
            n_newton=method.m_step_newton_steps,
            latent_kind=design.latent_kind,
            complete=complete,
            monotone=bool(design.monotone.any()),
            on_iteration=on_iteration,
        )

    def draw(rng: np.random.Generator) -> tuple[Any, Any, Any]:
        # Item parameters and the class distribution of every cluster class as for a
        # multiple-group model (flexpydcm._starts.random_start); omega is Dirichlet(1).
        delta, latent = random_start(design, rng, delta0, latent0, method.probability_bound)
        return delta, latent, np.log(rng.dirichlet(np.ones(W)))

    starts = None
    if method.n_starts == 1:
        out = run_reported(
            "EM",
            lambda on_iteration: run((delta0, latent0, omega0), method.max_iter, on_iteration),
            objective="log-lik",
            value_of=lambda out: out.loglik,
            max_iter=method.max_iter,
            tol=method.tol,
            progress=progress,
        )
    else:
        out, starts, _ = multi_start(
            method,
            run,
            (delta0, latent0, omega0),
            draw,
            lambda screen: (screen.delta, screen.latent_params, screen.log_omega),
            progress=progress,
        )
    # Label the cluster classes by decreasing proportion.
    order = np.argsort(-np.asarray(out.log_omega), kind="stable")
    delta = np.asarray(out.delta)
    latent_params = np.asarray(out.latent_params)[order]
    log_omega = np.asarray(out.log_omega)[order]
    log_class_probs = np.asarray(out.log_class_probs)[order]
    joint_posterior = np.asarray(out.posterior)[:, order, :]
    cluster_posterior = np.asarray(out.cluster_posterior)[:, order]

    parameterization = _Parameterization(design, latent_params)
    theta = parameterization.pack(delta, latent_params, log_omega)
    vcov = None
    if se is not None:
        with stage(f"Standard errors ({se})", progress=progress):
            vcov = covariance(parameterization, problem, theta, se, cluster_index, n_clusters)
    delta_se = np.full(delta.shape, np.nan)
    latent_se = np.full(latent_params.shape, np.nan)
    if vcov is not None:
        sd = np.sqrt(np.where(np.diag(vcov) > 0, np.diag(vcov), np.nan))
        n_item = parameterization.inner.n_item_params
        delta_se[parameterization.inner.free] = sd[:n_item]
        if design.latent_kind != "saturated":
            latent_se = sd[n_item : parameterization.inner.n_params].reshape(latent_params.shape)
    return MultilevelFitResult(
        spec=spec,
        parameters=parameter_frame(
            replace(design, group_names=()), {"estimate": delta, "se": delta_se}
        ),
        latent=_latent_frame(design, latent_params, latent_se),
        item_class_probs=np.asarray(out.item_class_probs),
        cluster_class_probs=np.exp(log_omega),
        class_probs=np.exp(log_class_probs),
        posterior=joint_posterior.sum(axis=1),
        cluster_posterior=cluster_posterior,
        loglik=float(out.loglik),
        n_params=parameterization.n_params,
        n_persons=responses.shape[0],
        n_clusters=n_clusters,
        n_iter=int(out.n_iter) if starts is None else int(starts["n_iter"].sum()),
        converged=bool(out.converged),
        vcov=vcov,
        se_method=se,
        starts=starts,
        cluster_names=cluster_names,
        _design=design,
    )


def covariance(
    parameterization: _Parameterization,
    problem: _core.Problem,
    theta: np.ndarray,
    kind: SEMethod,
    cluster: jax.Array,
    n_clusters: int,
) -> np.ndarray:
    r"""Covariance of the free parameters (see :mod:`flexpydcm._se`).

    The clusters are the independent units: :math:`H` is the observed information of
    :math:`\sum_s \log L_s` and :math:`I` the outer product of the per-cluster scores, by
    automatic differentiation (probabilities unclipped).
    """
    complete = is_complete(problem)
    logliks = partial(
        _cluster_logliks,
        parameterization,
        problem=problem,
        cluster=cluster,
        n_clusters=n_clusters,
        bound=0.0,
        complete=complete,
    )
    return _se.covariance(
        lambda values: logliks(values).sum(),
        logliks,
        theta,
        kind,
        n_values=problem.X.shape[0] * problem.M.shape[1] * parameterization.n_classes,
    )


def _latent_frame(design: Design, latent_params: np.ndarray, latent_se: np.ndarray) -> pd.DataFrame:
    """Within-class latent parameters (empty for the saturated distribution)."""
    if design.latent_kind == "saturated":
        return pd.DataFrame(
            {
                "cluster_class": pd.Series(dtype=str),
                "param": pd.Series(dtype=str),
                "estimate": pd.Series(dtype=float),
                "se": pd.Series(dtype=float),
            }
        )
    names = list(design.latent_param_names)
    return pd.DataFrame(
        {
            "cluster_class": np.repeat(design.group_names, len(names)),
            "param": names * len(design.group_names),
            "estimate": latent_params.ravel(),
            "se": latent_se.ravel(),
        }
    )


@dataclass(frozen=True, eq=False, repr=False)
class MultilevelFitResult(ExplainsUnsupported, JSONResult):
    """Result of fitting a multilevel model by EM.

    See :meth:`flexpydcm.Model.with_clusters`.
    """

    _unsupported = MULTILEVEL

    spec: Model
    """Model specification that was estimated."""
    parameters: pd.DataFrame
    """Item parameters: columns ``item``, ``param``, ``estimate`` and ``se``."""
    latent: pd.DataFrame
    """Parameters of the attribute distribution within every cluster class (columns
    ``cluster_class``, ``param``, ``estimate``, ``se``); empty for the saturated distribution."""
    item_class_probs: np.ndarray
    """Success probability of every item in every class, shape (n_items, L)."""
    cluster_class_probs: np.ndarray
    r"""Cluster class proportions :math:`\omega_w`, shape (W,), decreasing."""
    class_probs: np.ndarray
    r"""Class proportions within every cluster class :math:`\pi_{c \mid w}`, shape (W, L)."""
    posterior: np.ndarray
    """Posterior class membership of every fitted person, shape (n_persons, L)."""
    cluster_posterior: np.ndarray
    """Posterior cluster class of every cluster, shape (n_clusters, W)."""
    loglik: float
    """Marginal log-likelihood (the sum over the clusters)."""
    n_params: int
    """Number of free parameters (item parameters, the distribution within every cluster
    class and the cluster class proportions)."""
    n_persons: int
    """Number of persons."""
    n_clusters: int
    """Number of clusters."""
    n_iter: int
    """Number of EM iterations."""
    converged: bool
    """Whether the convergence criterion was met."""
    vcov: np.ndarray | None
    r"""Covariance of the free parameters (item parameters, the latent parameters of every
    cluster class as for a multiple-group model, then :math:`\log(\omega_w/\omega_1)`), with
    the clusters as the independent units, or ``None`` when fitted with ``se=None``."""
    se_method: SEMethod | None
    """How :attr:`vcov` was computed, or ``None``."""
    starts: pd.DataFrame | None = field(default=None, kw_only=True)
    """Every starting point of a multi-start fit (``EM(n_starts > 1)``), or ``None``; see
    :attr:`flexpydcm.FitResult.starts`."""
    cluster_names: pd.Index = field(kw_only=True)
    """Cluster labels, in order of first appearance in the data."""
    _design: Design = field(kw_only=True)

    @property
    def deviance(self) -> float:
        r"""Deviance, :math:`-2\ell`."""
        return -2 * self.loglik

    @property
    def aic(self) -> float:
        """Akaike information criterion."""
        return self.deviance + 2 * self.n_params

    @property
    def bic(self) -> float:
        """Bayesian information criterion with the number of persons."""
        return self.deviance + float(np.log(self.n_persons)) * self.n_params

    @property
    def cluster_classes(self) -> pd.DataFrame:
        """Cluster class proportions: columns ``cluster_class`` and ``proportion``."""
        return pd.DataFrame(
            {
                "cluster_class": list(self.spec.cluster_classes),
                "proportion": self.cluster_class_probs,
            }
        )

    @property
    def classes(self) -> pd.DataFrame:
        """Class proportions within every cluster class.

        Columns ``cluster_class``, ``pattern`` and ``proportion`` (permitted patterns only).
        """
        permitted = np.flatnonzero(self._design.class_mask)
        labels = pattern_labels(self._design.patterns)
        return pd.DataFrame(
            {
                "cluster_class": np.repeat(self.spec.cluster_classes, len(permitted)),
                "pattern": [labels[c] for c in permitted] * len(self.spec.cluster_classes),
                "proportion": self.class_probs[:, permitted].ravel(),
            }
        )

    @property
    def attributes(self) -> pd.DataFrame:
        """Attribute prevalence within every cluster class.

        Columns ``cluster_class``, ``attribute`` and ``prevalence``.
        """
        prevalence = self.class_probs @ self._design.patterns
        names = list(self.spec.attribute_names)
        return pd.DataFrame(
            {
                "cluster_class": np.repeat(self.spec.cluster_classes, len(names)),
                "attribute": names * len(self.spec.cluster_classes),
                "prevalence": prevalence.ravel(),
            }
        )

    @property
    def cluster_membership(self) -> pd.DataFrame:
        """Posterior probability of every cluster class (columns), per cluster (index)."""
        return pd.DataFrame(
            self.cluster_posterior,
            index=self.cluster_names,
            columns=list(self.spec.cluster_classes),
        )

    @property
    def scores(self) -> pd.DataFrame:
        """Expected a posteriori attribute probabilities of the fitted persons."""
        return pd.DataFrame(
            self.posterior @ self._design.patterns, columns=list(self.spec.attribute_names)
        )

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        lines = [
            "Multilevel diagnostic classification model "
            f"({', '.join(sorted({type(m).__name__ for _, m in self.spec.items}))})",
            f"  persons: {self.n_persons}  clusters: {self.n_clusters}  items: "
            f"{len(self.spec.items)}  attributes: {self.spec.n_attributes}  cluster classes: "
            f"{len(self.spec.cluster_classes)}",
            f"  iterations: {self.n_iter}  converged: {self.converged}",
            f"  log-likelihood: {self.loglik:.4f}  parameters: {self.n_params}  "
            f"AIC: {self.aic:.2f}  BIC: {self.bic:.2f}",
            "  cluster classes: "
            + ", ".join(
                f"{name}={value:.3f}"
                for name, value in zip(
                    self.spec.cluster_classes, self.cluster_class_probs, strict=True
                )
            ),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()
