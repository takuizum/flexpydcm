r"""Longitudinal (hidden Markov) DCMs: estimation and results.

The attribute patterns of a person at the time points :math:`t = 1, \dots, T` form a
first-order Markov chain (see :meth:`flexpydcm.Model.longitudinal`). The kernels are
:func:`flexpydcm._core.hmm_em` and :func:`flexpydcm._core.forward_backward`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import digamma

from flexpydcm import _core, _se
from flexpydcm._data import prepare_responses
from flexpydcm._design import Design, compile_design, pattern_labels, starting_delta
from flexpydcm._history import (
    History,
    history_arrays,
    hmm_em_history,
    hmm_vb_history,
    join_history,
)
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem as cross_sectional_problem
from flexpydcm._problem import check_conjugate, vb_item_priors, vb_item_start
from flexpydcm._report import run_reported, stage
from flexpydcm._se import SEMethod
from flexpydcm._starts import multi_start, random_start
from flexpydcm._tables import parameter_frame
from flexpydcm.method import EM, VB
from flexpydcm.model import Model

__all__ = ["LongitudinalFitResult", "LongitudinalVBFitResult"]


def time_arrays(
    spec: Model, design: Design, responses: np.ndarray, observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map the response columns to (persons, time points, design rows) arrays.

    With invariant item parameters the design row of an item is observed at every time point;
    otherwise the design row of (time point, item) is observed only at its time point.

    Returns
    -------
    X, W : ndarray, shape (N, T, J)
    """
    n_times = len(spec.times)
    n_base = len(spec.items)
    n_rows = design.mask.shape[0]
    source = np.full((n_times, n_rows), -1)
    for t in range(n_times):
        if spec.invariant:
            source[t] = t * n_base + np.arange(n_rows)
        else:
            source[t, t * n_base : (t + 1) * n_base] = np.arange(t * n_base, (t + 1) * n_base)
    used = source >= 0
    columns = np.where(used, source, 0)
    X = np.where(used, responses[:, columns], 0.0)
    W = np.where(used, observed[:, columns], 0.0)
    return X, W


def build_problem(
    spec: Model, design: Design, responses: np.ndarray, observed: np.ndarray
) -> _core.Problem:
    """Bundle the data and the design arrays; ``X`` and ``W`` have shape (N, T, J)."""
    X, W = time_arrays(spec, design, responses, observed)
    problem = cross_sectional_problem(design, X[:, 0], W[:, 0])
    return problem._replace(X=jnp.asarray(X), W=jnp.asarray(W))


@dataclass(frozen=True)
class _Parameterization:
    r"""Free parameters of a longitudinal model.

    :math:`\theta` holds the item parameters not removed by padding, the log-odds of the
    initial classes against the largest one and, for every pair of time points and origin
    class, the log-odds of the destination classes against the most likely one.
    """

    mask: np.ndarray
    initial_reference: int
    transition_reference: np.ndarray  # (T - 1, L)

    @property
    def n_item_params(self) -> int:
        return int(self.mask.sum())

    def pack(self, delta: np.ndarray, log_initial: np.ndarray, log_transition: np.ndarray) -> Any:
        L = log_initial.shape[0]
        initial = np.delete(
            log_initial - log_initial[self.initial_reference], self.initial_reference
        )
        rows = []
        for t, references in enumerate(self.transition_reference):
            for c in range(L):
                row = log_transition[t, c] - log_transition[t, c, references[c]]
                rows.append(np.delete(row, references[c]))
        return np.concatenate([delta[self.mask], initial, np.concatenate(rows)])

    def unpack(self, theta: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        n_items = self.n_item_params
        T1, L = self.transition_reference.shape
        delta = jnp.zeros(self.mask.shape).at[np.nonzero(self.mask)].set(theta[:n_items])
        initial = jnp.insert(theta[n_items : n_items + L - 1], self.initial_reference, 0.0)
        transition = theta[n_items + L - 1 :].reshape(T1, L, L - 1)
        transition = jnp.stack(
            [
                jnp.stack(
                    [
                        jnp.insert(transition[t, c], int(self.transition_reference[t, c]), 0.0)
                        for c in range(L)
                    ]
                )
                for t in range(T1)
            ]
        )
        return (
            delta,
            jax.nn.log_softmax(initial),
            jax.nn.log_softmax(transition, axis=2),
        )


def covariance(
    parameterization: _Parameterization, problem: _core.Problem, theta: np.ndarray, kind: SEMethod
) -> np.ndarray:
    r"""Covariance of the free parameters (see :mod:`flexpydcm._se`).

    :math:`H^{+}`, :math:`I^{+}` or :math:`H^{+} I H^{+}` with the observed information
    :math:`H` and the outer product :math:`I` of the per-person scores, by automatic
    differentiation of :func:`flexpydcm._core.hmm_person_logliks` (probabilities unclipped).
    """

    def person_logliks(values: jax.Array) -> jax.Array:
        return _core.hmm_person_logliks(*parameterization.unpack(values), problem, 0.0)

    n_values = problem.X.shape[0] * problem.X.shape[1] * problem.M.shape[1]  # N x T x L
    return _se.covariance(
        lambda values: person_logliks(values).sum(),
        person_logliks,
        theta,
        kind,
        n_values=n_values,
    )


@partial(jax.jit, static_argnames=("n_newton", "monotone", "on_iteration", "history_size"))
def _hmm_em(
    problem: _core.Problem,
    *args: Any,
    n_newton: int,
    monotone: bool,
    history_size: int,
    **kwargs: Any,
) -> _core.HMMOutput:
    return _core.hmm_em(
        problem, *args, n_newton=n_newton, monotone=monotone, history_size=history_size, **kwargs
    )


_forward_backward = jax.jit(_core.forward_backward)


def fit_longitudinal(
    spec: Model,
    data: Any,
    *,
    method: EM,
    se: SEMethod | None,
    item_names: Any = None,
    progress: bool = False,
) -> LongitudinalFitResult:
    """Fit a longitudinal model by EM (see :meth:`flexpydcm.Model.longitudinal`)."""
    check_x64()
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    design = compile_design(spec.measurement_model())
    problem = build_problem(spec, design, responses, observed)
    L = design.patterns.shape[0]
    n_times = len(spec.times)
    delta0 = starting_delta(design)
    initial0 = np.full(L, -np.log(L))
    transition0 = np.full((n_times - 1, L, L), -np.log(L))

    def run(
        start: tuple[Any, Any, Any], max_iter: int, on_iteration: Any = None
    ) -> _core.HMMOutput:
        out: _core.HMMOutput = _hmm_em(
            problem,
            *(jnp.asarray(values) for values in start),
            tol=method.tol,
            max_iter=max_iter,
            bound=method.probability_bound,
            n_newton=method.m_step_newton_steps,
            monotone=bool(design.monotone.any()),
            on_iteration=on_iteration,
            history_size=max_iter + 1 if method.track else 0,
        )
        return out

    def draw(rng: np.random.Generator) -> tuple[Any, Any, Any]:
        # The item parameters and the initial proportions as for a cross-sectional model
        # (see flexpydcm._starts.random_start); every transition row is Dirichlet(1).
        delta, initial = random_start(design, rng, delta0, initial0[None], method.probability_bound)
        transition = np.log(rng.dirichlet(np.ones(L), size=(n_times - 1, L)))
        return delta, initial[0], transition

    starts = None
    if method.n_starts == 1:
        out = run_reported(
            "EM",
            lambda on_iteration: run(
                (delta0, initial0, transition0), method.max_iter, on_iteration
            ),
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
            run,
            (delta0, initial0, transition0),
            draw,
            lambda screen: (screen.delta, screen.log_initial, screen.log_transition),
            progress=progress,
        )
    history = None
    if method.track:
        arrays = history_arrays(screen)
        if screen is not out:
            arrays = join_history(arrays, history_arrays(out))
        history = hmm_em_history(design, problem, spec.times, arrays, method.probability_bound)
    delta = np.asarray(out.delta)
    log_initial = np.asarray(out.log_initial)
    log_transition = np.asarray(out.log_transition)
    parameterization = _Parameterization(
        mask=design.mask,
        initial_reference=int(np.argmax(log_initial)),
        transition_reference=np.argmax(log_transition, axis=2),
    )
    theta = parameterization.pack(delta, log_initial, log_transition)
    if se is None:
        vcov = None
    else:
        with stage(f"Standard errors ({se})", progress=progress):
            vcov = covariance(parameterization, problem, theta, se)
    delta_se = np.full(delta.shape, np.nan)
    if vcov is not None:
        variance = np.diag(vcov)[: parameterization.n_item_params]
        delta_se[design.mask] = np.sqrt(np.where(variance > 0, variance, np.nan))
    return LongitudinalFitResult(
        spec=spec,
        parameters=parameter_frame(design, {"estimate": delta, "se": delta_se}),
        item_class_probs=np.asarray(out.item_class_probs),
        initial_probs=np.exp(log_initial),
        transition_probs=np.exp(log_transition),
        posterior=np.asarray(out.posterior),
        loglik=float(out.loglik),
        n_params=len(theta),
        n_persons=responses.shape[0],
        n_iter=int(out.n_iter) if starts is None else int(starts["n_iter"].sum()),
        converged=bool(out.converged),
        vcov=vcov,
        se_method=se,
        starts=starts,
        history=history,
        _design=design,
    )


class _LongitudinalTables:
    """Tables and scoring shared by the results of longitudinal models."""

    spec: Model
    item_class_probs: np.ndarray
    initial_probs: np.ndarray
    transition_probs: np.ndarray
    _design: Design

    def _log_parameters(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the log item, complement, initial and transition probabilities."""
        with np.errstate(divide="ignore"):
            return (
                np.log(self.item_class_probs),
                np.log1p(-self.item_class_probs),
                np.log(self.initial_probs),
                np.log(self.transition_probs),
            )

    def _marginals(self) -> np.ndarray:
        """Class proportions at every time point, shape (T, L)."""
        marginals = [self.initial_probs]
        for transition in self.transition_probs:
            marginals.append(marginals[-1] @ transition)
        return np.stack(marginals)

    @property
    def classes(self) -> pd.DataFrame:
        """Class proportions at every time point: columns ``time``, ``pattern``, ``proportion``."""
        labels = pattern_labels(self._design.patterns)
        marginals = self._marginals()
        return pd.DataFrame(
            {
                "time": np.repeat(self.spec.times, len(labels)),
                "pattern": labels * len(self.spec.times),
                "proportion": marginals.ravel(),
            }
        )

    @property
    def attributes(self) -> pd.DataFrame:
        """Attribute prevalence at every time point: ``time``, ``attribute``, ``prevalence``."""
        prevalence = self._marginals() @ self._design.patterns
        return pd.DataFrame(
            {
                "time": np.repeat(self.spec.times, self.spec.n_attributes),
                "attribute": list(self.spec.attribute_names) * len(self.spec.times),
                "prevalence": prevalence.ravel(),
            }
        )

    @property
    def transitions(self) -> pd.DataFrame:
        """Transition probabilities: ``from_time``, ``to_time``, ``from``, ``to``, ``probability``.

        One row per pair of consecutive time points and pair of classes; the probabilities
        from a class sum to 1.
        """
        labels = pattern_labels(self._design.patterns)
        L = len(labels)
        times = self.spec.times
        return pd.DataFrame(
            {
                "from_time": np.repeat(times[:-1], L * L),
                "to_time": np.repeat(times[1:], L * L),
                "from": np.tile(np.repeat(labels, L), len(times) - 1),
                "to": labels * L * (len(times) - 1),
                "probability": self.transition_probs.ravel(),
            }
        )

    @property
    def attribute_transitions(self) -> pd.DataFrame:
        r"""Transitions of every attribute between consecutive time points.

        Columns ``from_time``, ``to_time``, ``attribute``, ``from`` (0 or 1), ``to`` (0 or 1)
        and ``probability``,
        :math:`P(\alpha_{k,t+1} = b \mid \alpha_{kt} = a)`, marginal over the other attributes
        at the class proportions of time :math:`t`.
        """
        patterns = self._design.patterns
        marginals = self._marginals()
        rows = []
        for t, transition in enumerate(self.transition_probs):
            joint = marginals[t][:, None] * transition  # P(alpha_t = c, alpha_{t+1} = c')
            for k, attribute in enumerate(self.spec.attribute_names):
                for a in (0, 1):
                    for b in (0, 1):
                        mass = joint[np.ix_(patterns[:, k] == a, patterns[:, k] == b)].sum()
                        total = joint[patterns[:, k] == a].sum()
                        rows.append(
                            (
                                self.spec.times[t],
                                self.spec.times[t + 1],
                                attribute,
                                a,
                                b,
                                mass / total if total > 0 else np.nan,
                            )
                        )
        return pd.DataFrame(
            rows, columns=["from_time", "to_time", "attribute", "from", "to", "probability"]
        )

    def score(self, data: Any, *, item_names: Any = None) -> pd.DataFrame:
        r"""Posterior mastery probability of every attribute at every time point.

        :math:`P(\alpha_{ikt} = 1 \mid x_i)` by the forward-backward algorithm, using the
        responses at all time points. A variational Bayes result uses the expected log
        parameters, as its fit does.

        Returns
        -------
        DataFrame
            One row per person (the index of ``data``) and columns (``time``, ``attribute``).
        """
        check_x64()
        responses, observed, index = prepare_responses(self.spec, data, item_names=item_names)
        problem = build_problem(self.spec, self._design, responses, observed)
        log_p, log_1mp, log_initial, log_transition = self._log_parameters()
        emission = _core.time_log_likelihoods(
            jnp.asarray(log_p), jnp.asarray(log_1mp), problem.X, problem.W
        )
        posterior = np.asarray(_forward_backward(emission, log_initial, log_transition)[0])
        mastery = posterior @ self._design.patterns  # (N, T, K)
        columns = pd.MultiIndex.from_product(
            [self.spec.times, self.spec.attribute_names], names=["time", "attribute"]
        )
        return pd.DataFrame(mastery.reshape(len(mastery), -1), index=index, columns=columns)


@dataclass(frozen=True, eq=False, repr=False)
class LongitudinalFitResult(_LongitudinalTables):
    """Result of fitting a longitudinal (hidden Markov) model by EM.

    See :meth:`flexpydcm.Model.longitudinal`.
    """

    spec: Model
    """Model specification that was estimated."""
    parameters: pd.DataFrame
    """Item parameters: columns ``item``, ``param``, ``estimate`` and ``se``. Without
    measurement invariance the items are named like the data columns, ``f"{item}_{time}"``."""
    item_class_probs: np.ndarray
    """Success probability of every item (design row) in every class, shape (n_rows, L)."""
    initial_probs: np.ndarray
    """Class proportions at the first time point :math:`\\pi_c`, shape (L,)."""
    transition_probs: np.ndarray
    r"""Transition probabilities :math:`\tau^{(t)}_{cc'}` from class :math:`c` at time
    :math:`t` to :math:`c'` at :math:`t + 1`, shape (T - 1, L, L); rows sum to 1."""
    posterior: np.ndarray
    """Posterior class membership of every fitted person at every time point, shape
    (n_persons, T, L)."""
    loglik: float
    """Marginal log-likelihood."""
    n_params: int
    """Number of free parameters (item parameters, initial and transition probabilities)."""
    n_persons: int
    """Number of persons."""
    n_iter: int
    """Number of EM iterations."""
    converged: bool
    """Whether the convergence criterion was met."""
    vcov: np.ndarray | None
    """Covariance of the free parameters (item parameters, then the log-odds of the initial
    and the transition probabilities), or ``None`` when fitted with ``se=None``."""
    se_method: SEMethod | None
    """How :attr:`vcov` was computed, or ``None``."""
    starts: pd.DataFrame | None = field(default=None, kw_only=True)
    """Every starting point of a multi-start fit (``EM(n_starts > 1)``), or ``None``; see
    :attr:`flexpydcm.FitResult.starts`."""
    history: History | None = field(default=None, kw_only=True)
    """Iteration history, recorded with ``EM(track=True)``, or ``None``; ``items`` has the
    columns ``item``, ``pattern`` and ``probability``."""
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
        """Bayesian information criterion."""
        return self.deviance + float(np.log(self.n_persons)) * self.n_params

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        prevalence = self.attributes
        lines = [
            "Longitudinal diagnostic classification model, hidden Markov "
            f"({', '.join(sorted({type(m).__name__ for _, m in self.spec.items}))})",
            f"  persons: {self.n_persons}  items per time point: {len(self.spec.items)}  "
            f"attributes: {self.spec.n_attributes}  time points: {len(self.spec.times)}",
            f"  measurement invariance: {self.spec.invariant}",
            f"  iterations: {self.n_iter}  converged: {self.converged}",
            f"  log-likelihood: {self.loglik:.4f}  parameters: {self.n_params}  "
            f"AIC: {self.aic:.2f}  BIC: {self.bic:.2f}",
        ]
        for time in self.spec.times:
            rows = prevalence[prevalence["time"] == time]
            lines.append(
                f"  attribute prevalence ({time}): "
                + ", ".join(
                    f"{name}={value:.3f}"
                    for name, value in zip(rows["attribute"], rows["prevalence"], strict=True)
                )
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()


_hmm_cavi = jax.jit(_core.hmm_cavi, static_argnames=("on_iteration", "history_size"))


def fit_longitudinal_vb(
    spec: Model, data: Any, *, method: VB, item_names: Any = None, progress: bool = False
) -> LongitudinalVBFitResult:
    """Fit a longitudinal model by variational Bayes (see :func:`flexpydcm._core.hmm_cavi`).

    The Beta posteriors start at the EM starting values held with the weight of
    :data:`flexpydcm._problem.VB_START_WEIGHT` observations, the Dirichlet posteriors at their
    priors plus the persons spread evenly over the classes and over the transitions.
    """
    check_x64()
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    design = compile_design(spec.measurement_model())
    check_conjugate(spec.measurement_model().items, design, "GDINA, DINA and DINO items")
    problem = build_problem(spec, design, responses, observed)
    n_persons = responses.shape[0]
    L = design.patterns.shape[0]
    n_times = len(spec.times)
    prior_a, prior_b = vb_item_priors(design, method)
    prior_initial = np.full(L, float(method.class_prior.concentration))
    prior_transition = np.full((n_times - 1, L, L), float(method.transition_prior.concentration))
    beta_a0, beta_b0 = vb_item_start(design, problem)
    out = run_reported(
        "VB",
        lambda on_iteration: _hmm_cavi(
            problem,
            jnp.asarray(beta_a0),
            jnp.asarray(beta_b0),
            jnp.asarray(prior_initial + n_persons / L),
            jnp.asarray(prior_transition + n_persons / L**2),
            prior_a=jnp.asarray(prior_a),
            prior_b=jnp.asarray(prior_b),
            prior_initial=jnp.asarray(prior_initial),
            prior_transition=jnp.asarray(prior_transition),
            tol=method.tol,
            max_iter=method.max_iter,
            on_iteration=on_iteration,
            history_size=method.max_iter + 1 if method.track else 0,
        ),
        objective="ELBO",
        value_of=lambda out: out.elbo,
        max_iter=method.max_iter,
        tol=method.tol,
        progress=progress,
    )
    history = hmm_vb_history(design, spec.times, history_arrays(out)) if method.track else None
    beta_a, beta_b = np.asarray(out.beta_a), np.asarray(out.beta_b)
    initial, transition = np.asarray(out.initial), np.asarray(out.transition)
    return LongitudinalVBFitResult(
        spec=spec,
        item_class_probs=np.einsum("jg,jlg->jl", beta_a / (beta_a + beta_b), design.H),
        initial_probs=initial / initial.sum(),
        transition_probs=transition / transition.sum(axis=2, keepdims=True),
        posterior=np.asarray(out.posterior),
        elbo=float(out.elbo),
        beta_a=beta_a,
        beta_b=beta_b,
        initial_dirichlet=initial,
        transition_dirichlet=transition,
        n_persons=n_persons,
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        history=history,
        _design=design,
    )


@dataclass(frozen=True, eq=False, repr=False)
class LongitudinalVBFitResult(_LongitudinalTables):
    """Result of fitting a longitudinal (hidden Markov) model by variational Bayes.

    See :meth:`flexpydcm.Model.longitudinal` and :class:`flexpydcm.VB`. ``item_class_probs``,
    ``initial_probs`` and ``transition_probs`` are posterior means.
    """

    spec: Model
    """Model specification that was estimated."""
    item_class_probs: np.ndarray
    """Posterior mean of the success probability of every item (design row) in every class,
    shape (n_rows, L)."""
    initial_probs: np.ndarray
    """Posterior mean of the class proportions at the first time point, shape (L,)."""
    transition_probs: np.ndarray
    r"""Posterior mean of the transition probabilities :math:`\tau^{(t)}_{cc'}`, shape
    (T - 1, L, L); rows sum to 1."""
    posterior: np.ndarray
    """Posterior class membership of every fitted person at every time point, shape
    (n_persons, T, L)."""
    elbo: float
    """Evidence lower bound, a lower bound of the log marginal likelihood."""
    beta_a: np.ndarray
    """First shape parameter of the Beta posteriors, shape (n_rows, n_groups)."""
    beta_b: np.ndarray
    """Second shape parameter of the Beta posteriors, shape (n_rows, n_groups)."""
    initial_dirichlet: np.ndarray
    """Parameters of the Dirichlet posterior of the initial class proportions, shape (L,)."""
    transition_dirichlet: np.ndarray
    """Parameters of the Dirichlet posteriors of the rows of the transition matrices, shape
    (T - 1, L, L)."""
    n_persons: int
    """Number of persons."""
    n_iter: int
    """Number of iterations."""
    converged: bool
    """Whether the convergence criterion was met."""
    history: History | None = field(default=None, kw_only=True)
    """Iteration history of the posterior means, recorded with ``VB(track=True)``, or
    ``None``."""
    _design: Design = field(kw_only=True)

    def _log_parameters(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the expected log parameters under the variational posterior."""
        log_p, log_1mp, log_initial = _core.expected_logs(
            jnp.asarray(self.beta_a),
            jnp.asarray(self.beta_b),
            jnp.asarray(self.initial_dirichlet),
            jnp.asarray(self._design.H),
            jnp.ones(len(self.initial_dirichlet), dtype=bool),
        )
        omega = self.transition_dirichlet
        return (
            np.asarray(log_p),
            np.asarray(log_1mp),
            np.asarray(log_initial),
            np.asarray(digamma(omega) - digamma(omega.sum(axis=2, keepdims=True))),
        )

    @property
    def item_probabilities(self) -> pd.DataFrame:
        """Posterior of the success probability for each reduced pattern of each item.

        Columns ``item``, ``pattern``, ``probability`` (posterior mean) and ``sd``. Without
        measurement invariance the items are named like the data columns,
        ``f"{item}_{time}"``.
        """
        a, b = self.beta_a, self.beta_b
        variance = np.einsum("jg,jlg->jl", a * b / ((a + b) ** 2 * (a + b + 1)), self._design.H)
        rows = []
        for j, (item, _) in enumerate(self._design.item_rows):
            labels, classes = self._design.reduced_patterns(j)
            rows.append(
                pd.DataFrame(
                    {
                        "item": item,
                        "pattern": labels,
                        "probability": self.item_class_probs[j, classes],
                        "sd": np.sqrt(variance[j, classes]),
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    @property
    def transitions(self) -> pd.DataFrame:
        """Posterior of the transition probabilities.

        Columns ``from_time``, ``to_time``, ``from``, ``to``, ``probability`` (posterior
        mean) and ``sd``; one row per pair of consecutive time points and pair of classes.
        """
        mean = self.transition_probs
        total = self.transition_dirichlet.sum(axis=2, keepdims=True)
        return super().transitions.assign(sd=np.sqrt(mean * (1 - mean) / (total + 1)).ravel())

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        prevalence = self.attributes
        lines = [
            "Longitudinal diagnostic classification model, hidden Markov, variational Bayes "
            f"({', '.join(sorted({type(m).__name__ for _, m in self.spec.items}))})",
            f"  persons: {self.n_persons}  items per time point: {len(self.spec.items)}  "
            f"attributes: {self.spec.n_attributes}  time points: {len(self.spec.times)}",
            f"  measurement invariance: {self.spec.invariant}",
            f"  iterations: {self.n_iter}  converged: {self.converged}",
            f"  ELBO: {self.elbo:.4f}",
        ]
        for time in self.spec.times:
            rows = prevalence[prevalence["time"] == time]
            lines.append(
                f"  attribute prevalence ({time}): "
                + ", ".join(
                    f"{name}={value:.3f}"
                    for name, value in zip(rows["attribute"], rows["prevalence"], strict=True)
                )
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()
