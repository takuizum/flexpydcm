r"""Longitudinal (hidden Markov) DCMs: estimation and results.

The attribute patterns of a person at the time points :math:`t = 1, \dots, T` form a
first-order Markov chain (see :meth:`flexpydcm.Model.longitudinal`). The kernels are
:func:`flexpydcm._core.hmm_em` and :func:`flexpydcm._core.forward_backward`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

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
from flexpydcm._json import JSONResult
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem as cross_sectional_problem
from flexpydcm._problem import check_conjugate, vb_item_priors, vb_item_start
from flexpydcm._report import run_reported, stage
from flexpydcm._se import SEMethod
from flexpydcm._starts import multi_start, random_start
from flexpydcm._tables import parameter_frame
from flexpydcm._unsupported import LONGITUDINAL_EM, LONGITUDINAL_VB, ExplainsUnsupported
from flexpydcm.errors import SpecificationError
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.plausible import check_plausible_arguments, plausible_path_frame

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


@dataclass(frozen=True, eq=False)
class TransitionStructure:
    """Restrictions of the transition matrices (see :meth:`flexpydcm.Model.longitudinal`).

    Attributes
    ----------
    patterns : ndarray, shape (L, K)
    n_pairs : int
        Number of pairs of consecutive time points, ``T - 1``.
    kind : {"unrestricted", "independent"}
    homogeneous : bool
    can_forget : ndarray of bool, shape (K,)
    """

    patterns: np.ndarray
    n_pairs: int
    kind: str
    homogeneous: bool
    can_forget: np.ndarray

    @classmethod
    def of(cls, spec: Model, design: Design) -> TransitionStructure:
        return cls(
            patterns=np.asarray(design.patterns),
            n_pairs=len(spec.times) - 1,
            kind=spec.transition_kind,
            homogeneous=spec.homogeneous,
            can_forget=np.array([name not in spec.no_forgetting for name in spec.attribute_names]),
        )

    @property
    def allowed(self) -> np.ndarray:
        """Transitions that are not structural zeros, shape (L, L)."""
        lost = (self.patterns[:, None, :] == 1) & (self.patterns[None, :, :] == 0)
        allowed: np.ndarray = ~(lost & ~self.can_forget).any(axis=2)
        return allowed

    @property
    def restricted(self) -> bool:
        return self.kind != "unrestricted" or self.homogeneous or not self.can_forget.all()

    @property
    def n_blocks(self) -> int:
        """Number of distinct transition matrices."""
        return 1 if self.homogeneous else self.n_pairs

    def kernel_options(self) -> dict[str, Any]:
        """Keyword arguments of :func:`flexpydcm._core.hmm_em`."""
        return {
            "allowed": jnp.asarray(self.allowed),
            "can_forget": jnp.asarray(self.can_forget),
            "transition_kind": self.kind,
            "homogeneous": self.homogeneous,
        }

    def from_attribute_probs(self, learn: Any, forget: Any) -> Any:
        """Log transition matrices (T - 1, L, L) from per-attribute probabilities (T', K)."""
        log_transition = _core.attribute_transition_log_probs(
            jnp.log(learn),
            jnp.log1p(-learn),
            jnp.log(forget),
            jnp.log1p(-forget),
            jnp.asarray(self.patterns),
        )
        return jnp.broadcast_to(log_transition, (self.n_pairs, *log_transition.shape[1:]))

    def from_attribute_logits(self, learn: Any, forget: Any) -> Any:
        """Log transition matrices (T - 1, L, L) from logits of learning and forgetting (T', K).

        The forgetting logits of attributes that cannot be forgotten are ignored, so that the
        derivatives stay finite (no logarithm of 0).
        """
        can_forget = jnp.asarray(self.can_forget)
        log_transition = _core.attribute_transition_log_probs(
            jax.nn.log_sigmoid(learn),
            jax.nn.log_sigmoid(-learn),
            jnp.where(can_forget, jax.nn.log_sigmoid(forget), -jnp.inf),
            jnp.where(can_forget, jax.nn.log_sigmoid(-forget), 0.0),
            jnp.asarray(self.patterns),
        )
        return jnp.broadcast_to(log_transition, (self.n_pairs, *log_transition.shape[1:]))

    def attribute_probs(self, log_transition: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Learning and forgetting probabilities (T', K) of independent transitions.

        Read from the rows of the classes mastering no attribute and every attribute.
        """
        tau = np.exp(np.asarray(log_transition)[: self.n_blocks])
        none = int(np.flatnonzero(self.patterns.sum(axis=1) == 0)[0])
        every = int(np.flatnonzero(self.patterns.sum(axis=1) == self.patterns.shape[1])[0])
        learn = tau[:, none] @ self.patterns
        forget = tau[:, every] @ (1 - self.patterns)
        return learn, forget

    def default_start(self) -> np.ndarray:
        """Uniform transitions over the allowed destinations, shape (T - 1, L, L)."""
        if self.kind == "independent":
            K = self.patterns.shape[1]
            learn = np.full((self.n_blocks, K), 0.5)
            forget = np.where(self.can_forget, 0.5, 0.0) * np.ones((self.n_blocks, 1))
            return np.asarray(self.from_attribute_probs(jnp.asarray(learn), jnp.asarray(forget)))
        allowed = self.allowed
        rows = np.where(allowed, 1.0, 0.0) / allowed.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            return np.broadcast_to(np.log(rows), (self.n_pairs, *rows.shape)).copy()

    def random_start(self, rng: np.random.Generator) -> np.ndarray:
        """Random transitions: Dirichlet(1) rows, or uniform attribute probabilities."""
        K = self.patterns.shape[1]
        if self.kind == "independent":
            learn = rng.uniform(0.05, 0.95, (self.n_blocks, K))
            forget = np.where(self.can_forget, rng.uniform(0.05, 0.95, (self.n_blocks, K)), 0.0)
            return np.asarray(self.from_attribute_probs(jnp.asarray(learn), jnp.asarray(forget)))
        allowed = self.allowed
        L = len(allowed)
        rows = np.zeros((self.n_blocks, L, L))
        for t in range(self.n_blocks):
            for c in range(L):
                rows[t, c, allowed[c]] = rng.dirichlet(np.ones(int(allowed[c].sum())))
        with np.errstate(divide="ignore"):
            log_rows = np.log(rows)
        return np.broadcast_to(log_rows, (self.n_pairs, L, L)).copy()


@dataclass(frozen=True)
class _Parameterization:
    r"""Free parameters of a longitudinal model.

    :math:`\theta` holds the item parameters not removed by padding, the log-odds of the
    initial classes against the largest one and the transition parameters: for unrestricted
    transitions, per distinct transition matrix and origin class, the log-odds of the allowed
    destination classes against the most likely one; for independent transitions, per distinct
    matrix and attribute, the logits of learning and (if it can be forgotten) forgetting.
    """

    mask: np.ndarray
    initial_reference: int
    transition_reference: np.ndarray  # (T', L); unused for independent transitions
    structure: TransitionStructure

    @classmethod
    def from_estimates(
        cls, design: Design, structure: TransitionStructure, log_initial: Any, log_transition: Any
    ) -> _Parameterization:
        return cls(
            mask=design.mask,
            initial_reference=int(np.argmax(log_initial)),
            transition_reference=np.argmax(
                np.asarray(log_transition)[: structure.n_blocks], axis=2
            ),
            structure=structure,
        )

    @property
    def n_item_params(self) -> int:
        return int(self.mask.sum())

    def _destinations(self, t: int, c: int) -> np.ndarray:
        allowed = np.flatnonzero(self.structure.allowed[c])
        destinations: np.ndarray = allowed[allowed != self.transition_reference[t, c]]
        return destinations

    def pack(self, delta: np.ndarray, log_initial: np.ndarray, log_transition: np.ndarray) -> Any:
        initial = np.delete(
            log_initial - log_initial[self.initial_reference], self.initial_reference
        )
        structure = self.structure
        if structure.kind == "independent":
            learn, forget = structure.attribute_probs(log_transition)
            rows = []
            for t in range(structure.n_blocks):
                rows.append(np.log(learn[t]) - np.log1p(-learn[t]))
                kept = structure.can_forget
                rows.append(np.log(forget[t, kept]) - np.log1p(-forget[t, kept]))
            transition = np.concatenate(rows)
        else:
            rows = []
            for t in range(structure.n_blocks):
                for c in range(len(structure.allowed)):
                    reference = self.transition_reference[t, c]
                    rows.append(
                        log_transition[t, c, self._destinations(t, c)]
                        - log_transition[t, c, reference]
                    )
            transition = np.concatenate(rows)
        return np.concatenate([delta[self.mask], initial, transition])

    def unpack(self, theta: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        n_items = self.n_item_params
        structure = self.structure
        L = len(structure.allowed)
        delta = jnp.zeros(self.mask.shape).at[np.nonzero(self.mask)].set(theta[:n_items])
        initial = jnp.insert(theta[n_items : n_items + L - 1], self.initial_reference, 0.0)
        values = theta[n_items + L - 1 :]
        if structure.kind == "independent":
            K = structure.patterns.shape[1]
            kept = np.flatnonzero(structure.can_forget)
            learn, forget, offset = [], [], 0
            for _ in range(structure.n_blocks):
                learn.append(values[offset : offset + K])
                offset += K
                forget.append(jnp.zeros(K).at[kept].set(values[offset : offset + len(kept)]))
                offset += len(kept)
            log_transition = structure.from_attribute_logits(jnp.stack(learn), jnp.stack(forget))
        else:
            blocks, offset = [], 0
            for t in range(structure.n_blocks):
                block = []
                for c in range(L):
                    destinations = self._destinations(t, c)
                    row = jnp.full(L, -jnp.inf).at[int(self.transition_reference[t, c])].set(0.0)
                    row = row.at[destinations].set(values[offset : offset + len(destinations)])
                    offset += len(destinations)
                    block.append(jax.nn.log_softmax(row))
                blocks.append(jnp.stack(block))
            log_transition = jnp.broadcast_to(jnp.stack(blocks), (structure.n_pairs, L, L))
        return delta, jax.nn.log_softmax(initial), log_transition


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


@partial(
    jax.jit,
    static_argnames=(
        "n_newton",
        "monotone",
        "transition_kind",
        "homogeneous",
        "on_iteration",
        "history_size",
    ),
)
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
    structure = TransitionStructure.of(spec, design)
    delta0 = starting_delta(design)
    initial0 = np.full(L, -np.log(L))
    transition0 = structure.default_start()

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
            **structure.kernel_options(),
            on_iteration=on_iteration,
            history_size=max_iter + 1 if method.track else 0,
        )
        return out

    def draw(rng: np.random.Generator) -> tuple[Any, Any, Any]:
        # The item parameters and the initial proportions as for a cross-sectional model
        # (see flexpydcm._starts.random_start); the transitions by
        # TransitionStructure.random_start.
        delta, initial = random_start(design, rng, delta0, initial0[None], method.probability_bound)
        return delta, initial[0], structure.random_start(rng)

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
    parameterization = _Parameterization.from_estimates(
        design, structure, log_initial, log_transition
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
    attribute_params = (
        _attribute_transition_frame(spec, structure, parameterization, log_transition, vcov)
        if structure.kind == "independent"
        else None
    )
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
        attribute_transition_params=attribute_params,
        history=history,
        _design=design,
    )


def free_parameter_labels(result: LongitudinalFitResult) -> tuple[list[str], np.ndarray]:
    r"""Name every free parameter of an EM fit and return the structural ones.

    The free parameters are ordered as in :attr:`LongitudinalFitResult.vcov`: the item
    parameters (``"item: param"``), then the structural parameters of :class:`_Parameterization`:
    the log-odds of the initial classes against the largest one (``"initial 01 vs 00"``),
    and either, per distinct transition matrix and origin class, the log-odds of the allowed
    destinations against the most likely one (``"transition 1->2: 00 -> 01 vs 00 -> 00"``,
    ``*`` for a homogeneous matrix), or, for independent transitions, the logits of learning
    and forgetting (``"learn A1 (1->2)"``).

    Returns
    -------
    labels : list of str
        Labels of all free parameters, in the order of ``vcov``.
    structural : ndarray
        Values of the structural parameters (log-odds and logits), in the same order as the
        structural labels at the end of ``labels``.
    """
    design = result._design
    structure = TransitionStructure.of(result.spec, design)
    with np.errstate(divide="ignore"):
        log_initial = np.log(np.asarray(result.initial_probs))
        log_transition = np.log(np.asarray(result.transition_probs))
    parameterization = _Parameterization.from_estimates(
        design, structure, log_initial, log_transition
    )
    theta = parameterization.pack(np.zeros(design.mask.shape), log_initial, log_transition)
    structural = np.asarray(theta[parameterization.n_item_params :])
    classes = pattern_labels(np.asarray(design.patterns))
    times = result.spec.times
    labels = [f"{row.item}: {row.param}" for row in result.parameters.itertuples()]
    reference = parameterization.initial_reference
    labels += [
        f"initial {classes[c]} vs {classes[reference]}"
        for c in range(len(classes))
        if c != reference
    ]
    for t in range(structure.n_blocks):
        pair = "*" if structure.homogeneous else f"{times[t]}->{times[t + 1]}"
        if structure.kind == "independent":
            for kind, kept in (
                ("learn", np.ones_like(structure.can_forget)),
                ("forget", structure.can_forget),
            ):
                labels += [
                    f"{kind} {name} ({pair})"
                    for k, name in enumerate(result.spec.attribute_names)
                    if kept[k]
                ]
        else:
            for c in range(len(classes)):
                top = classes[parameterization.transition_reference[t, c]]
                labels += [
                    f"transition {pair}: {classes[c]} -> {classes[d]} vs {classes[c]} -> {top}"
                    for d in parameterization._destinations(t, c)
                ]
    return labels, structural


def _attribute_transition_frame(
    spec: Model,
    structure: TransitionStructure,
    parameterization: _Parameterization,
    log_transition: np.ndarray,
    vcov: np.ndarray | None,
) -> pd.DataFrame:
    r"""Learning and forgetting probabilities of independent transitions, with delta-method SEs.

    :math:`\operatorname{se}(p) = p(1 - p)\operatorname{se}(\operatorname{logit} p)`.
    """
    learn, forget = structure.attribute_probs(log_transition)
    sd = np.sqrt(np.where(np.diag(vcov) > 0, np.diag(vcov), np.nan)) if vcov is not None else None
    offset = parameterization.n_item_params + len(structure.patterns) - 1
    times = spec.times
    rows = []
    for t in range(structure.n_blocks):
        pair = ("*", "*") if structure.homogeneous else (times[t], times[t + 1])
        for kind, probs, kept in (
            ("learn", learn[t], np.ones_like(structure.can_forget)),
            ("forget", forget[t], structure.can_forget),
        ):
            for k, name in enumerate(spec.attribute_names):
                se = np.nan
                if kept[k]:
                    if sd is not None:
                        se = probs[k] * (1 - probs[k]) * sd[offset]
                    offset += 1
                rows.append((*pair, name, kind, probs[k] if kept[k] else 0.0, se))
    return pd.DataFrame(
        rows, columns=["from_time", "to_time", "attribute", "param", "estimate", "se"]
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

    def score(
        self,
        data: Any,
        *,
        item_names: Any = None,
        method: Literal["EAP", "PV"] = "EAP",
        n_draws: int = 5,
        key: jax.Array | None = None,
    ) -> pd.DataFrame:
        r"""Posterior mastery probability of every attribute at every time point, or draws.

        :math:`P(\alpha_{ikt} = 1 \mid x_i)` by the forward-backward algorithm, using the
        responses at all time points. A variational Bayes result uses the expected log
        parameters, as its fit does.

        With ``method="PV"``, plausible values: each draws a person's whole path of attribute
        patterns from its joint posterior (forward filtering, backward sampling), so that the
        changes between time points within a set are draws too.

        Parameters
        ----------
        data : DataFrame or array-like
            Responses at all time points, as for :func:`~flexpydcm.fit`.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        method : {"EAP", "PV"}
            Posterior probabilities or plausible values.
        n_draws : int, default 5
            Number of plausible values per person (``"PV"`` only).
        key : JAX PRNG key, optional
            E.g. ``jax.random.key(0)``; required for ``"PV"`` and only used by it.

        Returns
        -------
        DataFrame
            One row per person (the index of ``data``) and columns (``time``, ``attribute``),
            for ``"PV"`` (``draw``, ``time``, ``attribute``) with 0/1 values.
        """
        check_x64()
        if method not in ("EAP", "PV"):
            raise SpecificationError(f"Unknown method={method!r}; use 'EAP' or 'PV'.")
        check_plausible_arguments(method, n_draws, key)
        responses, observed, index = prepare_responses(self.spec, data, item_names=item_names)
        problem = build_problem(self.spec, self._design, responses, observed)
        log_p, log_1mp, log_initial, log_transition = self._log_parameters()
        emission = _core.time_log_likelihoods(
            jnp.asarray(log_p), jnp.asarray(log_1mp), problem.X, problem.W
        )
        if key is not None:  # method="PV"
            return plausible_path_frame(
                emission,
                log_initial,
                log_transition,
                self._design.patterns,
                n_draws=n_draws,
                key=key,
                index=index,
                times=self.spec.times,
                attribute_names=self.spec.attribute_names,
            )
        posterior = np.asarray(_forward_backward(emission, log_initial, log_transition)[0])
        mastery = posterior @ self._design.patterns  # (N, T, K)
        columns = pd.MultiIndex.from_product(
            [self.spec.times, self.spec.attribute_names], names=["time", "attribute"]
        )
        return pd.DataFrame(mastery.reshape(len(mastery), -1), index=index, columns=columns)


@dataclass(frozen=True, eq=False, repr=False)
class LongitudinalFitResult(ExplainsUnsupported, JSONResult, _LongitudinalTables):
    """Result of fitting a longitudinal (hidden Markov) model by EM.

    See :meth:`flexpydcm.Model.longitudinal`.
    """

    _unsupported = LONGITUDINAL_EM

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
    attribute_transition_params: pd.DataFrame | None = field(default=None, kw_only=True)
    """For ``transitions="independent"``: the learning (``param`` ``"learn"``,
    :math:`P_k(0 \to 1)`) and forgetting (``"forget"``, :math:`P_k(1 \to 0)`) probability of
    every attribute, with columns ``from_time``, ``to_time`` (``"*"`` when homogeneous),
    ``attribute``, ``param``, ``estimate`` and ``se`` (delta method; NaN for a forgetting
    probability fixed at 0). ``None`` otherwise."""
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
    if spec.no_forgetting or spec.transition_kind != "unrestricted" or spec.homogeneous:
        raise SpecificationError("VB does not support restricted transitions yet; use EM.")
    if method.logit_prior == "normal" and any(model.link == "logit" for _, model in spec.items):
        raise SpecificationError(
            "VB(logit_prior='normal') does not support longitudinal models yet; use 'beta'."
        )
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
class LongitudinalVBFitResult(ExplainsUnsupported, JSONResult, _LongitudinalTables):
    """Result of fitting a longitudinal (hidden Markov) model by variational Bayes.

    See :meth:`flexpydcm.Model.longitudinal` and :class:`flexpydcm.VB`. ``item_class_probs``,
    ``initial_probs`` and ``transition_probs`` are posterior means.
    """

    _unsupported = LONGITUDINAL_VB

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
