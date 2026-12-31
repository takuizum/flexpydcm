"""Estimation of the Q-matrix from the responses (Shell layer)."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from flexpydcm import _factor, _qpenalized, _qvb
from flexpydcm._data import prepare_responses
from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm._polars import frame_to_pandas, q_to_pandas
from flexpydcm._precision import check_x64
from flexpydcm.errors import SpecificationError
from flexpydcm.items import DINA
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior, DirichletPrior

__all__ = [
    "FactorLoading",
    "FactorLoadingEstimate",
    "PenalizedEM",
    "PenalizedEMEstimate",
    "QMatrixEstimate",
    "StochasticVB",
    "StochasticVBEstimate",
    "align_q_matrix",
    "estimate_q_matrix",
]

_run = jax.jit(_qvb.run, static_argnames=("n_iter", "n_discard", "batch_size", "complete"))
_penalized_em = jax.jit(_qpenalized.penalized_em, static_argnames=("n_sweeps", "complete"))

Penalty = Literal["lasso", "scad", "truncated_lasso"]
_PENALTY_IDS = {
    "lasso": _qpenalized.LASSO,
    "scad": _qpenalized.SCAD,
    "truncated_lasso": _qpenalized.TRUNCATED,
}
DEFAULT_PENALTY_WEIGHTS = (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08)
"""Default grid of the penalty weight."""
MAX_PENALIZED_ATTRIBUTES = 8
"""Largest number of attributes of :class:`PenalizedEM` (256 coefficients per item)."""
START_GUESSING = 0.2
"""Success probability without attributes at the starting values; with them, one minus it."""


@dataclass(frozen=True)
class PenalizedEM:
    r"""Settings of the Q-matrix estimation by penalised likelihood (Chen et al., 2015).

    Every item follows the saturated logit model over all attributes and the Q-matrix is read
    from the non-zero coefficients of the maximiser of

    .. math::

        \ell(\beta, \pi) - N \sum_j \sum_{s \ne \emptyset} p_\lambda(|\beta_{js}|)

    (:mod:`flexpydcm._qpenalized`): item :math:`j` requires attribute :math:`k` when the
    coefficient of a main effect or an interaction that contains :math:`\alpha_k` is not zero.
    For every :math:`\lambda` in ``penalty_weights`` the model is fitted from ``n_starts``
    starting values, with the lasso and then, from the lasso solution, with ``penalty``; the
    best solution is refitted without a penalty on its non-zero coefficients, and the
    :math:`\lambda` with the smallest

    .. math::

        \mathrm{BIC} = -2\ell + \log N\,(\#\{\beta_{js} \ne 0\} + 2^K - 1)

    is selected. The model does not assume the DINA model: it applies to any item model with a
    logit link, at the price of :math:`2^K` coefficients per item.

    The starting values are random (the model is symmetric in the attributes, and EM does not
    leave a symmetric start): the result depends on ``seed`` and is the same for the same
    ``seed``.

    Parameters
    ----------
    seed : int
        Seed of the starting values.
    penalty : {"scad", "lasso", "truncated_lasso"}
        SCAD (Fan & Li, 2001), the lasso (both in Chen et al., 2015) or the truncated lasso
        (Xu & Shang, 2018).
    penalty_weights : sequence of float
        Grid of :math:`\lambda`.
    scad_shape : float
        :math:`a > 2` of SCAD.
    truncation : float
        :math:`\tau > 0` of the truncated lasso.
    n_starts : int
        Number of starting values; ignored when ``initial_q`` is given.
    tol, max_iter : float, int
        Convergence when the largest change of the item and class probabilities is below
        ``tol``.
    """

    seed: int
    penalty: Penalty = "scad"
    penalty_weights: Sequence[float] = DEFAULT_PENALTY_WEIGHTS
    scad_shape: float = 3.7
    truncation: float = 1.0
    n_starts: int = 5
    tol: float = 1e-6
    max_iter: int = 2000

    def __post_init__(self) -> None:
        """Validate settings."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int | np.integer):
            raise SpecificationError(f"seed must be an integer, got {self.seed!r}.")
        if self.penalty not in get_args(Penalty):
            raise SpecificationError(
                f"Unknown penalty={self.penalty!r}; use 'scad', 'lasso' or 'truncated_lasso'."
            )
        weights = tuple(float(weight) for weight in self.penalty_weights)
        if not weights or not all(weight > 0 for weight in weights):
            raise SpecificationError("penalty_weights must be positive and not empty.")
        object.__setattr__(self, "penalty_weights", weights)
        if not self.scad_shape > 2:
            raise SpecificationError(f"scad_shape must exceed 2, got {self.scad_shape}.")
        if not self.truncation > 0:
            raise SpecificationError(f"truncation must be positive, got {self.truncation}.")
        if self.n_starts < 1 or self.max_iter < 1:
            raise SpecificationError("n_starts and max_iter must be at least 1.")
        if not self.tol > 0:
            raise SpecificationError(f"tol must be positive, got {self.tol}.")


@dataclass(frozen=True)
class StochasticVB:
    r"""Settings of the Q-matrix estimation of Oka & Okada (2023) for the DINA model.

    Every iteration draws a mini-batch of persons, fits the DINA model with the current
    Q-matrix by variational Bayes (Yamaguchi & Okada, 2020) and replaces the q-vector of every
    item by the one with the largest likelihood at the estimated guessing and slip
    probabilities and attribute patterns; the Q-matrices after a burn-in are averaged and
    rounded, and the run with the largest average evidence lower bound is returned. See
    :mod:`flexpydcm._qvb`.

    The mini-batches and the initial Q-matrices are random: the result depends on ``seed``
    and is the same for the same ``seed``.

    Parameters
    ----------
    seed : int
        Seed of the mini-batches and the initial Q-matrices.
    n_runs : int
        Number of runs, each from its own initial Q-matrix.
    n_iter : int
        Iterations per run.
    n_discard : int
        Iterations at the start of a run left out of the average.
    batch_size : int
        Persons per mini-batch, drawn with replacement.
    tol, max_iter : float, int
        Convergence criterion and iteration limit of variational Bayes on a mini-batch.
    item_prior : BetaPrior
        Prior on the guessing and the success (one minus slip) probabilities.
    class_prior : DirichletPrior
        Prior on the latent class proportions.
    """

    seed: int
    n_runs: int = 10
    n_iter: int = 550
    n_discard: int = 50
    batch_size: int = 300
    tol: float = 1e-5
    max_iter: int = 1000
    item_prior: BetaPrior = field(default_factory=BetaPrior)
    class_prior: DirichletPrior = field(default_factory=DirichletPrior)

    def __post_init__(self) -> None:
        """Validate settings."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int | np.integer):
            raise SpecificationError(f"seed must be an integer, got {self.seed!r}.")
        if self.n_runs < 1 or self.batch_size < 1 or self.max_iter < 1:
            raise SpecificationError("n_runs, batch_size and max_iter must be at least 1.")
        if not 0 <= self.n_discard < self.n_iter:
            raise SpecificationError(
                f"n_discard must be in [0, n_iter), got {self.n_discard} with n_iter={self.n_iter}."
            )
        if not self.tol > 0:
            raise SpecificationError(f"tol must be positive, got {self.tol}.")
        if not isinstance(self.item_prior, BetaPrior):
            raise SpecificationError("item_prior must be a BetaPrior.")
        if not isinstance(self.class_prior, DirichletPrior):
            raise SpecificationError("class_prior must be a DirichletPrior.")


LoadingCriterion = Literal["row_mean", "column_mean"]
LoadingCorrelation = Literal["tetrachoric", "pearson"]


@dataclass(frozen=True)
class FactorLoading:
    r"""Settings of the discrete factor loading method (Wang, Song & Ding, 2018).

    The Q-matrix is the dichotomised pattern of the loadings of an exploratory factor analysis
    with as many factors as attributes: tetrachoric correlations of the items, unweighted
    least squares extraction and the oblique quartimin rotation (:mod:`flexpydcm._factor`),
    then :math:`q_{jk} = 1` when the loading :math:`\lambda_{jk}` reaches the cut-off. With
    one attribute every item requires it. The method is deterministic and fast, and its result
    is a starting point for the validation of the Q-matrix rather than a final estimate.

    Parameters
    ----------
    criterion : {"row_mean", "column_mean"} or float
        Cut-off of the loadings: the mean loading of the item (``"row_mean"``, the default of
        R cdmTools' ``estQ(criterion = "row")``), the mean loading of the factor
        (``"column_mean"``) or a number in (0, 1).
    correlation : {"tetrachoric", "pearson"}
        Correlations of the items.
    """

    criterion: LoadingCriterion | float = "row_mean"
    correlation: LoadingCorrelation = "tetrachoric"

    def __post_init__(self) -> None:
        """Validate settings."""
        if isinstance(self.criterion, str):
            if self.criterion not in get_args(LoadingCriterion):
                raise SpecificationError(
                    f"Unknown criterion={self.criterion!r}; use 'row_mean', 'column_mean' or "
                    "a number in (0, 1)."
                )
        elif not 0.0 < self.criterion < 1.0:
            raise SpecificationError(f"criterion must be in (0, 1), got {self.criterion}.")
        if self.correlation not in get_args(LoadingCorrelation):
            raise SpecificationError(
                f"Unknown correlation={self.correlation!r}; use 'tetrachoric' or 'pearson'."
            )


@dataclass(frozen=True)
class QMatrixEstimate:
    """Result of :func:`estimate_q_matrix`.

    Attributes
    ----------
    q_matrix : DataFrame
        Estimated Q-matrix: items as the index, attributes as the columns. The attributes are
        identified up to their order (see :func:`align_q_matrix`).
    """

    q_matrix: pd.DataFrame


@dataclass(frozen=True)
class StochasticVBEstimate(QMatrixEstimate):
    """Result of :func:`estimate_q_matrix` with :class:`StochasticVB`.

    Attributes
    ----------
    q_matrix : DataFrame
        Estimated Q-matrix. An item without attributes is one that the attributes do not
        explain.
    mean_q : DataFrame
        Average of the Q-matrices over the retained iterations of the selected run;
        ``q_matrix`` rounds it.
    elbo : ndarray, shape (n_runs,)
        Average evidence lower bound of the mini-batches over the retained iterations.
    run : int
        Index of the selected run, the one with the largest ``elbo``.
    """

    mean_q: pd.DataFrame
    elbo: np.ndarray
    run: int

    def __repr__(self) -> str:
        """Show the estimated Q-matrix."""
        return f"StochasticVBEstimate (run {self.run} of {len(self.elbo)})\n{self.q_matrix}"


@dataclass(frozen=True)
class PenalizedEMEstimate(QMatrixEstimate):
    """Result of :func:`estimate_q_matrix` with :class:`PenalizedEM`.

    Attributes
    ----------
    q_matrix : DataFrame
        Estimated Q-matrix at the selected penalty weight. An item without attributes has no
        non-zero coefficient besides its intercept.
    coefficients : DataFrame
        Coefficients of the refit without a penalty: items as the index and the terms as the
        columns (``intercept``, ``A1``, ..., ``A1:A2``, ...); zero where not selected.
    class_probs : Series
        Class proportions of the refit, indexed by the attribute pattern.
    path : DataFrame
        One row per penalty weight: ``penalty_weight``, ``n_nonzero`` (non-zero coefficients),
        ``loglik`` (of the refit), ``bic``, ``converged`` and ``selected``.
    penalty_weight : float
        The selected penalty weight.
    loglik, bic : float
        Log-likelihood and BIC of the refit at the selected penalty weight.
    """

    coefficients: pd.DataFrame
    class_probs: pd.Series
    path: pd.DataFrame
    penalty_weight: float
    loglik: float
    bic: float

    def __repr__(self) -> str:
        """Show the estimated Q-matrix."""
        return (
            f"PenalizedEMEstimate (penalty weight {self.penalty_weight:g}, "
            f"BIC {self.bic:.2f})\n{self.q_matrix}"
        )


@dataclass(frozen=True)
class FactorLoadingEstimate(QMatrixEstimate):
    """Result of :func:`estimate_q_matrix` with :class:`FactorLoading`.

    Attributes
    ----------
    q_matrix : DataFrame
        Estimated Q-matrix. The attributes are the factors, by decreasing sum of squared
        loadings.
    loadings : DataFrame
        Rotated (pattern) loadings: items as the index, attributes as the columns.
    communalities : Series
        One minus the uniqueness of every item.
    factor_correlation : DataFrame
        Correlations of the factors.
    """

    loadings: pd.DataFrame
    communalities: pd.Series
    factor_correlation: pd.DataFrame


def align_q_matrix(q_matrix: Any, reference: Any) -> tuple[Any, np.ndarray]:
    """Reorder the attributes of a Q-matrix to agree with a reference as far as possible.

    The order of the attributes of an estimated Q-matrix is arbitrary. The columns are
    permuted to maximise the number of entries equal to those of ``reference`` (an assignment
    problem).

    Parameters
    ----------
    q_matrix, reference : DataFrame or array-like, shape (n_items, n_attributes)
        Rows in the same order.

    Returns
    -------
    aligned : DataFrame or ndarray
        ``q_matrix`` with its columns reordered; a DataFrame takes the column names of
        ``reference`` (when that is a DataFrame).
    order : ndarray of int, shape (n_attributes,)
        ``aligned[:, k]`` is column ``order[k]`` of ``q_matrix``.

    Raises
    ------
    SpecificationError
        If the shapes differ.
    """
    q_matrix, reference = q_to_pandas(q_matrix), q_to_pandas(reference)
    values, target = np.asarray(q_matrix), np.asarray(reference)
    if values.ndim != 2 or values.shape != target.shape:
        raise SpecificationError(
            f"q_matrix and reference must be matrices of the same shape, got {values.shape} "
            f"and {target.shape}."
        )
    agreement = (target[:, :, None] == values[:, None, :]).sum(axis=0)  # reference x estimated
    _, order = linear_sum_assignment(agreement, maximize=True)
    if isinstance(q_matrix, pd.DataFrame):
        aligned = q_matrix.iloc[:, order]
        if isinstance(reference, pd.DataFrame):
            aligned = aligned.set_axis(reference.columns, axis=1)
        return aligned, order
    return values[:, order], order


def prepare_exploratory(
    data: Any,
    n_attributes: Any,
    *,
    item_names: Sequence[str] | None,
    attribute_names: Iterable[Any] | None,
) -> tuple[Model, np.ndarray, np.ndarray, pd.Index]:
    """Validate the data and the number of attributes of a model without a Q-matrix.

    Returns
    -------
    spec : Model
        DINA model of all items with a Q-matrix of ones, which holds the names.
    responses, observed, index
        See :func:`flexpydcm._data.prepare_responses`.
    """
    if isinstance(n_attributes, bool) or not isinstance(n_attributes, int | np.integer):
        raise SpecificationError(f"n_attributes must be an integer, got {n_attributes!r}.")
    if n_attributes < 1:
        raise SpecificationError(f"n_attributes must be at least 1, got {n_attributes}.")
    data = frame_to_pandas(data)
    if isinstance(data, pd.DataFrame):
        names: Sequence[str] | None = [str(column) for column in data.columns]
    else:
        names = item_names
    n_items = np.shape(data)[1] if np.ndim(data) == 2 else 0
    if n_items == 0:
        raise SpecificationError("data must have persons as rows and items as columns.")
    spec = Model.uniform(
        DINA(),
        q_matrix=np.ones((n_items, n_attributes), dtype=int),
        items=names,
        attribute_names=attribute_names,
    )
    return spec, *prepare_responses(spec, data, item_names=item_names)


def check_initial_q(initial_q: Any, spec: Model) -> np.ndarray:
    """Return ``initial_q`` as an array of 0 and 1 with the shape of ``spec.q_matrix``."""
    start = np.asarray(q_to_pandas(initial_q))
    n_items, n_attributes = spec.q_matrix.shape
    if start.shape != (n_items, n_attributes) or not np.isin(start, (0, 1)).all():
        raise SpecificationError(
            f"initial_q must be a {n_items} x {n_attributes} matrix of 0 and 1."
        )
    return start


def estimate_q_matrix(
    data: Any,
    *,
    n_attributes: int,
    method: StochasticVB | PenalizedEM | FactorLoading,
    initial_q: Any = None,
    item_names: Sequence[str] | None = None,
    attribute_names: Iterable[Any] | None = None,
) -> StochasticVBEstimate | PenalizedEMEstimate | FactorLoadingEstimate:
    """Estimate the Q-matrix from the responses.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing.
    n_attributes : int
        Number of attributes.
    method : StochasticVB, PenalizedEM or FactorLoading
        Estimation method and its settings: :class:`StochasticVB` for the DINA model (Oka &
        Okada, 2023), :class:`PenalizedEM` for the saturated logit model (Chen et al., 2015),
        :class:`FactorLoading` for the dichotomised factor loadings (Wang et al., 2018).
    initial_q : DataFrame or array-like, shape (n_items, n_attributes), optional
        Initial Q-matrix. Default: random, different in every run or start. Not used by
        :class:`FactorLoading`.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    attribute_names : iterable, optional
        Attribute names; default ``A1, A2, ...``.

    Returns
    -------
    StochasticVBEstimate, PenalizedEMEstimate or FactorLoadingEstimate
        Each is a :class:`QMatrixEstimate` with ``q_matrix``.

    Raises
    ------
    PrecisionError
        If ``jax_enable_x64`` is disabled.
    SpecificationError
        If an argument is invalid.
    """
    check_x64()
    if not isinstance(method, StochasticVB | PenalizedEM | FactorLoading):
        raise SpecificationError(
            "method must be StochasticVB, PenalizedEM or FactorLoading, got "
            f"{type(method).__name__}."
        )
    spec, responses, observed, _ = prepare_exploratory(
        data, n_attributes, item_names=item_names, attribute_names=attribute_names
    )
    if isinstance(method, FactorLoading):
        if initial_q is not None:
            raise SpecificationError("FactorLoading does not use initial_q.")
        return _estimate_factor_loading(spec, responses, observed, method)
    start = None if initial_q is None else check_initial_q(initial_q, spec)
    if isinstance(method, PenalizedEM):
        return _estimate_penalized(spec, responses, observed, method, start)
    return _estimate_stochastic_vb(spec, responses, observed, method, start)


def _estimate_stochastic_vb(
    spec: Model,
    responses: np.ndarray,
    observed: np.ndarray,
    method: StochasticVB,
    initial_q: np.ndarray | None,
) -> StochasticVBEstimate:
    n_items, n_attributes = spec.q_matrix.shape
    patterns = attribute_patterns(n_attributes)
    candidates = patterns[patterns.sum(axis=1) > 0]
    keys = jax.random.split(jax.random.key(method.seed), method.n_runs + 1)
    if initial_q is None:
        rows = jax.random.randint(keys[0], (method.n_runs, n_items), 0, len(candidates))
        starts = candidates[np.asarray(rows)]
    else:
        starts = np.tile(initial_q, (method.n_runs, 1, 1))
    outputs = [
        _run(
            key,
            jnp.asarray(start, dtype=float),
            jnp.asarray(responses),
            jnp.asarray(observed),
            jnp.asarray(patterns, dtype=float),
            jnp.asarray(candidates, dtype=float),
            n_iter=method.n_iter,
            n_discard=method.n_discard,
            batch_size=method.batch_size,
            prior_a=float(method.item_prior.a),
            prior_b=float(method.item_prior.b),
            prior_dirichlet=float(method.class_prior.concentration),
            tol=method.tol,
            max_iter=method.max_iter,
            complete=bool(observed.all()),
        )
        for key, start in zip(keys[1:], starts, strict=True)
    ]
    elbo = np.array([float(out.mean_elbo) for out in outputs])
    best = int(np.argmax(elbo))
    mean_q = np.asarray(outputs[best].mean_q)
    index, columns = list(spec.item_names), list(spec.attribute_names)
    return StochasticVBEstimate(
        q_matrix=pd.DataFrame((mean_q >= 0.5).astype(int), index=index, columns=columns),
        mean_q=pd.DataFrame(mean_q, index=index, columns=columns),
        elbo=elbo,
        run=best,
    )


def saturated_terms(n_attributes: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Terms of the saturated model over all attributes.

    Returns
    -------
    design : ndarray, shape (2**K, 2**K)
        :math:`h(\alpha)` of every class (rows as :func:`flexpydcm._design.attribute_patterns`):
        the intercept, the main effects, then the interactions by their order.
    contains : ndarray of bool, shape (2**K, K)
        Whether the term contains the attribute.
    """
    patterns = attribute_patterns(n_attributes)
    subsets = [
        subset
        for size in range(n_attributes + 1)
        for subset in itertools.combinations(range(n_attributes), size)
    ]
    design = np.stack([patterns[:, list(subset)].prod(axis=1) for subset in subsets], axis=1)
    contains = np.array([[k in subset for k in range(n_attributes)] for subset in subsets])
    return design.astype(float), contains


def _starting_coefficients(q: np.ndarray, contains: np.ndarray) -> np.ndarray:
    """Additive starting values: 0.2 without and 0.8 with all attributes of the q-vector."""
    low = np.log(START_GUESSING / (1 - START_GUESSING))
    main = contains.sum(axis=1) == 1
    beta = np.zeros((len(q), len(contains)))
    beta[:, 0] = low
    beta[:, main] = -2 * low * q / np.maximum(q.sum(axis=1, keepdims=True), 1)
    return beta


def _estimate_penalized(
    spec: Model,
    responses: np.ndarray,
    observed: np.ndarray,
    method: PenalizedEM,
    initial_q: np.ndarray | None,
) -> PenalizedEMEstimate:
    n_items, n_attributes = spec.q_matrix.shape
    if n_attributes > MAX_PENALIZED_ATTRIBUTES:
        raise SpecificationError(
            f"PenalizedEM estimates 2**n_attributes coefficients per item and supports at most "
            f"{MAX_PENALIZED_ATTRIBUTES} attributes, got {n_attributes}."
        )
    n_persons = responses.shape[0]
    design, contains = saturated_terms(n_attributes)
    n_classes = len(design)
    if initial_q is None:
        rng = np.random.default_rng(method.seed)
        single = np.eye(n_attributes, dtype=int)
        starts = [
            _starting_coefficients(single[rng.integers(n_attributes, size=n_items)], contains)
            for _ in range(method.n_starts)
        ]
    else:
        starts = [_starting_coefficients(initial_q, contains)]
    uniform = jnp.full(n_classes, -np.log(n_classes))
    everything = jnp.ones((n_items, n_classes), dtype=bool)
    shape = method.truncation if method.penalty == "truncated_lasso" else method.scad_shape

    def em(beta: Any, log_class_probs: Any, active: Any, weight: float, penalty: str) -> Any:
        return _penalized_em(
            jnp.asarray(responses),
            jnp.asarray(observed),
            jnp.asarray(design),
            jnp.asarray(beta),
            log_class_probs,
            active,
            weight=weight,
            shape=shape,
            penalty_id=_PENALTY_IDS[penalty],
            tol=method.tol,
            max_iter=method.max_iter,
            complete=bool(observed.all()),
        )

    rows, refits = [], []
    for weight in method.penalty_weights:
        fits = []
        for start in starts:
            out = em(start, uniform, everything, weight, "lasso")
            if method.penalty != "lasso":
                out = em(out.beta, out.log_class_probs, everything, weight, method.penalty)
            fits.append(out)
        best = max(fits, key=lambda out: float(out.objective))
        support = np.asarray(best.beta) != 0
        support[:, 0] = True
        refit = em(best.beta, best.log_class_probs, jnp.asarray(support), 0.0, "lasso")
        loglik = float(refit.loglik)
        n_nonzero = int(support.sum())
        rows.append(
            {
                "penalty_weight": weight,
                "n_nonzero": n_nonzero,
                "loglik": loglik,
                "bic": -2 * loglik + np.log(n_persons) * (n_nonzero + n_classes - 1),
                "converged": bool(best.converged) and bool(refit.converged),
            }
        )
        refits.append((support, refit))
    path = pd.DataFrame(rows)
    selected = int(np.argmin(path["bic"].to_numpy()))
    path["selected"] = path.index == selected
    support, refit = refits[selected]
    attribute_names = list(spec.attribute_names)
    terms = ["intercept"] + [
        ":".join(name for name, inside in zip(attribute_names, term, strict=True) if inside)
        for term in contains[1:]
    ]
    q = (support[:, 1:, None] & contains[None, 1:, :]).any(axis=1).astype(int)
    return PenalizedEMEstimate(
        q_matrix=pd.DataFrame(q, index=list(spec.item_names), columns=attribute_names),
        coefficients=pd.DataFrame(
            np.asarray(refit.beta) * support, index=list(spec.item_names), columns=terms
        ),
        class_probs=pd.Series(
            np.exp(np.asarray(refit.log_class_probs)),
            index=pattern_labels(attribute_patterns(n_attributes)),
            name="proportion",
        ),
        path=path,
        penalty_weight=float(rows[selected]["penalty_weight"]),
        loglik=float(rows[selected]["loglik"]),
        bic=float(rows[selected]["bic"]),
    )


def _estimate_factor_loading(
    spec: Model, responses: np.ndarray, observed: np.ndarray, method: FactorLoading
) -> FactorLoadingEstimate:
    n_items, n_attributes = spec.q_matrix.shape
    if n_attributes >= n_items:
        raise SpecificationError(
            f"FactorLoading needs fewer attributes than items, got {n_attributes} attributes "
            f"and {n_items} items."
        )
    if method.correlation == "tetrachoric":
        correlation = _factor.tetrachoric(responses, observed)
    else:
        correlation = _factor.pearson(responses, observed)
    unrotated, uniquenesses = _factor.minres(correlation, n_attributes)
    loadings, factor_correlation = _factor.quartimin(unrotated)
    if n_attributes == 1:
        q = np.ones((n_items, 1), dtype=int)
    elif method.criterion == "row_mean":
        q = (loadings >= loadings.mean(axis=1, keepdims=True)).astype(int)
    elif method.criterion == "column_mean":
        q = (loadings >= loadings.mean(axis=0, keepdims=True)).astype(int)
    else:
        q = (loadings >= method.criterion).astype(int)
    index, columns = list(spec.item_names), list(spec.attribute_names)
    return FactorLoadingEstimate(
        q_matrix=pd.DataFrame(q, index=index, columns=columns),
        loadings=pd.DataFrame(loadings, index=index, columns=columns),
        communalities=pd.Series(1 - uniquenesses, index=index, name="communality"),
        factor_correlation=pd.DataFrame(factor_correlation, index=columns, columns=columns),
    )
