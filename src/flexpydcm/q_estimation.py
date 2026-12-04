"""Estimation of the Q-matrix from the responses (Shell layer)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from flexpydcm import _qvb
from flexpydcm._data import prepare_responses
from flexpydcm._design import attribute_patterns
from flexpydcm._precision import check_x64
from flexpydcm.errors import SpecificationError
from flexpydcm.items import DINA
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior, DirichletPrior

__all__ = [
    "QMatrixEstimate",
    "StochasticVB",
    "StochasticVBEstimate",
    "align_q_matrix",
    "estimate_q_matrix",
]

_run = jax.jit(_qvb.run, static_argnames=("n_iter", "n_discard", "batch_size", "complete"))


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


def estimate_q_matrix(
    data: Any,
    *,
    n_attributes: int,
    method: StochasticVB,
    initial_q: Any = None,
    item_names: Sequence[str] | None = None,
    attribute_names: Iterable[Any] | None = None,
) -> StochasticVBEstimate:
    """Estimate the Q-matrix of the DINA model from the responses.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing.
    n_attributes : int
        Number of attributes.
    method : StochasticVB
        Estimation method and its settings (Oka & Okada, 2023).
    initial_q : DataFrame or array-like, shape (n_items, n_attributes), optional
        Initial Q-matrix of every run; default: a random non-zero q-vector for every item,
        different in every run.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    attribute_names : iterable, optional
        Attribute names; default ``A1, A2, ...``.

    Returns
    -------
    StochasticVBEstimate

    Raises
    ------
    PrecisionError
        If ``jax_enable_x64`` is disabled.
    SpecificationError
        If an argument is invalid.
    """
    check_x64()
    if not isinstance(method, StochasticVB):
        raise SpecificationError(f"method must be StochasticVB, got {type(method).__name__}.")
    if isinstance(n_attributes, bool) or not isinstance(n_attributes, int | np.integer):
        raise SpecificationError(f"n_attributes must be an integer, got {n_attributes!r}.")
    if n_attributes < 1:
        raise SpecificationError(f"n_attributes must be at least 1, got {n_attributes}.")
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
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)

    patterns = attribute_patterns(n_attributes)
    candidates = patterns[patterns.sum(axis=1) > 0]
    keys = jax.random.split(jax.random.key(method.seed), method.n_runs + 1)
    if initial_q is None:
        rows = jax.random.randint(keys[0], (method.n_runs, n_items), 0, len(candidates))
        starts = candidates[np.asarray(rows)]
    else:
        start = np.asarray(initial_q)
        if start.shape != (n_items, n_attributes) or not np.isin(start, (0, 1)).all():
            raise SpecificationError(
                f"initial_q must be a {n_items} x {n_attributes} matrix of 0 and 1."
            )
        starts = np.tile(start, (method.n_runs, 1, 1))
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
