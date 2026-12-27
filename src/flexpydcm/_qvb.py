r"""Kernel of the Q-matrix estimation of Oka & Okada (2023) (functional core).

The Q-matrix of the DINA model is treated as a model structure and chosen to maximise the
marginal likelihood, with the evidence lower bound of mean-field variational Bayes in its place
and mini-batches of persons as the source of the variation that lets the search leave poor
Q-matrices. One iteration, given :math:`Q^{t-1}`:

1. draw a mini-batch of :math:`S` persons, uniformly with replacement;
2. maximise the evidence lower bound of the DINA model with :math:`Q^{t-1}` on the mini-batch
   (:func:`flexpydcm._core.cavi`);
3. fix the posterior means :math:`\hat g_j`, :math:`1 - \hat s_j` and the most probable
   attribute pattern :math:`\hat\alpha_i` of every person in the mini-batch;
4. for every item and every non-zero q-vector :math:`\epsilon_h`, with
   :math:`\eta_{ih} = \prod_k \hat\alpha_{ik}^{\epsilon_{hk}}`,

   .. math::

       \log p(x_j \mid \epsilon_h) = \sum_i w_{ij}\Bigl\{\eta_{ih}\bigl[x_{ij}\log(1-\hat s_j)
           + (1-x_{ij})\log \hat s_j\bigr] + (1-\eta_{ih})\bigl[x_{ij}\log \hat g_j
           + (1-x_{ij})\log(1-\hat g_j)\bigr]\Bigr\};

5. set the q-vector of item :math:`j` in :math:`Q^t` to the maximiser.

The prior of Oka & Okada, :math:`q_{jk} \sim \mathrm{Bernoulli}(\gamma_{jk})` with
:math:`\gamma_{jk} \sim \mathrm{Beta}(1, 1)`, gives every q-vector the same prior probability, so
the posterior mode in step 5 is the maximiser of the likelihood. The Q-matrices after a burn-in
are averaged (Polyak & Juditsky, 1992).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from flexpydcm import _core

__all__ = ["RunOutput", "candidate_ideal_responses", "run", "update_q"]

START_WEIGHT = 10.0
"""Weight, in observations, of the starting values of the item probabilities."""
START_GUESSING = 0.2
"""Starting success probability without the required attributes; with them, one minus it."""


class RunOutput(NamedTuple):
    """Result of :func:`run`."""

    mean_q: Array
    """Average of the Q-matrices after the burn-in, shape (J, K)."""
    mean_elbo: Array
    """Average evidence lower bound of the mini-batches after the burn-in."""
    last_q: Array
    """Q-matrix of the last iteration, shape (J, K)."""


def candidate_ideal_responses(patterns: Array, candidates: Array) -> Array:
    r""":math:`\eta_{hl} = \prod_k \alpha_{lk}^{\epsilon_{hk}}`, shape (n_candidates, L)."""
    return jnp.all(patterns[None, :, :] >= candidates[:, None, :], axis=-1).astype(patterns.dtype)


def _problem(X: Array, W: Array, H: Array, patterns: Array) -> _core.Problem:
    """Problem with the fields that :func:`flexpydcm._core.cavi` reads; the others are empty."""
    empty = jnp.zeros(())
    fields: dict[str, Any] = dict.fromkeys(_core.Problem._fields, empty)
    fields["regression"] = None
    fields.update(
        X=X,
        W=W,
        H=H,
        patterns=patterns,
        class_mask=jnp.ones(patterns.shape[0], dtype=bool),
        group=jnp.zeros(X.shape[0], dtype=int),
    )
    return _core.Problem(**fields)


def update_q(
    q: Array,
    X: Array,
    W: Array,
    patterns: Array,
    candidates: Array,
    *,
    prior_a: float | Array,
    prior_b: float | Array,
    prior_dirichlet: float | Array,
    tol: float | Array,
    max_iter: int | Array,
    complete: bool = False,
) -> tuple[Array, Array]:
    """Apply steps 2 to 5 of one iteration (module docstring) to the responses ``X``.

    Parameters
    ----------
    q : Array, shape (J, K)
        Current Q-matrix, as floats.
    X, W : Array, shape (S, J)
        Responses (missing set to 0) and the observed-entry mask.
    patterns : Array, shape (L, K)
        Attribute patterns of the classes.
    candidates : Array, shape (2**K - 1, K)
        Non-zero q-vectors.

    Returns
    -------
    q_new : Array, shape (J, K)
    elbo : Array, scalar
        Maximised evidence lower bound with ``q``.
    """
    n_items, n_classes = q.shape[0], patterns.shape[0]
    eta = candidate_ideal_responses(patterns, q)  # (J, L)
    H = jnp.stack([1 - eta, eta], axis=-1)
    start = jnp.tile(jnp.array([START_GUESSING, 1 - START_GUESSING]), (n_items, 1))
    dirichlet0 = jnp.full((1, n_classes), prior_dirichlet)  # one population
    out = _core.cavi(
        _problem(X, W, H, patterns),
        1 + START_WEIGHT * start,
        1 + START_WEIGHT * (1 - start),
        dirichlet0 + X.shape[0] / n_classes,
        prior_a=prior_a,
        prior_b=prior_b,
        prior_dirichlet=dirichlet0,
        tol=tol,
        max_iter=max_iter,
        complete=complete,
    )
    mean = out.beta_a / (out.beta_a + out.beta_b)
    log_g, log_1mg = jnp.log(mean[:, :1]), jnp.log1p(-mean[:, :1])
    log_1ms, log_s = jnp.log(mean[:, 1:]), jnp.log1p(-mean[:, 1:])
    membership = jax.nn.one_hot(jnp.argmax(out.posterior, axis=1), n_classes, dtype=X.dtype)
    eta_candidates = candidate_ideal_responses(patterns, candidates)  # (C, L)
    total = W.T @ membership  # (J, L)
    correct = (W * X).T @ membership
    n_all, r_all = total.sum(axis=1, keepdims=True), correct.sum(axis=1, keepdims=True)
    n_1, r_1 = total @ eta_candidates.T, correct @ eta_candidates.T  # (J, C)
    loglik = (
        r_1 * log_1ms
        + (n_1 - r_1) * log_s
        + (r_all - r_1) * log_g
        + (n_all - n_1 - r_all + r_1) * log_1mg
    )
    return candidates[jnp.argmax(loglik, axis=1)], out.elbo


def run(
    key: Array,
    q0: Array,
    X: Array,
    W: Array,
    patterns: Array,
    candidates: Array,
    *,
    n_iter: int,
    n_discard: int,
    batch_size: int,
    prior_a: float | Array,
    prior_b: float | Array,
    prior_dirichlet: float | Array,
    tol: float | Array,
    max_iter: int | Array,
    complete: bool = False,
) -> RunOutput:
    """Run ``n_iter`` iterations from ``q0`` and average those after the first ``n_discard``.

    ``n_iter``, ``n_discard``, ``batch_size`` and ``complete`` are static under ``jax.jit``.
    """
    n_persons = X.shape[0]

    def step(q: Array, inputs: tuple[Array, Array]) -> tuple[Array, tuple[Array, Array]]:
        subkey, keep = inputs
        rows = jax.random.randint(subkey, (batch_size,), 0, n_persons)
        q_new, elbo = update_q(
            q,
            X[rows],
            W[rows],
            patterns,
            candidates,
            prior_a=prior_a,
            prior_b=prior_b,
            prior_dirichlet=prior_dirichlet,
            tol=tol,
            max_iter=max_iter,
            complete=complete,
        )
        return q_new, (keep * q_new, keep * elbo)

    keep = (jnp.arange(n_iter) >= n_discard).astype(X.dtype)
    last_q, (q_sum, elbo_sum) = jax.lax.scan(step, q0, (jax.random.split(key, n_iter), keep))
    n_kept = n_iter - n_discard
    return RunOutput(q_sum.sum(axis=0) / n_kept, elbo_sum.sum() / n_kept, last_q)
