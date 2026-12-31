r"""Asymptotic covariance of maximum likelihood estimates by automatic differentiation.

With the observed information :math:`H = -\nabla^2_\theta \ell(\hat\theta)` and the outer
product of the per-person scores :math:`I = \sum_i s_i s_i^\top`,
:math:`s_i = \nabla_\theta \log L_i(\hat\theta)`:

.. math::

    V_{\text{hessian}} = H^{+}, \qquad V_{\text{opg}} = I^{+}, \qquad
    V_{\text{sandwich}} = H^{+} I H^{+}

(White, 1982; for DCMs Philipp, Strobl, de la Torre & Zeileis, 2018; Liu, Xin, Andersson &
Tian, 2019), with Moore-Penrose inverses.

With sampling weights :math:`w_i` the estimate solves :math:`\sum_i w_i s_i(\hat\theta) = 0` and
:math:`H` is the information of :math:`\sum_i w_i \log L_i`. The sandwich is then the design-based
(linearization) covariance of a sample drawn with unequal probabilities (Binder, 1983),

.. math::

    V_{\text{sandwich}} = H^{+} \Bigl(\sum_i w_i^2 s_i s_i^\top\Bigr) H^{+},

which does not change when all weights are multiplied by a constant. :math:`H^{+}` and
:math:`V_{\text{opg}} = (\sum_i w_i s_i s_i^\top)^{+}` are those of data with row :math:`i` repeated
:math:`w_i` times: valid for frequency weights only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "BATCH_VALUES",
    "SCORE_BATCH",
    "SEMethod",
    "batch_size",
    "covariance",
    "observed_information",
    "person_scores",
]

SEMethod = Literal["hessian", "opg", "sandwich"]

SCORE_BATCH = 32
"""Largest number of parameters whose derivatives are computed together."""

BATCH_VALUES = 2**27
"""Values (1 GiB of float64) that one array of the likelihood may take over a batch."""


def batch_size(n_values: int | None) -> int:
    """Return the number of parameters to differentiate together.

    Forward-mode differentiation along ``b`` directions keeps ``b`` copies of every
    intermediate array of the likelihood. ``n_values`` is the size of the largest of them
    (persons x classes, times the number of time points for a longitudinal model); the batch
    is at most ``SCORE_BATCH`` and small enough that ``b * n_values <= BATCH_VALUES``, so the
    memory does not grow with the number of parameters. ``None`` gives ``SCORE_BATCH``.
    """
    if n_values is None:
        return SCORE_BATCH
    return int(max(1, min(SCORE_BATCH, BATCH_VALUES // max(n_values, 1))))


def person_scores(
    person_logliks: Callable[[jax.Array], jax.Array],
    theta: jax.Array,
    *,
    n_values: int | None = None,
) -> np.ndarray:
    """Per-person scores, shape (n_persons, n_free_params), by forward-mode derivatives.

    ``person_logliks`` maps the free parameters to the log-likelihood of every person. The
    columns are computed ``batch_size(n_values)`` at a time.
    """
    batch = batch_size(n_values)

    @jax.jit
    def columns(point: jax.Array) -> jax.Array:
        directions = jnp.eye(point.shape[0])
        derivatives: jax.Array = jax.lax.map(
            lambda direction: jax.jvp(person_logliks, (point,), (direction,))[1],
            directions,
            batch_size=batch,
        )
        return derivatives

    return np.asarray(columns(theta)).T


def observed_information(
    log_likelihood: Callable[[jax.Array], jax.Array],
    theta: jax.Array,
    *,
    n_values: int | None = None,
) -> np.ndarray:
    r"""Observed information :math:`H = -\nabla^2_\theta \ell(\theta)`, forward over reverse.

    Column :math:`k` is the directional derivative of the gradient along the unit vector
    :math:`e_k`, :math:`H e_k = -\partial_{e_k} \nabla_\theta \ell(\theta)`. The columns are
    computed ``batch_size(n_values)`` at a time: differentiating along all directions at once
    (as ``jax.hessian`` does) keeps one copy of every intermediate array of the likelihood per
    parameter, n_free_params x N x L values.
    """
    batch = batch_size(n_values)
    gradient = jax.grad(lambda values: -log_likelihood(values))

    @jax.jit
    def columns(point: jax.Array) -> jax.Array:
        directions = jnp.eye(point.shape[0])
        derivatives: jax.Array = jax.lax.map(
            lambda direction: jax.jvp(gradient, (point,), (direction,))[1],
            directions,
            batch_size=batch,
        )
        return derivatives

    return np.asarray(columns(theta)).T


def covariance(
    log_likelihood: Callable[[jax.Array], jax.Array],
    person_logliks: Callable[[jax.Array], jax.Array],
    theta: np.ndarray,
    kind: SEMethod,
    *,
    n_values: int | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    r"""Return :math:`H^{+}`, :math:`I^{+}` or :math:`H^{+} I H^{+}` at ``theta``.

    Parameters
    ----------
    log_likelihood : callable
        Maps the free parameters to the log-likelihood :math:`\ell(\theta)`.
    person_logliks : callable
        Maps the free parameters to :math:`\log L_i(\theta)` of every person, shape (N,).
    theta : ndarray
        The estimate :math:`\hat\theta`.
    kind : {"hessian", "opg", "sandwich"}
    n_values : int, optional
        Size of the largest intermediate array of the likelihood (persons x classes), which
        bounds the number of parameters differentiated together (see :func:`batch_size`).
    weights : ndarray, shape (N,), optional
        Sampling weights :math:`w_i`, already applied in ``log_likelihood`` and not in
        ``person_logliks``. The outer product is :math:`\sum_i w_i^2 s_i s_i^\top` for
        ``"sandwich"`` and :math:`\sum_i w_i s_i s_i^\top` for ``"opg"`` (see the module).
    """
    estimate = jnp.asarray(theta)
    hessian_inverse = None
    if kind in ("hessian", "sandwich"):
        hessian = observed_information(log_likelihood, estimate, n_values=n_values)
        hessian_inverse = np.linalg.pinv(np.asarray(hessian), hermitian=True)
        if kind == "hessian":
            return hessian_inverse
    scores = person_scores(person_logliks, estimate, n_values=n_values)
    if weights is None:
        outer = scores.T @ scores
    else:
        multiplier = weights**2 if kind == "sandwich" else weights
        outer = scores.T @ (multiplier[:, None] * scores)
    if hessian_inverse is None:
        return np.linalg.pinv(outer, hermitian=True)
    sandwich = hessian_inverse @ outer @ hessian_inverse
    return np.asarray(0.5 * (sandwich + sandwich.T), dtype=float)
