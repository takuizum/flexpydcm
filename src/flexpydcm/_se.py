r"""Asymptotic covariance of maximum likelihood estimates by automatic differentiation.

With the observed information :math:`H = -\nabla^2_\theta \ell(\hat\theta)` and the outer
product of the per-person scores :math:`I = \sum_i s_i s_i^\top`,
:math:`s_i = \nabla_\theta \log L_i(\hat\theta)`:

.. math::

    V_{\text{hessian}} = H^{+}, \qquad V_{\text{opg}} = I^{+}, \qquad
    V_{\text{sandwich}} = H^{+} I H^{+}

(White, 1982; for DCMs Philipp, Strobl, de la Torre & Zeileis, 2018; Liu, Xin, Andersson &
Tian, 2019), with Moore-Penrose inverses.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["SCORE_BATCH", "SEMethod", "covariance", "person_scores"]

SEMethod = Literal["hessian", "opg", "sandwich"]

SCORE_BATCH = 32
"""Parameters whose score columns are computed together (bounds the memory to a few N x L)."""


def person_scores(person_logliks: Callable[[jax.Array], jax.Array], theta: jax.Array) -> np.ndarray:
    """Per-person scores, shape (n_persons, n_free_params), by forward-mode derivatives.

    ``person_logliks`` maps the free parameters to the log-likelihood of every person.
    """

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


def covariance(
    log_likelihood: Callable[[jax.Array], jax.Array],
    person_logliks: Callable[[jax.Array], jax.Array],
    theta: np.ndarray,
    kind: SEMethod,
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
    """
    estimate = jnp.asarray(theta)
    hessian_inverse = None
    if kind in ("hessian", "sandwich"):
        hessian = jax.hessian(lambda values: -log_likelihood(values))(estimate)
        hessian_inverse = np.linalg.pinv(np.asarray(hessian), hermitian=True)
        if kind == "hessian":
            return hessian_inverse
    scores = person_scores(person_logliks, estimate)
    outer = scores.T @ scores
    if hessian_inverse is None:
        return np.linalg.pinv(outer, hermitian=True)
    sandwich = hessian_inverse @ outer @ hessian_inverse
    return np.asarray(0.5 * (sandwich + sandwich.T), dtype=float)
