r"""Kernel of the Q-matrix estimation by penalised likelihood (functional core).

Every item follows the saturated logit model over all :math:`K` attributes,

.. math::

    \operatorname{logit} P(X_j = 1 \mid \alpha) = \beta_j^\top h(\alpha), \qquad
    h(\alpha) = \Bigl(1, \alpha_1, \dots, \alpha_K, \alpha_1\alpha_2, \dots,
                \prod_k \alpha_k\Bigr),

and the Q-matrix is the pattern of the non-zero coefficients: item :math:`j` requires attribute
:math:`k` when a coefficient of a term that contains :math:`\alpha_k` is not zero. The
coefficients maximise the penalised marginal log-likelihood (Chen, Liu, Xu & Ying, 2015)

.. math::

    \ell(\beta, \pi) - N \sum_j \sum_{s \ne \emptyset} p_\lambda(|\beta_{js}|),

where the intercepts are not penalised and :math:`p_\lambda` is

* the lasso, :math:`p_\lambda(x) = \lambda x`;
* SCAD (Fan & Li, 2001), with :math:`p'_\lambda(x) = \lambda\{1(x \le \lambda) +
  \max(a\lambda - x, 0) / ((a - 1)\lambda)\,1(x > \lambda)\}`;
* the truncated lasso (Shen, Pan & Zhu, 2012; for Q-matrices, Xu & Shang, 2018),
  :math:`p_\lambda(x) = \lambda\min(x, \tau)`.

EM: the E-step is that of the unpenalised model. In the M-step every concave penalty is
replaced by its tangent at the current coefficient (local linear approximation; Zou & Li,
2008), which gives a lasso with weights :math:`\omega_{js} = p'_\lambda(|\beta_{js}|)`, and the
expected complete-data log-likelihood of item :math:`j`,

.. math::

    \sum_c \bigl\{R_{jc}\log P_{jc} + (N_{jc} - R_{jc})\log(1 - P_{jc})\bigr\},

is increased by cyclic coordinate descent on its quadratic lower bound: with
:math:`g_s = \sum_c h_{cs}(R_{jc} - N_{jc}P_{jc})` and :math:`v_s = \sum_c h_{cs}^2 N_{jc} / 4`,

.. math::

    \beta_{js} \leftarrow \operatorname{sign}(z)\max\bigl(|z| - N\omega_{js}/v_s, 0\bigr), \qquad
    z = \beta_{js} + g_s / v_s .

Both replacements are minorisations, so every sweep increases the penalised log-likelihood.
A coefficient outside the set of active coefficients stays at zero, which with
:math:`\lambda = 0` gives the maximum likelihood estimate for a given pattern of zeros.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from flexpydcm import _core

__all__ = [
    "LASSO",
    "SCAD",
    "TRUNCATED",
    "PenalizedOutput",
    "penalized_em",
    "penalty_derivative",
    "penalty_value",
    "sweep_item",
]

LASSO, SCAD, TRUNCATED = 0, 1, 2


class PenalizedOutput(NamedTuple):
    """Result of :func:`penalized_em`."""

    beta: Array
    """Coefficients, shape (J, L)."""
    log_class_probs: Array
    """Log class proportions, shape (L,)."""
    loglik: Array
    """Marginal log-likelihood (without the penalty)."""
    objective: Array
    """Penalised marginal log-likelihood."""
    n_iter: Array
    converged: Array


def penalty_derivative(
    x: Array, weight: float | Array, shape: float | Array, penalty_id: int | Array
) -> Array:
    r""":math:`p'_\lambda(x)` for :math:`x \ge 0`; ``shape`` is :math:`a` or :math:`\tau`."""
    scad = weight * jnp.where(
        x <= weight,
        1.0,
        jnp.maximum(shape * weight - x, 0.0) / ((shape - 1.0) * jnp.maximum(weight, 1e-300)),
    )
    truncated = weight * (x < shape)
    return jnp.select(
        [penalty_id == LASSO, penalty_id == SCAD], [weight + 0.0 * x, scad], truncated
    )


def penalty_value(
    x: Array, weight: float | Array, shape: float | Array, penalty_id: int | Array
) -> Array:
    r""":math:`p_\lambda(x)` for :math:`x \ge 0`; ``shape`` is :math:`a` or :math:`\tau`."""
    scad = jnp.where(
        x <= weight,
        weight * x,
        jnp.where(
            x <= shape * weight,
            (2 * shape * weight * x - x**2 - weight**2) / (2 * (shape - 1.0)),
            weight**2 * (shape + 1.0) / 2,
        ),
    )
    truncated = weight * jnp.minimum(x, shape)
    return jnp.select([penalty_id == LASSO, penalty_id == SCAD], [weight * x, scad], truncated)


def sweep_item(
    beta: Array, R: Array, N: Array, threshold: Array, active: Array, design: Array
) -> Array:
    r"""Run one cycle of coordinate descent for one item (module docstring).

    Parameters
    ----------
    beta : Array, shape (L,)
    R, N : Array, shape (L,)
        Expected numbers of correct responses and of responses in every class.
    threshold : Array, shape (L,)
        :math:`N\omega_s` (0 for the intercept).
    active : Array of bool, shape (L,)
    design : Array, shape (L, L)
    """
    curvature = jnp.maximum((design**2 * N[:, None]).sum(axis=0) / 4.0, 1e-12)

    def coordinate(carry: tuple[Array, Array], s: Array) -> tuple[tuple[Array, Array], None]:
        beta, eta = carry
        gradient = design[:, s] @ (R - N * jax.nn.sigmoid(eta))
        z = beta[s] + gradient / curvature[s]
        value = jnp.sign(z) * jnp.maximum(jnp.abs(z) - threshold[s] / curvature[s], 0.0)
        value = jnp.where(active[s], value, 0.0)
        return (beta.at[s].set(value), eta + design[:, s] * (value - beta[s])), None

    (beta, _), _ = jax.lax.scan(coordinate, (beta, design @ beta), jnp.arange(beta.shape[0]))
    return beta


def penalized_em(
    X: Array,
    W: Array,
    design: Array,
    beta0: Array,
    log_class_probs0: Array,
    active: Array,
    *,
    weight: float | Array,
    shape: float | Array,
    penalty_id: int | Array,
    tol: float | Array,
    max_iter: int | Array,
    n_sweeps: int = 5,
    complete: bool = False,
) -> PenalizedOutput:
    r"""Maximise the penalised marginal log-likelihood by EM (module docstring).

    Parameters
    ----------
    X, W : Array, shape (N, J)
        Responses (missing set to 0) and the observed-entry mask.
    design : Array, shape (L, L)
        :math:`h(\alpha)` of every class; the first column is the intercept.
    beta0 : Array, shape (J, L)
        Starting coefficients.
    log_class_probs0 : Array, shape (L,)
    active : Array of bool, shape (J, L)
        Coefficients that may differ from zero.
    weight, shape, penalty_id
        :math:`\lambda`, :math:`a` or :math:`\tau`, and the penalty.
    tol, max_iter
        Convergence when the largest change of the item and class probabilities is below
        ``tol``.
    n_sweeps : int
        Cycles of coordinate descent per M-step (static under ``jax.jit``).
    """
    n_persons = X.shape[0]
    penalised = jnp.arange(design.shape[1]) > 0

    def probabilities(beta: Array) -> Array:
        return jnp.clip(jax.nn.sigmoid(beta @ design.T), 1e-10, 1 - 1e-10)

    def e_step(beta: Array, log_class_probs: Array) -> tuple[Array, Array]:
        P = probabilities(beta)
        return _core.class_posterior(
            jnp.log(P), jnp.log1p(-P), log_class_probs, X, W, complete=complete
        )

    def iterate(state: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        beta, log_class_probs, n_iter, _ = state
        posterior, _ = e_step(beta, log_class_probs)
        R, N = _core.expected_counts(posterior, X, W, complete=complete)
        derivative = penalty_derivative(jnp.abs(beta), weight, shape, penalty_id)
        threshold = n_persons * derivative * penalised

        def sweeps(beta_j: Array, R_j: Array, N_j: Array, t_j: Array, a_j: Array) -> Array:
            def one(value: Array, _: Array) -> tuple[Array, None]:
                return sweep_item(value, R_j, N_j, t_j, a_j, design), None

            return jax.lax.scan(one, beta_j, jnp.arange(n_sweeps))[0]

        beta_new = jax.vmap(sweeps)(beta, R, N, threshold, active)
        class_probs = jnp.maximum(posterior.mean(axis=0), 1e-300)
        log_new = jnp.log(class_probs / class_probs.sum())
        change = jnp.maximum(
            jnp.max(jnp.abs(probabilities(beta_new) - probabilities(beta))),
            jnp.max(jnp.abs(jnp.exp(log_new) - jnp.exp(log_class_probs))),
        )
        return beta_new, log_new, n_iter + 1, change

    def not_converged(state: tuple[Array, Array, Array, Array]) -> Array:
        return (state[2] < max_iter) & (state[3] > tol)

    initial = (beta0 * active, log_class_probs0, jnp.asarray(0), jnp.asarray(jnp.inf))
    beta, log_class_probs, n_iter, change = jax.lax.while_loop(not_converged, iterate, initial)
    _, loglik = e_step(beta, log_class_probs)
    penalty = penalty_value(jnp.abs(beta), weight, shape, penalty_id) * penalised
    return PenalizedOutput(
        beta, log_class_probs, loglik, loglik - n_persons * penalty.sum(), n_iter, change <= tol
    )
