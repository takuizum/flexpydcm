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

A parameter that is not locally identified has no standard error, but the inverses above still give
it a finite variance: :math:`I^{+}` drops a flat direction, and :math:`H^{+}` inverts the rounding
errors and the remaining gradient in it. :func:`unidentified_parameters` finds these parameters, and
:func:`covariance` sets their rows and columns to 0, the variance that every caller reports as a
missing standard error.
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
    "unidentified_parameters",
]

SEMethod = Literal["hessian", "opg", "sandwich"]

SCORE_BATCH = 32
"""Largest number of parameters whose derivatives are computed together."""

BATCH_VALUES = 2**27
"""Values (1 GiB of float64) that one array of the likelihood may take over a batch."""


FLAT_INFORMATION = 1e-10
"""Outer product of the scores along a flat direction, relative to that of single parameters: 0 up
to rounding. An identified direction below it has a standard error more than 1e5 times that of the
same parameters with all others known."""

FLAT_CURVATURE = 1e-3
"""Curvature of the log-likelihood along a flat direction, relative to that of single parameters. It
is 0 only at an exact maximum, so the limit leaves room for the gradient at the end of the EM. In
identified models with dependent scores it goes down to about 0.01, so the limit cannot be higher:
classes with a proportion near 0, whose relative gradient is larger, can be missed at a loose
``EM(tol=...)``."""

INVOLVED_LOADING = 1e-3
"""Loading (on the scaled parameters) from which a parameter takes part in a flat direction."""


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
    directions: np.ndarray | None = None,
) -> np.ndarray:
    r"""Observed information :math:`H = -\nabla^2_\theta \ell(\theta)`, forward over reverse.

    Column :math:`k` is the directional derivative of the gradient along the unit vector
    :math:`e_k`, :math:`H e_k = -\partial_{e_k} \nabla_\theta \ell(\theta)`. The columns are
    computed ``batch_size(n_values)`` at a time: differentiating along all directions at once
    (as ``jax.hessian`` does) keeps one copy of every intermediate array of the likelihood per
    parameter, n_free_params x N x L values. With ``directions`` :math:`V`, shape
    (n_free_params, n_directions), the result is :math:`H V`.
    """
    batch = batch_size(n_values)
    tangents = jnp.eye(theta.shape[0]) if directions is None else jnp.asarray(directions).T
    gradient = jax.grad(lambda values: -log_likelihood(values))

    @jax.jit
    def columns(point: jax.Array, along: jax.Array) -> jax.Array:
        derivatives: jax.Array = jax.lax.map(
            lambda direction: jax.jvp(gradient, (point,), (direction,))[1],
            along,
            batch_size=batch,
        )
        return derivatives

    return np.asarray(columns(theta, tangents)).T


def unidentified_parameters(
    outer: np.ndarray,
    curvature_along: Callable[[np.ndarray], np.ndarray],
    curvature: np.ndarray | None = None,
) -> np.ndarray:
    r"""Find the parameters that are not locally identified.

    A model is locally identified at :math:`\theta` when no direction :math:`v \ne 0` leaves the
    likelihood of every response pattern unchanged (Rothenberg, 1971). Along such a direction both
    the scores of all persons and the curvature vanish, :math:`s_i^\top v = 0` and
    :math:`v^\top H v = 0`. The scores alone are not enough: those of a sample can be linearly
    dependent in an identified model (few persons, probabilities at the bound).

    The parameters have different scales (the log-odds of a class with a proportion near 0 has
    hardly any information, yet is identified), so the outer product :math:`I` of the scores is
    first scaled to a unit diagonal, :math:`\tilde I = D I D` with
    :math:`D = \operatorname{diag}(I_{kk}^{-1/2})`. The flat directions are those combinations of
    its eigenvectors with eigenvalues below :data:`FLAT_INFORMATION` along which the curvature is
    below :data:`FLAT_CURVATURE`. The scores give the directions to rounding error;
    :math:`H` would not, because it is singular only at an exact maximum. With a prior :math:`H`
    is that of the log posterior, so a parameter that only the prior identifies is not reported.

    Parameters
    ----------
    outer : ndarray, shape (P, P)
        Outer product :math:`I` of the scores.
    curvature_along : callable
        Maps directions :math:`V`, shape (P, m), to :math:`V^\top H V`. Called only when the
        scores are linearly dependent.
    curvature : ndarray, shape (P,), optional
        Diagonal of :math:`H`, when the variances come from :math:`H`. A parameter whose scores are
        all 0 is then put on the scale of its curvature: a stationary point by symmetry, such as
        a slope of 0 in the higher-order model, is identified although its scores vanish. Without
        it such a parameter is reported, since :math:`I` has no information on it.

    Returns
    -------
    ndarray of bool, shape (P,)
        Parameters that take part in a flat direction.

    References
    ----------
    Rothenberg, T. J. (1971). Identification in parametric models. *Econometrica*, 39(3),
    577-591.
    """
    n_params = len(outer)
    none = np.zeros(n_params, dtype=bool)
    if n_params == 0 or not np.isfinite(outer).all():
        return none
    diagonal = np.diag(outer)
    # Parameters below the cutoff of the pseudoinverse have no information at all.
    cutoff = n_params * np.finfo(float).eps
    used = diagonal > diagonal.max() * cutoff
    if curvature is not None:
        size = np.abs(curvature)
        curved = ~used & (size > size.max() * cutoff)
        diagonal = np.where(curved, size, diagonal)
        used = used | curved
    scale = np.where(used, 1.0 / np.sqrt(np.where(used, diagonal, 1.0)), 0.0)
    eigenvalues, vectors = np.linalg.eigh(outer * scale[:, None] * scale)
    dependent = vectors[:, eigenvalues < FLAT_INFORMATION]
    if dependent.shape[1] == 0:
        return none
    along = curvature_along(scale[:, None] * dependent)
    if not np.isfinite(along).all():
        return none
    eigenvalues, rotation = np.linalg.eigh(0.5 * (along + along.T))
    flat = dependent @ rotation[:, np.abs(eigenvalues) < FLAT_CURVATURE]
    return np.asarray(np.linalg.norm(flat, axis=1) > INVOLVED_LOADING)


def _without(matrix: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Return ``matrix`` with the rows and columns of ``parameters`` set to 0."""
    kept = ~parameters
    return np.asarray(matrix * np.outer(kept, kept))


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

    The rows and columns of parameters that are not identified are 0
    (:func:`unidentified_parameters`).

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
    scores = person_scores(person_logliks, estimate, n_values=n_values)
    if weights is None:
        outer = scores.T @ scores
    else:
        multiplier = weights**2 if kind == "sandwich" else weights
        outer = scores.T @ (multiplier[:, None] * scores)
    if kind == "opg":
        return _without(
            np.linalg.pinv(outer, hermitian=True),
            unidentified_parameters(
                outer,
                lambda directions: (
                    directions.T
                    @ observed_information(
                        log_likelihood, estimate, n_values=n_values, directions=directions
                    )
                ),
            ),
        )
    hessian = observed_information(log_likelihood, estimate, n_values=n_values)
    unidentified = unidentified_parameters(
        outer, lambda directions: directions.T @ hessian @ directions, np.diag(hessian)
    )
    inverse = np.linalg.pinv(hessian, hermitian=True)
    if kind == "hessian":
        return _without(inverse, unidentified)
    sandwich = inverse @ outer @ inverse
    return _without(0.5 * (sandwich + sandwich.T), unidentified)
