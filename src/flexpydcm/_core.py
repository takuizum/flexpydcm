r"""Estimation kernels (Core layer): pure functions of arrays, jit-compiled by the caller.

Notation: N persons, J items, L latent classes, K attributes, P (padded) parameters per item,
G (padded) groups per item. ``X`` holds the responses with missing entries set to 0 and ``W``
flags the observed entries. ``problem.group`` gives the population of every person in a
multiple-group model; the latent distribution then has one row per population.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import digamma, gammaln, logsumexp

__all__ = [
    "CAVIOutput",
    "EMOutput",
    "MCSDTCAVIOutput",
    "Problem",
    "UtilityCAVIOutput",
    "cavi",
    "class_posterior",
    "em",
    "expected_counts",
    "expected_logs",
    "item_probabilities",
    "latent_log_probs",
    "marginal_loglik",
    "mc_sdt_cavi",
    "model_margins",
    "person_logliks",
    "score_moments",
    "utility_cavi",
    "utility_expected_logs",
]


def _report(
    on_iteration: Callable[..., None] | None, it: Array, value: Array, change: Array
) -> None:
    """Report iteration ``it`` (1-based) from inside a jitted loop through a host callback.

    ``value`` is the log-likelihood (EM) or the evidence lower bound (variational Bayes) of the
    parameters entering the iteration. ``on_iteration`` is static under ``jax.jit`` and a
    module-level function, so that it hashes equally between calls; without one nothing is
    compiled in.
    """
    if on_iteration is not None:
        jax.debug.callback(on_iteration, it, value, change, ordered=True)


N_LINE_SEARCH_STEPS = 12
"""Step sizes ``1, 1/2, 1/4, ...`` tried by the Newton line searches."""
EMPTY_GROUP_COUNT = 1e-10
"""Pseudo-count that sets the success probability of a group without examinees to 0.5."""
MIN_CLASS_PROBABILITY = 1e-300
"""Floor of the class proportions before taking logarithms."""
N_CONSTRAINED_LINE_SEARCH_STEPS = 48
"""Step halvings of the joint M-step of constrained items, down to steps of about 1e-14, so
that a probability close to 0 or 1 does not block the other parameters."""
MIN_CURVATURE = 1e-8
"""Floor of the absolute Hessian eigenvalues in the latent-distribution Newton step."""

_CAVIState = tuple[Array, Array, Array, Array, Array]


class Problem(NamedTuple):
    """Data and design arrays of one estimation problem (see :class:`flexpydcm._design.Design`)."""

    X: Array
    W: Array
    M: Array
    M_pinv: Array
    H: Array
    mask: Array
    link_id: Array
    closed_form: Array
    patterns: Array
    class_mask: Array
    latent_design: Array
    nodes: Array
    log_weights: Array
    group: Array
    item_map: Array
    item_offset: Array
    constrained: Array
    monotone: Array
    lower_sets: Array
    upper_sets: Array


class EMOutput(NamedTuple):
    """Result of :func:`em`."""

    delta: Array
    latent_params: Array
    log_class_probs: Array
    n_iter: Array
    converged: Array
    loglik: Array
    posterior: Array
    item_class_probs: Array


class CAVIOutput(NamedTuple):
    """Result of :func:`cavi`."""

    beta_a: Array
    beta_b: Array
    dirichlet: Array
    n_iter: Array
    converged: Array
    elbo: Array
    posterior: Array


def _inverse_link(eta: Array, link_id: Array) -> Array:
    return jnp.select([link_id == 0, link_id == 1], [eta, jax.nn.sigmoid(eta)], jnp.exp(eta))


def _link(probability: Array, link_id: Array) -> Array:
    return jnp.select(
        [link_id == 0, link_id == 1],
        [probability, jnp.log(probability) - jnp.log1p(-probability)],
        jnp.log(probability),
    )


def item_probabilities(delta: Array, M: Array, link_id: Array, bound: float | Array) -> Array:
    r"""Success probabilities :math:`P(X_j = 1 \mid \alpha_c)`, shape (J, L)."""
    eta = jnp.einsum("jlp,jp->jl", M, delta)
    return jnp.clip(_inverse_link(eta, link_id[:, None]), bound, 1 - bound)


def latent_log_probs(kind: str, params: Array, problem: Problem) -> Array:
    r"""Log class proportions :math:`\log\pi_c` of a latent distribution, shape (L,).

    ``kind`` selects the kernel and must be static under ``jax.jit``:

    - ``"saturated"``: ``params`` are the log proportions themselves.
    - ``"log_linear"``: :math:`\log\pi_c = D_c\lambda - \log Z` (Xu & von Davier, 2008).
    - ``"higher_order_free"`` / ``"_equal"`` / ``"_fixed"``:
      :math:`\pi_c = \int \prod_k \sigma(a_k\theta + d_k)^{\alpha_{ck}}
      (1 - \sigma(a_k\theta + d_k))^{1 - \alpha_{ck}}\,\phi(\theta)\,d\theta` on a quadrature
      grid (de la Torre & Douglas, 2004); ``params`` holds the K intercepts, then the slopes.

    Classes excluded by ``problem.class_mask`` get ``-inf`` and the rest is renormalised.
    """
    if kind == "saturated":
        return params
    if kind == "log_linear":
        unnormalised = problem.latent_design @ params
    else:
        K = problem.patterns.shape[1]
        intercepts = params[:K]
        slopes = {"free": params[K:], "equal": params[K:], "fixed": jnp.ones(1)}[
            kind.removeprefix("higher_order_")
        ]
        eta = problem.nodes[:, None] * slopes + intercepts
        log_joint = (
            jax.nn.log_sigmoid(eta) @ problem.patterns.T
            + jax.nn.log_sigmoid(-eta) @ (1 - problem.patterns).T
        )
        unnormalised = logsumexp(log_joint + problem.log_weights[:, None], axis=0)
    unnormalised = jnp.where(problem.class_mask, unnormalised, -jnp.inf)
    return unnormalised - logsumexp(unnormalised)


def person_log_priors(log_class_probs: Array, group: Array) -> Array:
    """Log class proportions of every person: rows of a (n_groups, L) array, or (L,) as is."""
    if log_class_probs.ndim == 2:
        return log_class_probs[group]
    return log_class_probs


def group_latent_log_probs(kind: str, params: Array, problem: Problem) -> Array:
    """:func:`latent_log_probs` of every group, shape (n_groups, L), from (n_groups, ...)."""
    return jax.vmap(lambda values: latent_log_probs(kind, values, problem))(params)


def class_posterior(
    log_p: Array,
    log_1mp: Array,
    log_class_probs: Array,
    X: Array,
    W: Array,
    *,
    complete: bool = False,
) -> tuple[Array, Array]:
    r"""Posterior class membership and the summed log normalising constants.

    .. math::

        r_{ic} \propto \pi_c \prod_j P_{jc}^{x_{ij}} (1 - P_{jc})^{1 - x_{ij}}

    With (expected) log probabilities of shape (J, L) this is the E-step of EM and the
    :math:`q(Z)` update of variational Bayes.

    ``complete`` (static under ``jax.jit``) asserts that no response is missing. The log joint
    is then an offset per class plus one contraction with the contrasts,

    .. math::

        \sum_j \log(1 - P_{jc}) + \sum_j x_{ij}\,[\log P_{jc} - \log(1 - P_{jc})],

    instead of two contractions. The result is the same up to the order of summation.

    Returns
    -------
    posterior : Array, shape (N, L)
    log_normaliser : Array, scalar
        The marginal log-likelihood when the inputs are exact log probabilities.
    """
    joint = _joint_log_probs(log_p, log_1mp, log_class_probs, X, W, complete=complete)
    normaliser = logsumexp(joint, axis=1, keepdims=True)
    return jnp.exp(joint - normaliser), normaliser.sum()


def _joint_log_probs(
    log_p: Array,
    log_1mp: Array,
    log_class_probs: Array,
    X: Array,
    W: Array,
    *,
    complete: bool,
) -> Array:
    r"""Joint log probabilities of persons and classes, shape (N, L).

    .. math::

        \log \pi_c + \sum_j w_{ij}\bigl[x_{ij}\log P_{jc} + (1 - x_{ij})\log(1 - P_{jc})\bigr]

    With ``complete`` (no missing response, static) one contraction with the contrasts is used,
    see :func:`class_posterior`.
    """
    if complete:
        return log_1mp.sum(axis=0) + X @ (log_p - log_1mp) + log_class_probs
    return (W * X) @ log_p + (W * (1 - X)) @ log_1mp + log_class_probs


def person_logliks(
    delta: Array,
    log_class_probs: Array,
    problem: Problem,
    bound: float | Array,
    *,
    complete: bool = False,
) -> Array:
    r"""Marginal log-likelihood of each person, shape (N,).

    .. math::

        \log L_i = \log \sum_c \pi_c \prod_j P_{jc}^{w_{ij} x_{ij}}
        (1 - P_{jc})^{w_{ij}(1 - x_{ij})}

    Their sum is :func:`marginal_loglik`; their gradients are the per-person scores used by
    outer-product-of-gradients standard errors and limited-information fit statistics.
    """
    P = item_probabilities(delta, problem.M, problem.link_id, bound)
    joint = _joint_log_probs(
        jnp.log(P),
        jnp.log1p(-P),
        person_log_priors(log_class_probs, problem.group),
        problem.X,
        problem.W,
        complete=complete,
    )
    return logsumexp(joint, axis=1)


def model_margins(P: Array, class_probs: Array) -> tuple[Array, Array]:
    r"""Model-implied first- and second-order margins of the responses.

    .. math::

        \pi_j = \sum_c \pi_c P_{jc}, \qquad \pi_{jk} = \sum_c \pi_c P_{jc} P_{kc}

    Returns
    -------
    first : Array, shape (J,)
        Proportions correct :math:`\pi_j`.
    second : Array, shape (J, J)
        Joint proportions correct :math:`\pi_{jk}`; the diagonal is :math:`\pi_j`, not a
        margin of two distinct items.
    """
    first = P @ class_probs
    second = (P * class_probs) @ P.T
    second = second.at[jnp.diag_indices(P.shape[0])].set(first)
    return first, second


def score_moments(P: Array, rows: Array, valid: Array) -> tuple[Array, Array]:
    r"""First and second moments of the item scores in every class of a sequential model.

    With the step probabilities :math:`S_{jh}(\alpha_c)` (Ma & de la Torre, 2016),
    :math:`P(X_j \ge h \mid \alpha_c) = \prod_{x \le h} S_{jx}(\alpha_c)` and, because
    :math:`X = \sum_h 1\{X \ge h\}` and :math:`X^2 = \sum_h (2h - 1)\,1\{X \ge h\}`,

    .. math::

        E[X_j \mid \alpha_c] = \sum_{h=1}^{H_j} P(X_j \ge h \mid \alpha_c), \qquad
        E[X_j^2 \mid \alpha_c] = \sum_{h=1}^{H_j} (2h - 1)\,P(X_j \ge h \mid \alpha_c).

    Parameters
    ----------
    P : Array, shape (R, L)
        Step probabilities, one row per step.
    rows : Array of int, shape (J, H)
        Row of ``P`` of step :math:`h` of item :math:`j`, padded for items with fewer steps.
    valid : Array of bool, shape (J, H)
        False for the padding.

    Returns
    -------
    first, second : Array, shape (J, L)
    """
    steps = jnp.where(valid[:, :, None], P[rows], 1.0)
    reach = jnp.cumprod(steps, axis=1) * valid[:, :, None]
    weights = 2.0 * jnp.arange(1, rows.shape[1] + 1) - 1.0
    return reach.sum(axis=1), jnp.einsum("h,jhl->jl", weights, reach)


def marginal_loglik(
    delta: Array,
    log_class_probs: Array,
    problem: Problem,
    bound: float | Array,
    *,
    complete: bool = False,
) -> Array:
    """Marginal log-likelihood of the item parameters and class proportions.

    ``log_class_probs`` has shape (L,), or (n_groups, L) in a multiple-group model.
    """
    P = item_probabilities(delta, problem.M, problem.link_id, bound)
    return class_posterior(
        jnp.log(P),
        jnp.log1p(-P),
        person_log_priors(log_class_probs, problem.group),
        problem.X,
        problem.W,
        complete=complete,
    )[1]


def expected_counts(posterior: Array, X: Array, W: Array, *, complete: bool) -> tuple[Array, Array]:
    r"""Return the expected numbers of correct responses and of examinees, each (J, L).

    .. math::

        R_{jc} = \sum_i w_{ij} x_{ij} r_{ic}, \qquad N_{jc} = \sum_i w_{ij} r_{ic}

    Without missing responses (``complete``) :math:`N_{jc} = \sum_i r_{ic}` for every item.
    """
    if complete:
        return X.T @ posterior, jnp.broadcast_to(
            posterior.sum(axis=0), (X.shape[1], posterior.shape[1])
        )
    return (W * X).T @ posterior, W.T @ posterior


def _expected_loglik_item(
    delta: Array, M: Array, R: Array, N: Array, link_id: Array, bound: float | Array
) -> Array:
    """Return the expected complete-data log-likelihood of one item."""
    p = jnp.clip(_inverse_link(M @ delta, link_id), bound, 1 - bound)
    return jnp.sum(R * jnp.log(p) + (N - R) * jnp.log1p(-p))


def _feasible_expected_loglik_item(
    delta: Array, M: Array, R: Array, N: Array, link_id: Array, bound: float | Array
) -> Array:
    """Like :func:`_expected_loglik_item` but ``-inf`` outside the probability bounds."""
    p = _inverse_link(M @ delta, link_id)
    feasible = jnp.all((p >= bound) & (p <= 1 - bound))
    value = jnp.where(feasible, _expected_loglik_item(delta, M, R, N, link_id, bound), -jnp.inf)
    return jnp.nan_to_num(value, nan=-jnp.inf, posinf=-jnp.inf)


def _newton_step_item(
    delta: Array,
    M: Array,
    R: Array,
    N: Array,
    link_id: Array,
    mask: Array,
    bound: float | Array,
) -> Array:
    """One damped Newton step with a feasibility-preserving line search.

    The objective is concave in delta for all three links, so the Newton direction is an ascent
    direction; step halving keeps every probability inside the bounds.
    """
    gradient = jax.grad(_expected_loglik_item)(delta, M, R, N, link_id, bound)
    hessian = jax.hessian(_expected_loglik_item)(delta, M, R, N, link_id, bound)
    hessian = hessian - jnp.diag(1.0 - mask) - 1e-8 * jnp.eye(delta.shape[0])
    direction = -jnp.linalg.solve(hessian, gradient) * mask
    step_sizes = 0.5 ** jnp.arange(N_LINE_SEARCH_STEPS)
    values = jax.vmap(
        lambda size: _feasible_expected_loglik_item(
            delta + size * direction, M, R, N, link_id, bound
        )
    )(step_sizes)
    best = jnp.argmax(values)
    improved = values[best] > _feasible_expected_loglik_item(delta, M, R, N, link_id, bound)
    return jnp.where(improved, delta + step_sizes[best] * direction, delta)


def isotonic_regression(values: Array, weights: Array, lower: Array, upper: Array) -> Array:
    r"""Weighted isotonic regression on a partial order, by the max-min formula.

    .. math::

        y^*_x = \max_{U \ni x} \min_{L \ni x} \mathrm{Av}(U \cap L), \qquad
        \mathrm{Av}(S) = \frac{\sum_{g \in S} w_g y_g}{\sum_{g \in S} w_g}

        over the upper sets :math:`U` and lower sets :math:`L` of the order (Robertson,
        Wright & Dykstra, 1988, Theorem 1.4.4). For Bernoulli proportions :math:`y_g = R_g /
        N_g` with weights :math:`N_g` it is the maximum likelihood estimate under the order
        (Theorem 1.5.1).

    Parameters
    ----------
    values, weights : Array, shape (G,)
    lower, upper : Array, shape (S, G)
        Indicators of the lower and upper sets (rows of zeros are ignored).

    Returns
    -------
    Array, shape (G,)
        ``-inf`` for groups in no set (padding).
    """
    both = upper[:, None, :] * lower[None, :, :]  # (S_u, S_l, G)
    total = both @ weights
    average = jnp.where(
        total > 0, (both @ (weights * values)) / jnp.where(total > 0, total, 1.0), 0.0
    )
    inner = jnp.min(jnp.where(lower[None, :, :] > 0, average[:, :, None], jnp.inf), axis=1)
    return jnp.max(jnp.where(upper > 0, inner, -jnp.inf), axis=0)


def _m_step_items(
    delta: Array,
    R: Array,
    N: Array,
    problem: Problem,
    bound: float | Array,
    n_newton: int,
    constrained: bool = False,
    monotone: bool = False,
) -> Array:
    # Closed form: classes sharing a success probability are pooled (proportion correct).
    R_group = jnp.einsum("jl,jlg->jg", R, problem.H)
    N_group = jnp.einsum("jl,jlg->jg", N, problem.H)
    weights = N_group + 2 * EMPTY_GROUP_COUNT
    proportions = (R_group + EMPTY_GROUP_COUNT) / weights
    if monotone:
        # Monotone items: the proportions are projected on the order of the groups.
        ordered = jax.vmap(isotonic_regression)(
            proportions, weights, problem.lower_sets, problem.upper_sets
        )
        use = problem.monotone[:, None] & jnp.isfinite(ordered)
        proportions = jnp.where(use, ordered, proportions)
    p_group = jnp.clip(proportions, bound, 1 - bound)
    P = jnp.einsum("jg,jlg->jl", p_group, problem.H)
    delta_closed = jnp.einsum("jpl,jl->jp", problem.M_pinv, _link(P, problem.link_id[:, None]))

    # Additive models: a few Newton steps per item (generalised EM).
    mask = problem.mask.astype(delta.dtype)
    delta_newton = delta
    for _ in range(n_newton):
        delta_newton = jax.vmap(_newton_step_item, in_axes=(0, 0, 0, 0, 0, 0, None))(
            delta_newton, problem.M, R, N, problem.link_id, mask, bound
        )
    delta_new = jnp.where(problem.closed_form[:, None], delta_closed, delta_newton)
    if constrained:
        delta_joint = _m_step_constrained(delta, R, N, problem, bound, n_newton)
        delta_new = jnp.where(problem.constrained[:, None], delta_joint, delta_new)
    return delta_new


def free_item_params(delta: Array, item_map: Array) -> Array:
    r"""Free item parameters :math:`\phi` of padded parameters :math:`\delta = A\phi + b`.

    :math:`A` selects entries, so :math:`\phi_f` is the mean of the entries tied to it (they
    are equal when :math:`\delta` satisfies the constraints).
    """
    return (item_map.T @ delta.ravel()) / item_map.sum(axis=0)


def constrained_delta(phi: Array, item_map: Array, item_offset: Array) -> Array:
    r"""Return the padded item parameters :math:`\delta = A\phi + b`, shape (J, P)."""
    return (item_map @ phi).reshape(item_offset.shape) + item_offset


def _m_step_constrained(
    delta: Array, R: Array, N: Array, problem: Problem, bound: float | Array, n_newton: int
) -> Array:
    r"""Joint Newton steps over the free parameters of the constrained items.

    Maximizes :math:`\sum_{j \in C} Q_j(\delta_j(\phi))` over :math:`\phi`, where
    :math:`C` are the items with fixed or equal parameters and :math:`Q_j` is the expected
    complete-data log-likelihood of item :math:`j`. :math:`\delta` is affine in
    :math:`\phi`, so the objective stays concave. As in the closed-form M-step, the expected
    counts get the pseudo-counts ``EMPTY_GROUP_COUNT`` (so that the maximum is inside
    :math:`(0, 1)`), step halving keeps every probability inside :math:`(0, 1)`, and the
    probability bound is applied afterwards, when the E-step clips the probabilities. Keeping
    the steps inside the bound instead would stop them where the Newton direction pushes one
    probability across it while others still need to move. Free parameters of the other items
    do not enter and are left unchanged. ``bound`` is not used.
    """
    weight = problem.constrained.astype(delta.dtype)
    involved = (problem.item_map.reshape(*delta.shape, -1) * weight[:, None, None]).sum(
        axis=(0, 1)
    ) > 0

    R = R + EMPTY_GROUP_COUNT
    N = N + 2 * EMPTY_GROUP_COUNT

    def per_item(candidate: Array) -> Array:
        return jax.vmap(_expected_loglik_item, in_axes=(0, 0, 0, 0, 0, None))(
            candidate, problem.M, R, N, problem.link_id, 0.0
        )

    def objective(phi: Array) -> Array:
        candidate = constrained_delta(phi, problem.item_map, problem.item_offset)
        return jnp.sum(weight * per_item(candidate))

    def feasible_objective(phi: Array) -> Array:
        candidate = constrained_delta(phi, problem.item_map, problem.item_offset)
        p = _inverse_link(jnp.einsum("jlp,jp->jl", problem.M, candidate), problem.link_id[:, None])
        inside = jnp.all(jnp.where(weight[:, None] > 0, (p > 0) & (p < 1), True))
        value = jnp.where(inside, objective(phi), -jnp.inf)
        return jnp.nan_to_num(value, nan=-jnp.inf, posinf=-jnp.inf)

    phi = free_item_params(delta, problem.item_map)
    for _ in range(n_newton):
        gradient = jax.grad(objective)(phi) * involved
        hessian = jax.hessian(objective)(phi)
        hessian = hessian - jnp.diag(1.0 - involved) - 1e-8 * jnp.eye(phi.shape[0])
        direction = -jnp.linalg.solve(hessian, gradient) * involved
        step_sizes = 0.5 ** jnp.arange(N_CONSTRAINED_LINE_SEARCH_STEPS)
        candidates = phi + step_sizes[:, None] * direction
        values = jax.vmap(feasible_objective)(candidates)
        best = jnp.argmax(values)
        improved = values[best] > feasible_objective(phi)
        phi = jnp.where(improved, candidates[best], phi)
    return constrained_delta(phi, problem.item_map, problem.item_offset)


def _ascent_step(objective: Callable[[Array], Array], params: Array) -> Array:
    """One Newton-type ascent step that is safe for non-concave objectives.

    The Hessian is replaced by the negative definite matrix with the same eigenvectors and
    absolute eigenvalues, so the direction is always an ascent direction; the step size is the
    best of a halving sequence and the step is rejected if nothing improves.
    """
    gradient = jax.grad(objective)(params)
    eigenvalues, eigenvectors = jnp.linalg.eigh(jax.hessian(objective)(params))
    curvature = jnp.maximum(jnp.abs(eigenvalues), MIN_CURVATURE)
    direction = eigenvectors @ ((eigenvectors.T @ gradient) / curvature)
    step_sizes = 0.5 ** jnp.arange(N_LINE_SEARCH_STEPS)
    values = jnp.nan_to_num(
        jax.vmap(lambda size: objective(params + size * direction))(step_sizes), nan=-jnp.inf
    )
    best = jnp.argmax(values)
    improved = values[best] > objective(params)
    return jnp.where(improved, params + step_sizes[best] * direction, params)


def _m_step_latent(
    kind: str, params: Array, class_probs: Array, problem: Problem, n_newton: int
) -> Array:
    r"""Maximise :math:`\sum_c \bar r_c \log\pi_c(\lambda)` over the latent parameters."""
    if kind == "saturated":
        return jnp.where(
            problem.class_mask,
            jnp.log(jnp.maximum(class_probs, MIN_CLASS_PROBABILITY)),
            -jnp.inf,
        )

    def expected_loglik(candidate: Array) -> Array:
        log_probs = latent_log_probs(kind, candidate, problem)
        return jnp.sum(jnp.where(problem.class_mask, class_probs * log_probs, 0.0))

    for _ in range(n_newton):
        params = _ascent_step(expected_loglik, params)
    return params


def em(
    problem: Problem,
    delta0: Array,
    latent_params0: Array,
    *,
    tol: float | Array,
    max_iter: int | Array,
    bound: float | Array,
    n_newton: int,
    latent_kind: str,
    complete: bool = False,
    constrained: bool = False,
    monotone: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> EMOutput:
    r"""Marginal maximum likelihood by EM.

    The item M-step is closed form for saturated, conjunctive and disjunctive items and
    ``n_newton`` Newton steps for additive items. The latent M-step is closed form for the
    saturated distribution and ``n_newton`` Newton steps otherwise (see
    :func:`latent_log_probs`). ``complete`` selects the faster E-step for data without
    missing responses (see :func:`class_posterior`). ``n_newton``, ``latent_kind`` and
    ``complete`` must be static under ``jax.jit``, as must ``constrained``, which selects the
    joint M-step of items with fixed or equal parameters (:func:`_m_step_constrained`);
    ``delta0`` must then satisfy the constraints. ``monotone`` (static) projects the group
    proportions of monotone items on their order in the closed-form M-step
    (:func:`isotonic_regression`), the exact M-step under the order. ``on_iteration`` (static; a
    module-level function) receives ``(iteration, loglik, max change)`` of every iteration
    through ``jax.debug.callback``.

    ``latent_params0`` has one row per group (a single row for one population). Each group's
    latent M-step uses the mean posterior of its persons,
    :math:`\bar r^{(g)}_c = N_g^{-1}\sum_{i: g(i) = g} r_{ic}`; the returned
    ``log_class_probs`` has shape (n_groups, L).
    """
    X, W = problem.X, problem.W
    membership = jax.nn.one_hot(problem.group, latent_params0.shape[0], dtype=X.dtype)
    group_sizes = membership.sum(axis=0)

    def e_step(delta: Array, latent_params: Array) -> tuple[Array, Array, Array, Array]:
        P = item_probabilities(delta, problem.M, problem.link_id, bound)
        log_class_probs = group_latent_log_probs(latent_kind, latent_params, problem)
        posterior, loglik = class_posterior(
            jnp.log(P),
            jnp.log1p(-P),
            log_class_probs[problem.group],
            X,
            W,
            complete=complete,
        )
        return P, log_class_probs, posterior, loglik

    def iterate(state: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        delta, latent_params, n_iter, _ = state
        P, log_class_probs, posterior, loglik = e_step(delta, latent_params)
        R, N = expected_counts(posterior, X, W, complete=complete)
        delta_new = _m_step_items(delta, R, N, problem, bound, n_newton, constrained, monotone)
        group_means = (membership.T @ posterior) / group_sizes[:, None]
        latent_params_new = jax.vmap(
            lambda params, means: _m_step_latent(latent_kind, params, means, problem, n_newton)
        )(latent_params, group_means)
        P_new = item_probabilities(delta_new, problem.M, problem.link_id, bound)
        log_class_probs_new = group_latent_log_probs(latent_kind, latent_params_new, problem)
        change = jnp.maximum(
            jnp.max(jnp.abs(P_new - P)),
            jnp.max(jnp.abs(jnp.exp(log_class_probs_new) - jnp.exp(log_class_probs))),
        )
        _report(on_iteration, n_iter + 1, loglik, change)
        return delta_new, latent_params_new, n_iter + 1, change

    def not_converged(state: tuple[Array, Array, Array, Array]) -> Array:
        return (state[2] < max_iter) & (state[3] > tol)

    initial = (delta0, latent_params0, jnp.asarray(0), jnp.asarray(jnp.inf))
    delta, latent_params, n_iter, change = jax.lax.while_loop(not_converged, iterate, initial)
    P, log_class_probs, posterior, loglik = e_step(delta, latent_params)
    return EMOutput(
        delta, latent_params, log_class_probs, n_iter, change <= tol, loglik, posterior, P
    )


def _kl_beta(a: Array, b: Array, a0: float | Array, b0: float | Array) -> Array:
    r""":math:`\mathrm{KL}(\mathrm{Beta}(a, b)\,\|\,\mathrm{Beta}(a_0, b_0))`, elementwise."""

    def log_beta(x: Array | float, y: Array | float) -> Array:
        return gammaln(x) + gammaln(y) - gammaln(x + y)

    return (
        log_beta(a0, b0)
        - log_beta(a, b)
        + (a - a0) * digamma(a)
        + (b - b0) * digamma(b)
        - (a - a0 + b - b0) * digamma(a + b)
    )


def _kl_dirichlet(alpha: Array, alpha0: Array, class_mask: Array) -> Array:
    r""":math:`\mathrm{KL}(\mathrm{Dir}(\alpha)\,\|\,\mathrm{Dir}(\alpha_0))`, permitted classes."""
    total, total0 = alpha.sum(), alpha0.sum()  # excluded classes hold 0
    terms = gammaln(alpha0) - gammaln(alpha) + (alpha - alpha0) * (digamma(alpha) - digamma(total))
    return gammaln(total) - gammaln(total0) + jnp.sum(jnp.where(class_mask, terms, 0.0))


def expected_logs(
    beta_a: Array, beta_b: Array, dirichlet: Array, H: Array, class_mask: Array
) -> tuple[Array, Array, Array]:
    r"""Return the variational expectations of the log probabilities.

    Returns :math:`E[\log P_{jc}]`, :math:`E[\log(1 - P_{jc})]` (both of shape (J, L)) and
    :math:`E[\log\pi_c]`, which is ``-inf`` for classes excluded by ``class_mask`` (their
    Dirichlet parameter is 0).
    """
    total = digamma(beta_a + beta_b)
    return (
        jnp.einsum("jg,jlg->jl", digamma(beta_a) - total, H),
        jnp.einsum("jg,jlg->jl", digamma(beta_b) - total, H),
        jnp.where(class_mask, digamma(dirichlet) - digamma(dirichlet.sum()), -jnp.inf),
    )


def cavi(
    problem: Problem,
    beta_a_init: Array,
    beta_b_init: Array,
    dirichlet_init: Array,
    *,
    prior_a: float | Array,
    prior_b: float | Array,
    prior_dirichlet: Array,
    tol: float | Array,
    max_iter: int | Array,
    complete: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> CAVIOutput:
    r"""Mean-field variational Bayes by coordinate ascent (Yamaguchi & Okada, 2020).

    Model: one success probability :math:`\theta_{jg} \sim \mathrm{Beta}(a_0, b_0)` per group g
    of classes that item j cannot distinguish, and :math:`\pi \sim \mathrm{Dir}(\alpha_0)` on
    the classes permitted by ``problem.class_mask`` (``prior_dirichlet`` and
    ``dirichlet_init`` are 0 elsewhere). With :math:`q(Z)\,q(\theta)\,q(\pi)` the updates are

    .. math::

        a_{jg} = a_0 + \sum_i r_{ig} x_{ij}, \quad
        b_{jg} = b_0 + \sum_i r_{ig} (1 - x_{ij}), \quad
        \alpha_c = \alpha_{0c} + \sum_i r_{ic},

    and :math:`r_{ic}` from :func:`class_posterior` with expected log probabilities. The
    evidence lower bound is the summed log normaliser of :math:`q(Z)` minus the KL divergences
    of :math:`q(\theta)` and :math:`q(\pi)` from their priors. ``complete`` (static under
    ``jax.jit``) selects the faster path for data without missing responses. ``on_iteration``
    (static; a module-level function) receives ``(iteration, ELBO, max change)`` of every
    iteration through ``jax.debug.callback``.

    ``prior_a`` and ``prior_b`` are scalars or arrays of shape (J, G). With the rows of a
    multiple-choice item, i.e. the steps :math:`s_{jgh} = P(X_j \ge h \mid X_j \ge h - 1)`
    observed by the persons with :math:`X_j \ge h - 1`, and the priors
    :math:`s_{jgh} \sim \mathrm{Beta}(\sum_{k \ge h} a^0_{jgk}, a^0_{jg,h-1})`, this is
    variational Bayes for the MC-DINA model with
    :math:`p_{jg} \sim \mathrm{Dir}(a^0_{jg})` on the option probabilities
    (Yamaguchi, 2020): the stick-breaking map from :math:`p_{jg}` to the steps is one-to-one
    and takes a Dirichlet to independent Betas, so the posterior
    :math:`\mathrm{Dir}(a^0_{jgh} + \sum_i r_{ig} 1\{x_{ij} = h\})`, the expected log
    probabilities :math:`E[\log p_{jgh}] = E[\log(1 - s_{jg,h+1})] + \sum_{x \le h}
    E[\log s_{jgx}]` and the KL divergences are the same in both forms.
    """
    X, W, H = problem.X, problem.W, problem.H

    def update_classes(beta_a: Array, beta_b: Array, dirichlet: Array) -> tuple[Array, Array]:
        log_p, log_1mp, log_class_probs = expected_logs(
            beta_a, beta_b, dirichlet, H, problem.class_mask
        )
        posterior, log_normaliser = class_posterior(
            log_p, log_1mp, log_class_probs, X, W, complete=complete
        )
        elbo = (
            log_normaliser
            - _kl_beta(beta_a, beta_b, prior_a, prior_b).sum()
            - _kl_dirichlet(dirichlet, prior_dirichlet, problem.class_mask)
        )
        return posterior, elbo

    def iterate(state: _CAVIState) -> _CAVIState:
        beta_a, beta_b, dirichlet, n_iter, _ = state
        posterior, elbo = update_classes(beta_a, beta_b, dirichlet)
        R, N = expected_counts(posterior, X, W, complete=complete)
        R_group = jnp.einsum("jl,jlg->jg", R, H)
        N_group = jnp.einsum("jl,jlg->jg", N, H)
        beta_a_new = prior_a + R_group
        beta_b_new = prior_b + N_group - R_group
        dirichlet_new = prior_dirichlet + posterior.sum(axis=0)
        change = jnp.maximum(
            jnp.max(jnp.abs(beta_a_new / (beta_a_new + beta_b_new) - beta_a / (beta_a + beta_b))),
            jnp.max(jnp.abs(dirichlet_new / dirichlet_new.sum() - dirichlet / dirichlet.sum())),
        )
        _report(on_iteration, n_iter + 1, elbo, change)
        return beta_a_new, beta_b_new, dirichlet_new, n_iter + 1, change

    def not_converged(state: _CAVIState) -> Array:
        return (state[3] < max_iter) & (state[4] > tol)

    initial = (beta_a_init, beta_b_init, dirichlet_init, jnp.asarray(0), jnp.asarray(jnp.inf))
    beta_a, beta_b, dirichlet, n_iter, change = jax.lax.while_loop(not_converged, iterate, initial)
    posterior, elbo = update_classes(beta_a, beta_b, dirichlet)
    return CAVIOutput(beta_a, beta_b, dirichlet, n_iter, change <= tol, elbo, posterior)


class UtilityCAVIOutput(NamedTuple):
    """Result of :func:`utility_cavi`."""

    mean: Array
    cov: Array
    dirichlet: Array
    n_iter: Array
    converged: Array
    elbo: Array
    posterior: Array


_UtilityState = tuple[Array, Array, Array, Array, Array]

PG_SMALL = 1e-6
r"""Below this :math:`c`, :math:`\tanh(c/2)/(2c)` is replaced by its Taylor series."""


def _log_cosh_half(c: Array) -> Array:
    r""":math:`\log\cosh(c/2)`, stable for large :math:`|c|`."""
    a = jnp.abs(c) / 2
    return a + jnp.log1p(jnp.exp(-2 * a)) - jnp.log(2.0)


def polya_gamma_mean(c: Array) -> Array:
    r"""Mean of :math:`\mathrm{PG}(1, c)`: :math:`\tanh(c/2) / (2c)`, and :math:`1/4` at 0."""
    small = jnp.abs(c) < PG_SMALL
    safe = jnp.where(small, 1.0, c)
    return jnp.where(small, 0.25 - c**2 / 48, jnp.tanh(safe / 2) / (2 * safe))


def utility_moments(
    mean: Array, cov: Array, branch_design: Array, offsets: Array, row_item: Array
) -> tuple[Array, Array]:
    r"""Return the mean and the root mean square of every branch logit, each (J, G).

    :math:`\mu_{jg} = c_j + x_{jg}^\top m_{i(j)}` and
    :math:`\tilde c_{jg} = \sqrt{\mu_{jg}^2 + x_{jg}^\top V_{i(j)} x_{jg}}` for the branch
    (design row) :math:`j` of item :math:`i(j)` and the group :math:`g`.
    """
    m = mean[row_item]  # (J, P)
    V = cov[row_item]  # (J, P, P)
    mu = offsets[:, None] + jnp.einsum("jgp,jp->jg", branch_design, m)
    variance = jnp.einsum("jgp,jpq,jgq->jg", branch_design, V, branch_design)
    square = mu**2 + jnp.maximum(variance, 0.0)
    positive = square > 0  # padded groups and the last branch of an item can give exactly 0
    return mu, jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)


def utility_expected_logs(
    mean: Array,
    cov: Array,
    dirichlet: Array,
    branch_design: Array,
    offsets: Array,
    row_item: Array,
    H: Array,
    class_mask: Array,
) -> tuple[Array, Array, Array]:
    r"""Return the bounds on the expected log probabilities of the branches, each (J, L).

    A design row is the step :math:`1\{X \ge t\}` of the branch :math:`t`: it succeeds when the
    person does not choose :math:`o_t`, with probability :math:`\sigma(-\psi)`. With the
    Pólya-Gamma variable optimized out (Polson, Scott & Windle, 2013; Durante & Rigon, 2019),

    .. math::

        E[\log\sigma(\pm\psi)] \ge \pm\tfrac12\mu - \log 2 - \log\cosh(\tilde c / 2),

    which equals the Jaakkola-Jordan bound at :math:`\xi = \tilde c` (Jaakkola & Jordan,
    2000). Also returns :math:`E[\log\pi_c]` (``-inf`` for excluded classes).
    """
    mu, c = utility_moments(mean, cov, branch_design, offsets, row_item)
    common = -jnp.log(2.0) - _log_cosh_half(c)
    return (
        jnp.einsum("jg,jlg->jl", -mu / 2 + common, H),
        jnp.einsum("jg,jlg->jl", mu / 2 + common, H),
        jnp.where(class_mask, digamma(dirichlet) - digamma(dirichlet.sum()), -jnp.inf),
    )


def _kl_normal(mean: Array, cov: Array, prior_mean: Array, prior_precision: Array) -> Array:
    r"""Return the KL divergences of the normal posteriors from their priors, summed over items.

    :math:`\mathrm{KL}(\mathcal{N}(m, V)\,\|\,\mathcal{N}(m_0, \mathrm{diag}(\lambda_0)^{-1}))`.
    """
    diagonal = jnp.diagonal(cov, axis1=1, axis2=2)
    _, log_det = jnp.linalg.slogdet(cov)
    return 0.5 * jnp.sum(
        jnp.sum(prior_precision * (diagonal + (mean - prior_mean) ** 2), axis=1)
        - mean.shape[1]
        - jnp.sum(jnp.log(prior_precision), axis=1)
        - log_det
    )


def utility_cavi(
    X: Array,
    W: Array,
    H: Array,
    class_mask: Array,
    branch_design: Array,
    offsets: Array,
    row_item: Array,
    mean_init: Array,
    cov_init: Array,
    dirichlet_init: Array,
    *,
    prior_mean: Array,
    prior_precision: Array,
    prior_dirichlet: Array,
    tol: float | Array,
    max_iter: int | Array,
    on_iteration: Callable[..., None] | None = None,
) -> UtilityCAVIOutput:
    r"""Variational Bayes for option utilities by stick-breaking and Pólya-Gamma augmentation.

    The rows of ``X`` and ``W`` (shape (N, J)) are the branches :math:`t` of the items in
    stick-breaking form (see :meth:`flexpydcm.Model.mc_rdina`): :math:`x_{it} = 1\{X \ge t\}`,
    observed when :math:`X \ge t - 1`. The branch logit of the persons in group :math:`g` of
    branch :math:`j` is :math:`\psi_{jg} = c_j + x_{jg}^\top\theta_{i(j)}` with the item's
    parameters :math:`\theta_i \sim \mathcal{N}(m_0, \mathrm{diag}(\lambda_0)^{-1})`
    (``branch_design`` (J, G, P), ``offsets`` (J,), ``row_item`` (J,)), and
    :math:`\pi \sim \mathrm{Dir}(\alpha_0)`. Every branch factor is written with
    :math:`\omega \sim \mathrm{PG}(1, 0)` (Polson, Scott & Windle, 2013; Linderman, Johnson &
    Adams, 2015), and the posterior is approximated by
    :math:`q(\pi)\prod_i q(z_i)\,q(\omega_i \mid z_i)\prod_i q(\theta_i)`. Given
    :math:`q(\theta)`, the optimal :math:`q(\omega_{ij} \mid z_i = c)` is
    :math:`\mathrm{PG}(1, \tilde c_{jg(c)})` (:func:`utility_moments`) and the class update
    uses the bounds of :func:`utility_expected_logs`. With the expected numbers of persons
    who reach and who choose the branch, :math:`A_{jg}` and :math:`B_{jg}`, and
    :math:`\bar\omega_{jg} = \tanh(\tilde c_{jg}/2)/(2\tilde c_{jg})`,

    .. math::

        V_i^{-1} = \mathrm{diag}(\lambda_0) + \sum_{j \in i}\sum_g A_{jg}\bar\omega_{jg}\,
            x_{jg}x_{jg}^\top, \qquad
        m_i = V_i\Bigl(\mathrm{diag}(\lambda_0) m_0 + \sum_{j \in i}\sum_g
            \bigl(B_{jg} - \tfrac12 A_{jg} - A_{jg}\bar\omega_{jg} c_j\bigr) x_{jg}\Bigr),

    and :math:`\alpha = \alpha_0 + \sum_i r_i`. The evidence lower bound is the summed log
    normaliser of the class update minus the KL divergences of :math:`q(\theta)` and
    :math:`q(\pi)`; every update is closed form and the bound does not decrease.
    ``on_iteration`` (static) receives ``(iteration, ELBO, max change)``; the change is that
    of the posterior means of the parameters and the class proportions.
    """
    n_items = prior_mean.shape[0]

    def update_classes(mean: Array, cov: Array, dirichlet: Array) -> tuple[Array, Array]:
        log_p, log_1mp, log_class_probs = utility_expected_logs(
            mean, cov, dirichlet, branch_design, offsets, row_item, H, class_mask
        )
        posterior, log_normaliser = class_posterior(
            log_p, log_1mp, log_class_probs, X, W, complete=False
        )
        elbo = (
            log_normaliser
            - _kl_normal(mean, cov, prior_mean, prior_precision)
            - _kl_dirichlet(dirichlet, prior_dirichlet, class_mask)
        )
        return posterior, elbo

    def update_utilities(mean: Array, cov: Array, posterior: Array) -> tuple[Array, Array]:
        _, c = utility_moments(mean, cov, branch_design, offsets, row_item)
        R, N = expected_counts(posterior, X, W, complete=False)
        reached = jnp.einsum("jl,jlg->jg", N, H)
        chosen = reached - jnp.einsum("jl,jlg->jg", R, H)
        weight = reached * polya_gamma_mean(c)
        precision = jax.ops.segment_sum(
            jnp.einsum("jg,jgp,jgq->jpq", weight, branch_design, branch_design),
            row_item,
            num_segments=n_items,
        ) + jax.vmap(jnp.diag)(prior_precision)
        linear = (
            jax.ops.segment_sum(
                jnp.einsum(
                    "jg,jgp->jp", chosen - reached / 2 - weight * offsets[:, None], branch_design
                ),
                row_item,
                num_segments=n_items,
            )
            + prior_precision * prior_mean
        )
        cov_new = jnp.linalg.inv(precision)
        cov_new = (cov_new + jnp.swapaxes(cov_new, 1, 2)) / 2
        return jnp.einsum("ipq,iq->ip", cov_new, linear), cov_new

    def iterate(state: _UtilityState) -> _UtilityState:
        mean, cov, dirichlet, n_iter, _ = state
        posterior, elbo = update_classes(mean, cov, dirichlet)
        mean_new, cov_new = update_utilities(mean, cov, posterior)
        dirichlet_new = prior_dirichlet + posterior.sum(axis=0)
        change = jnp.maximum(
            jnp.max(jnp.abs(mean_new - mean)),
            jnp.max(jnp.abs(dirichlet_new / dirichlet_new.sum() - dirichlet / dirichlet.sum())),
        )
        _report(on_iteration, n_iter + 1, elbo, change)
        return mean_new, cov_new, dirichlet_new, n_iter + 1, change

    def not_converged(state: _UtilityState) -> Array:
        return (state[3] < max_iter) & (state[4] > tol)

    initial = (mean_init, cov_init, dirichlet_init, jnp.asarray(0), jnp.asarray(jnp.inf))
    mean, cov, dirichlet, n_iter, change = jax.lax.while_loop(not_converged, iterate, initial)
    posterior, elbo = update_classes(mean, cov, dirichlet)
    return UtilityCAVIOutput(mean, cov, dirichlet, n_iter, change <= tol, elbo, posterior)


class MCSDTCAVIOutput(NamedTuple):
    """Result of :func:`mc_sdt_cavi`."""

    mean: Array
    cov: Array
    knowledge: Array
    ability_a: Array
    ability_b: Array
    n_iter: Array
    converged: Array
    elbo: Array


_MCSDTState = tuple[Array, Array, Array, Array, Array, Array, Array]


def mc_sdt_branch_moments(
    mean: Array, cov: Array, branch_design: Array, offsets: Array
) -> tuple[Array, Array]:
    r"""Return the mean and the root mean square of every branch logit, each (J, T, 2).

    :math:`\mu_{jts} = c_{jt} + x_{jts}^\top m_j` and
    :math:`\tilde c_{jts} = \sqrt{\mu_{jts}^2 + x_{jts}^\top V_j x_{jts}}` for branch :math:`t`
    of item :math:`j` and the knowledge state :math:`s \in \{0, 1\}`.
    """
    mu = offsets[:, :, None] + jnp.einsum("jtsp,jp->jts", branch_design, mean)
    variance = jnp.einsum("jtsp,jpq,jtsq->jts", branch_design, cov, branch_design)
    square = mu**2 + jnp.maximum(variance, 0.0)
    positive = square > 0  # padded branches give exactly 0
    return mu, jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)


def mc_sdt_expected_logs(
    mean: Array,
    cov: Array,
    branch_design: Array,
    offsets: Array,
    reached: Array,
    chosen: Array,
) -> Array:
    r"""Return the bound on :math:`E_{q(\theta_j)}[\log P(y_{ij} \mid S_{ij} = s)]`, (N, J, 2).

    With :math:`r_{ijt} = 1\{y_{ij} \text{ reaches branch } t\}`,
    :math:`z_{ijt} = 1\{y_{ij} = o_{jt}\}` and the Pólya-Gamma variables optimized out
    (Polson, Scott & Windle, 2013; Durante & Rigon, 2019),

    .. math::

        \ell_{ijs} = \sum_t \bigl(z_{ijt} - \tfrac12 r_{ijt}\bigr)\mu_{jts}
            - r_{ijt}\bigl(\log 2 + \log\cosh(\tilde c_{jts}/2)\bigr).
    """
    mu, c = mc_sdt_branch_moments(mean, cov, branch_design, offsets)
    return jnp.einsum("ijt,jts->ijs", chosen - reached / 2, mu) - jnp.einsum(
        "ijt,jts->ijs", reached, jnp.log(2.0) + _log_cosh_half(c)
    )


def _entropy_bernoulli(p: Array) -> Array:
    """Entropy of Bernoulli(p), 0 at p = 0 and 1."""
    inside = (p > 0) & (p < 1)
    safe = jnp.where(inside, p, 0.5)
    return jnp.where(inside, -safe * jnp.log(safe) - (1 - safe) * jnp.log1p(-safe), 0.0)


def mc_sdt_elbo(
    mean: Array,
    cov: Array,
    knowledge: Array,
    ability_a: Array,
    ability_b: Array,
    branch_design: Array,
    offsets: Array,
    reached: Array,
    chosen: Array,
    observed: Array,
    *,
    prior_mean: Array,
    prior_precision: Array,
    prior_a: float | Array,
    prior_b: float | Array,
) -> Array:
    r"""Evidence lower bound of the MC-SDT model (see :func:`mc_sdt_cavi`).

    .. math::

        \mathcal{L} = \sum_{ij \text{ observed}} \Bigl[(1 - \varphi_{ij})\ell_{ij0}
            + \varphi_{ij}\ell_{ij1} + \varphi_{ij} E[\log\lambda_i]
            + (1 - \varphi_{ij}) E[\log(1 - \lambda_i)] + H(\varphi_{ij})\Bigr]
            - \sum_i \mathrm{KL}(q(\lambda_i)\,\|\,p(\lambda_i))
            - \sum_j \mathrm{KL}(q(\theta_j)\,\|\,p(\theta_j)).
    """
    logs = mc_sdt_expected_logs(mean, cov, branch_design, offsets, reached, chosen)
    total = ability_a + ability_b
    log_known = (digamma(ability_a) - digamma(total))[:, None]
    log_unknown = (digamma(ability_b) - digamma(total))[:, None]
    per_response = (
        (1 - knowledge) * (logs[..., 0] + log_unknown)
        + knowledge * (logs[..., 1] + log_known)
        + _entropy_bernoulli(knowledge)
    )
    return (
        jnp.sum(jnp.where(observed, per_response, 0.0))
        - jnp.sum(_kl_beta(ability_a, ability_b, prior_a, prior_b))
        - _kl_normal(mean, cov, prior_mean, prior_precision)
    )


def mc_sdt_cavi(
    branch_design: Array,
    offsets: Array,
    reached: Array,
    chosen: Array,
    observed: Array,
    mean_init: Array,
    cov_init: Array,
    knowledge_init: Array,
    *,
    prior_mean: Array,
    prior_precision: Array,
    prior_a: float | Array,
    prior_b: float | Array,
    tol: float | Array,
    max_iter: int | Array,
    collapsed: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> MCSDTCAVIOutput:
    r"""Variational Bayes for the multiple-choice signal detection model by stick-breaking.

    Person :math:`i` knows the answer to item :math:`j` (:math:`S_{ij} = 1`) with probability
    :math:`\lambda_i \sim \mathrm{Beta}(a_0, b_0)`, and chooses its options by stick-breaking
    with branch logits :math:`\psi_{jt}(s) = c_{jt} + x_{jts}^\top\theta_j`
    (``branch_design`` (J, T, 2, P), ``offsets`` (J, T); see
    :func:`flexpydcm.fit_mc_sdt`), :math:`\theta_j \sim \mathcal{N}(m_0,
    \mathrm{diag}(\lambda_0)^{-1})`. ``reached`` and ``chosen`` (N, J, T) flag the branches a
    response reaches and the one it stops at; ``observed`` (N, J) the observed responses.
    With Pólya-Gamma augmentation of every branch factor (Polson, Scott & Windle, 2013;
    Linderman, Johnson & Adams, 2015) the mean-field posterior
    :math:`\prod_j q(\theta_j)\prod_i q(\lambda_i)\prod_{ij} q(S_{ij})\,q(\omega_{ij} \mid
    S_{ij})` has the closed-form updates (Itamiya, 2026, for the multiple-choice signal
    detection model of DeCarlo, 2021)

    .. math::

        \operatorname{logit}\varphi_{ij} = E[\log\lambda_i] - E[\log(1 - \lambda_i)]
            + \ell_{ij1} - \ell_{ij0}, \qquad
        q(\lambda_i) = \mathrm{Beta}\Bigl(a_0 + \sum_j \varphi_{ij},\;
            b_0 + \sum_j (1 - \varphi_{ij})\Bigr),

        V_j^{-1} = \mathrm{diag}(\lambda_0) + \sum_{ts} A_{jts}\bar\omega_{jts}
            x_{jts}x_{jts}^\top, \qquad
        m_j = V_j\Bigl(\mathrm{diag}(\lambda_0) m_0 + \sum_{ts}
            \bigl(B_{jts} - \tfrac12 A_{jts} - A_{jts}\bar\omega_{jts} c_{jt}\bigr)x_{jts}\Bigr),

    with :math:`\ell` from :func:`mc_sdt_expected_logs`, the expected numbers of responses in
    state :math:`s` that reach and that stop at branch :math:`t`, :math:`A_{jts}` and
    :math:`B_{jts}`, and :math:`\bar\omega_{jts} = \tanh(\tilde c_{jts}/2)/(2\tilde c_{jts})`.
    The bound (:func:`mc_sdt_elbo`) does not decrease.

    With ``collapsed=True`` (static) :math:`\lambda_i` is integrated out (Teh, Newman &
    Welling, 2006) and the prior odds of :math:`S_{ij}` are the leave-one-out Pólya urn with
    the expected counts (the zeroth-order approximation of Asuncion et al., 2009):

    .. math::

        \operatorname{logit}\varphi_{ij} = \log\bigl(a_0 + \textstyle\sum_{k \ne j}
            \varphi_{ik}\bigr) - \log\bigl(b_0 + \textstyle\sum_{k \ne j}
            (1 - \varphi_{ik})\bigr) + \ell_{ij1} - \ell_{ij0},

    all :math:`\varphi` being updated from those of the previous iteration. This keeps the
    dependence of a person's knowledge states through :math:`\lambda_i`, but the updates
    are not coordinate ascent of one bound, so the bound need not increase. :math:`q(\lambda_i)`
    is then reported as :math:`\mathrm{Beta}(a_0 + \sum_j \varphi_{ij}, b_0 + \sum_j (1 -
    \varphi_{ij}))`, the posterior of :math:`\lambda_i` given the expected counts, and the
    ELBO is :func:`mc_sdt_elbo` with it, a lower bound of the log marginal likelihood all the
    same.

    The updates run in the order :math:`q(S)`, :math:`q(\lambda)`, :math:`q(\theta)`; the
    change is that of the posterior means of the parameters and of the knowledge
    probabilities. ``on_iteration`` (static) receives ``(iteration, ELBO, max change)``.
    """
    n_observed = observed.sum(axis=1)

    def update_abilities(knowledge: Array) -> tuple[Array, Array]:
        known = jnp.where(observed, knowledge, 0.0).sum(axis=1)
        return prior_a + known, prior_b + n_observed - known

    def update_knowledge(mean: Array, cov: Array, knowledge: Array, a: Array, b: Array) -> Array:
        logs = mc_sdt_expected_logs(mean, cov, branch_design, offsets, reached, chosen)
        if collapsed:
            others = a[:, None] - prior_a - knowledge  # sum of the other items' phi
            rest = (n_observed[:, None] - 1) - others
            prior_logit = jnp.log(prior_a + others) - jnp.log(prior_b + rest)
        else:
            prior_logit = (digamma(a) - digamma(b))[:, None]
        logit = prior_logit + logs[..., 1] - logs[..., 0]
        return jnp.where(observed, jax.nn.sigmoid(logit), 0.0)

    def update_parameters(mean: Array, cov: Array, knowledge: Array) -> tuple[Array, Array]:
        _, c = mc_sdt_branch_moments(mean, cov, branch_design, offsets)
        weights = jnp.stack([1 - knowledge, knowledge], axis=-1) * observed[..., None]
        reach = jnp.einsum("ijs,ijt->jts", weights, reached)
        stop = jnp.einsum("ijs,ijt->jts", weights, chosen)
        weight = reach * polya_gamma_mean(c)
        precision = jnp.einsum(
            "jts,jtsp,jtsq->jpq", weight, branch_design, branch_design
        ) + jax.vmap(jnp.diag)(prior_precision)
        linear = (
            jnp.einsum(
                "jts,jtsp->jp", stop - reach / 2 - weight * offsets[:, :, None], branch_design
            )
            + prior_precision * prior_mean
        )
        cov_new = jnp.linalg.inv(precision)
        cov_new = (cov_new + jnp.swapaxes(cov_new, 1, 2)) / 2
        return jnp.einsum("jpq,jq->jp", cov_new, linear), cov_new

    def elbo_of(mean: Array, cov: Array, knowledge: Array, a: Array, b: Array) -> Array:
        return mc_sdt_elbo(
            mean,
            cov,
            knowledge,
            a,
            b,
            branch_design,
            offsets,
            reached,
            chosen,
            observed,
            prior_mean=prior_mean,
            prior_precision=prior_precision,
            prior_a=prior_a,
            prior_b=prior_b,
        )

    def iterate(state: _MCSDTState) -> _MCSDTState:
        mean, cov, knowledge, a, b, n_iter, _ = state
        knowledge_new = update_knowledge(mean, cov, knowledge, a, b)
        a_new, b_new = update_abilities(knowledge_new)
        mean_new, cov_new = update_parameters(mean, cov, knowledge_new)
        change = jnp.maximum(
            jnp.max(jnp.abs(mean_new - mean)), jnp.max(jnp.abs(knowledge_new - knowledge))
        )
        if on_iteration is not None:  # the bound of the state entering the iteration
            _report(on_iteration, n_iter + 1, elbo_of(mean, cov, knowledge, a, b), change)
        return mean_new, cov_new, knowledge_new, a_new, b_new, n_iter + 1, change

    def not_converged(state: _MCSDTState) -> Array:
        return (state[5] < max_iter) & (state[6] > tol)

    knowledge0 = jnp.where(observed, knowledge_init, 0.0)
    a0, b0 = update_abilities(knowledge0)
    initial = (mean_init, cov_init, knowledge0, a0, b0, jnp.asarray(0), jnp.asarray(jnp.inf))
    mean, cov, knowledge, a, b, n_iter, change = jax.lax.while_loop(not_converged, iterate, initial)
    return MCSDTCAVIOutput(
        mean, cov, knowledge, a, b, n_iter, change <= tol, elbo_of(mean, cov, knowledge, a, b)
    )


class HMMOutput(NamedTuple):
    """Result of :func:`hmm_em`."""

    delta: Array
    log_initial: Array
    log_transition: Array
    n_iter: Array
    converged: Array
    loglik: Array
    posterior: Array
    item_class_probs: Array


def time_log_likelihoods(log_p: Array, log_1mp: Array, X: Array, W: Array) -> Array:
    r"""Log-likelihood of every person's responses at every time point in every class.

    .. math::

        e_{itc} = \sum_j w_{ijt}\bigl[x_{ijt}\log P_{jc} + (1 - x_{ijt})\log(1 - P_{jc})\bigr]

    Parameters
    ----------
    log_p, log_1mp : Array, shape (J, L)
    X, W : Array, shape (N, T, J)
        Responses and observation indicators of the design rows at every time point.

    Returns
    -------
    Array, shape (N, T, L)
    """
    return jnp.einsum("ntj,jl->ntl", W * X, log_p) + jnp.einsum("ntj,jl->ntl", W * (1 - X), log_1mp)


def forward_backward(
    emission: Array, log_initial: Array, log_transition: Array
) -> tuple[Array, Array, Array]:
    r"""Posterior of the hidden attribute patterns of a first-order Markov chain.

    With the forward and backward quantities (Baum, Petrie, Soules & Weiss, 1970; Rabiner, 1989)

    .. math::

        a_{i1c} = \pi_c e^{e_{i1c}}, \qquad
        a_{i,t+1,c'} = e^{e_{i,t+1,c'}} \sum_c a_{itc}\tau^{(t)}_{cc'}, \qquad
        b_{iTc} = 1, \qquad
        b_{itc} = \sum_{c'} \tau^{(t)}_{cc'} e^{e_{i,t+1,c'}} b_{i,t+1,c'},

    the likelihood is :math:`L_i = \sum_c a_{iTc}`, the posterior of the pattern at time
    :math:`t` is :math:`a_{itc} b_{itc} / L_i`, and the expected transitions are
    :math:`\xi^{(t)}_{cc'} = \sum_i a_{itc}\tau^{(t)}_{cc'} e^{e_{i,t+1,c'}} b_{i,t+1,c'}
    / L_i`. Everything is computed on the log scale.

    Parameters
    ----------
    emission : Array, shape (N, T, L)
        :func:`time_log_likelihoods`.
    log_initial : Array, shape (L,)
    log_transition : Array, shape (T - 1, L, L)

    Returns
    -------
    posterior : Array, shape (N, T, L)
    transitions : Array, shape (T - 1, L, L)
        Expected numbers of transitions :math:`\xi^{(t)}_{cc'}`, summed over persons.
    person_logliks : Array, shape (N,)
    """
    n_times = emission.shape[1]
    forward = [log_initial + emission[:, 0]]
    for t in range(1, n_times):
        forward.append(
            logsumexp(forward[-1][:, :, None] + log_transition[t - 1][None], axis=1)
            + emission[:, t]
        )
    backward = [jnp.zeros_like(forward[-1])]
    for t in range(n_times - 2, -1, -1):
        backward.insert(
            0,
            logsumexp(
                log_transition[t][None] + (emission[:, t + 1] + backward[0])[:, None, :], axis=2
            ),
        )
    person_logliks = logsumexp(forward[-1], axis=1)
    log_a, log_b = jnp.stack(forward, axis=1), jnp.stack(backward, axis=1)
    posterior = jnp.exp(log_a + log_b - person_logliks[:, None, None])
    transitions = jnp.stack(
        [
            jnp.exp(
                log_a[:, t, :, None]
                + log_transition[t][None]
                + (emission[:, t + 1] + log_b[:, t + 1])[:, None, :]
                - person_logliks[:, None, None]
            ).sum(axis=0)
            for t in range(n_times - 1)
        ]
    )
    return posterior, transitions, person_logliks


def hmm_person_logliks(
    delta: Array,
    log_initial: Array,
    log_transition: Array,
    problem: Problem,
    bound: float | Array,
) -> Array:
    """Marginal log-likelihood of every person of a longitudinal model, shape (N,).

    ``problem.X`` and ``problem.W`` have shape (N, T, J); see :func:`forward_backward`.
    """
    P = item_probabilities(delta, problem.M, problem.link_id, bound)
    emission = time_log_likelihoods(jnp.log(P), jnp.log1p(-P), problem.X, problem.W)
    return forward_backward(emission, log_initial, log_transition)[2]


def hmm_em(
    problem: Problem,
    delta0: Array,
    log_initial0: Array,
    log_transition0: Array,
    *,
    tol: float | Array,
    max_iter: int | Array,
    bound: float | Array,
    n_newton: int,
    monotone: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> HMMOutput:
    r"""Marginal maximum likelihood of a longitudinal (hidden Markov) DCM by EM.

    The E-step is :func:`forward_backward`. The item M-step is that of :func:`em` with the
    expected counts summed over the time points,
    :math:`R_{jc} = \sum_{i,t} w_{ijt} x_{ijt} r_{itc}` and
    :math:`N_{jc} = \sum_{i,t} w_{ijt} r_{itc}`; the latent M-step is closed form,
    :math:`\hat\pi_c = N^{-1}\sum_i r_{i1c}` and
    :math:`\hat\tau^{(t)}_{cc'} = \xi^{(t)}_{cc'} / \sum_{c''}\xi^{(t)}_{cc''}`
    (Baum-Welch). ``problem.X`` and ``problem.W`` have shape (N, T, J). ``monotone`` projects
    the group proportions of monotone items on their order, as in :func:`em`; ``n_newton``
    and ``monotone`` must be static under ``jax.jit``. ``on_iteration`` is as in :func:`em`.
    """
    X, W = problem.X, problem.W

    def e_step(
        delta: Array, log_initial: Array, log_transition: Array
    ) -> tuple[Array, Array, Array, Array]:
        P = item_probabilities(delta, problem.M, problem.link_id, bound)
        emission = time_log_likelihoods(jnp.log(P), jnp.log1p(-P), X, W)
        posterior, transitions, person_logliks = forward_backward(
            emission, log_initial, log_transition
        )
        return P, posterior, transitions, person_logliks.sum()

    def iterate(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        delta, log_initial, log_transition, n_iter, _ = state
        P, posterior, transitions, loglik = e_step(delta, log_initial, log_transition)
        R = jnp.einsum("ntj,ntl->jl", W * X, posterior)
        N = jnp.einsum("ntj,ntl->jl", W, posterior)
        delta_new = _m_step_items(delta, R, N, problem, bound, n_newton, monotone=monotone)
        log_initial_new = jnp.log(jnp.maximum(posterior[:, 0].mean(axis=0), MIN_CLASS_PROBABILITY))
        rows = transitions / jnp.maximum(transitions.sum(axis=2, keepdims=True), 1e-300)
        log_transition_new = jnp.log(jnp.maximum(rows, MIN_CLASS_PROBABILITY))
        P_new = item_probabilities(delta_new, problem.M, problem.link_id, bound)
        change = jnp.maximum(
            jnp.max(jnp.abs(P_new - P)),
            jnp.maximum(
                jnp.max(jnp.abs(jnp.exp(log_initial_new) - jnp.exp(log_initial))),
                jnp.max(jnp.abs(jnp.exp(log_transition_new) - jnp.exp(log_transition))),
            ),
        )
        _report(on_iteration, n_iter + 1, loglik, change)
        return delta_new, log_initial_new, log_transition_new, n_iter + 1, change

    def not_converged(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        return (state[3] < max_iter) & (state[4] > tol)

    initial = (delta0, log_initial0, log_transition0, jnp.asarray(0), jnp.asarray(jnp.inf))
    delta, log_initial, log_transition, n_iter, change = jax.lax.while_loop(
        not_converged, iterate, initial
    )
    P, posterior, _, loglik = e_step(delta, log_initial, log_transition)
    return HMMOutput(
        delta, log_initial, log_transition, n_iter, change <= tol, loglik, posterior, P
    )


class HMMCAVIOutput(NamedTuple):
    """Result of :func:`hmm_cavi`."""

    beta_a: Array
    beta_b: Array
    initial: Array
    transition: Array
    n_iter: Array
    converged: Array
    elbo: Array
    posterior: Array


_HMMCAVIState = tuple[Array, Array, Array, Array, Array, Array]


def hmm_cavi(
    problem: Problem,
    beta_a_init: Array,
    beta_b_init: Array,
    initial_init: Array,
    transition_init: Array,
    *,
    prior_a: float | Array,
    prior_b: float | Array,
    prior_initial: Array,
    prior_transition: Array,
    tol: float | Array,
    max_iter: int | Array,
    on_iteration: Callable[..., None] | None = None,
) -> HMMCAVIOutput:
    r"""Variational Bayes for a longitudinal (hidden Markov) DCM by coordinate ascent.

    Model (Yamaguchi & Martinez, 2024): the classes :math:`z_{i1}, \dots, z_{iT}` of a person
    form a Markov chain, with conjugate priors

    .. math::

        \theta_{jg} \sim \mathrm{Beta}(a_0, b_0), \qquad \pi \sim \mathrm{Dir}(\delta_0),
        \qquad \tau^{(t)}_{c\cdot} \sim \mathrm{Dir}(\omega_{0c\cdot})

    on the success probability of every group :math:`g` of classes that item :math:`j` cannot
    distinguish, the initial class proportions and every row of the transition matrix of every
    pair of consecutive time points. The posterior is approximated by
    :math:`q(Z)\,q(\theta)\,q(\pi)\,q(\tau)`, where :math:`q(Z)` keeps the dependence between
    the time points of a person (structured mean field). :math:`q(Z)` is the posterior of a
    hidden Markov chain with the expected log parameters

    .. math::

        E[\log\pi_c] = \psi(\delta_c) - \psi\Bigl(\sum_{c'}\delta_{c'}\Bigr), \qquad
        E[\log\tau^{(t)}_{cc'}] = \psi(\omega^{(t)}_{cc'})
        - \psi\Bigl(\sum_{c''}\omega^{(t)}_{cc''}\Bigr),

    :math:`E[\log\theta_{jg}]` and :math:`E[\log(1 - \theta_{jg})]` (:func:`expected_logs`) in
    place of the log parameters, computed by :func:`forward_backward`. With its marginals
    :math:`r_{itc}` and expected transitions :math:`\xi^{(t)}_{cc'}` the other updates are

    .. math::

        a_{jg} = a_0 + \sum_{i,t} w_{ijt} x_{ijt} r_{itg}, \quad
        b_{jg} = b_0 + \sum_{i,t} w_{ijt} (1 - x_{ijt}) r_{itg}, \quad
        \delta_c = \delta_{0c} + \sum_i r_{i1c}, \quad
        \omega^{(t)}_{cc'} = \omega_{0cc'} + \xi^{(t)}_{cc'}.

    The evidence lower bound is the summed log normaliser of :math:`q(Z)` (the forward pass)
    minus the KL divergences of :math:`q(\theta)`, :math:`q(\pi)` and every row of
    :math:`q(\tau)` from their priors.

    Parameters
    ----------
    problem : Problem
        ``X`` and ``W`` have shape (N, T, J).
    beta_a_init, beta_b_init : Array, shape (J, G)
    initial_init : Array, shape (L,)
        Dirichlet parameters of the initial class proportions.
    transition_init : Array, shape (T - 1, L, L)
        Dirichlet parameters of the rows of the transition matrices.
    prior_a, prior_b : float or Array, shape (J, G)
    prior_initial : Array, shape (L,)
    prior_transition : Array, shape (T - 1, L, L) or (L, L)
    tol, max_iter
        Convergence when the largest change of the posterior means is at most ``tol``.
    on_iteration
        As in :func:`cavi` (static; reports the ELBO).
    """
    X, W, H = problem.X, problem.W, problem.H
    every_class = jnp.ones_like(prior_initial, dtype=bool)
    prior_transition = jnp.broadcast_to(prior_transition, transition_init.shape)

    def update_classes(
        beta_a: Array, beta_b: Array, initial: Array, transition: Array
    ) -> tuple[Array, Array, Array]:
        log_p, log_1mp, log_initial = expected_logs(beta_a, beta_b, initial, H, every_class)
        log_transition = digamma(transition) - digamma(transition.sum(axis=2, keepdims=True))
        emission = time_log_likelihoods(log_p, log_1mp, X, W)
        posterior, transitions, log_normalisers = forward_backward(
            emission, log_initial, log_transition
        )
        kl_rows = jax.vmap(jax.vmap(_kl_dirichlet, in_axes=(0, 0, None)), in_axes=(0, 0, None))(
            transition, prior_transition, every_class
        )
        elbo = (
            log_normalisers.sum()
            - _kl_beta(beta_a, beta_b, prior_a, prior_b).sum()
            - _kl_dirichlet(initial, prior_initial, every_class)
            - kl_rows.sum()
        )
        return posterior, transitions, elbo

    def iterate(state: _HMMCAVIState) -> _HMMCAVIState:
        beta_a, beta_b, initial, transition, n_iter, _ = state
        posterior, transitions, elbo = update_classes(beta_a, beta_b, initial, transition)
        R = jnp.einsum("ntj,ntl->jl", W * X, posterior)
        N = jnp.einsum("ntj,ntl->jl", W, posterior)
        R_group = jnp.einsum("jl,jlg->jg", R, H)
        N_group = jnp.einsum("jl,jlg->jg", N, H)
        beta_a_new = prior_a + R_group
        beta_b_new = prior_b + N_group - R_group
        initial_new = prior_initial + posterior[:, 0].sum(axis=0)
        transition_new = prior_transition + transitions

        def row_means(values: Array) -> Array:
            return values / values.sum(axis=-1, keepdims=True)

        change = jnp.maximum(
            jnp.max(jnp.abs(beta_a_new / (beta_a_new + beta_b_new) - beta_a / (beta_a + beta_b))),
            jnp.maximum(
                jnp.max(jnp.abs(row_means(initial_new) - row_means(initial))),
                jnp.max(jnp.abs(row_means(transition_new) - row_means(transition))),
            ),
        )
        _report(on_iteration, n_iter + 1, elbo, change)
        return beta_a_new, beta_b_new, initial_new, transition_new, n_iter + 1, change

    def not_converged(state: _HMMCAVIState) -> Array:
        return (state[4] < max_iter) & (state[5] > tol)

    start = (
        beta_a_init,
        beta_b_init,
        initial_init,
        transition_init,
        jnp.asarray(0),
        jnp.asarray(jnp.inf),
    )
    beta_a, beta_b, initial, transition, n_iter, change = jax.lax.while_loop(
        not_converged, iterate, start
    )
    posterior, _, elbo = update_classes(beta_a, beta_b, initial, transition)
    return HMMCAVIOutput(
        beta_a, beta_b, initial, transition, n_iter, change <= tol, elbo, posterior
    )
