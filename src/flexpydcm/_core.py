r"""Estimation kernels (Core layer): pure functions of arrays, jit-compiled by the caller.

Notation: N persons, J items, L latent classes, K attributes, P (padded) parameters per item,
G (padded) groups per item. ``X`` holds the responses with missing entries set to 0 and ``W``
flags the observed entries. ``problem.group`` gives the population of every person in a
multiple-group model; the latent distribution then has one row per population.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import digamma, gammaln, log_ndtr, logsumexp, ndtr

from flexpydcm._polya_gamma import log_cosh_half, polya_gamma_mean

__all__ = [
    "CAVIOutput",
    "EMOutput",
    "MCSDTCAVIOutput",
    "Problem",
    "Regression",
    "UtilityCAVIOutput",
    "cavi",
    "class_posterior",
    "covariate_log_priors",
    "em",
    "expected_counts",
    "expected_logs",
    "higher_order_regression_log_priors",
    "item_probabilities",
    "latent_log_probs",
    "marginal_loglik",
    "mc_sdt_cavi",
    "model_margins",
    "person_logliks",
    "regression_em",
    "regression_log_priors",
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


BOUND_ROUNDING = 1e-12
"""Rounding error, relative to one plus the bound on the link scale, with which a linear
predictor of an additive item counts as at its bound."""
N_LINE_SEARCH_STEPS = 12
"""Step sizes ``1, 1/2, 1/4, ...`` tried by the Newton line searches."""
EMPTY_GROUP_COUNT = 1e-10
"""Pseudo-count that sets the success probability of a group without examinees to 0.5."""
MIN_CLASS_PROBABILITY = 1e-300
"""Floor of the class proportions before taking logarithms."""
CPT_BOUND = 1e-10
"""Bound of the conditional probabilities of a Bayesian network, keeping their logits finite."""
N_CONSTRAINED_LINE_SEARCH_STEPS = 48
"""Step halvings of the joint M-step of constrained items, down to steps of about 1e-14, so
that a probability close to 0 or 1 does not block the other parameters."""
MIN_CURVATURE = 1e-8
"""Floor of the absolute Hessian eigenvalues in the latent-distribution Newton step."""

_History = tuple[Array, ...]
_CAVIState = tuple[Array, Array, Array, Array, Array, _History]


def _empty_history(size: int, *values: Array) -> _History:
    """Buffers of ``size`` NaN rows: the objective, the convergence criterion and ``values``.

    Row ``t`` holds the state after ``t`` iterations (see :func:`_record`), so that a run of
    ``max_iter`` iterations needs ``max_iter + 1`` rows; size 0 records nothing.
    """
    scalar = jnp.asarray(0.0)
    return tuple(
        jnp.full((size, *jnp.shape(value)), jnp.nan, dtype=jnp.result_type(value, float))
        for value in (scalar, scalar, *values)
    )


def _record(history: _History, n_iter: Array, objective: Array, *values: Array) -> _History:
    """Record the objective and the parameters after ``n_iter`` iterations.

    Rows beyond the buffers are dropped; buffers of size 0 (``history_size=0``, a static
    shape) record nothing.
    """
    if history[0].shape[0] == 0:
        return history
    objective_history, change_history, *value_history = history
    return (
        objective_history.at[n_iter].set(objective, mode="drop"),
        change_history,
        *(
            buffer.at[n_iter].set(value, mode="drop")
            for buffer, value in zip(value_history, values, strict=True)
        ),
    )


def _record_change(history: _History, n_iter: Array, change: Array) -> _History:
    """Record the convergence criterion of the iteration that leads to ``n_iter`` iterations."""
    if history[0].shape[0] == 0:
        return history
    return (history[0], history[1].at[n_iter].set(change, mode="drop"), *history[2:])


class Regression(NamedTuple):
    """Person covariates of the structural model (see :func:`regression_log_priors`)."""

    covariates: Array
    """Covariates with a leading constant column, shape (N, p + 1)."""
    effects: Array
    """Effect design :math:`D`, shape (L, E)."""
    free_index: Array
    """Indices of the free coefficients in the row-major flattened (E, p + 1) matrix."""


class Problem(NamedTuple):
    """Data and design arrays of one estimation problem (see :class:`flexpydcm._design.Design`).

    ``regression`` holds the person covariates of a structural model with covariates; the
    class proportions are then those of every person, shape (N, L).

    ``person_weight`` (N,) holds the sampling weights :math:`w_i` of the persons, ``None`` for an
    unweighted fit. They multiply the log-likelihood of a person and its expected counts in
    :func:`em` and :func:`marginal_loglik`; the other kernels do not take them.

    ``latent_map`` (n_groups, n_latent, F) gives the latent parameters of every group as a linear
    function of free parameters that groups share, ``None`` when every group has its own.
    """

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
    relevance: Array
    regression: Regression | None = None
    person_weight: Array | None = None
    latent_map: Array | None = None


def log_item_probs(P: Array, problem: Problem) -> tuple[Array, Array]:
    r"""Return :math:`\log P_{jc}` and :math:`\log(1 - P_{jc})`, 0 where a row does not apply.

    In a mixture model a virtual item of component :math:`g` does not apply to the classes of
    the other components (``problem.relevance``); it then contributes a factor 1.
    """
    applies = problem.relevance > 0
    return jnp.where(applies, jnp.log(P), 0.0), jnp.where(applies, jnp.log1p(-P), 0.0)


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
    history: _History = ()
    """Log-likelihood, convergence criterion, ``delta``, ``latent_params`` and
    ``log_class_probs`` after every iteration (see ``history_size`` of :func:`em`)."""
    log_posterior: Array | None = None
    """Objective that :func:`em` maximises: ``loglik`` plus the log densities (up to a constant)
    of the item and class priors; ``loglik`` itself without priors."""


class CAVIOutput(NamedTuple):
    """Result of :func:`cavi`."""

    beta_a: Array
    beta_b: Array
    dirichlet: Array
    n_iter: Array
    converged: Array
    elbo: Array
    posterior: Array
    history: _History = ()
    """ELBO, convergence criterion, ``beta_a``, ``beta_b`` and ``dirichlet`` after every
    iteration (see ``history_size`` of :func:`cavi`)."""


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


TINY_CORRELATION = 1e-12
"""Below this absolute correlation a Plackett term uses the limit of its substitution."""


def correlation_matrix(chol_params: Array, K: int) -> Array:
    r"""Correlation matrix :math:`R = LL^\top` from the free entries of :math:`L`.

    ``chol_params`` holds the entries below the diagonal of a lower triangular matrix with
    ones on the diagonal, in the order of the pairs ``(0, 1), (0, 2), ..., (K - 2, K - 1)``
    (entry ``(j, i)`` for pair ``(i, j)``); its rows are normalised to unit length, so that
    :math:`R` is a correlation matrix for any values and the identity at zero.
    """
    rows, cols = zip(*[(j, i) for i, j in itertools.combinations(range(K), 2)], strict=True)
    lower: Array = jnp.eye(K).at[jnp.array(rows), jnp.array(cols)].set(chol_params)
    lower = lower / jnp.linalg.norm(lower, axis=1, keepdims=True)
    return lower @ lower.T


def mvn_cdf(b: Array, R: Array, nodes: Array, weights: Array) -> Array:
    r"""Return the normal orthant probability :math:`\Phi_K(b; R) = P(Z \le b)`, Z ~ N(0, R).

    By Plackett's (1954) identity, :math:`\partial\Phi_K / \partial\rho_{ij} =
    \phi_2(b_i, b_j; \rho_{ij})\,\Phi_{K-2}(\cdot)` with the conditional distribution of the
    other variables given :math:`Z_i = b_i, Z_j = b_j`. Integrating along
    :math:`R(t) = I + t(R - I)` from the independent case,

    .. math::

        \Phi_K(b; R) = \prod_k \Phi(b_k) + \sum_{i<j} \int_0^{\arcsin\rho_{ij}}
        \frac{1}{2\pi} \exp\Bigl(-\frac{b_i^2 + b_j^2 - 2 b_i b_j \sin\vartheta}
        {2\cos^2\vartheta}\Bigr)\,\Phi_{K-2}\bigl(\cdot; R(t)\bigr)\,d\vartheta,
        \qquad t = \sin\vartheta / \rho_{ij},

    where the substitution :math:`t\rho_{ij} = \sin\vartheta` removes the singularity of
    :math:`\phi_2` at :math:`|\rho| \to 1` (Genz, 2004). Every integral uses the
    Gauss-Legendre rule ``nodes``, ``weights`` on (0, 1); the integrals nest :math:`K / 2` deep.

    Parameters
    ----------
    b : Array, shape (..., K)
    R : Array, shape (..., K, K)
        Correlation matrices.
    nodes, weights : Array, shape (n,)

    Returns
    -------
    Array, shape (...)
    """
    K = b.shape[-1]
    if K == 0:
        return jnp.ones(b.shape[:-1])
    if K == 1:
        return ndtr(b[..., 0])
    total = jnp.prod(ndtr(b), axis=-1)
    for i, j in itertools.combinations(range(K), 2):
        rho = R[..., i, j]
        tiny = jnp.abs(rho) < TINY_CORRELATION
        safe_rho = jnp.where(tiny, 1.0, rho)
        top = jnp.arcsin(jnp.clip(rho, -1.0, 1.0))
        angle = top[..., None] * nodes  # (..., n)
        t = jnp.where(tiny[..., None], nodes, jnp.sin(angle) / safe_rho[..., None])
        bi, bj = b[..., i, None], b[..., j, None]
        density = (
            top[..., None]
            * jnp.exp(-(bi**2 + bj**2 - 2 * bi * bj * jnp.sin(angle)) / (2 * jnp.cos(angle) ** 2))
            / (2 * jnp.pi)
        )
        if K == 2:
            inner = jnp.ones_like(density)
        else:
            rest = [k for k in range(K) if k not in (i, j)]
            identity = jnp.eye(K)
            Rt = identity + t[..., None, None] * (R[..., None, :, :] - identity)  # (..., n, K, K)
            pair = Rt[..., [i, j], :][..., :, [i, j]]
            cross = Rt[..., rest, :][..., :, [i, j]]
            det = pair[..., 0, 0] * pair[..., 1, 1] - pair[..., 0, 1] ** 2
            inverse = (
                jnp.stack(
                    [
                        jnp.stack([pair[..., 1, 1], -pair[..., 0, 1]], axis=-1),
                        jnp.stack([-pair[..., 1, 0], pair[..., 0, 0]], axis=-1),
                    ],
                    axis=-2,
                )
                / det[..., None, None]
            )
            gain = cross @ inverse  # (..., n, K - 2, 2)
            b_pair = jnp.stack([bi, bj], axis=-1)  # (..., 1, 2)
            mean = jnp.einsum("...rp,...p->...r", gain, b_pair)
            cov = Rt[..., rest, :][..., :, rest] - gain @ jnp.swapaxes(cross, -1, -2)
            sd = jnp.sqrt(jnp.diagonal(cov, axis1=-2, axis2=-1))
            inner = mvn_cdf(
                (b[..., None, rest] - mean) / sd,
                cov / (sd[..., :, None] * sd[..., None, :]),
                nodes,
                weights,
            )
        total = total + jnp.sum(weights * density * inner, axis=-1)
    return total


def _tetrachoric_log_probs(kind: str, params: Array, problem: Problem) -> Array:
    """Unnormalised log class proportions of the tetrachoric models, shape (L,)."""
    K = problem.patterns.shape[1]
    if kind == "tetrachoric_unstructured":
        R = correlation_matrix(params[K:], K)
        signs = 1 - 2 * problem.patterns  # +1: z_k <= kappa_k, -1: z_k > kappa_k
        probs = mvn_cdf(
            signs * params[:K],
            signs[:, :, None] * R * signs[:, None, :],
            problem.nodes,
            jnp.exp(problem.log_weights),
        )
        return jnp.log(jnp.maximum(probs, MIN_CLASS_PROBABILITY))
    # One factor: the higher-order model with a probit link.
    eta = problem.nodes[:, None] * params[K:] + params[:K]
    log_joint = log_ndtr(eta) @ problem.patterns.T + log_ndtr(-eta) @ (1 - problem.patterns).T
    return logsumexp(log_joint + problem.log_weights[:, None], axis=0)


def latent_report(kind: str, params: Array, K: int) -> Array:
    r"""Parameters reported for a latent distribution (``Design.latent_report_names``).

    The tetrachoric models report the thresholds :math:`\kappa_k` and the correlations
    :math:`\rho_{kl}` (``"tetrachoric_unstructured"``) or the loadings :math:`\lambda_k`. The
    one-factor model is estimated as :math:`P(\alpha_k = 1 \mid \theta) = \Phi(a_k\theta +
    d_k)`, so :math:`\lambda_k = a_k / \sqrt{1 + a_k^2}` and :math:`\kappa_k = -d_k /
    \sqrt{1 + a_k^2}`. Other kinds report their parameters as they are.
    """
    if kind == "tetrachoric_unstructured":
        R = correlation_matrix(params[K:], K)
        upper = jnp.array(list(itertools.combinations(range(K), 2))).T
        return jnp.concatenate([params[:K], R[upper[0], upper[1]]])
    if kind.startswith("tetrachoric_one_factor"):
        slopes = params[K:]
        scale = jnp.sqrt(1 + slopes**2)
        return jnp.concatenate([-params[:K] / jnp.broadcast_to(scale, (K,)), slopes / scale])
    return params


def latent_log_probs(kind: str, params: Array, problem: Problem) -> Array:
    r"""Log class proportions :math:`\log\pi_c` of a latent distribution, shape (L,).

    ``kind`` selects the kernel and must be static under ``jax.jit``:

    - ``"saturated"``: ``params`` are the log proportions themselves.
    - ``"log_linear"``: :math:`\log\pi_c = D_c\lambda - \log Z` (Xu & von Davier, 2008).
    - ``"higher_order_free"`` / ``"_equal"`` / ``"_fixed"``: the attributes are independent
      given :math:`\theta`, each with adjacent-category logits (de la Torre & Douglas, 2004;
      for polytomous attributes Zhan, Wang & Li, 2020),

      .. math::

          P(\alpha_k = m \mid \theta) \propto \exp\Bigl(m a_k\theta + \sum_{h=1}^{m} d_{kh}\Bigr),
          \qquad \pi_c = \int \prod_k P(\alpha_k = \alpha_{ck} \mid \theta)\,\phi(\theta)\,
          d\theta,

      on a quadrature grid; with two levels :math:`P(\alpha_k = 1 \mid \theta) =
      \sigma(a_k\theta + d_{k1})`. ``params`` holds the steps :math:`d_{kh}` (attribute-major),
      then the slopes; ``problem.latent_design`` maps the steps to
      :math:`\sum_k \sum_{h \le \alpha_{ck}} d_{kh}`. Since the classes are all combinations
      of the levels, the product of the normalising constants of the attributes is the sum
      over the classes.
    - ``"common_ability_free"`` / ``"_equal"`` / ``"_fixed"``: the higher-order model of one of
      several groups with the ability :math:`\theta \sim N(\mu, \sigma^2)`; ``params`` ends with
      :math:`\mu` and :math:`\log\sigma`. The quadrature grid moves with the group,
      :math:`\theta_q = \mu + \sigma u_q` for the standard normal nodes :math:`u_q`.
    - ``"tetrachoric_unstructured"`` / ``"tetrachoric_one_factor_free"`` / ``"_equal"``:
      orthant probabilities of :math:`z \sim N_K(0, R)` with :math:`\alpha_k = 1\{z_k >
      \kappa_k\}`; ``params`` holds the thresholds and the free entries of the Cholesky factor
      of :math:`R` (see :func:`mvn_cdf`, :func:`correlation_matrix`), or the intercepts and
      slopes of the probit higher-order form of the one-factor model (see
      :func:`latent_report`).
    - ``"bayes_net"``: :math:`\log\pi_c = \sum_e |D_{ce}|\log\sigma(D_{ce}\beta_e)` with the
      logits :math:`\beta_e` of the conditional probabilities of a Bayesian network and its
      signed design :math:`D` (``problem.latent_design``); the product over the attributes sums
      to 1 over the permitted classes, so the renormalisation changes nothing.

    Classes excluded by ``problem.class_mask`` get ``-inf`` and the rest is renormalised.
    """
    if kind == "saturated":
        return params
    if kind.startswith("mixture_"):
        return _mixture_log_probs(kind.removeprefix("mixture_"), params, problem)
    if kind == "log_linear":
        unnormalised = problem.latent_design @ params
    elif kind == "bayes_net":
        signs = problem.latent_design
        unnormalised = jnp.sum(
            jnp.where(signs != 0, jax.nn.log_sigmoid(signs * params), 0.0), axis=1
        )
    elif kind.startswith("tetrachoric"):
        unnormalised = _tetrachoric_log_probs(kind, params, problem)
    else:
        K = problem.patterns.shape[1]
        n_steps = problem.latent_design.shape[1]
        ability = problem.nodes
        if kind.startswith("common_ability_"):
            ability = params[-2] + jnp.exp(params[-1]) * ability
            params = params[:-2]
        slopes = {"free": params[n_steps:], "equal": params[n_steps:], "fixed": jnp.ones(1)}[
            kind.removeprefix("higher_order_").removeprefix("common_ability_")
        ]
        eta = (
            ability[:, None] * (problem.patterns @ jnp.broadcast_to(slopes, (K,)))
            + problem.latent_design @ params[:n_steps]
        )  # (n_points, L)
        log_joint = eta - logsumexp(eta, axis=1, keepdims=True)
        unnormalised = logsumexp(log_joint + problem.log_weights[:, None], axis=0)
    unnormalised = jnp.where(problem.class_mask, unnormalised, -jnp.inf)
    return unnormalised - logsumexp(unnormalised)


def _mixture_log_probs(kind: str, params: Array, problem: Problem) -> Array:
    r""":math:`\log\omega_g + \log\pi_{c \mid g}` of the classes (g, c) of a mixture model.

    ``params`` holds the log-odds :math:`\log(\omega_g / \omega_1)`, :math:`g \ge 2`, then the
    parameters of the distribution ``kind`` of every component. The classes are
    component-major, so component :math:`g` has the classes :math:`gL, \dots, (g + 1)L - 1`;
    :math:`\pi_{\cdot \mid g}` is ``kind`` restricted to them.
    """
    n_classes = problem.class_mask.shape[0]
    L = 2 ** problem.patterns.shape[1]  # binary attributes: 2^K patterns per component
    G = n_classes // L
    log_omega = jax.nn.log_softmax(jnp.concatenate([jnp.zeros(1), params[: G - 1]]))
    inner = params[G - 1 :].reshape(G, -1)
    component = jnp.arange(n_classes) // L
    total = jnp.full(n_classes, -jnp.inf)
    for g in range(G):
        restricted = problem._replace(class_mask=problem.class_mask & (component == g))
        total = jnp.where(
            component == g, log_omega[g] + latent_log_probs(kind, inner[g], restricted), total
        )
    return total


def person_log_priors(log_class_probs: Array, group: Array) -> Array:
    """Log class proportions of every person: rows of a (n_groups, L) array, or (L,) as is."""
    if log_class_probs.ndim == 2:
        return log_class_probs[group]
    return log_class_probs


def regression_log_priors(free: Array, regression: Regression, class_mask: Array) -> Array:
    r"""Log class proportions of every person in a latent class regression, shape (N, L).

    .. math::

        \log\pi_{ic} = D_c B z_i - \log\sum_{c'} \exp(D_{c'} B z_i)

    with the covariates :math:`z_i = (1, x_i)`, the effect design :math:`D` and the
    coefficients :math:`B`, whose free entries are ``free`` and the others 0. With :math:`D = I`
    and the row of a reference class fixed at 0 this is the multinomial logit of the latent
    class regression (Dayton & Macready, 1988; Bandeen-Roche, Miglioretti, Zeger & Rathouz,
    1997); with the log-linear design of :func:`latent_log_probs` and covariates on its main
    effects only, the log-linear model with covariates. Classes excluded by ``class_mask`` get
    ``-inf``.
    """
    n_effects, n_columns = regression.effects.shape[1], regression.covariates.shape[1]
    coefficients = (
        jnp.zeros(n_effects * n_columns, dtype=free.dtype)
        .at[regression.free_index]
        .set(free)
        .reshape(n_effects, n_columns)
    )
    eta = (regression.covariates @ coefficients.T) @ regression.effects.T
    eta = jnp.where(class_mask, eta, -jnp.inf)
    return eta - logsumexp(eta, axis=1, keepdims=True)


def higher_order_regression_log_priors(
    kind: str,
    free: Array,
    covariates: Array,
    nodes: Array,
    log_weights: Array,
    patterns: Array,
    class_mask: Array,
) -> Array:
    r"""Log class proportions of every person in a higher-order latent regression, (N, L).

    The ability of person :math:`i` is :math:`\theta_i \mid x_i \sim N(x_i^\top\gamma, 1)`,
    a latent regression without intercept (it would be confounded with the :math:`d_k`), and

    .. math::

        \pi_{ic} = \int \prod_k \sigma(a_k\theta + d_k)^{\alpha_{ck}}
        \bigl(1 - \sigma(a_k\theta + d_k)\bigr)^{1 - \alpha_{ck}}\,
        \phi(\theta - x_i^\top\gamma)\,d\theta
        \approx \sum_q w_q \prod_k \sigma\bigl(a_k(u_q + x_i^\top\gamma) + d_k\bigr)^{\alpha_{ck}}
        \bigl(1 - \sigma(\cdot)\bigr)^{1 - \alpha_{ck}},

    the higher-order model of de la Torre & Douglas (2004) with its standard normal quadrature
    (nodes :math:`u_q`, weights :math:`w_q`) moved to every person's mean, as in the latent
    regression of item response models (Mislevy, 1985; Adams, Wilson & Wu, 1997). ``kind``
    (static) is ``"higher_order_free"``, ``"_equal"`` or ``"_fixed"``; ``free`` holds the K
    intercepts :math:`d_k`, the slopes :math:`a_k` (K, 1 or none) and the p coefficients
    :math:`\gamma`. ``covariates`` has a leading constant column, which is not used. Classes
    excluded by ``class_mask`` get ``-inf`` and the rest is renormalised.
    """
    K = patterns.shape[1]
    n_slopes = {"free": K, "equal": 1, "fixed": 0}[kind.removeprefix("higher_order_")]
    intercepts = free[:K]
    slopes = free[K : K + n_slopes] if n_slopes else jnp.ones(1, dtype=free.dtype)
    gamma = free[K + n_slopes :]
    means = covariates[:, 1:] @ gamma  # (N,)
    theta = nodes[None, :] + means[:, None]  # (N, Q)
    eta = theta[:, :, None] * slopes + intercepts  # (N, Q, K)
    log_joint = jax.nn.log_sigmoid(eta) @ patterns.T + jax.nn.log_sigmoid(-eta) @ (1 - patterns).T
    unnormalised = logsumexp(log_joint + log_weights[None, :, None], axis=1)
    unnormalised = jnp.where(class_mask, unnormalised, -jnp.inf)
    return unnormalised - logsumexp(unnormalised, axis=1, keepdims=True)


def covariate_log_priors(kind: str, free: Array, problem: Problem) -> Array:
    """Log class proportions of every person of a model with covariates, shape (N, L).

    ``kind`` (static) is ``"linear"`` for :func:`regression_log_priors` (saturated and
    log-linear distributions) or a higher-order kind for
    :func:`higher_order_regression_log_priors`.
    """
    regression = problem.regression
    if regression is None:
        raise ValueError("The problem has no covariates.")
    if kind.startswith("higher_order"):
        return higher_order_regression_log_priors(
            kind,
            free,
            regression.covariates,
            problem.nodes,
            problem.log_weights,
            problem.patterns,
            problem.class_mask,
        )
    return regression_log_priors(free, regression, problem.class_mask)


def _prior_rows(log_class_probs: Array, problem: Problem) -> Array:
    """Log class proportions of every person: per person with covariates, else by group."""
    if problem.regression is not None:
        return log_class_probs
    return person_log_priors(log_class_probs, problem.group)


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
    person_weight: Array | None = None,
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

    With ``person_weight`` :math:`w_i` (N,) the log normalising constants are summed as
    :math:`\sum_i w_i \log L_i`; the posterior of a person does not depend on its weight.

    Returns
    -------
    posterior : Array, shape (N, L)
    log_normaliser : Array, scalar
        The marginal log-likelihood when the inputs are exact log probabilities.
    """
    joint = _joint_log_probs(log_p, log_1mp, log_class_probs, X, W, complete=complete)
    normaliser = logsumexp(joint, axis=1, keepdims=True)
    if person_weight is not None:
        return jnp.exp(joint - normaliser), person_weight @ normaliser[:, 0]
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

    Their sum (weighted by ``problem.person_weight``, if any; the values returned here are not)
    is :func:`marginal_loglik`; their gradients are the per-person scores used by
    outer-product-of-gradients standard errors and limited-information fit statistics.
    """
    P = item_probabilities(delta, problem.M, problem.link_id, bound)
    log_p, log_1mp = log_item_probs(P, problem)
    joint = _joint_log_probs(
        log_p,
        log_1mp,
        _prior_rows(log_class_probs, problem),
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
    r"""Marginal log-likelihood of the item parameters and class proportions.

    ``log_class_probs`` has shape (L,), (n_groups, L) in a multiple-group model, or (N, L) with
    covariates (``problem.regression``). With ``problem.person_weight`` it is the weighted
    :math:`\sum_i w_i \log L_i`.
    """
    P = item_probabilities(delta, problem.M, problem.link_id, bound)
    log_p, log_1mp = log_item_probs(P, problem)
    return class_posterior(
        log_p,
        log_1mp,
        _prior_rows(log_class_probs, problem),
        problem.X,
        problem.W,
        complete=complete,
        person_weight=problem.person_weight,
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


def _face_newton_direction(gradient: Array, curvature: Array, inward: Array) -> Array:
    r"""Newton direction that does not leave the bounds the item is at.

    With the gradient :math:`g`, the negative Hessian :math:`A` and the rows :math:`B` of the
    probabilities at a bound (signed so that :math:`Bd \ge 0` moves into the bounds), solves

    .. math::

        \max_d\; g^\top d - \tfrac12 d^\top A d \quad \text{subject to } Bd \ge 0

    through its dual: :math:`d = A^{-1}(g + B^\top\lambda)` with multipliers
    :math:`\lambda \ge 0`, zero for the rows with :math:`Bd > 0`. The multipliers are a
    nonnegative least squares problem, solved by the active-set method of Lawson & Hanson
    (1974, ch. 23): the row that :math:`d` violates most joins the active rows, whose
    multipliers are solved for, and a row whose multiplier would become negative leaves them.
    Each round adds or removes one row; without a violated row there is no round and :math:`d`
    is the Newton direction.

    Parameters
    ----------
    gradient : Array, shape (P,)
    curvature : Array, shape (P, P)
        Positive definite.
    inward : Array, shape (L, P)
        Rows :math:`B`; rows of zeros for the probabilities that are not at a bound.

    Returns
    -------
    Array, shape (P,)

    References
    ----------
    Lawson, C. L., & Hanson, R. J. (1974). *Solving least squares problems*. Prentice-Hall.
    """
    n_params = gradient.shape[0]
    factor = jax.scipy.linalg.cho_factor(curvature)
    newton = jax.scipy.linalg.cho_solve(factor, gradient)
    tolerance = 1e-12 * jnp.max(jnp.abs(inward) @ jnp.abs(newton))
    # At most P independent rows can be active: P slots hold their indices.
    State = tuple[Array, Array, Array, Array, Array, Array]

    def violated(state: State) -> Array:
        _, used, _, direction, solving, n_rounds = state
        outward = jnp.min(inward @ direction) < -tolerance
        return (solving | (outward & ~used.all())) & (n_rounds < 6 * n_params)

    def round_(state: State) -> State:
        rows, used, multipliers, direction, solving, n_rounds = state
        # Add the most violated row, unless the multipliers are still being solved for.
        slot = jnp.argmin(used)
        entering = jnp.argmin(inward @ direction)
        rows = jnp.where(solving, rows, rows.at[slot].set(entering))
        multipliers = jnp.where(solving, multipliers, multipliers.at[slot].set(0.0))
        used = jnp.where(solving, used, used.at[slot].set(True))
        # Multipliers that hold the active rows at Bd = 0.
        active = inward[rows] * used[:, None]
        response = jax.scipy.linalg.cho_solve(factor, active.T)
        gram = active @ response
        scale = jnp.where(used, 1 / jnp.sqrt(jnp.where(used, jnp.diag(gram), 1.0)), 1.0)
        gram = gram * scale[:, None] * scale + jnp.diag(jnp.where(used, 1e-14, 1.0))
        solved = jnp.linalg.solve(gram, -scale * (active @ newton)) * scale * used
        negative = used & (solved <= 0)
        # Move towards them until the first multiplier reaches zero; its row leaves.
        shares = jnp.where(
            negative, multipliers / jnp.where(negative, multipliers - solved, 1.0), jnp.inf
        )
        blocked = negative.any()
        moved = multipliers + jnp.where(blocked, jnp.min(shares), 1.0) * (solved - multipliers)
        leaving = blocked & (jnp.arange(n_params) == jnp.argmin(shares))
        used = used & ~leaving
        multipliers = jnp.where(used, jnp.maximum(moved, 0.0), 0.0)
        direction = jnp.where(blocked, direction, newton + response @ solved)
        return rows, used, multipliers, direction, blocked, n_rounds + 1

    start = (
        jnp.zeros(n_params, dtype=int),
        jnp.zeros(n_params, dtype=bool),
        jnp.zeros_like(gradient),
        newton,
        jnp.asarray(False),
        jnp.asarray(0),
    )
    return jax.lax.while_loop(violated, round_, start)[3]


def _at_bounds(eta: Array, lower: Array, upper: Array) -> tuple[Array, Array]:
    """Whether linear predictors are at (or beyond) their bounds, up to rounding."""
    return (
        eta - lower <= BOUND_ROUNDING * (1 + jnp.abs(lower)),
        upper - eta <= BOUND_ROUNDING * (1 + jnp.abs(upper)),
    )


def _newton_step_item(
    delta: Array,
    M: Array,
    R: Array,
    N: Array,
    link_id: Array,
    mask: Array,
    bound: float | Array,
    restricted: Array,
) -> Array:
    r"""One damped Newton step of an additive item within the probability bounds.

    Maximizes the expected complete-data log-likelihood :math:`Q_j`, which is concave in
    :math:`\delta_j` for all three links, under :math:`\epsilon \le P_{jc} \le 1 - \epsilon`.
    On the link scale these are the linear constraints :math:`h(\epsilon) \le M_c\delta_j \le
    h(1 - \epsilon)`, and the step is that of an active-set method (Nocedal & Wright, 2006, ch.
    16):

    1. The direction :math:`d` is the Newton direction among those that do not move a
       probability that is at a bound out of it (:func:`_face_newton_direction`). It is zero
       only where the Karush-Kuhn-Tucker conditions hold,
       :math:`\nabla Q_j = \sum_c (\mu_c - \lambda_c) M_c` with :math:`\lambda_c \ge 0` for
       the probabilities at :math:`\epsilon`, :math:`\mu_c \ge 0` for those at
       :math:`1 - \epsilon` and zero for the others: the constrained maximum.
    2. The first step size tried is :math:`\min(1, s)`, where :math:`s` is the size at which
       the first other probability reaches a bound. It is taken if :math:`Q_j` still increases
       there (then it increases along the whole step, by concavity); otherwise the best of its
       halvings, if it increases :math:`Q_j`.

    A step can therefore end exactly at a bound, and the next one moves the other parameters
    along it. Halving the step until every probability is inside the bounds instead would stop
    all parameters of the item as soon as one probability is close to a bound.

    Parameters
    ----------
    restricted : Array of bool, shape (L,)
        Classes whose probabilities the bounds restrict: those permitted by the attribute
        hierarchy, to which the item applies. All ``False`` for items with a closed-form
        M-step, whose Newton steps are not used.

    References
    ----------
    Nocedal, J., & Wright, S. J. (2006). *Numerical optimization* (2nd ed.). Springer.
    """
    lower = _link(jnp.asarray(bound, dtype=delta.dtype), link_id)
    upper = _link(1 - jnp.asarray(bound, dtype=delta.dtype), link_id)

    def expected_loglik(delta: Array) -> Array:
        eta = M @ delta
        # Only the value is clipped (rounding): the derivatives are those at the bound.
        eta = eta + jax.lax.stop_gradient(jnp.clip(eta, lower, upper) - eta)
        p = _inverse_link(eta, link_id)
        return jnp.sum(R * jnp.log(p) + (N - R) * jnp.log1p(-p))

    # A starting point outside the bounds is pulled towards the probabilities 0.5.
    middle = jnp.zeros_like(delta).at[0].set(_link(jnp.asarray(0.5, dtype=delta.dtype), link_id))
    offset = M @ (delta - middle)
    allowed = jnp.where(offset > 0, upper - middle[0], middle[0] - lower)
    shrink = jnp.min(
        jnp.where(
            restricted & (jnp.abs(offset) > allowed + BOUND_ROUNDING * (1 + jnp.abs(allowed))),
            allowed / jnp.maximum(jnp.abs(offset), allowed),
            1.0,
        )
    )
    delta = jnp.where(shrink < 1, middle + shrink * (delta - middle), delta)

    eta = M @ delta
    at_lower, at_upper = _at_bounds(eta, lower, upper)
    at_lower, at_upper = at_lower & restricted, at_upper & restricted
    gradient = jax.grad(expected_loglik)(delta) * mask
    curvature = -jax.hessian(expected_loglik)(delta)
    curvature = curvature + jnp.diag(1.0 - mask) + 1e-8 * jnp.eye(delta.shape[0])
    inward = M * (at_lower.astype(delta.dtype) - at_upper.astype(delta.dtype))[:, None]
    direction = _face_newton_direction(gradient, curvature, inward) * mask

    rate = M @ direction
    room = jnp.where(rate < 0, eta - lower, upper - eta)
    approaches = restricted & (((rate < 0) & ~at_lower) | ((rate > 0) & ~at_upper))
    sizes = jnp.where(approaches, room / jnp.where(approaches, jnp.abs(rate), 1.0), jnp.inf)
    largest = jnp.minimum(1.0, jnp.min(sizes))
    still_increasing = jax.grad(expected_loglik)(delta + largest * direction) @ direction >= 0
    step_sizes = largest * 0.5 ** jnp.arange(N_LINE_SEARCH_STEPS)
    values = jax.vmap(lambda size: expected_loglik(delta + size * direction))(step_sizes)
    values = jnp.nan_to_num(values, nan=-jnp.inf, posinf=-jnp.inf)
    best = jnp.where(still_increasing, 0, jnp.argmax(values))
    improved = still_increasing | (values[best] > expected_loglik(delta))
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


def additive_restrictions(problem: Problem) -> Array:
    """Probabilities that the bounds restrict in the Newton steps of additive items, (J, L)."""
    newton = ~(problem.closed_form | problem.constrained)
    return newton[:, None] & problem.class_mask & (problem.relevance > 0)


def _m_step_items(
    delta: Array,
    R: Array,
    N: Array,
    problem: Problem,
    bound: float | Array,
    n_newton: int,
    constrained: bool = False,
    monotone: bool = False,
    pseudo_counts: Array | None = None,
) -> Array:
    r"""Item M-step of EM (closed form, or Newton steps for additive items).

    ``pseudo_counts`` (J, 2) adds :math:`a_j - 1` successes and :math:`b_j - 1` failures to
    every success probability of item :math:`j`, giving the mode of its Beta posterior. Only
    the closed-form M-step uses ``pseudo_counts``; :func:`flexpydcm.fit` rejects item priors
    for the items with Newton steps.
    """
    # Closed form: classes sharing a success probability are pooled (proportion correct).
    R_group = jnp.einsum("jl,jlg->jg", R, problem.H)
    N_group = jnp.einsum("jl,jlg->jg", N, problem.H)
    if pseudo_counts is not None:
        present = (problem.H.sum(axis=1) > 0).astype(R_group.dtype)
        R_group = R_group + pseudo_counts[:, :1] * present
        N_group = N_group + (pseudo_counts[:, :1] + pseudo_counts[:, 1:]) * present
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
    restricted = additive_restrictions(problem)
    mask = problem.mask.astype(delta.dtype)

    def newton_step(_: int, delta: Array) -> Array:
        return jax.vmap(_newton_step_item, in_axes=(0, 0, 0, 0, 0, 0, None, 0))(
            delta, problem.M, R, N, problem.link_id, mask, bound, restricted
        )

    # A loop, not n_newton copies of the step: the step is then compiled once.
    delta_newton = jax.lax.fori_loop(0, n_newton, newton_step, delta)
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

    if kind == "bayes_net":
        # Closed form: the share of the expected count with a parent pattern that masters k.
        weights = jnp.where(problem.class_mask, class_probs, 0.0)
        signs = problem.latent_design
        mastered = weights @ (signs > 0)
        total = weights @ (signs != 0)
        current = jax.nn.sigmoid(params)
        probability = jnp.where(total > 0, mastered / jnp.where(total > 0, total, 1.0), current)
        probability = jnp.clip(probability, CPT_BOUND, 1 - CPT_BOUND)
        return jnp.log(probability) - jnp.log1p(-probability)

    def expected_loglik(candidate: Array) -> Array:
        log_probs = latent_log_probs(kind, candidate, problem)
        return jnp.sum(jnp.where(problem.class_mask, class_probs * log_probs, 0.0))

    for _ in range(n_newton):
        params = _ascent_step(expected_loglik, params)
    return params


def _m_step_shared_latent(
    kind: str,
    params: Array,
    class_probs: Array,
    group_sizes: Array,
    problem: Problem,
    n_newton: int,
) -> Array:
    r"""Latent M-step when the groups share parameters (``problem.latent_map``).

    Maximises :math:`\sum_g N_g \sum_c \bar r_{gc} \log\pi_c(\lambda_g)`, divided by :math:`N`,
    over the free parameters :math:`\phi` with :math:`\lambda_g = A_g\phi`. ``params`` and the
    result hold the parameters :math:`\lambda_g` of every group, shape (n_groups, n_latent).
    """
    latent_map = problem.latent_map
    if latent_map is None:
        raise ValueError("The groups of the problem share no latent parameters.")
    weights = (group_sizes / group_sizes.sum())[:, None] * class_probs

    def expected_loglik(free: Array) -> Array:
        log_probs = group_latent_log_probs(kind, latent_map @ free, problem)
        return jnp.sum(jnp.where(problem.class_mask, weights * log_probs, 0.0))

    # Every latent parameter is a free one or 0, so the mean over the copies inverts the map.
    free = jnp.einsum("gpf,gp->f", latent_map, params) / latent_map.sum(axis=(0, 1))
    for _ in range(n_newton):
        free = _ascent_step(expected_loglik, free)
    result: Array = latent_map @ free
    return result


def class_log_prior(log_class_probs: Array, problem: Problem, pseudo_count: Array) -> Array:
    r""":math:`(\alpha - 1)\sum_c \log\pi_c` over the permitted classes (every group)."""
    # A flat prior (alpha = 1) adds nothing, also where a proportion is 0.
    used = problem.class_mask & (pseudo_count > 0)
    return pseudo_count * jnp.sum(jnp.where(used, log_class_probs, 0.0))


def item_log_prior(
    delta: Array, problem: Problem, pseudo_counts: Array, bound: float | Array | None = None
) -> Array:
    r"""Log density of Beta item priors, up to a constant (see :func:`_m_step_items`).

    :math:`\sum_j\sum_g (a_j - 1)\log p_{jg} + (b_j - 1)\log(1 - p_{jg})` over the success
    probabilities :math:`p_{jg}` that item :math:`j` estimates (its latent groups). With
    ``bound`` the probabilities are clipped to ``[bound, 1 - bound]`` as in the likelihood of
    :func:`em`; without it they are not, as in the standard errors. A term with a pseudo-count
    of 0 is left out, so that an item without a prior contributes 0 (and a gradient of 0) also
    where its probability is 0 or 1.
    """
    P = _inverse_link(jnp.einsum("jlp,jp->jl", problem.M, delta), problem.link_id[:, None])
    if bound is not None:
        P = jnp.clip(P, bound, 1 - bound)
    sizes = problem.H.sum(axis=1)
    present = sizes > 0
    p_group = jnp.einsum("jl,jlg->jg", P, problem.H) / jnp.where(present, sizes, 1.0)
    successes = jnp.where(present, pseudo_counts[:, :1], 0.0)
    failures = jnp.where(present, pseudo_counts[:, 1:], 0.0)
    # The probabilities are replaced inside the logarithms, which keeps the gradient finite.
    log_p = jnp.log(jnp.where(successes > 0, p_group, 0.5))
    log_1mp = jnp.log1p(-jnp.where(failures > 0, p_group, 0.5))
    return jnp.sum(successes * log_p + failures * log_1mp)


def fix_mastery(log_class_probs: Array, in_set: Array, value: Array | float) -> Array:
    r"""Rescale saturated log class proportions so that the classes in ``in_set`` sum to ``value``.

    For :math:`\max_\pi \sum_c \bar r_c\log\pi_c` subject to :math:`\sum_{c\in S}\pi_c = p`
    and :math:`\sum_c \pi_c = 1`, the Lagrange conditions give
    :math:`\pi_c = p\,\bar r_c / \sum_{c' \in S}\bar r_{c'}` in :math:`S` and
    :math:`(1 - p)\,\bar r_c / \sum_{c' \notin S}\bar r_{c'}` outside, so rescaling the
    unconstrained M-step :math:`\pi_c \propto \bar r_c` within the two sets is the constrained
    M-step. Classes at :math:`-\infty` stay there.
    """
    probs = jnp.exp(log_class_probs)
    inside = jnp.sum(probs * in_set, axis=-1, keepdims=True)
    outside = jnp.sum(probs * (1 - in_set), axis=-1, keepdims=True)
    scale = jnp.where(in_set > 0, value / inside, (1 - value) / outside)
    return log_class_probs + jnp.log(scale)


SQUAREM_FLOOR = 0.1
"""Smallest extrapolated class proportion, relative to that of the last EM step (SQUAREM)."""
SQUAREM_STEP_FACTOR = 4.0
"""Factor by which the largest SQUAREM step length grows and shrinks."""
SQUAREM_MIN_STEP = 1.01
"""Step lengths up to this one are not extrapolated: at 1 the extrapolation is the EM step."""


def _project_proportions(
    candidate: Array, reference: Array, mastery: tuple[Array, Array] | None = None
) -> Array:
    r"""Return extrapolated class proportions to the simplex, as log proportions.

    A proportion below :data:`SQUAREM_FLOOR` times the one in ``reference`` (possibly negative)
    is raised to that floor: at 0 the EM algorithm could never leave it. Classes at 0 in
    ``reference`` stay there. The rows are then normalised and, with ``mastery``, rescaled by
    :func:`fix_mastery`.
    """
    probs = jnp.maximum(candidate, SQUAREM_FLOOR * reference)
    log_probs = jnp.log(probs / probs.sum(axis=-1, keepdims=True))
    return log_probs if mastery is None else fix_mastery(log_probs, *mastery)


class _Point(NamedTuple):
    """A point of :func:`em`: the parameters, and the probabilities that the E-step uses."""

    delta: Array
    latent_params: Array
    P: Array
    log_class_probs: Array


class _SquaremState(NamedTuple):
    """State of the SQUAREM loop of :func:`em`; every iteration is one EM step at ``point``."""

    point: _Point
    phase: Array
    """What ``point`` is: one of the ``_*_PHASE`` constants."""
    n_iter: Array
    change: Array
    """Convergence criterion of the last EM step, infinite where it does not count."""
    history: _History
    start: _Point
    """First point :math:`x_0` of the cycle."""
    first: _Point
    """:math:`x_1 = F(x_0)`."""
    second: _Point
    """:math:`x_2 = F(x_1)`, to which a rejected cycle returns."""
    objective: Array
    """Objective at :math:`x_1`, the least that an extrapolated point must reach."""
    loglik: Array
    """Log-likelihood of the last accepted point (reported to ``on_iteration``)."""
    length: Array
    """Step length of the cycle."""
    max_length: Array
    """Largest step length allowed."""


_START_PHASE, _FIRST_PHASE, _EXTRAPOLATED_PHASE, _CANDIDATE_PHASE = range(4)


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
    history_size: int = 0,
    squarem: bool = False,
    item_pseudo_counts: Array | None = None,
    class_pseudo_count: Array | None = None,
    mastery: tuple[Array, Array] | None = None,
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

    ``history_size`` (static) is the number of iterations recorded in ``history`` plus one:
    row ``t`` holds the log-likelihood, ``delta``, ``latent_params`` and ``log_class_probs``
    after ``t`` iterations and the convergence criterion of iteration ``t`` (NaN for
    ``t = 0`` and beyond ``n_iter``). Pass ``max_iter + 1`` to record every iteration, 0 to
    record none.

    ``squarem`` (static) accelerates EM by SQUAREM (Varadhan & Roland, 2008, scheme S3). With
    the EM map :math:`F`, a cycle from :math:`x_0` computes :math:`x_1 = F(x_0)`,
    :math:`x_2 = F(x_1)`, :math:`r = x_1 - x_0`, :math:`v = x_2 - 2x_1 + x_0` and the step length
    :math:`a = \lVert r\rVert / \lVert v\rVert`, extrapolates

    .. math::

        y = x_0 + 2a r + a^2 v = x_2 + 2\eta (x_2 - x_1) + \eta^2 v,\qquad \eta = a - 1,

    and takes the stabilising EM step :math:`x' = F(y)`, the start of the next cycle. Here
    :math:`x = (p, \pi)` holds the probabilities that the E-step uses, whatever the link and the
    structural model: the success probability :math:`p_{jg}` of every reduced pattern of every
    item and the class proportions. The proportions are extrapolated themselves and not their
    logarithms, on which the classes that tend to 0 dominate the step length;
    :func:`_project_proportions` returns them to the simplex, and :math:`p` is clipped to the
    probability bounds. Newton steps in the M-step at :math:`y` start from the parameters of
    :math:`x_2`. As in the R package SQUAREM (Du & Varadhan, 2020), :math:`a` is kept in
    :math:`[1, a_{\max}]`, where :math:`a_{\max}` starts at 1 and is multiplied by
    :data:`SQUAREM_STEP_FACTOR` when a step of that length is accepted and divided by it when one
    is rejected.

    :math:`x'` is accepted when its objective :math:`\ell` (the log-likelihood, plus the log
    prior densities with ``item_pseudo_counts`` or ``class_pseudo_count``) is finite and at least
    :math:`\ell(x_1)`; otherwise the next cycle starts from :math:`x_2`. Either way the objective
    never decreases from one accepted point to the next. Every such point is an M-step output, so
    it satisfies the constraints of the model.

    Every EM step (one E-step and one M-step) counts in ``n_iter`` and ``max_iter``, as for plain
    EM: three per accepted cycle, four with the E-step that rejects :math:`x'`. The convergence
    criterion is that of plain EM, the change of an EM step, at :math:`x_0` and :math:`x_1`. A
    cycle that ``max_iter`` would stop before the test of :math:`x'` is not extrapolated. The
    history has rows for the accepted points only; those of the other steps stay NaN.

    ``item_pseudo_counts`` (J, 2), when given, turns the item M-step into the mode of the
    Beta posteriors (see :func:`_m_step_items`); ``loglik`` stays the log-likelihood.
    ``class_pseudo_count`` (:math:`\alpha - 1` of a symmetric Dirichlet prior, saturated
    distribution only) adds :math:`\alpha - 1` to the expected count of every permitted class:
    :math:`\pi_c = (n_c + \alpha - 1) / (N + C^{*}(\alpha - 1))` with :math:`C^*` permitted
    classes.
    ``mastery`` = ``(in_set, p)``, for the saturated distribution only, fixes
    :math:`\sum_{c \in S}\pi_c = p` for the classes :math:`S` marked by ``in_set`` (L,):
    the latent M-step maximises :math:`\sum_c \bar r_c \log\pi_c` under the constraint by
    :func:`fix_mastery`.

    With ``problem.person_weight`` :math:`w_i` (sampling weights) EM maximises the weighted
    log-likelihood :math:`\sum_i w_i \log L_i`: :math:`r_{ic}` is replaced by
    :math:`w_i r_{ic}` in the expected counts and :math:`N_g` by
    :math:`\sum_{i: g(i) = g} w_i`. The priors keep their own scale.
    """
    X, W = problem.X, problem.W
    membership = jax.nn.one_hot(problem.group, latent_params0.shape[0], dtype=X.dtype)
    if problem.person_weight is not None:
        membership = membership * problem.person_weight[:, None]
    group_sizes = membership.sum(axis=0)
    log_class_probs0 = group_latent_log_probs(latent_kind, latent_params0, problem)

    def probabilities(delta: Array, latent_params: Array) -> tuple[Array, Array]:
        P = item_probabilities(delta, problem.M, problem.link_id, bound)
        return P, group_latent_log_probs(latent_kind, latent_params, problem)

    def posterior_and_loglik(P: Array, log_class_probs: Array) -> tuple[Array, Array]:
        log_p, log_1mp = log_item_probs(P, problem)
        return class_posterior(
            log_p,
            log_1mp,
            log_class_probs[problem.group],
            X,
            W,
            complete=complete,
            person_weight=problem.person_weight,
        )

    def e_step(delta: Array, latent_params: Array) -> tuple[Array, Array, Array, Array]:
        P, log_class_probs = probabilities(delta, latent_params)
        return P, log_class_probs, *posterior_and_loglik(P, log_class_probs)

    def log_posterior(loglik: Array, delta: Array, log_class_probs: Array) -> Array:
        """Objective of EM: the log-likelihood plus the log prior densities (if any)."""
        if item_pseudo_counts is not None:
            loglik = loglik + item_log_prior(delta, problem, item_pseudo_counts, bound)
        if class_pseudo_count is not None:
            loglik = loglik + class_log_prior(log_class_probs, problem, class_pseudo_count)
        return loglik

    def m_step(delta: Array, latent_params: Array, posterior: Array) -> tuple[Array, Array]:
        weighted = (
            posterior
            if problem.person_weight is None
            else posterior * problem.person_weight[:, None]
        )
        R, N = expected_counts(weighted, X, W, complete=complete)
        R, N = R * problem.relevance, N * problem.relevance
        delta_new = _m_step_items(
            delta, R, N, problem, bound, n_newton, constrained, monotone, item_pseudo_counts
        )
        group_means = (membership.T @ posterior) / group_sizes[:, None]
        if problem.latent_map is not None:
            latent_params_new = _m_step_shared_latent(
                latent_kind, latent_params, group_means, group_sizes, problem, n_newton
            )
        else:
            latent_params_new = jax.vmap(
                lambda params, means: _m_step_latent(latent_kind, params, means, problem, n_newton)
            )(latent_params, group_means)
        if class_pseudo_count is not None:
            # Saturated only (checked by fit): the Dirichlet mode in every group.
            counts = membership.T @ posterior + class_pseudo_count * problem.class_mask
            totals = counts.sum(axis=1, keepdims=True)
            proportions = jnp.maximum(counts / totals, MIN_CLASS_PROBABILITY)
            latent_params_new = jnp.where(problem.class_mask, jnp.log(proportions), -jnp.inf)
        if mastery is not None:
            latent_params_new = fix_mastery(latent_params_new, *mastery)
        return delta_new, latent_params_new

    def em_change(
        P: Array, log_class_probs: Array, P_new: Array, log_class_probs_new: Array
    ) -> Array:
        return jnp.maximum(
            jnp.max(jnp.abs(P_new - P) * problem.relevance),
            jnp.max(jnp.abs(jnp.exp(log_class_probs_new) - jnp.exp(log_class_probs))),
        )

    def iterate(
        state: tuple[Array, Array, Array, Array, _History],
    ) -> tuple[Array, Array, Array, Array, _History]:
        delta, latent_params, n_iter, _, history = state
        P, log_class_probs, posterior, loglik = e_step(delta, latent_params)
        history = _record(history, n_iter, loglik, delta, latent_params, log_class_probs)
        delta_new, latent_params_new = m_step(delta, latent_params, posterior)
        change = em_change(P, log_class_probs, *probabilities(delta_new, latent_params_new))
        history = _record_change(history, n_iter + 1, change)
        _report(on_iteration, n_iter + 1, loglik, change)
        return delta_new, latent_params_new, n_iter + 1, change, history

    def extrapolate(
        start: _Point, first: _Point, second: _Point, max_length: Array
    ) -> tuple[_Point, Array]:
        """Return the extrapolated point :math:`y` and the step length."""
        x0, x1, x2 = ((point.P, jnp.exp(point.log_class_probs)) for point in (start, first, second))
        s = [b - a for a, b in zip(x1, x2, strict=True)]
        r = [b - a for a, b in zip(x0, x1, strict=True)]
        v = [b - a for a, b in zip(r, s, strict=True)]
        # Every distinct success probability counts once, whatever the number of its classes.
        sizes = jnp.maximum(problem.H.sum(axis=1), 1.0)
        share = jnp.einsum("jlg,jg->jl", problem.H, 1 / sizes)

        def square(items: Array, classes: Array) -> Array:
            return jnp.sum(share * items**2) + jnp.sum(classes**2)

        v_square = square(*v)
        ratio = square(*r) / jnp.where(v_square > 0, v_square, 1.0)
        length = jnp.where(v_square > 0, jnp.sqrt(ratio), 1.0)
        length = jnp.clip(length, 1.0, max_length)
        eta = length - 1
        P, probs = (a + 2 * eta * b + eta**2 * c for a, b, c in zip(x2, s, v, strict=True))
        extrapolated = second._replace(
            P=jnp.clip(P, bound, 1 - bound),
            log_class_probs=_project_proportions(probs, x2[1], mastery),
        )
        return extrapolated, length

    def accelerated(state: _SquaremState) -> _SquaremState:
        n_iter, phase = state.n_iter, state.phase
        x = state.point
        posterior, loglik = posterior_and_loglik(x.P, x.log_class_probs)
        objective = log_posterior(loglik, x.delta, x.log_class_probs)
        accepted = jnp.isfinite(objective) & (objective >= state.objective)
        rejected = (phase == _CANDIDATE_PHASE) & ~accepted
        starting = (phase == _START_PHASE) | ((phase == _CANDIDATE_PHASE) & accepted)
        halfway = phase == _FIRST_PHASE
        counts = starting | halfway  # EM steps from a point of the sequence
        loglik = jnp.where(counts, loglik, state.loglik)
        # Row history_size is outside the buffers, so nothing is recorded there.
        row = jnp.where(counts, n_iter, history_size)
        history = _record(state.history, row, loglik, x.delta, x.latent_params, x.log_class_probs)

        parameters = m_step(x.delta, x.latent_params, posterior)
        mapped = _Point(*parameters, *probabilities(*parameters))
        change = em_change(x.P, x.log_class_probs, mapped.P, mapped.log_class_probs)
        history = _record_change(history, n_iter + 1, change)
        _report(on_iteration, n_iter + 1, loglik, change)

        def choose(condition: Array, one: _Point, other: _Point) -> _Point:
            return _Point(*(jnp.where(condition, a, b) for a, b in zip(one, other, strict=True)))

        start = choose(starting, x, state.start)
        first = choose(starting, mapped, state.first)
        second = choose(halfway, mapped, state.second)
        extrapolated, length = extrapolate(start, first, second, state.max_length)
        length = jnp.where(halfway, length, state.length)
        # The test of the candidate is the third EM step from here; without it there is no use.
        extrapolates = (
            halfway & (length > SQUAREM_MIN_STEP) & (change > tol) & (n_iter + 3 <= max_iter)
        )

        # A step of the largest length allowed: shorter ones after a rejection, else longer ones.
        # A cycle without extrapolation has length 1.
        at_max = length == state.max_length
        max_length = jnp.where(
            rejected & at_max,
            jnp.maximum(state.max_length / SQUAREM_STEP_FACTOR, 1.0),
            state.max_length,
        )
        taken = ((phase == _CANDIDATE_PHASE) & accepted) | (halfway & ~extrapolates)
        grows = (taken & at_max) | (rejected & (max_length == 1.0))
        max_length = jnp.where(grows, SQUAREM_STEP_FACTOR * max_length, max_length)

        point = choose(extrapolates, extrapolated, choose(rejected, state.second, mapped))
        next_phase = jnp.select(
            [starting, extrapolates, phase == _EXTRAPOLATED_PHASE],
            [_FIRST_PHASE, _EXTRAPOLATED_PHASE, _CANDIDATE_PHASE],
            _START_PHASE,
        )
        return _SquaremState(
            point=point,
            phase=next_phase,
            n_iter=n_iter + 1,
            change=jnp.where(counts, change, jnp.inf),
            history=history,
            start=start,
            first=first,
            second=second,
            objective=jnp.where(halfway, objective, state.objective),
            loglik=loglik,
            length=length,
            max_length=max_length,
        )

    def iterates(n_iter: Array, change: Array) -> Array:
        return (n_iter < max_iter) & (change > tol)

    history = _empty_history(history_size, delta0, latent_params0, log_class_probs0)
    n_iter, change = jnp.asarray(0), jnp.asarray(jnp.inf)
    if squarem:
        point = _Point(delta0, latent_params0, *probabilities(delta0, latent_params0))
        final = jax.lax.while_loop(
            lambda state: iterates(state.n_iter, state.change),
            accelerated,
            _SquaremState(
                point=point,
                phase=jnp.asarray(_START_PHASE),
                n_iter=n_iter,
                change=change,
                history=history,
                start=point,
                first=point,
                second=point,
                objective=jnp.asarray(-jnp.inf),
                loglik=jnp.asarray(-jnp.inf),
                length=jnp.asarray(1.0),
                max_length=jnp.asarray(1.0),
            ),
        )
        delta, latent_params = final.point.delta, final.point.latent_params
        n_iter, change, history = final.n_iter, final.change, final.history
    else:
        delta, latent_params, n_iter, change, history = jax.lax.while_loop(
            lambda state: iterates(state[2], state[3]),
            iterate,
            (delta0, latent_params0, n_iter, change, history),
        )
    P, log_class_probs, posterior, loglik = e_step(delta, latent_params)
    history = _record(history, n_iter, loglik, delta, latent_params, log_class_probs)
    return EMOutput(
        delta,
        latent_params,
        log_class_probs,
        n_iter,
        change <= tol,
        loglik,
        posterior,
        P,
        history,
        log_posterior(loglik, delta, log_class_probs),
    )


class MultilevelOutput(NamedTuple):
    """Result of :func:`em_multilevel`."""

    delta: Array
    latent_params: Array
    log_class_probs: Array
    log_omega: Array
    n_iter: Array
    converged: Array
    loglik: Array
    posterior: Array
    cluster_posterior: Array
    item_class_probs: Array


def multilevel_e_step(
    log_p: Array,
    log_1mp: Array,
    log_class_probs: Array,
    log_omega: Array,
    X: Array,
    W: Array,
    cluster: Array,
    n_clusters: int,
    *,
    complete: bool = False,
) -> tuple[Array, Array, Array, Array]:
    r"""E-step of the multilevel latent class model (Vermunt, 2003).

    Cluster :math:`s` belongs to cluster class :math:`w` with probability :math:`\omega_w`,
    and its persons' patterns follow :math:`\pi_{c \mid w}`:

    .. math::

        L_s = \sum_w \omega_w \prod_{i \in s} \ell_{iw}, \qquad
        \ell_{iw} = \sum_c \pi_{c \mid w} \prod_j P_{jc}^{x_{ij}}(1 - P_{jc})^{1 - x_{ij}}.

    The posterior of the cluster class is :math:`q_{sw} \propto \omega_w \prod_{i \in s}
    \ell_{iw}` (upward pass), and the joint posterior of a person's class and the cluster class
    :math:`r_{icw} = q_{s(i)w}\,\pi_{c \mid w} f_{ic} / \ell_{iw}` (downward pass).

    Parameters
    ----------
    log_p, log_1mp : Array, shape (J, L)
    log_class_probs : Array, shape (n_cluster_classes, L)
        :math:`\log\pi_{c \mid w}`.
    log_omega : Array, shape (n_cluster_classes,)
    X, W : Array, shape (N, J)
    cluster : Array of int, shape (N,)
        Cluster index of every person, ``0, ..., n_clusters - 1``.
    n_clusters : int
        Number of clusters (static under ``jax.jit``).

    Returns
    -------
    posterior : Array, shape (N, n_cluster_classes, L)
        :math:`r_{icw}`.
    cluster_posterior : Array, shape (n_clusters, n_cluster_classes)
        :math:`q_{sw}`.
    cluster_logliks : Array, shape (n_clusters,)
        :math:`\log L_s`; their sum is the marginal log-likelihood.
    person_class_logliks : Array, shape (N, n_cluster_classes)
        :math:`\log\ell_{iw}`.
    """
    base = _joint_log_probs(log_p, log_1mp, jnp.zeros(log_p.shape[1]), X, W, complete=complete)
    joint = base[:, None, :] + log_class_probs[None, :, :]
    person = logsumexp(joint, axis=2)
    by_cluster = jax.ops.segment_sum(person, cluster, num_segments=n_clusters)
    cluster_joint = log_omega + by_cluster
    cluster_logliks = logsumexp(cluster_joint, axis=1)
    cluster_posterior = jnp.exp(cluster_joint - cluster_logliks[:, None])
    posterior = cluster_posterior[cluster][:, :, None] * jnp.exp(joint - person[:, :, None])
    return posterior, cluster_posterior, cluster_logliks, person


def em_multilevel(
    problem: Problem,
    delta0: Array,
    latent_params0: Array,
    log_omega0: Array,
    cluster: Array,
    *,
    n_clusters: int,
    tol: float | Array,
    max_iter: int | Array,
    bound: float | Array,
    n_newton: int,
    latent_kind: str,
    complete: bool = False,
    constrained: bool = False,
    monotone: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> MultilevelOutput:
    r"""Marginal maximum likelihood of the multilevel model by EM (Vermunt, 2003).

    The E-step is :func:`multilevel_e_step`. The item M-step is that of :func:`em` with the
    person posteriors :math:`r_{ic} = \sum_w r_{icw}`; the latent M-step of cluster class
    :math:`w` uses :math:`\bar r^{(w)}_c = \sum_i r_{icw} / \sum_i q_{s(i)w}`, and
    :math:`\hat\omega_w = S^{-1}\sum_s q_{sw}`. ``latent_params0`` has one row per cluster
    class. ``n_clusters``, ``n_newton``, ``latent_kind``, ``complete``, ``constrained`` and
    ``monotone`` must be static under ``jax.jit``.
    """
    X, W = problem.X, problem.W

    def e_step(
        delta: Array, latent_params: Array, log_omega: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        P = item_probabilities(delta, problem.M, problem.link_id, bound)
        log_class_probs = group_latent_log_probs(latent_kind, latent_params, problem)
        posterior, cluster_posterior, cluster_logliks, _ = multilevel_e_step(
            jnp.log(P),
            jnp.log1p(-P),
            log_class_probs,
            log_omega,
            X,
            W,
            cluster,
            n_clusters,
            complete=complete,
        )
        return P, log_class_probs, posterior, cluster_posterior, cluster_logliks.sum()

    State = tuple[Array, Array, Array, Array, Array]

    def iterate(state: State) -> State:
        delta, latent_params, log_omega, n_iter, _ = state
        P, log_class_probs, posterior, cluster_posterior, loglik = e_step(
            delta, latent_params, log_omega
        )
        R, N = expected_counts(posterior.sum(axis=1), X, W, complete=complete)
        delta_new = _m_step_items(delta, R, N, problem, bound, n_newton, constrained, monotone)
        weights = jnp.maximum(cluster_posterior[cluster].sum(axis=0), MIN_CLASS_PROBABILITY)
        means = posterior.sum(axis=0) / weights[:, None]
        latent_params_new = jax.vmap(
            lambda params, m: _m_step_latent(latent_kind, params, m, problem, n_newton)
        )(latent_params, means)
        log_omega_new = jnp.log(cluster_posterior.mean(axis=0))
        P_new = item_probabilities(delta_new, problem.M, problem.link_id, bound)
        log_class_probs_new = group_latent_log_probs(latent_kind, latent_params_new, problem)
        change = jnp.maximum(
            jnp.max(jnp.abs(P_new - P)),
            jnp.maximum(
                jnp.max(jnp.abs(jnp.exp(log_class_probs_new) - jnp.exp(log_class_probs))),
                jnp.max(jnp.abs(jnp.exp(log_omega_new) - jnp.exp(log_omega))),
            ),
        )
        _report(on_iteration, n_iter + 1, loglik, change)
        return delta_new, latent_params_new, log_omega_new, n_iter + 1, change

    def not_converged(state: State) -> Array:
        return (state[3] < max_iter) & (state[4] > tol)

    initial: State = (delta0, latent_params0, log_omega0, jnp.asarray(0), jnp.asarray(jnp.inf))
    delta, latent_params, log_omega, n_iter, change = jax.lax.while_loop(
        not_converged, iterate, initial
    )
    P, log_class_probs, posterior, cluster_posterior, loglik = e_step(
        delta, latent_params, log_omega
    )
    return MultilevelOutput(
        delta,
        latent_params,
        log_class_probs,
        log_omega,
        n_iter,
        change <= tol,
        loglik,
        posterior,
        cluster_posterior,
        P,
    )


def _m_step_regression(
    free: Array, posterior: Array, problem: Problem, n_newton: int, kind: str = "linear"
) -> Array:
    r"""Maximise :math:`\sum_i\sum_c r_{ic}\log\pi_{ic}(B)` over the free coefficients.

    For the linear forms (``kind="linear"``) the objective is the log-likelihood of a
    multinomial logit with fractional responses :math:`r_{ic}`, concave in :math:`B` because
    :math:`\log\pi_{ic}` is linear in :math:`B` minus a log-sum-exp; for the higher-order
    latent regression it is not concave. ``n_newton`` safeguarded Newton steps
    (:func:`_ascent_step`) are taken; ``kind`` is static (see :func:`covariate_log_priors`).
    """

    def expected_loglik(candidate: Array) -> Array:
        log_priors = covariate_log_priors(kind, candidate, problem)
        return jnp.sum(jnp.where(problem.class_mask, posterior * log_priors, 0.0))

    for _ in range(n_newton):
        free = _ascent_step(expected_loglik, free)
    return free


def regression_em(
    problem: Problem,
    delta0: Array,
    free0: Array,
    *,
    tol: float | Array,
    max_iter: int | Array,
    bound: float | Array,
    n_newton: int,
    latent_kind: str = "linear",
    complete: bool = False,
    constrained: bool = False,
    monotone: bool = False,
    on_iteration: Callable[..., None] | None = None,
) -> EMOutput:
    r"""Marginal maximum likelihood of a DCM with covariates in the structural model, by EM.

    Person :math:`i` has the class proportions :math:`\pi_{ic}(B)` of
    :func:`covariate_log_priors` (``latent_kind``, static), so the E-step gives
    :math:`r_{ic} \propto \pi_{ic}\prod_j P_{jc}^{x_{ij}}(1 - P_{jc})^{1 - x_{ij}}`. The
    expected complete-data log-likelihood separates into the item part, maximised as in
    :func:`em`, and :math:`\sum_i\sum_c r_{ic}\log\pi_{ic}(B)`, maximised by
    :func:`_m_step_regression` (the EM of the latent class regression; Bandeen-Roche et al.,
    1997, use the same split). ``problem.regression`` must be set; the static arguments are those
    of :func:`em`. The returned ``latent_params`` are the free coefficients and
    ``log_class_probs`` the log class proportions of every person, shape (N, L).
    """
    X, W = problem.X, problem.W

    def e_step(delta: Array, free: Array) -> tuple[Array, Array, Array, Array]:
        P = item_probabilities(delta, problem.M, problem.link_id, bound)
        log_priors = covariate_log_priors(latent_kind, free, problem)
        posterior, loglik = class_posterior(
            jnp.log(P), jnp.log1p(-P), log_priors, X, W, complete=complete
        )
        return P, log_priors, posterior, loglik

    def iterate(state: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
        delta, free, n_iter, _ = state
        P, log_priors, posterior, loglik = e_step(delta, free)
        R, N = expected_counts(posterior, X, W, complete=complete)
        delta_new = _m_step_items(delta, R, N, problem, bound, n_newton, constrained, monotone)
        free_new = _m_step_regression(free, posterior, problem, n_newton, latent_kind)
        P_new = item_probabilities(delta_new, problem.M, problem.link_id, bound)
        log_priors_new = covariate_log_priors(latent_kind, free_new, problem)
        change = jnp.maximum(
            jnp.max(jnp.abs(P_new - P)),
            jnp.max(jnp.abs(jnp.exp(log_priors_new) - jnp.exp(log_priors))),
        )
        _report(on_iteration, n_iter + 1, loglik, change)
        return delta_new, free_new, n_iter + 1, change

    def not_converged(state: tuple[Array, Array, Array, Array]) -> Array:
        return (state[2] < max_iter) & (state[3] > tol)

    initial = (delta0, free0, jnp.asarray(0), jnp.asarray(jnp.inf))
    delta, free, n_iter, change = jax.lax.while_loop(not_converged, iterate, initial)
    P, log_priors, posterior, loglik = e_step(delta, free)
    return EMOutput(delta, free, log_priors, n_iter, change <= tol, loglik, posterior, P)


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
    r""":math:`\mathrm{KL}(\mathrm{Dir}(\alpha)\,\|\,\mathrm{Dir}(\alpha_0))`, permitted classes.

    With leading axes (the groups) the divergences are summed.
    """
    # Excluded classes hold 0.
    total, total0 = alpha.sum(axis=-1, keepdims=True), alpha0.sum(axis=-1, keepdims=True)
    terms = gammaln(alpha0) - gammaln(alpha) + (alpha - alpha0) * (digamma(alpha) - digamma(total))
    normalisers = jnp.sum(gammaln(total) - gammaln(total0))
    return normalisers + jnp.sum(jnp.where(class_mask, terms, 0.0))


def expected_logs(
    beta_a: Array, beta_b: Array, dirichlet: Array, H: Array, class_mask: Array
) -> tuple[Array, Array, Array]:
    r"""Return the variational expectations of the log probabilities.

    Returns :math:`E[\log P_{jc}]`, :math:`E[\log(1 - P_{jc})]` (both of shape (J, L)) and
    :math:`E[\log\pi_c]`, which is ``-inf`` for classes excluded by ``class_mask`` (their
    Dirichlet parameter is 0). ``dirichlet`` has shape (L,) or, with one posterior per group,
    (n_groups, L), and so has the last result.
    """
    total = digamma(beta_a + beta_b)
    return (
        jnp.einsum("jg,jlg->jl", digamma(beta_a) - total, H),
        jnp.einsum("jg,jlg->jl", digamma(beta_b) - total, H),
        jnp.where(
            class_mask,
            digamma(dirichlet) - digamma(dirichlet.sum(axis=-1, keepdims=True)),
            -jnp.inf,
        ),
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
    history_size: int = 0,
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

    ``dirichlet_init`` and ``prior_dirichlet`` have one row per population (``problem.group``),
    shape (n_groups, L); a single population has one row. The class proportions
    :math:`\pi_g \sim \mathrm{Dir}(\alpha_0)` of the populations are independent a priori and in
    :math:`q`, so

    .. math::

        \alpha_{gc} = \alpha_{0c} + \sum_{i:\,g(i) = g} r_{ic}, \qquad
        r_{ic} \propto \exp\Bigl\{E[\log \pi_{g(i)c}] + \sum_j E[\log p(x_{ij} \mid c)]\Bigr\},

    and the bound has one Dirichlet divergence per population. The Beta update of a shared item
    pools the expected counts of all persons; an item freed across groups has one row per group,
    observed (``problem.W``) by the persons of that group only.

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

    ``history_size`` (static) records the ELBO, ``beta_a``, ``beta_b`` and ``dirichlet`` after
    every iteration and the convergence criterion of every iteration, as in :func:`em`.
    """
    X, W, H = problem.X, problem.W, problem.H
    membership = jax.nn.one_hot(problem.group, dirichlet_init.shape[0], dtype=X.dtype)

    def update_classes(beta_a: Array, beta_b: Array, dirichlet: Array) -> tuple[Array, Array]:
        log_p, log_1mp, log_class_probs = expected_logs(
            beta_a, beta_b, dirichlet, H, problem.class_mask
        )
        posterior, log_normaliser = class_posterior(
            log_p, log_1mp, log_class_probs[problem.group], X, W, complete=complete
        )
        elbo = (
            log_normaliser
            - _kl_beta(beta_a, beta_b, prior_a, prior_b).sum()
            - _kl_dirichlet(dirichlet, prior_dirichlet, problem.class_mask)
        )
        return posterior, elbo

    def proportions(dirichlet: Array) -> Array:
        return dirichlet / dirichlet.sum(axis=1, keepdims=True)

    def iterate(state: _CAVIState) -> _CAVIState:
        beta_a, beta_b, dirichlet, n_iter, _, history = state
        posterior, elbo = update_classes(beta_a, beta_b, dirichlet)
        history = _record(history, n_iter, elbo, beta_a, beta_b, dirichlet)
        R, N = expected_counts(posterior, X, W, complete=complete)
        R_group = jnp.einsum("jl,jlg->jg", R, H)
        N_group = jnp.einsum("jl,jlg->jg", N, H)
        beta_a_new = prior_a + R_group
        beta_b_new = prior_b + N_group - R_group
        dirichlet_new = prior_dirichlet + membership.T @ posterior
        change = jnp.maximum(
            jnp.max(jnp.abs(beta_a_new / (beta_a_new + beta_b_new) - beta_a / (beta_a + beta_b))),
            jnp.max(jnp.abs(proportions(dirichlet_new) - proportions(dirichlet))),
        )
        history = _record_change(history, n_iter + 1, change)
        _report(on_iteration, n_iter + 1, elbo, change)
        return beta_a_new, beta_b_new, dirichlet_new, n_iter + 1, change, history

    def not_converged(state: _CAVIState) -> Array:
        return (state[3] < max_iter) & (state[4] > tol)

    initial = (
        beta_a_init,
        beta_b_init,
        dirichlet_init,
        jnp.asarray(0),
        jnp.asarray(jnp.inf),
        _empty_history(history_size, beta_a_init, beta_b_init, dirichlet_init),
    )
    beta_a, beta_b, dirichlet, n_iter, change, history = jax.lax.while_loop(
        not_converged, iterate, initial
    )
    posterior, elbo = update_classes(beta_a, beta_b, dirichlet)
    history = _record(history, n_iter, elbo, beta_a, beta_b, dirichlet)
    return CAVIOutput(beta_a, beta_b, dirichlet, n_iter, change <= tol, elbo, posterior, history)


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
    common = -jnp.log(2.0) - log_cosh_half(c)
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
        "ijt,jts->ijs", reached, jnp.log(2.0) + log_cosh_half(c)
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
    history: _History = ()
    """Log-likelihood, convergence criterion, ``delta``, ``log_initial`` and
    ``log_transition`` after every iteration (see ``history_size`` of :func:`hmm_em`)."""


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


def attribute_transition_log_probs(
    log_learn: Array, log_stay: Array, log_forget: Array, log_keep: Array, patterns: Array
) -> Array:
    r"""Log transition matrices of attributes that change independently, (T', L, L).

    .. math::

        \log\tau_{cc'} = \sum_k \log P_k(\alpha_{c'k} \mid \alpha_{ck})

    from the log probabilities of every attribute, each of shape (T', K): learning
    :math:`P_k(0 \to 1)`, staying unmastered :math:`P_k(0 \to 0)`, forgetting
    :math:`P_k(1 \to 0)` and keeping :math:`P_k(1 \to 1)`.
    """
    a = patterns[None, :, None, :]  # origin
    b = patterns[None, None, :, :]  # destination
    terms = jnp.where(
        a == 0,
        jnp.where(b == 1, log_learn[:, None, None, :], log_stay[:, None, None, :]),
        jnp.where(b == 0, log_forget[:, None, None, :], log_keep[:, None, None, :]),
    )
    return terms.sum(axis=3)


def transition_m_step(
    transitions: Array,
    allowed: Array,
    can_forget: Array,
    patterns: Array,
    *,
    kind: str,
    homogeneous: bool,
) -> Array:
    r"""Closed-form M-step of the transition matrices, log probabilities (T - 1, L, L).

    ``transitions`` are the expected transition counts :math:`\xi^{(t)}_{cc'}`. With
    ``homogeneous`` they are summed over :math:`t` first. Unrestricted transitions (``kind``
    ``"unrestricted"``) are the rows of :math:`\xi` normalised over the ``allowed``
    destinations (structural zeros elsewhere). For attributes that change independently
    (``"independent"``) the expected complete-data log-likelihood separates by attribute,

    .. math::

        \hat P_k(a \to b) = \frac{n_k(a, b)}{n_k(a, 0) + n_k(a, 1)}, \qquad
        n_k(a, b) = \sum_{c, c'} \xi_{cc'} [\alpha_{ck} = a][\alpha_{c'k} = b],

    and :math:`P_k(1 \to 0) = 0` for an attribute that cannot be forgotten (``can_forget``
    false). Probabilities are kept at least ``MIN_CLASS_PROBABILITY`` where allowed.
    ``kind`` and ``homogeneous`` must be static under ``jax.jit``.
    """
    n_pairs = transitions.shape[0]
    if homogeneous:
        transitions = transitions.sum(axis=0, keepdims=True)
    if kind == "unrestricted":
        rows = transitions / jnp.maximum(transitions.sum(axis=2, keepdims=True), 1e-300)
        log_transition = jnp.where(
            allowed, jnp.log(jnp.maximum(rows, MIN_CLASS_PROBABILITY)), -jnp.inf
        )
    else:
        origin = jnp.stack([1 - patterns, patterns], axis=2)  # (L, K, 2)
        counts = jnp.einsum("tcd,cka,dkb->tkab", transitions, origin, origin)
        probs = counts / jnp.maximum(counts.sum(axis=3, keepdims=True), 1e-300)
        learn = jnp.clip(probs[:, :, 0, 1], MIN_CLASS_PROBABILITY, 1 - MIN_CLASS_PROBABILITY)
        forget = jnp.where(
            can_forget,
            jnp.clip(probs[:, :, 1, 0], MIN_CLASS_PROBABILITY, 1 - MIN_CLASS_PROBABILITY),
            0.0,
        )
        log_transition = attribute_transition_log_probs(
            jnp.log(learn), jnp.log1p(-learn), jnp.log(forget), jnp.log1p(-forget), patterns
        )
    return jnp.broadcast_to(log_transition, (n_pairs, *log_transition.shape[1:]))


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
    allowed: Array | None = None,
    can_forget: Array | None = None,
    transition_kind: str = "unrestricted",
    homogeneous: bool = False,
    on_iteration: Callable[..., None] | None = None,
    history_size: int = 0,
) -> HMMOutput:
    r"""Marginal maximum likelihood of a longitudinal (hidden Markov) DCM by EM.

    The E-step is :func:`forward_backward`. The item M-step is that of :func:`em` with the
    expected counts summed over the time points,
    :math:`R_{jc} = \sum_{i,t} w_{ijt} x_{ijt} r_{itc}` and
    :math:`N_{jc} = \sum_{i,t} w_{ijt} r_{itc}`; the latent M-step is closed form,
    :math:`\hat\pi_c = N^{-1}\sum_i r_{i1c}` and
    :math:`\hat\tau^{(t)}_{cc'} = \xi^{(t)}_{cc'} / \sum_{c''}\xi^{(t)}_{cc''}`
    (Baum-Welch), or with restricted transitions :func:`transition_m_step` (``allowed``
    destinations, ``can_forget`` attributes, ``transition_kind`` and ``homogeneous``, the
    last two static). ``problem.X`` and ``problem.W`` have shape (N, T, J). ``monotone`` projects
    the group proportions of monotone items on their order, as in :func:`em`; ``n_newton``
    and ``monotone`` must be static under ``jax.jit``, as must ``history_size``, which records
    the log-likelihood, ``delta``, ``log_initial`` and ``log_transition`` after every iteration
    and the convergence criterion of every iteration, as in :func:`em`.
    ``on_iteration`` is as in :func:`em`.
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
        state: tuple[Array, Array, Array, Array, Array, _History],
    ) -> tuple[Array, Array, Array, Array, Array, _History]:
        delta, log_initial, log_transition, n_iter, _, history = state
        P, posterior, transitions, loglik = e_step(delta, log_initial, log_transition)
        history = _record(history, n_iter, loglik, delta, log_initial, log_transition)
        R = jnp.einsum("ntj,ntl->jl", W * X, posterior)
        N = jnp.einsum("ntj,ntl->jl", W, posterior)
        delta_new = _m_step_items(delta, R, N, problem, bound, n_newton, monotone=monotone)
        log_initial_new = jnp.log(jnp.maximum(posterior[:, 0].mean(axis=0), MIN_CLASS_PROBABILITY))
        log_transition_new = transition_m_step(
            transitions,
            jnp.ones(transitions.shape[1:], dtype=bool) if allowed is None else allowed,
            jnp.ones(problem.patterns.shape[1], dtype=bool) if can_forget is None else can_forget,
            problem.patterns,
            kind=transition_kind,
            homogeneous=homogeneous,
        )
        P_new = item_probabilities(delta_new, problem.M, problem.link_id, bound)
        change = jnp.maximum(
            jnp.max(jnp.abs(P_new - P)),
            jnp.maximum(
                jnp.max(jnp.abs(jnp.exp(log_initial_new) - jnp.exp(log_initial))),
                jnp.max(jnp.abs(jnp.exp(log_transition_new) - jnp.exp(log_transition))),
            ),
        )
        history = _record_change(history, n_iter + 1, change)
        _report(on_iteration, n_iter + 1, loglik, change)
        return delta_new, log_initial_new, log_transition_new, n_iter + 1, change, history

    def not_converged(state: tuple[Array, Array, Array, Array, Array, _History]) -> Array:
        return (state[3] < max_iter) & (state[4] > tol)

    initial = (
        delta0,
        log_initial0,
        log_transition0,
        jnp.asarray(0),
        jnp.asarray(jnp.inf),
        _empty_history(history_size, delta0, log_initial0, log_transition0),
    )
    delta, log_initial, log_transition, n_iter, change, history = jax.lax.while_loop(
        not_converged, iterate, initial
    )
    P, posterior, _, loglik = e_step(delta, log_initial, log_transition)
    history = _record(history, n_iter, loglik, delta, log_initial, log_transition)
    return HMMOutput(
        delta, log_initial, log_transition, n_iter, change <= tol, loglik, posterior, P, history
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
    history: _History = ()
    """ELBO, convergence criterion, ``beta_a``, ``beta_b``, ``initial`` and ``transition``
    after every iteration (see ``history_size`` of :func:`hmm_cavi`)."""


_HMMCAVIState = tuple[Array, Array, Array, Array, Array, Array, _History]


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
    history_size: int = 0,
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
    history_size : int
        Static. Records the ELBO, ``beta_a``, ``beta_b``, ``initial`` and ``transition``
        after every iteration and the convergence criterion of every iteration, as in
        :func:`em`.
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
        beta_a, beta_b, initial, transition, n_iter, _, history = state
        posterior, transitions, elbo = update_classes(beta_a, beta_b, initial, transition)
        history = _record(history, n_iter, elbo, beta_a, beta_b, initial, transition)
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
        history = _record_change(history, n_iter + 1, change)
        _report(on_iteration, n_iter + 1, elbo, change)
        return beta_a_new, beta_b_new, initial_new, transition_new, n_iter + 1, change, history

    def not_converged(state: _HMMCAVIState) -> Array:
        return (state[4] < max_iter) & (state[5] > tol)

    start = (
        beta_a_init,
        beta_b_init,
        initial_init,
        transition_init,
        jnp.asarray(0),
        jnp.asarray(jnp.inf),
        _empty_history(history_size, beta_a_init, beta_b_init, initial_init, transition_init),
    )
    beta_a, beta_b, initial, transition, n_iter, change, history = jax.lax.while_loop(
        not_converged, iterate, start
    )
    posterior, _, elbo = update_classes(beta_a, beta_b, initial, transition)
    history = _record(history, n_iter, elbo, beta_a, beta_b, initial, transition)
    return HMMCAVIOutput(
        beta_a, beta_b, initial, transition, n_iter, change <= tol, elbo, posterior, history
    )
