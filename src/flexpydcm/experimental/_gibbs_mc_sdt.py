r"""Gibbs sampling kernel of the multiple-choice signal detection model.

The knowledge states :math:`S_{ij}` are not functions of a person's latent class, so the model does
not fit the blocks of :mod:`flexpydcm.experimental._gibbs` and has its own sweep: the item
parameters given the knowledge states (:func:`draw_parameters`), and the abilities and knowledge
states of every person together given the item parameters (:func:`draw_knowledge`).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax, random
from jax.scipy.special import betaln, logsumexp

from flexpydcm._polya_gamma import polya_gamma, polya_gamma_sum
from flexpydcm.experimental._gibbs import truncated_normal

__all__ = ["SDTData", "SDTDraws", "draw_knowledge", "draw_parameters", "run_chains"]


class SDTData(NamedTuple):
    r"""Responses, design and priors (see :func:`flexpydcm.mc_sdt._design`).

    ``reached`` and ``chosen`` (N, J, T) flag the branches that a response reaches and the one it
    stops at, ``observed`` (N, J) the observed responses. ``branch_design`` (J, T, 2, P) and
    ``offsets`` (J, T) give the logits :math:`\psi_{jt}(s) = c_{jt} + x_{jts}^\top\theta_j`.
    ``prior_mean`` and ``prior_precision`` (J, P) are those of the normal priors and
    ``is_discrimination`` (J, P) marks :math:`d_j`. ``ability_a`` and ``ability_b`` are the
    parameters of the Beta prior of :math:`\lambda_i`.
    """

    reached: Array
    chosen: Array
    observed: Array
    branch_design: Array
    offsets: Array
    prior_mean: Array
    prior_precision: Array
    is_discrimination: Array
    ability_a: Array
    ability_b: Array


class Knowledge(NamedTuple):
    """One draw of the persons' quantities and their conditional moments."""

    states: Array  # (N, J), bool
    abilities: Array  # (N,)
    state_probs: Array  # (N, J): P(S = 1) given the abilities and the item parameters
    ability_moments: Array  # (N, 2): E[lambda] and E[lambda^2] given the item parameters
    loglik: Array  # scalar


class SDTDraws(NamedTuple):
    """Output of :func:`run_chains`, with the chains (M) first."""

    item_params: Array  # (M, S, J, P)
    loglik: Array  # (M, S)
    abilities: Array | None  # (M, S, N)
    state_probs: Array  # (M, N, J), averaged over the draws
    ability_moments: Array  # (M, N, 2), averaged over the draws


def branch_logits(params: Array, data: SDTData) -> Array:
    r"""Return :math:`\psi_{jt}(s)`, shape (J, T, 2)."""
    logits: Array = data.offsets[:, :, None] + jnp.einsum(
        "jtsp,jp->jts", data.branch_design, params
    )
    return logits


def draw_parameters(
    key: Array, params: Array, states: Array, data: SDTData, *, monotone: bool, exact: bool = False
) -> Array:
    r"""Draw the parameters :math:`\theta_j = (b_j, d_j)` of all items by Pólya-Gamma augmentation.

    With :math:`r_{ijt} = 1` when the response reaches branch :math:`t`, :math:`z_{ijt} = 1` when it
    stops there, :math:`s = S_{ij}`, and :math:`n_{jts}` the number of responses in state :math:`s`
    that reach the branch (Polson, Scott & Windle, 2013; Linderman, Johnson & Adams,
    2015),

    .. math::

        \omega_{jts} \mid \cdot &\sim \mathrm{PG}(n_{jts}, \psi_{jt}(s)), \\
        \theta_j \mid \omega, \cdot &\sim \mathrm{N}(V_j h_j, V_j), \qquad
        V_j^{-1} = \sum_{ts} \omega_{jts}\,x_{jts}x_{jts}^\top + \Sigma^{-1}, \\
        h_j &= \sum_{it} r_{ijt}\,\bigl(z_{ijt} - \tfrac12\bigr) x_{jts}
        - \sum_{ts} \omega_{jts}c_{jt}\,x_{jts} + \Sigma^{-1}\mu.

    With ``exact`` (static) the :math:`\omega_{jts}` are sums of one exact draw per response, else
    :func:`~flexpydcm._polya_gamma.polya_gamma_sum`.

    With ``monotone`` (static) the distribution is truncated to :math:`d_j > 0`. With the Cholesky
    factor :math:`V_j^{-1} = LL^\top` a draw is :math:`L^{-\top}(L^{-1}h_j + \varepsilon)`. As
    :math:`d_j` is the last parameter of its item, it is :math:`(L^{-1}h_j + \varepsilon)_d /
    L_{dd}`, so it is enough to truncate :math:`\varepsilon_d`.
    """
    pg_key, normal_key, truncated_key = random.split(key, 3)
    known = states.astype(params.dtype)
    by_state = jnp.stack([1 - known, known], axis=-1)  # (N, J, 2)
    logits = branch_logits(params, data)
    if exact:
        by_response = jnp.einsum("jts,ijs->ijt", logits, by_state)
        omega = data.reached * polya_gamma(pg_key, by_response)
        weight = jnp.einsum("ijt,ijs->jts", omega, by_state)
    else:
        n_reached = jnp.einsum("ijt,ijs->jts", data.reached.astype(params.dtype), by_state)
        weight = polya_gamma_sum(pg_key, n_reached, logits)
    kappa = jnp.einsum("ijt,ijs->jts", data.chosen - 0.5 * data.reached, by_state)
    x = data.branch_design
    precision = jnp.einsum("jts,jtsp,jtsq->jpq", weight, x, x)
    precision += jax.vmap(jnp.diag)(data.prior_precision)
    shift = jnp.einsum("jts,jtsp->jp", kappa - weight * data.offsets[:, :, None], x)
    shift += data.prior_precision * data.prior_mean
    factor = jnp.linalg.cholesky(precision)
    half = jax.vmap(lambda f, h: jax.scipy.linalg.solve_triangular(f, h, lower=True))(factor, shift)
    noise = random.normal(normal_key, shift.shape, dtype=shift.dtype)
    if monotone:
        zero = jnp.zeros_like(half)
        positive = truncated_normal(truncated_key, zero, zero + 1, -half)
        noise = jnp.where(data.is_discrimination, positive, noise)
    drawn: Array = jax.vmap(
        lambda f, v: jax.scipy.linalg.solve_triangular(f, v, lower=True, trans="T")
    )(factor, half + noise)
    return drawn


def draw_knowledge(key: Array, params: Array, data: SDTData) -> Knowledge:
    r"""Draw :math:`\lambda_i` and all :math:`S_{ij}` together given the item parameters.

    Let :math:`\ell_{ijs} = P(y_{ij} \mid S_{ij} = s)`, :math:`q_{ij} = \ell_{ij1} / (\ell_{ij0} +
    \ell_{ij1})` and :math:`n_i` the number of observed responses. Summing over the states with
    :math:`\sum_j S_{ij} = k`,

    .. math::

        P(y_i \mid \theta) = \prod_j (\ell_{ij0} + \ell_{ij1}) \sum_{k=0}^{n_i} e_{ik}
            \frac{B(a + k, b + n_i - k)}{B(a, b)},

    where :math:`e_{ik}` is the probability of :math:`k` successes in independent trials with the
    probabilities :math:`q_{ij}`, computed by adding one item at a time. So :math:`\lambda_i \mid
    y_i, \theta` is a mixture of :math:`\mathrm{Beta}(a + k, b + n_i - k)` with weights
    proportional to the terms of the sum. It is drawn from the mixture, and then the states are
    independent, with :math:`P(S_{ij} = 1 \mid \lambda_i, \cdot) \propto \lambda_i \ell_{ij1}`.
    """
    a, b = data.ability_a, data.ability_b
    n_items = data.observed.shape[1]
    logits = branch_logits(params, data)
    # log P(y | s): the branch where the response stops, and those it passes.
    logs = jnp.einsum("ijt,jts->ijs", data.chosen, jax.nn.log_sigmoid(logits)) + jnp.einsum(
        "ijt,jts->ijs", data.reached - data.chosen, jax.nn.log_sigmoid(-logits)
    )
    log_odds = logs[..., 1] - logs[..., 0]
    q = jnp.where(data.observed, jax.nn.sigmoid(log_odds), 0.0)

    def add_item(e: Array, q_item: Array) -> tuple[Array, None]:
        shifted = jnp.concatenate([jnp.zeros_like(e[:, :1]), e[:, :-1]], axis=1)
        return (1 - q_item[:, None]) * e + q_item[:, None] * shifted, None

    none_known = jnp.zeros((len(q), n_items + 1), dtype=q.dtype).at[:, 0].set(1.0)
    e, _ = lax.scan(add_item, none_known, q.T)
    n_observed = data.observed.sum(axis=1, keepdims=True)
    k = jnp.arange(n_items + 1)
    possible = k <= n_observed
    beta_a = a + jnp.where(possible, k, 0)
    beta_b = b + jnp.where(possible, n_observed - k, 0)
    log_e = jnp.where(e > 0, jnp.log(jnp.where(e > 0, e, 1.0)), -jnp.inf)
    log_weight = jnp.where(possible, log_e + betaln(beta_a, beta_b) - betaln(a, b), -jnp.inf)
    log_total = logsumexp(log_weight, axis=1)
    per_response = jnp.where(data.observed, jnp.logaddexp(logs[..., 0], logs[..., 1]), 0.0)
    loglik = per_response.sum() + log_total.sum()

    count_key, ability_key, state_key = random.split(key, 3)
    count = random.categorical(count_key, log_weight, axis=1)[:, None]
    chosen_a = jnp.take_along_axis(beta_a, count, axis=1)[:, 0]
    chosen_b = jnp.take_along_axis(beta_b, count, axis=1)[:, 0]
    # The log of two Gamma variates keeps abilities near 0 and 1 apart from the bounds.
    gamma_keys = random.split(ability_key)
    log_known = random.loggamma(gamma_keys[0], chosen_a)
    log_unknown = random.loggamma(gamma_keys[1], chosen_b)
    ability_logit = log_known - log_unknown
    state_probs = jnp.where(data.observed, jax.nn.sigmoid(ability_logit[:, None] + log_odds), 0.0)
    states = random.uniform(state_key, state_probs.shape, dtype=q.dtype) < state_probs
    weight = jnp.exp(log_weight - log_total[:, None])
    total = beta_a + beta_b
    first = beta_a / total
    second = first * (beta_a + 1) / (total + 1)
    moments = jnp.stack([(weight * first).sum(axis=1), (weight * second).sum(axis=1)], axis=-1)
    return Knowledge(states, jax.nn.sigmoid(ability_logit), state_probs, moments, loglik)


def start_parameters(key: Array, data: SDTData) -> Array:
    """Dispersed starting values with :math:`d_j` in (1, 3) and the intercepts in (-1, 1)."""
    u = random.uniform(key, data.prior_mean.shape, dtype=data.prior_mean.dtype)
    return jnp.where(data.is_discrimination, 1 + 2 * u, 2 * u - 1)


@partial(
    jax.jit,
    static_argnames=(
        "monotone",
        "exact",
        "n_chains",
        "n_warmup",
        "n_draws",
        "thin",
        "store_abilities",
    ),
)
def run_chains(
    key: Array,
    data: SDTData,
    start: Array | None = None,
    *,
    monotone: bool,
    exact: bool = False,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    thin: int,
    store_abilities: bool,
) -> SDTDraws:
    """Run all chains: ``n_warmup`` discarded sweeps, then ``n_draws * thin`` sweeps.

    A sweep draws the item parameters and then the persons' quantities, so that everything kept
    belongs to the item parameters of the same draw. ``start`` (J, P) replaces the random starting
    values.
    """

    def sweep(state: tuple[Array, Knowledge], key: Array) -> tuple[Array, Knowledge]:
        params, knowledge = state
        item_key, person_key = random.split(key)
        params = draw_parameters(
            item_key, params, knowledge.states, data, monotone=monotone, exact=exact
        )
        return params, draw_knowledge(person_key, params, data)

    def sweeps(state: tuple[Array, Knowledge], key: Array, n: int) -> tuple[Array, Knowledge]:
        final: tuple[Array, Knowledge] = lax.fori_loop(
            0, n, lambda i, s: sweep(s, random.fold_in(key, i)), state
        )
        return final

    def chain(key: Array) -> SDTDraws:
        start_key, person_key, warmup_key, draw_key = random.split(key, 4)
        params = start_parameters(start_key, data) if start is None else start
        state = (params, draw_knowledge(person_key, params, data))
        state = sweeps(state, warmup_key, n_warmup)

        def kept_draw(carry, key):  # type: ignore[no-untyped-def]
            state, state_probs, moments = carry
            state = sweeps(state, key, thin)
            params, person = state
            kept = (params, person.loglik, person.abilities if store_abilities else None)
            return (state, state_probs + person.state_probs, moments + person.ability_moments), kept

        zeros = (jnp.zeros_like(state[1].state_probs), jnp.zeros_like(state[1].ability_moments))
        (_, state_probs, moments), (item_params, loglik, abilities) = lax.scan(
            kept_draw, (state, *zeros), random.split(draw_key, n_draws)
        )
        return SDTDraws(item_params, loglik, abilities, state_probs / n_draws, moments / n_draws)

    drawn: SDTDraws = jax.vmap(chain)(random.split(key, n_chains))
    return drawn
