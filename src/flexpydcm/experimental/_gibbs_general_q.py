r"""Gibbs sampling kernel of the saturated probit model with an unknown Q-matrix.

The success probability of class :math:`c` for item :math:`j` is :math:`\Phi(a_c^\top\beta_j)`, with
one coefficient for every subset of the attributes. ``active`` marks the coefficients that are not
zero (:math:`\Delta` in Chen, Culpepper & Liang, 2020); the Q-matrix follows from it. The model and
the order of the updates are those of the paper. Two updates are derived again here
(:func:`draw_coefficients`, :func:`draw_inclusion`), as the printed ones do not have the posterior
as their stationary distribution. :func:`replace_effects` and :func:`exchange_items` are not in the
paper.

Classes and coefficients have the same order, that of
:func:`flexpydcm._design.attribute_patterns`: coefficient :math:`p` belongs to the attributes that
pattern :math:`p` has, and coefficient 0 is the intercept.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax, random
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import log_ndtr, logsumexp

from flexpydcm.experimental._gibbs import draw_classes, draw_dirichlet, truncated_normal

__all__ = [
    "GeneralQData",
    "GeneralQDraws",
    "GeneralQState",
    "draw_coefficients",
    "draw_inclusion",
    "exchange_items",
    "is_monotone",
    "is_permitted",
    "lower_bound",
    "mastery",
    "q_rows",
    "replace_effects",
    "run_chains",
    "sweep",
]

_TOLERANCE = 1e-9
"""Lower bounds closer to 0 are 0: they are differences of the same sums of coefficients."""


_N_REPLACEMENTS = 4
"""Proposals of :func:`replace_effects` per item and sweep. More hardly raise the effective sample
size per second."""


class GeneralQData(NamedTuple):
    r"""Responses, design and priors.

    ``correct`` and ``incorrect`` (N, J) are 0 for missing responses. ``design`` (C, P) holds
    :math:`a_{cp} = 1` if class :math:`c` has all attributes of coefficient :math:`p`, ``patterns``
    (P, K) these attributes, and ``main`` (K,) the coefficients of single attributes. ``sd`` is the
    standard deviation of the coefficients, ``inclusion`` (2,) holds the parameters of the Beta
    prior and ``concentration`` is that of the Dirichlet prior.
    """

    correct: Array
    incorrect: Array
    design: Array
    patterns: Array
    main: Array
    sd: Array
    inclusion: Array
    concentration: Array


class GeneralQState(NamedTuple):
    """State of a chain; ``log_joint`` (N, C) is log P(class, responses) at the other values."""

    coefficients: Array
    active: Array
    inclusion: Array
    log_class_probs: Array
    log_joint: Array
    classes: Array


class GeneralQDraws(NamedTuple):
    """Output of :func:`run_chains`, with the chains (M) and draws (S) first."""

    coefficients: Array
    active: Array
    inclusion: Array
    log_class_probs: Array
    loglik: Array


def _features(active: Array, data: GeneralQData) -> Array:
    """Whether the main effects (..., K) are active, and whether they are the only effect."""
    main = active[..., data.main].astype(int)
    alone = active[..., 1:].sum(axis=-1, keepdims=True) == 1
    return jnp.concatenate([main, main * alone], axis=-1)


def _minimum(data: GeneralQData) -> Array:
    n_attributes = len(data.main)
    return jnp.repeat(jnp.array([3, 2]), n_attributes)


def is_permitted(active: Array, data: GeneralQData) -> Array:
    r"""Whether ``active`` (J, P) meets the conditions for strict identifiability.

    The conditions S1 and S2 of Theorem 2 of Chen, Culpepper & Liang (2020): for every attribute
    two items have its main effect and no other, and among the other items any two classes differ
    in the success probability of one. For coefficients in general position the second holds if and
    only if every main effect is active in one of the other items (class 0 and the class with only
    attribute :math:`k` differ in no other coefficient). So for every attribute the main effect
    has to be active in at least three items, in two of them alone.
    """
    permitted: Array = (_features(active, data).sum(axis=0) >= _minimum(data)).all()
    return permitted


def q_rows(active: Array, data: GeneralQData) -> Array:
    """Attributes in an active coefficient: (..., P) to (..., K)."""
    rows: Array = (active[..., None] * data.patterns).max(axis=-2)
    return rows


def lower_bound(coefficients: Array, active: Array, p: Array, data: GeneralQData) -> Array:
    r"""Smallest value of coefficient ``p`` > 0 of an item at which the item stays monotone.

    With :math:`\gamma_c` the linear predictor of class :math:`c` without the intercept and
    without :math:`\beta_p`, and :math:`q` the class with the attributes that the item requires,

    .. math::

        L = \max\Bigl\{\max_{c:\,a_{cp} = 1} (-\gamma_c),\;
                       \max_{c \ne 0:\,a_{cp} = 0} \gamma_c - \gamma_q\Bigr\}

    (Proposition 1 of Chen, Culpepper & Liang, 2020). :math:`\beta_p = 0` is permitted if and
    only if :math:`L \le 0`.
    """
    has = data.design[:, p] > 0
    rest = data.design @ coefficients - coefficients[0] - data.design[:, p] * coefficients[p]
    required = q_rows(active.at[0].set(False), data)
    full = (data.patterns == required).all(axis=1).argmax()
    others = ~has & (jnp.arange(len(has)) > 0)
    bound = jnp.maximum(
        jnp.where(has, -rest, -jnp.inf).max(),
        jnp.where(others, rest, -jnp.inf).max() - rest[full],
    )
    return jnp.where(jnp.abs(bound) < _TOLERANCE, 0.0, bound)


def is_monotone(coefficients: Array, active: Array, data: GeneralQData) -> Array:
    r"""Whether an item meets the monotonicity constraints (4) of Chen, Culpepper & Liang (2020).

    No class has a lower success probability than the class without attributes, and every class
    with all required attributes has a higher one than every class that lacks one, except for the
    class without attributes, if the item requires none.
    """
    predictor = data.design @ coefficients
    required = q_rows(active.at[0].set(False), data)
    full = (data.patterns >= required).all(axis=1)
    others = ~full & (jnp.arange(len(predictor)) > 0)
    highest = jnp.where(others, predictor, -jnp.inf).max()
    monotone: Array = (predictor.min() >= predictor[0] - _TOLERANCE) & (
        highest < jnp.where(full, predictor, jnp.inf).min()
    )
    return monotone


def replace_effects(
    key: Array,
    coefficients: Array,
    active: Array,
    gram: Array,
    cross: Array,
    others: Array,
    log_odds: Array,
    data: GeneralQData,
) -> tuple[Array, Array]:
    r"""Propose other active effects of an item together with all of its coefficients.

    With probability 1/2 one random effect changes between active and not, otherwise two random
    effects exchange whether they are active (:math:`\delta \to \delta'`, a symmetric proposal).
    The coefficients are then drawn from their distribution given :math:`\delta'` and the latent
    responses without the constraints, :math:`\mathrm N(M^{-1} h, M^{-1})` with :math:`M =
    X_{\delta'}^\top X_{\delta'} + \sigma^{-2} I` and :math:`h = X_{\delta'}^\top Z`. With

    .. math::

        m(\delta) = \Bigl(\frac{\omega}{1 - \omega}\Bigr)^{|\delta|} \sigma^{-|\delta|}\,
        |M|^{-1/2} \exp\bigl(\tfrac12 h^\top M^{-1} h\bigr),

    the proposal is accepted with probability :math:`\min\{1, m(\delta') / m(\delta)\}` if it
    meets the constraints, and never otherwise. :func:`draw_coefficients` alone moves slowly
    between patterns that fit about equally well, as one effect changes with the others fixed.
    """
    n_effects = len(active) - 1
    minimum = _minimum(data)

    def fit(active: Array) -> tuple[Array, Array, Array]:
        """Return log m, the Cholesky factor of M (identity if not active) and the scaled h."""
        used = active.astype(float)
        precision = gram * jnp.outer(used, used) + jnp.diag(jnp.where(active, data.sd**-2, 1.0))
        factor = jnp.linalg.cholesky(precision)
        scaled = solve_triangular(factor, cross * used, lower=True)
        log_m = (
            0.5 * scaled @ scaled
            - jnp.log(jnp.diag(factor)).sum()
            + active[1:].sum() * (log_odds - jnp.log(data.sd))
        )
        return log_m, factor, scaled

    def propose(carry: Exchange, key: Array) -> tuple[Exchange, None]:
        coefficients, active, log_m = carry
        pair_key, kind_key, value_key, accept_key = random.split(key, 4)
        p, q = 1 + random.choice(pair_key, n_effects, (2,), replace=False)
        changed = active.at[p].set(~active[p])
        exchanged = active.at[p].set(active[q]).at[q].set(active[p])
        proposed = jnp.where(random.bernoulli(kind_key), changed, exchanged)
        new, factor, scaled = fit(proposed)
        noise = random.normal(value_key, scaled.shape, dtype=scaled.dtype)
        values = solve_triangular(factor.T, scaled + noise, lower=False) * proposed
        accept = (
            (jnp.log(random.uniform(accept_key, dtype=scaled.dtype)) < new - log_m)
            & (others + _features(proposed, data) >= minimum).all()
            & is_monotone(values, proposed, data)
        )
        return (
            jnp.where(accept, values, coefficients),
            jnp.where(accept, proposed, active),
            jnp.where(accept, new, log_m),
        ), None

    start = (coefficients, active, fit(active)[0])
    (coefficients, active, _), _ = lax.scan(propose, start, random.split(key, _N_REPLACEMENTS))
    return coefficients, active


def _log_probs(coefficients: Array, data: GeneralQData) -> tuple[Array, Array]:
    """Log-probability of a correct and an incorrect response, (J, C)."""
    predictor = coefficients @ data.design.T
    return log_ndtr(predictor), log_ndtr(-predictor)


def _log_joint(coefficients: Array, log_class_probs: Array, data: GeneralQData) -> Array:
    log_p, log_1mp = _log_probs(coefficients, data)
    joint: Array = log_class_probs + data.correct @ log_p + data.incorrect @ log_1mp
    return joint


def draw_class_probs(key: Array, state: GeneralQState, data: GeneralQData) -> GeneralQState:
    r"""Draw :math:`\pi` from its Dirichlet distribution given the classes."""
    n_classes = len(data.design)
    counts = jnp.zeros(n_classes).at[state.classes].add(1.0)
    log_class_probs = draw_dirichlet(
        key, data.concentration + counts, jnp.ones(n_classes, dtype=bool)
    )
    return state._replace(log_class_probs=log_class_probs)


def _statistics(key: Array, state: GeneralQState, data: GeneralQData) -> tuple[Array, Array]:
    r"""Draw the latent responses; return :math:`X_j^\top X_j` and :math:`X_j^\top Z_j`.

    :math:`Z_{ij} \sim \mathrm N(a_{\alpha_i}^\top\beta_j, 1)`, positive if and only if the
    response is correct (Albert & Chib, 1993).
    """
    n_classes = len(data.design)
    observed = data.correct + data.incorrect
    sign = data.correct - data.incorrect
    predictor = (state.coefficients @ data.design.T).T[state.classes]
    ones = jnp.ones_like(predictor)
    latent = sign * truncated_normal(key, sign * predictor, ones, jnp.zeros_like(predictor))
    totals = jnp.zeros((n_classes, latent.shape[1])).at[state.classes].add(latent)
    counts = jnp.zeros((n_classes, latent.shape[1])).at[state.classes].add(observed)
    gram = jnp.einsum("cp,cj,cq->jpq", data.design, counts, data.design)
    return gram, totals.T @ data.design


def draw_coefficients(
    key: Array, state: GeneralQState, data: GeneralQData, *, backward: bool = False
) -> GeneralQState:
    r"""Draw the coefficients and which of them are active, item after item.

    An item starts with :func:`replace_effects`; then every coefficient is drawn given the others.

    The prior of :math:`(\beta, \delta)` is proportional to

    .. math::

        \mathbf 1\{(\beta, \delta) \in \mathcal B\} \prod_{j,\,p > 0} \bigl[\omega\,
        \mathrm N(\beta_{jp}; 0, \sigma^2)\bigr]^{\delta_{jp}} \bigl[(1 - \omega)\,
        \mathbf 1\{\beta_{jp} = 0\}\bigr]^{1 - \delta_{jp}},

    with :math:`\mathcal B` the monotone items (:func:`lower_bound`) in a permitted pattern
    (:func:`is_permitted`). With :math:`v = (x_p^\top x_p + \sigma^{-2})^{-1}` and :math:`m = v\,
    x_p^\top (Z_j - X_{-p}\beta_{-p})`, and :math:`\beta_{jp}` integrated over :math:`(L, \infty)`,

    .. math::

        \frac{P(\delta_{jp} = 1 \mid \cdot)}{P(\delta_{jp} = 0 \mid \cdot)} =
        \frac{\omega}{1 - \omega}\, \frac{\sqrt v}{\sigma}\, \Phi\Bigl(\frac{m - L}{\sqrt v}
        \Bigr) \exp\Bigl(\frac{m^2}{2 v}\Bigr)

    if both values are permitted; otherwise :math:`\delta_{jp}` does not change. Then
    :math:`\beta_{jp} \sim \mathrm N(m, v)` on :math:`(L, \infty)` if it is active.

    Chen, Culpepper & Liang (2020) print an additional factor :math:`\Phi(-L / \sigma)^{-1}`. It
    normalises the density of :math:`\beta_{jp}` on :math:`(L, \infty)`. As :math:`L` depends on
    the other coefficients, such conditional distributions do not belong to one joint prior.
    """
    latent_key, item_key = random.split(key)
    gram, cross = _statistics(latent_key, state, data)
    n_items, n_coefficients = state.coefficients.shape
    log_odds = jnp.log(state.inclusion) - jnp.log1p(-state.inclusion)
    minimum = _minimum(data)
    order = jnp.arange(1, n_coefficients)
    items = jnp.arange(n_items)
    if backward:
        order, items = order[::-1], items[::-1]

    def conditional(coefficients: Array, p: Array, j: Array) -> tuple[Array, Array]:
        variance = 1 / (gram[j, p, p] + data.sd**-2)
        rest = cross[j, p] - gram[j, p] @ coefficients + gram[j, p, p] * coefficients[p]
        return variance * rest, jnp.sqrt(variance)

    def item(totals: Array, x: tuple[Array, Array]) -> tuple[Array, tuple[Array, Array]]:
        j, key = x
        coefficients, active = state.coefficients[j], state.active[j]
        others = totals - _features(active, data)

        def intercept(key: Array, coefficients: Array) -> Array:
            mean, sd = conditional(coefficients, jnp.array(0), j)
            return coefficients.at[0].set(mean + sd * random.normal(key))

        def effect(carry: tuple[Array, Array], x: tuple[Array, Array]) -> tuple[Item, None]:
            coefficients, active = carry
            p, key = x
            active_key, value_key = random.split(key)
            bound = lower_bound(coefficients, active, p, data)
            mean, sd = conditional(coefficients, p, j)
            changed = active.at[p].set(~active[p])
            free = (bound <= 0) & (others + _features(changed, data) >= minimum).all()
            odds = (
                log_odds
                + jnp.log(sd / data.sd)
                + log_ndtr((mean - bound) / sd)
                + 0.5 * (mean / sd) ** 2
            )
            new = jnp.where(free, random.logistic(active_key) < odds, active[p])
            value = jnp.where(new, truncated_normal(value_key, mean, sd, bound), 0.0)
            return (coefficients.at[p].set(value), active.at[p].set(new)), None

        def replace(coefficients: Array, active: Array) -> tuple[Array, Array]:
            if n_coefficients == 2:  # a single effect
                return coefficients, active
            return replace_effects(
                replace_key, coefficients, active, gram[j], cross[j], others, log_odds, data
            )

        replace_key, first_key, effect_key = random.split(key, 3)
        if not backward:
            coefficients, active = replace(coefficients, active)
            coefficients = intercept(first_key, coefficients)
        (coefficients, active), _ = lax.scan(
            effect, (coefficients, active), (order, random.split(effect_key, len(order)))
        )
        if backward:
            coefficients = intercept(first_key, coefficients)
            coefficients, active = replace(coefficients, active)
        return others + _features(active, data), (coefficients, active)

    totals = _features(state.active, data).sum(axis=0)
    _, (coefficients, active) = lax.scan(item, totals, (items, random.split(item_key, n_items)))
    if backward:
        coefficients, active = coefficients[::-1], active[::-1]
    return state._replace(coefficients=coefficients, active=active)


def draw_inclusion(key: Array, state: GeneralQState, data: GeneralQData) -> GeneralQState:
    r"""Draw :math:`\omega` given the number of active coefficients, without the intercepts.

    :math:`\omega \sim \mathrm{Beta}(w_0 + \sum \delta_{jp},\; w_1 + \sum (1 - \delta_{jp}))`.
    Algorithm 2 of the paper prints the two sums exchanged.
    """
    effects = state.active[:, 1:]
    n_active = effects.sum()
    inclusion = random.beta(
        key, data.inclusion[0] + n_active, data.inclusion[1] + effects.size - n_active
    )
    return state._replace(inclusion=inclusion)


def exchange_items(key: Array, state: GeneralQState, data: GeneralQData) -> GeneralQState:
    r"""Propose to exchange the coefficients of two random items, as often as there are items.

    The prior is the same for all items, so the proposal is accepted with probability
    :math:`\min\{1, P(y \mid B', \pi) / P(y \mid B, \pi)\}`, with the classes summed out. They
    have to be drawn again before they are used.
    """
    n_items = data.correct.shape[1]

    def propose(carry: Exchange, key: Array) -> tuple[Exchange, None]:
        place, joint, loglik = carry
        pair_key, accept_key = random.split(key)
        i, j = random.choice(pair_key, n_items, (2,), replace=False)
        a, b = place[i], place[j]
        proposed = (
            joint
            + jnp.outer(data.correct[:, i] - data.correct[:, j], log_p[b] - log_p[a])
            + jnp.outer(data.incorrect[:, i] - data.incorrect[:, j], log_1mp[b] - log_1mp[a])
        )
        new = logsumexp(proposed, axis=1).sum()
        accept = jnp.log(random.uniform(accept_key, dtype=joint.dtype)) < new - loglik
        swapped = place.at[i].set(b).at[j].set(a)
        return (
            jnp.where(accept, swapped, place),
            jnp.where(accept, proposed, joint),
            jnp.where(accept, new, loglik),
        ), None

    log_p, log_1mp = _log_probs(state.coefficients, data)
    joint = _log_joint(state.coefficients, state.log_class_probs, data)
    start = (jnp.arange(n_items), joint, logsumexp(joint, axis=1).sum())
    (place, joint, _), _ = lax.scan(propose, start, random.split(key, n_items))
    return state._replace(
        coefficients=state.coefficients[place], active=state.active[place], log_joint=joint
    )


def draw_state_classes(key: Array, state: GeneralQState) -> GeneralQState:
    """Draw the persons' classes given everything else."""
    classes, _, _ = draw_classes(key, jnp.zeros(()), state.log_joint)
    return state._replace(classes=classes)


def sweep(key: Array, state: GeneralQState, data: GeneralQData) -> GeneralQState:
    """Draw the class proportions, the coefficients, the inclusion probability and the classes."""
    class_prob_key, item_key, inclusion_key, exchange_key, class_key = random.split(key, 5)
    state = draw_class_probs(class_prob_key, state, data)
    state = draw_coefficients(item_key, state, data)
    state = draw_inclusion(inclusion_key, state, data)
    state = exchange_items(exchange_key, state, data)
    return draw_state_classes(class_key, state)


Item = tuple[Array, Array]
Exchange = tuple[Array, Array, Array]
Sweep = Callable[[Array, GeneralQState, GeneralQData], GeneralQState]


def start_state(
    key: Array,
    coefficients: Array,
    active: Array,
    inclusion: Array,
    log_class_probs: Array,
    data: GeneralQData,
) -> GeneralQState:
    """State at these parameters, with the classes drawn given them."""
    joint = _log_joint(coefficients, log_class_probs, data)
    classes = jnp.zeros(len(joint), dtype=int)
    state = GeneralQState(coefficients, active, inclusion, log_class_probs, joint, classes)
    return draw_state_classes(key, state)


@partial(jax.jit, static_argnames=("n_warmup", "n_draws", "thin", "sweep"))
def run_chains(
    key: Array,
    data: GeneralQData,
    start: tuple[Array, Array, Array, Array],
    *,
    n_warmup: int,
    n_draws: int,
    thin: int,
    sweep: Sweep = sweep,
) -> GeneralQDraws:
    """Run a chain from every entry of ``start``.

    ``start`` holds the coefficients (M, J, P), the active ones (M, J, P), the inclusion
    probability (M,) and the log class proportions (M, C). ``n_warmup`` sweeps are discarded and
    ``n_draws * thin`` follow. ``sweep`` can be replaced to compare samplers.
    """

    def sweeps(state: GeneralQState, key: Array, n: int) -> GeneralQState:
        final: GeneralQState = lax.fori_loop(
            0, n, lambda i, s: sweep(random.fold_in(key, i), s, data), state
        )
        return final

    def kept_draw(state: GeneralQState, key: Array) -> tuple[GeneralQState, GeneralQDraws]:
        state = sweeps(state, key, thin)
        loglik = logsumexp(state.log_joint, axis=1).sum()
        return state, GeneralQDraws(*state[:4], loglik)

    def chain(key: Array, start: tuple[Array, Array, Array, Array]) -> GeneralQDraws:
        start_key, warmup_key, draw_key = random.split(key, 3)
        state = sweeps(start_state(start_key, *start, data), warmup_key, n_warmup)
        _, draws = lax.scan(kept_draw, state, random.split(draw_key, n_draws))
        return draws

    drawn: GeneralQDraws = jax.vmap(chain)(random.split(key, len(start[0])), start)
    return drawn


@jax.jit
def mastery(draws: GeneralQDraws, orders: Array, data: GeneralQData) -> Array:
    """P(attribute mastered) of every person (N, K), averaged over ``draws`` (S, ...).

    ``orders`` (S, K) are the columns of every draw in the common order of the attributes.
    """

    def add(total: Array, x: tuple[GeneralQDraws, Array]) -> tuple[Array, None]:
        draw, order = x
        joint = _log_joint(draw.coefficients, draw.log_class_probs, data)
        return total + jax.nn.softmax(joint, axis=1) @ data.patterns[:, order], None

    zeros = jnp.zeros((data.correct.shape[0], data.patterns.shape[1]))
    total, _ = lax.scan(add, zeros, (draws, orders))
    mean: Array = total / len(orders)
    return mean


def main_effects(n_attributes: int) -> np.ndarray:
    """Index of the coefficient of every single attribute among the patterns in counting order."""
    index: np.ndarray = 2 ** np.arange(n_attributes)[::-1]
    return index
