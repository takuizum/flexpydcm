r"""Gibbs sampling kernel of the DINA and DINO models with an unknown Q-matrix.

The Q-matrix is a vector of row numbers: ``rows[j]`` is the index of :math:`q_j` among the
:math:`2^K - 1` non-zero rows. The model, the priors and the set of permitted Q-matrices follow
Chen, Culpepper, Chen & Douglas (2018), whose samplers draw :math:`Q` given the persons' classes.
Here the classes are summed out (:func:`draw_rows`), and pairs of rows are exchanged
(:func:`exchange_rows`); neither is in the paper.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import combinations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax, random
from jax.scipy.special import logsumexp

from flexpydcm.experimental._gibbs import draw_classes, draw_dirichlet, truncated_beta

__all__ = [
    "QData",
    "QDraws",
    "QState",
    "draw_parameters",
    "draw_rows",
    "exchange_rows",
    "is_permitted",
    "mastery",
    "row_features",
    "run_chains",
    "sweep",
]

Carry = tuple[Array, Array, Array]


class QData(NamedTuple):
    r"""Responses, candidate rows and priors.

    ``correct`` and ``incorrect`` (N, J) are 0 for missing responses. ``ideal`` (R, C) holds the
    ideal response :math:`\eta_{rc}` of class :math:`c` to an item with row :math:`r`. ``features``
    (R, F) are the counts that every row adds to the totals of :func:`row_features`, and
    ``minimum`` (F,) the smallest permitted totals. ``guessing_prior`` and
    ``slip_prior`` (2,) hold the parameters of the Beta priors, and ``concentration`` is that of the
    Dirichlet prior.
    """

    correct: Array
    incorrect: Array
    ideal: Array
    features: Array
    minimum: Array
    guessing_prior: Array
    slip_prior: Array
    concentration: Array


class QState(NamedTuple):
    """State of a chain; ``log_joint`` (N, C) is log P(class, responses) at the other values."""

    rows: Array
    guessing: Array
    slip: Array
    log_class_probs: Array
    log_joint: Array
    classes: Array


class QDraws(NamedTuple):
    """Output of :func:`run_chains`, with the chains (M) and draws (S) first."""

    rows: Array
    guessing: Array
    slip: Array
    log_class_probs: Array
    loglik: Array


def row_features(candidates: np.ndarray, n_identities: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the counts that define the permitted Q-matrices, and their minima.

    Every candidate row adds to three groups of totals: the number of items that require
    attribute :math:`k` (at least 3), the number that require only :math:`k` (at least
    ``n_identities``), and the number of rows in which columns :math:`k` and :math:`l` differ (at
    least 3).

    With ``n_identities=1`` these are the conditions A, C and B of Gu & Xu (2021; see
    :mod:`flexpydcm._identifiability`): of the rows in which two columns differ, the unit vectors
    of both attributes are the two that condition B leaves out, so one more has to differ. With
    ``n_identities=2`` they are the set of Chen et al. (2018), two identity matrices and three
    items per attribute; the third minimum then always holds.
    """
    n_attributes = candidates.shape[1]
    single = candidates * (candidates.sum(axis=1, keepdims=True) == 1)
    pairs = [candidates[:, k] != candidates[:, m] for k, m in combinations(range(n_attributes), 2)]
    features = np.column_stack([candidates, single, *pairs]).astype(int)
    minimum = np.full(features.shape[1], 3)
    minimum[n_attributes : 2 * n_attributes] = n_identities
    return features, minimum


def is_permitted(rows: Array, data: QData) -> Array:
    """Whether the Q-matrix with these ``rows`` (J,) is in the permitted set."""
    permitted: Array = (data.features[rows].sum(axis=0) >= data.minimum).all()
    return permitted


def _response_logs(guessing: Array, slip: Array, data: QData) -> tuple[Array, Array]:
    """Log-probability of the responses (N, J) for the ideal responses 0 and 1."""
    without = data.correct * jnp.log(guessing) + data.incorrect * jnp.log1p(-guessing)
    with_ = data.correct * jnp.log1p(-slip) + data.incorrect * jnp.log(slip)
    return without, with_


def _log_joint(
    rows: Array, guessing: Array, slip: Array, log_class_probs: Array, data: QData
) -> Array:
    ideal = data.ideal[rows]
    without, with_ = _response_logs(guessing, slip, data)
    joint: Array = log_class_probs + without @ (1 - ideal) + with_ @ ideal
    return joint


def draw_parameters(key: Array, state: QState, data: QData) -> QState:
    r"""Draw :math:`g`, :math:`s` and :math:`\pi` given the Q-matrix and the classes.

    The conditionals are those of the DINA model with a known Q-matrix (Culpepper, 2015): with
    :math:`\eta_{ij}` the ideal responses, :math:`g_j` and then :math:`s_j` have Beta
    distributions truncated to :math:`g_j < 1 - s_j`, and :math:`\pi` a Dirichlet distribution.
    """
    guessing_key, slip_key, class_key = random.split(key, 3)
    n_classes = data.ideal.shape[1]
    ideal = data.ideal[state.rows][:, state.classes].T  # (N, J)
    correct = jnp.stack([((1 - ideal) * data.correct).sum(0), (ideal * data.correct).sum(0)])
    incorrect = jnp.stack([((1 - ideal) * data.incorrect).sum(0), (ideal * data.incorrect).sum(0)])
    (a_g, b_g), (a_s, b_s) = data.guessing_prior, data.slip_prior
    guessing = truncated_beta(guessing_key, a_g + correct[0], b_g + incorrect[0], 1 - state.slip)
    slip = truncated_beta(slip_key, a_s + incorrect[1], b_s + correct[1], 1 - guessing)
    counts = jnp.zeros(n_classes).at[state.classes].add(1.0)
    log_class_probs = draw_dirichlet(
        class_key, data.concentration + counts, jnp.ones(n_classes, dtype=bool)
    )
    joint = _log_joint(state.rows, guessing, slip, log_class_probs, data)
    return QState(state.rows, guessing, slip, log_class_probs, joint, state.classes)


def draw_rows(key: Array, state: QState, data: QData, items: Array | None = None) -> QState:
    r"""Draw the rows of the Q-matrix one after the other, with the classes summed out.

    With :math:`w_{ic} \propto \pi_c \prod_{m \ne j} P(y_{im} \mid c)` the class probabilities of
    person :math:`i` given the other items,

    .. math::

        P(q_j = r \mid Q_{-j}, g, s, \pi, y) \propto \mathbf 1\{Q \in \mathcal Q\}
            \prod_i \Bigl[M_{ir}\, (1 - s_j)^{y_{ij}} s_j^{1 - y_{ij}}
            + (1 - M_{ir})\, g_j^{y_{ij}} (1 - g_j)^{1 - y_{ij}}\Bigr], \qquad
        M_{ir} = \sum_c w_{ic}\, \eta_{rc}.

    The classes have to be drawn again before they are used. ``items`` is the order of the items,
    by default as in the data.
    """
    n_items = data.correct.shape[1]
    without, with_ = _response_logs(state.guessing, state.slip, data)
    order = jnp.arange(n_items) if items is None else items

    def update(carry: Carry, x: tuple[Array, Array]) -> tuple[Carry, None]:
        rows, totals, joint = carry
        j, key = x
        ideal = data.ideal[rows[j]]
        others = joint - jnp.outer(without[:, j], 1 - ideal) - jnp.outer(with_[:, j], ideal)
        weight = jax.nn.softmax(others, axis=1)
        mastery = jnp.clip(weight @ data.ideal.T, 0.0, 1.0)
        p_with, p_without = jnp.exp(with_[:, j, None]), jnp.exp(without[:, j, None])
        loglik = jnp.log(mastery * p_with + (1 - mastery) * p_without).sum(axis=0)
        rest = totals - data.features[rows[j]]
        permitted = (rest + data.features >= data.minimum).all(axis=1)
        new = random.categorical(key, jnp.where(permitted, loglik, -jnp.inf))
        ideal = data.ideal[new]
        joint = others + jnp.outer(without[:, j], 1 - ideal) + jnp.outer(with_[:, j], ideal)
        return (rows.at[j].set(new), rest + data.features[new], joint), None

    start = (state.rows, data.features[state.rows].sum(axis=0), state.log_joint)
    (rows, _, joint), _ = lax.scan(update, start, (order, random.split(key, n_items)))
    return state._replace(rows=rows, log_joint=joint)


def exchange_rows(key: Array, state: QState, data: QData) -> QState:
    r"""Propose to exchange the rows of two random items, as many times as there are items.

    The totals of :func:`row_features` do not change, so the proposal stays in the permitted set.
    It is symmetric, and accepted with probability :math:`\min\{1, P(y \mid Q', g, s, \pi) / P(y
    \mid Q, g, s, \pi)\}`, with the classes summed out. Without this step :func:`draw_rows` cannot
    leave the starting value in the smallest problems, where no row can change alone.
    """
    n_items = data.correct.shape[1]
    without, with_ = _response_logs(state.guessing, state.slip, data)
    gain = with_ - without

    def propose(carry: Carry, key: Array) -> tuple[Carry, None]:
        rows, joint, loglik = carry
        pair_key, accept_key = random.split(key)
        i, j = random.choice(pair_key, n_items, (2,), replace=False)
        change = data.ideal[rows[j]] - data.ideal[rows[i]]
        proposed = joint + jnp.outer(gain[:, i] - gain[:, j], change)
        new = logsumexp(proposed, axis=1).sum()
        accept = jnp.log(random.uniform(accept_key, dtype=joint.dtype)) < new - loglik
        swapped = rows.at[i].set(rows[j]).at[j].set(rows[i])
        return (
            jnp.where(accept, swapped, rows),
            jnp.where(accept, proposed, joint),
            jnp.where(accept, new, loglik),
        ), None

    start = (state.rows, state.log_joint, logsumexp(state.log_joint, axis=1).sum())
    (rows, joint, _), _ = lax.scan(propose, start, random.split(key, n_items))
    return state._replace(rows=rows, log_joint=joint)


def draw_state_classes(key: Array, state: QState) -> QState:
    """Draw the persons' classes given everything else."""
    classes, _, _ = draw_classes(key, jnp.zeros(()), state.log_joint)
    return state._replace(classes=classes)


def sweep(key: Array, state: QState, data: QData) -> QState:
    """Draw the parameters, the rows of the Q-matrix, and the classes."""
    parameter_key, row_key, exchange_key, class_key = random.split(key, 4)
    state = draw_parameters(parameter_key, state, data)
    state = draw_rows(row_key, state, data)
    state = exchange_rows(exchange_key, state, data)
    return draw_state_classes(class_key, state)


Sweep = Callable[[Array, QState, QData], QState]


Parameters = tuple[Array, Array, Array]


def start_state(key: Array, rows: Array, data: QData, start: Parameters | None) -> QState:
    """Guessing and slip uniform on (0, 0.5), class proportions from Dir(1), classes given them.

    ``start`` gives the guessing, slip and log class proportions instead.
    """
    parameter_key, prob_key, class_key = random.split(key, 3)
    guessing, slip = random.uniform(
        parameter_key, (2, data.correct.shape[1]), minval=0.001, maxval=0.499
    )
    ones = jnp.ones(data.ideal.shape[1])
    log_class_probs = draw_dirichlet(prob_key, ones, ones > 0)
    if start is not None:
        guessing, slip, log_class_probs = start
    joint = _log_joint(rows, guessing, slip, log_class_probs, data)
    classes = jnp.zeros(len(joint), dtype=int)
    return draw_state_classes(
        class_key, QState(rows, guessing, slip, log_class_probs, joint, classes)
    )


@partial(jax.jit, static_argnames=("n_warmup", "n_draws", "thin", "sweep"))
def run_chains(
    key: Array,
    data: QData,
    start_rows: Array,
    start: Parameters | None = None,
    *,
    n_warmup: int,
    n_draws: int,
    thin: int,
    sweep: Sweep = sweep,
) -> QDraws:
    """Run a chain from every row of ``start_rows`` (M, J), whose Q-matrices must be permitted.

    ``n_warmup`` sweeps are discarded and ``n_draws * thin`` follow. ``start`` holds the guessing,
    slip and log class proportions at which all chains start, by default random ones. ``sweep`` can
    be replaced to compare samplers.
    """

    def sweeps(state: QState, key: Array, n: int) -> QState:
        final: QState = lax.fori_loop(
            0, n, lambda i, s: sweep(random.fold_in(key, i), s, data), state
        )
        return final

    def kept_draw(state: QState, key: Array) -> tuple[QState, QDraws]:
        state = sweeps(state, key, thin)
        loglik = logsumexp(state.log_joint, axis=1).sum()
        return state, QDraws(state.rows, state.guessing, state.slip, state.log_class_probs, loglik)

    def chain(key: Array, rows: Array) -> QDraws:
        start_key, warmup_key, draw_key = random.split(key, 3)
        state = sweeps(start_state(start_key, rows, data, start), warmup_key, n_warmup)
        _, draws = lax.scan(kept_draw, state, random.split(draw_key, n_draws))
        return draws

    drawn: QDraws = jax.vmap(chain)(random.split(key, len(start_rows)), start_rows)
    return drawn


@jax.jit
def mastery(draws: QDraws, orders: Array, patterns: Array, data: QData) -> Array:
    """P(attribute mastered) of every person (N, K), averaged over ``draws`` (S, ...).

    ``orders`` (S, K) are the columns of every draw in the common order of the attributes.
    """

    def add(total: Array, x: tuple[QDraws, Array]) -> tuple[Array, None]:
        draw, order = x
        joint = _log_joint(draw.rows, draw.guessing, draw.slip, draw.log_class_probs, data)
        return total + jax.nn.softmax(joint, axis=1) @ patterns[:, order], None

    zeros = jnp.zeros((data.correct.shape[0], patterns.shape[1]))
    total, _ = lax.scan(add, zeros, (draws, orders))
    mean: Array = total / len(orders)
    return mean
