r"""Gibbs sampling kernels: pure functions on pytrees, traced by ``jax.jit``.

One sweep of :func:`run_chains` is assembled from two exchangeable blocks:

- an :class:`ItemBlock` draws the item parameters given the class memberships and turns them
  into the log success probabilities of every item in every class;
- a :class:`LatentBlock` draws the parameters of the structural model given the class
  memberships, and the class memberships given everything else.

A new item model (conjugate updates of every latent group, a logit link with Pólya-Gamma
augmentation, the steps of a multiple-choice item) is a new :class:`ItemBlock`; auxiliary
variables are drawn and discarded inside its ``draw``. A new structural model (higher-order,
hidden Markov) is a new :class:`LatentBlock`. Blocks hold module-level functions, so they are
hashable static arguments of ``jit``; numbers (priors) travel in :class:`Data`.

The conditionals follow from conjugacy. They were checked against the C++ source of Culpepper's R
package ``dina`` (``dina-estimation-routine.cpp``) and the priors restated by Wang, Shi, Zhang &
Xu (2021, "Sequential Gibbs sampling algorithm for cognitive diagnosis models with many
attributes", arXiv:2006.13790), not against the text of Culpepper (2015). Those of the G-DINA
model are Eqs. 20-21 and Section 3.2 of Yamaguchi & Templin (2022), checked against the paper;
those of the items on the logit scale are Appendix B of Balamuta & Culpepper (2022), with a fixed
Q-matrix and without their spike-and-slab prior.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax, random
from jax.scipy.special import betainc, betaln, logit, logsumexp, ndtr, ndtri

from flexpydcm._polya_gamma import polya_gamma

__all__ = [
    "DINA_ITEMS",
    "GROUP_ITEMS",
    "LOGIT_ITEMS",
    "MARKOV_CLASSES",
    "OPTION_ITEMS",
    "SATURATED_CLASSES",
    "Data",
    "Draws",
    "GroupPrior",
    "ItemBlock",
    "LatentBlock",
    "LogitPrior",
    "Relabelling",
    "TwoGroupPrior",
    "draw_classes",
    "draw_dirichlet",
    "draw_paths",
    "group_counts",
    "relabel_classes",
    "run_chains",
    "truncated_beta",
    "truncated_normal",
]

_MAX_INVERSION_STEPS = 100
"""Limit on the safeguarded Newton steps of the inversion."""

_INVERSION_TOL = 1e-10
"""Relative change of the solution at which the inversion stops."""

_MIN_MASS = 1e-290
"""Mass below the truncation point under which the distribution function is not inverted."""

_ORDERED_SWEEPS = 20
"""Sweeps over the coefficients of the monotone items per draw of the Pólya-Gamma variates."""

_TINY = 1e-300
_BELOW_ONE = 1.0 - 2.0**-53


class Data(NamedTuple):
    """Data, design and priors of one problem.

    ``correct`` is :math:`w_{ij}x_{ij}` and ``incorrect`` :math:`w_{ij}(1-x_{ij})`, each (N, J),
    where :math:`w_{ij}=0` for a missing response. ``H`` (J, L, G) maps the classes to the groups
    of every item that share a success probability, ``class_mask`` (L,) marks the classes
    permitted by the attribute hierarchy, ``item_prior`` is the prior the item block reads and
    ``class_concentration`` the symmetric Dirichlet concentration of the class proportions.
    ``relabelling`` holds the permutations of the classes that :func:`relabel_classes` draws from,
    ``None`` to leave the labels alone.

    For a longitudinal model the rows are the persons at every time point, person by person
    (N T rows), and ``transition_concentration`` (T - 1,) is the symmetric Dirichlet concentration
    of the rows of every transition matrix.
    """

    correct: Array
    incorrect: Array
    H: Array
    class_mask: Array
    item_prior: Any
    class_concentration: Array
    relabelling: Relabelling | None = None
    transition_concentration: Array | None = None


class Relabelling(NamedTuple):
    r"""Permutations of the classes, all of which map permitted classes to permitted ones.

    ``group`` (S, L) must be closed under composition and inversion; row :math:`\sigma` renames
    class :math:`c` to :math:`\sigma(c)`. ``swaps`` (T, 2) are pairs of classes to exchange,
    empty when ``group`` already holds every permutation.
    """

    group: Array
    swaps: Array


class ItemBlock(NamedTuple):
    r"""Updates of the item parameters.

    Attributes
    ----------
    start : callable
        ``start(key, data)`` returns dispersed starting values, a dict of arrays. Its keys name
        the stored draws.
    draw : callable
        ``draw(key, params, classes, data)`` returns new parameters: a transition that leaves
        their conditional distribution given the class memberships (N,) invariant.
    log_probs : callable
        ``log_probs(params, data)`` returns :math:`\log P_{jc}` and :math:`\log(1-P_{jc})`,
        each (J, L).
    log_marginal : callable, optional
        ``log_marginal(correct, incorrect, data)`` takes the numbers of correct and incorrect
        responses in every class, each (J, L), and returns the log probability of the responses
        given the class memberships, the item parameters integrated out, up to a constant. With
        it the labels of the classes can be redrawn; ``draw`` must then not depend on the
        previous parameters.
    """

    start: Callable[[Array, Data], dict[str, Array]]
    draw: Callable[[Array, dict[str, Array], Array, Data], dict[str, Array]]
    log_probs: Callable[[dict[str, Array], Data], tuple[Array, Array]]
    log_marginal: Callable[[Array, Array, Data], Array] | None = None


class LatentBlock(NamedTuple):
    """Updates of the structural parameters and of the class memberships.

    Attributes
    ----------
    start : callable
        ``start(key, data)`` returns dispersed starting values, a dict of arrays.
    draw : callable
        ``draw(key, params, classes, data)`` returns new structural parameters.
    draw_classes : callable
        ``draw_classes(key, params, log_likelihoods)`` takes the log-likelihoods of the persons'
        responses in every class (N, L) and returns the class memberships, their conditional
        probabilities (N, L) and the marginal log-likelihood of the data.
    """

    start: Callable[[Array, Data], dict[str, Array]]
    draw: Callable[[Array, dict[str, Array], Array, Data], dict[str, Array]]
    draw_classes: Callable[[Array, dict[str, Array], Array], tuple[Array, Array, Array]]


class Draws(NamedTuple):
    """Kept draws of every chain (leading axes: chains, draws).

    ``posterior`` (chains, N, L) is the mean over the kept draws of the conditional class
    probabilities of the persons; ``classes`` (chains, draws, N) is ``None`` unless stored.
    """

    items: dict[str, Array]
    latent: dict[str, Array]
    loglik: Array
    posterior: Array
    classes: Array | None


class TwoGroupPrior(NamedTuple):
    """Beta shapes of the guessing and slip probabilities, each a scalar or (J,)."""

    guessing_a: Array
    guessing_b: Array
    slip_a: Array
    slip_b: Array


class GroupPrior(NamedTuple):
    r"""Prior of the success probability of every group of every item.

    ``a`` and ``b`` (J, G) are the Beta shapes before truncation. ``below`` (J, G, G) is true at
    (j, h, g) when the constraint :math:`\theta_{jh} \le \theta_{jg}` holds, for every ordered
    pair and not only for neighbours, so that a group no class belongs to can be left out.
    ``share`` (J, G) is the fraction of the required attributes mastered in the group (for
    starting values).
    """

    a: Array
    b: Array
    below: Array
    share: Array


class LogitPrior(NamedTuple):
    r"""Design and normal priors of items with a linear predictor on the logit scale.

    ``mean`` and ``precision`` (J, P) are those of the independent normal priors (padded
    coefficients have a proper prior and a zero column in the design). ``design`` (J, L, P) holds
    the rows :math:`a_{jc}` of every class. ``monotone`` (J,) marks the monotone items, and
    ``increases`` (J, C, P) holds, for every ordered pair of groups :math:`h \prec g` of such an
    item, the difference :math:`a_{jg} - a_{jh}` (rows of zeros pad; C is 0 without monotone
    items): the constraint is :math:`(a_{jg} - a_{jh})^\top\beta_j \ge 0`. The entries are 0 or 1,
    so given the other coefficients each pair bounds a coefficient from below,

    .. math::

        \beta_{jp} \ge L_{jp} = \max_{h \prec g,\, a_{jgp} > a_{jhp}}
        -\sum_{q \ne p} (a_{jgq} - a_{jhq})\,\beta_{jq},

    and the intercept is free. ``rise`` (J, P) are the coefficients of the fraction of the
    required attributes that a class masters (for starting values).
    """

    mean: Array
    precision: Array
    design: Array
    monotone: Array
    increases: Array
    rise: Array


def truncated_normal(key: Array, mean: Array, sd: Array, lower: Array) -> Array:
    r"""Draw from :math:`\mathrm{N}(\mu,\sigma^2)` truncated to :math:`(l,\infty)`, elementwise.

    Inversion in the upper tail, :math:`x = \mu - \sigma\,\Phi^{-1}(v\,\Phi(-z))` with
    :math:`z = (l - \mu) / \sigma`, which keeps its relative accuracy for large :math:`z`; where
    :math:`\Phi(-z)` underflows (a transient state), :math:`z` plus an exponential variate with
    rate :math:`z`.
    """
    uniform_key, tail_key = random.split(key)
    z = (lower - mean) / sd
    mass = ndtr(-z)
    uniform = random.uniform(uniform_key, z.shape, dtype=z.dtype, minval=_TINY)
    tail = z + random.exponential(tail_key, z.shape, dtype=z.dtype) / jnp.maximum(z, 1.0)
    standard = jnp.where(mass > _MIN_MASS, -ndtri(uniform * mass), tail)
    return jnp.maximum(mean + sd * standard, lower)


def truncated_beta(
    key: Array, a: Array, b: Array, upper: Array, lower: Array | float = 0.0
) -> Array:
    r"""Draw from :math:`\mathrm{Beta}(a,b)` truncated to :math:`(l,u)`, elementwise.

    Inversion of the distribution function :math:`F` (the regularized incomplete beta function),
    as in the sampler of Culpepper (2015):

    .. math::

        x = F^{-1}\bigl(F(l) + v\,(F(u) - F(l))\bigr), \qquad v \sim \mathrm{U}(0,1).

    See :func:`_beta_quantile` for :math:`F^{-1}`. An interval above the mean is reflected
    (:math:`1-x \sim \mathrm{Beta}(b,a)` on :math:`(1-u,1-l)`), so that :math:`F` is always
    evaluated in the lower tail, where it keeps its relative accuracy. :math:`F(u)` then
    underflows only where the truncation removes all but about :math:`10^{-290}` of the mass (a
    transient state far from the posterior); there the density near :math:`u` is replaced by the
    exponential with its log-derivative at :math:`u`.
    """
    a, b, upper, lower = jnp.broadcast_arrays(a, b, jnp.minimum(upper, _BELOW_ONE), lower)
    reflect = lower * (a + b) > a
    a, b = jnp.where(reflect, b, a), jnp.where(reflect, a, b)
    low, high = jnp.where(reflect, 1 - upper, lower), jnp.where(reflect, 1 - lower, upper)
    uniform_key, tail_key = random.split(key)
    below, mass = betainc(a, b, low), betainc(a, b, high)
    uniform = random.uniform(uniform_key, high.shape, dtype=high.dtype, minval=_TINY)
    solution, _ = _beta_quantile(below + uniform * (mass - below), a, b, high, low)
    slope = jnp.maximum((a - 1) / high - (b - 1) / (1 - high), 1.0)
    tail_uniform = random.uniform(tail_key, high.shape, dtype=high.dtype)
    tail = high + jnp.log1p(tail_uniform * jnp.expm1(-slope * (high - low))) / slope
    x = jnp.clip(jnp.where(mass > _MIN_MASS, solution, tail), low, high)
    return jnp.clip(jnp.where(reflect, 1 - x, x), jnp.maximum(lower, _TINY), upper)


def _beta_quantile(
    target: Array, a: Array, b: Array, upper: Array, lower: Array | float = 0.0
) -> tuple[Array, Array]:
    r"""Solve :math:`F(x) = t` on :math:`(l,u)` for the Beta distribution function; and the steps.

    Newton steps for :math:`\log F` as a function of :math:`\log x`, which is concave and close
    to linear in the lower tail, from the normal approximation, within a bracket that is
    bisected when a step leaves it. An element is settled when a step changes :math:`x` by less
    than ``_INVERSION_TOL`` relative to :math:`x`, or :math:`F(x)` equals :math:`t` up to
    rounding.
    """
    log_target = jnp.log(jnp.maximum(target, _TINY))
    log_norm = betaln(a, b)
    mean = a / (a + b)
    width = upper - lower
    start = mean + jnp.sqrt(mean * (1 - mean) / (a + b + 1)) * ndtri(jnp.maximum(target, _TINY))

    def refine(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        step, low, high, x, _ = state
        cdf = jnp.maximum(betainc(a, b, x), _TINY)
        log_cdf = jnp.log(cdf)
        low, high = jnp.where(cdf < target, x, low), jnp.where(cdf < target, high, x)
        slope = jnp.exp(a * jnp.log(x) + (b - 1) * jnp.log1p(-x) - log_norm - log_cdf)
        newton = x * jnp.exp((log_target - log_cdf) / jnp.maximum(slope, _TINY))
        new = jnp.where((newton > low) & (newton < high), newton, 0.5 * (low + high))
        settled = (jnp.abs(new - x) <= _INVERSION_TOL * x) | (
            jnp.abs(log_cdf - log_target) <= 1e-13
        )
        return step + 1, low, high, jnp.where(settled, x, new), settled

    n_steps, _, _, x, _ = lax.while_loop(
        lambda state: (state[0] < _MAX_INVERSION_STEPS) & ~state[4].all(),
        refine,
        (
            jnp.asarray(0),
            jnp.broadcast_to(lower, upper.shape),
            upper,
            jnp.clip(start, lower + 0.05 * width, lower + 0.99 * width),
            target <= _TINY,
        ),
    )
    return x, n_steps


def draw_dirichlet(key: Array, concentration: Array, mask: Array) -> Array:
    r"""Log of a Dirichlet draw over the entries of ``mask``; :math:`-\infty` elsewhere.

    Normalized gamma variates on the log scale, so that small concentrations do not underflow.
    """
    log_gamma = random.loggamma(key, jnp.where(mask, concentration, 1.0))
    log_gamma = jnp.where(mask, log_gamma, -jnp.inf)
    return log_gamma - logsumexp(log_gamma)


def draw_classes(
    key: Array, log_class_probs: Array, log_likelihoods: Array
) -> tuple[Array, Array, Array]:
    r"""Draw every person's class from its full conditional.

    .. math::

        P(z_i = c \mid \cdot) = \frac{\pi_c \prod_j P_{jc}^{x_{ij}} (1-P_{jc})^{1-x_{ij}}}
        {\sum_{c'} \pi_{c'} \prod_j P_{jc'}^{x_{ij}} (1-P_{jc'})^{1-x_{ij}}},

    by inversion of the cumulative probabilities with one uniform variate per person.

    Returns
    -------
    classes : Array of int, shape (N,)
    posterior : Array, shape (N, L)
        The probabilities above.
    loglik : Array, scalar
        Marginal log-likelihood: the sum of the logs of the denominators.
    """
    joint = log_class_probs + log_likelihoods
    normaliser = logsumexp(joint, axis=1, keepdims=True)
    posterior = jnp.exp(joint - normaliser)
    return _draw_from_rows(key, posterior), posterior, normaliser.sum()


def _draw_from_rows(key: Array, probs: Array) -> Array:
    """Draw a column index from every row of ``probs`` (N, L) by inversion."""
    cumulative = jnp.cumsum(probs, axis=1)
    uniform = random.uniform(key, (probs.shape[0], 1), dtype=probs.dtype)
    # "<=" skips classes of probability 0; scaling by the total guards against rounding.
    return (cumulative <= uniform * cumulative[:, -1:]).sum(axis=1)


def draw_paths(
    key: Array, log_initial: Array, log_transition: Array, emission: Array
) -> tuple[Array, Array, Array]:
    r"""Draw every person's path of classes from its joint full conditional.

    Forward filtering, backward sampling (Carter & Kohn, 1994, "On Gibbs sampling for state space
    models", Biometrika, 81, 541-553; Frühwirth-Schnatter, 1994). With the log-likelihood
    :math:`e_{itc}` of the responses at time :math:`t` in class :math:`c`,

    .. math::

        a_{i1c} = \pi_c e^{e_{i1c}}, \qquad
        a_{i,t+1,c'} = e^{e_{i,t+1,c'}} \sum_c a_{itc}\tau^{(t)}_{cc'},

    :math:`z_{iT}` is drawn from :math:`\propto a_{iTc}` and then for :math:`t = T-1, \dots, 1`

    .. math::

        P(z_{it} = c \mid z_{i,t+1} = c', \cdot) =
        \frac{a_{itc}\tau^{(t)}_{cc'}}{\sum_d a_{itd}\tau^{(t)}_{dc'}}.

    The same matrices give the probabilities of the classes at every time point, not given the
    drawn path: :math:`\gamma_{itc} = \sum_{c'} P(z_{it} = c \mid z_{i,t+1} = c', \cdot)\,
    \gamma_{i,t+1,c'}`.

    Parameters
    ----------
    log_initial : Array, shape (L,)
    log_transition : Array, shape (T - 1, L, L)
    emission : Array, shape (N, T, L)

    Returns
    -------
    classes : Array of int, shape (N, T)
    posterior : Array, shape (N, T, L)
        :math:`\gamma`.
    loglik : Array, scalar
        Marginal log-likelihood :math:`\sum_i \log \sum_c a_{iTc}`.
    """
    n_persons, n_times, _ = emission.shape
    keys = random.split(key, n_times)
    forward = [log_initial + emission[:, 0]]
    for t in range(1, n_times):
        reached = logsumexp(forward[-1][:, :, None] + log_transition[t - 1], axis=1)
        forward.append(reached + emission[:, t])
    classes, last, loglik = draw_classes(keys[-1], jnp.zeros(()), forward[-1])
    paths, posterior = [classes], [last]
    for t in range(n_times - 2, -1, -1):
        given_next = jax.nn.softmax(forward[t][:, :, None] + log_transition[t], axis=1)
        paths.insert(0, _draw_from_rows(keys[t], given_next[jnp.arange(n_persons), :, paths[0]]))
        posterior.insert(0, jnp.einsum("ncd,nd->nc", given_next, posterior[0]))
    return jnp.stack(paths, axis=1), jnp.stack(posterior, axis=1), loglik


def group_counts(classes: Array, data: Data) -> tuple[Array, Array]:
    r"""Numbers of correct and incorrect responses in every group of every item, each (J, G).

    .. math::

        R_{jg} = \sum_i w_{ij} x_{ij} \mathbf{1}\{z_i \in g\}, \qquad
        U_{jg} = \sum_i w_{ij} (1-x_{ij}) \mathbf{1}\{z_i \in g\}
    """
    correct, incorrect = _class_counts(classes, data)
    return (
        jnp.einsum("jl,jlg->jg", correct, data.H),
        jnp.einsum("jl,jlg->jg", incorrect, data.H),
    )


def _class_counts(classes: Array, data: Data) -> tuple[Array, Array]:
    """Numbers of correct and incorrect responses to every item in every class, each (J, L)."""
    members = jax.nn.one_hot(classes, data.H.shape[1], dtype=data.correct.dtype)
    return data.correct.T @ members, data.incorrect.T @ members


def relabel_classes(
    key: Array, classes: Array, data: Data, log_marginal: Callable[[Array, Array, Data], Array]
) -> Array:
    r"""Redraw the labels of the classes, the memberships otherwise unchanged.

    Every person of class :math:`c` moves to class :math:`\sigma(c)`. With the item parameters
    and class proportions integrated out, the memberships have the posterior

    .. math::

        p(z \mid x) \propto p(x \mid z)\, p(z), \qquad
        p(x \mid z) \propto \prod_{j,g} B(a_{jg} + R_{jg},\, b_{jg} + U_{jg}),

    and :math:`p(z)` does not change with the labels, as the Dirichlet prior is symmetric. So

    1. :math:`\sigma` is drawn from the group :math:`G` of permutations with probability
       proportional to :math:`p(x \mid \sigma z)`. The memberships :math:`\{\sigma z\}` that can
       be reached are the same from each of them, so this is a Gibbs step on an orbit of
       :math:`G` (Liu & Sabatti, 2000, "Generalised Gibbs sampler and multigrid Monte Carlo for
       Bayesian computation", Biometrika, 87, 353-369);
    2. every pair in ``swaps``, in random order, is exchanged with probability
       :math:`\min\{1, p(x \mid \sigma z)/p(x \mid z)\}` (Metropolis).

    Both leave :math:`p(z \mid x)` invariant. The parameters must be drawn next from their full
    conditionals given the new memberships, which makes the pair a draw that leaves the joint
    posterior invariant.
    """
    assert data.relabelling is not None
    group, swaps = data.relabelling
    correct, incorrect = _class_counts(classes, data)
    n_classes = correct.shape[1]

    def log_prob(permutation: Array) -> Array:
        inverse = jnp.argsort(permutation)
        return log_marginal(correct[:, inverse], incorrect[:, inverse], data)

    orbit_key, order_key, accept_key = random.split(key, 3)
    permutation = group[random.categorical(orbit_key, jax.vmap(log_prob)(group))]
    if swaps.shape[0]:
        uniform = random.uniform(accept_key, swaps.shape[:1], dtype=correct.dtype, minval=_TINY)

        def exchange(state: tuple[Array, Array], step: tuple[Array, Array]) -> tuple[Any, None]:
            (current, log_current), (pair, u) = state, step
            swap = jnp.arange(n_classes).at[pair].set(pair[::-1])
            proposed = swap[current]
            log_proposed = log_prob(proposed)
            accept = jnp.log(u) < log_proposed - log_current
            return (
                jnp.where(accept, proposed, current),
                jnp.where(accept, log_proposed, log_current),
            ), None

        order = random.permutation(order_key, swaps)
        (permutation, _), _ = lax.scan(
            exchange, (permutation, log_prob(permutation)), (order, uniform)
        )
    return permutation[classes]


def _dina_start(key: Array, data: Data) -> dict[str, Array]:
    """Guessing and slip uniform on (0, 0.5), which satisfies the constraint."""
    values = random.uniform(key, (2, data.H.shape[0]), minval=0.001, maxval=0.499)
    return {"guessing": values[0], "slip": values[1]}


def _dina_draw(
    key: Array, params: dict[str, Array], classes: Array, data: Data
) -> dict[str, Array]:
    r"""Draw the guessing and then the slip probabilities of all items.

    With :math:`\eta_{ij}` the ideal response, and the prior
    :math:`p(g_j,s_j)\propto g_j^{a_g-1}(1-g_j)^{b_g-1}s_j^{a_s-1}(1-s_j)^{b_s-1}
    \mathbf{1}\{0\le g_j<1-s_j\le1\}` (Culpepper, 2015), the full conditionals are

    .. math::

        g_j \mid s_j, \cdot &\sim \mathrm{Beta}\Bigl(a_g + \sum_i (1-\eta_{ij}) x_{ij},\;
        b_g + \sum_i (1-\eta_{ij})(1-x_{ij})\Bigr)\,\mathbf{1}\{g_j < 1-s_j\}, \\
        s_j \mid g_j, \cdot &\sim \mathrm{Beta}\Bigl(a_s + \sum_i \eta_{ij} (1-x_{ij}),\;
        b_s + \sum_i \eta_{ij} x_{ij}\Bigr)\,\mathbf{1}\{s_j < 1-g_j\},

    the sums running over the observed responses, drawn in this order.
    """
    guessing_key, slip_key = random.split(key)
    correct, incorrect = group_counts(classes, data)
    prior = data.item_prior
    guessing = truncated_beta(
        guessing_key,
        prior.guessing_a + correct[:, 0],
        prior.guessing_b + incorrect[:, 0],
        1 - params["slip"],
    )
    slip = truncated_beta(
        slip_key, prior.slip_a + incorrect[:, 1], prior.slip_b + correct[:, 1], 1 - guessing
    )
    return {"guessing": guessing, "slip": slip}


def _dina_log_probs(params: dict[str, Array], data: Data) -> tuple[Array, Array]:
    guessing, slip = params["guessing"], params["slip"]
    log_p = jnp.stack([jnp.log(guessing), jnp.log1p(-slip)], axis=1)
    log_1mp = jnp.stack([jnp.log1p(-guessing), jnp.log(slip)], axis=1)
    return jnp.einsum("jlg,jg->jl", data.H, log_p), jnp.einsum("jlg,jg->jl", data.H, log_1mp)


DINA_ITEMS = ItemBlock(start=_dina_start, draw=_dina_draw, log_probs=_dina_log_probs)
"""DINA and DINO items: two groups per item (ideal response 0 and 1)."""


def _group_start(key: Array, data: Data) -> dict[str, Array]:
    """Success probabilities rising with the number of mastered attributes, from random ends."""
    share = data.item_prior.share
    ends = random.uniform(key, (2, share.shape[0], 1), minval=0.001, maxval=0.499)
    low, high = ends[0], 1 - ends[1]
    return {"success_probs": low + (high - low) * share}


def _group_draw(
    key: Array, params: dict[str, Array], classes: Array, data: Data
) -> dict[str, Array]:
    r"""Draw the success probability :math:`\theta_{jg}` of every group of every item.

    With the prior :math:`\theta_{jg} \sim \mathrm{Beta}(a_{jg}, b_{jg})`, restricted for a
    monotone item to :math:`\theta_{jh} \le \theta_{jg}` whenever the attributes mastered in
    :math:`h` are a subset of those mastered in :math:`g` (:math:`h \prec g`; Yamaguchi &
    Templin, 2022, Eq. 22), the full conditionals are (Eq. 20 and Section 3.2)

    .. math::

        \theta_{jg} \mid \cdot \sim \mathrm{Beta}(a_{jg} + R_{jg},\; b_{jg} + U_{jg})\,
        \mathbf{1}\Bigl\{\max_{h \prec g} \theta_{jh} \le \theta_{jg}
        \le \min_{h \succ g} \theta_{jh}\Bigr\},

    with the counts of :func:`group_counts`. As in the paper's Steps 2.2-2.5 the groups are drawn
    in the order of the number of mastered attributes; groups with the same number do not bound
    each other and are drawn together.
    """
    prior = data.item_prior
    correct, incorrect = group_counts(classes, data)
    a, b = prior.a + correct, prior.b + incorrect
    success = params["success_probs"]
    n_mastered = np.array([g.bit_count() for g in range(success.shape[1])])
    n_levels = int(n_mastered.max()) + 1
    for level, level_key in enumerate(random.split(key, n_levels)):
        groups = np.flatnonzero(n_mastered == level)
        lower = jnp.where(prior.below[:, :, groups], success[:, :, None], 0.0).max(axis=1)
        above = prior.below[:, groups, :]
        upper = jnp.where(above, success[:, None, :], 1.0).min(axis=2)
        drawn = truncated_beta(level_key, a[:, groups], b[:, groups], upper, lower)
        success = success.at[:, groups].set(drawn)
    return {"success_probs": success}


def _group_log_probs(params: dict[str, Array], data: Data) -> tuple[Array, Array]:
    success = params["success_probs"]
    return (
        jnp.einsum("jlg,jg->jl", data.H, jnp.log(success)),
        jnp.einsum("jlg,jg->jl", data.H, jnp.log1p(-success)),
    )


def _group_log_marginal(correct: Array, incorrect: Array, data: Data) -> Array:
    r""":math:`\sum_{j,g} \log B(a_{jg} + R_{jg}, b_{jg} + U_{jg})`, without monotone items."""
    prior = data.item_prior
    return betaln(
        prior.a + jnp.einsum("jl,jlg->jg", correct, data.H),
        prior.b + jnp.einsum("jl,jlg->jg", incorrect, data.H),
    ).sum()


GROUP_ITEMS = ItemBlock(
    start=_group_start,
    draw=_group_draw,
    log_probs=_group_log_probs,
    log_marginal=_group_log_marginal,
)
"""Items with a free success probability in every group: G-DINA items (a group per reduced
attribute pattern) and, among them, DINA and DINO items (two groups). The labels of the classes
can only be redrawn when no item is monotone (``GroupPrior.below`` is false everywhere)."""


def _option_start(key: Array, data: Data) -> dict[str, Array]:
    """Step probabilities around ``share``, dispersed on the logit scale."""
    center = logit(data.item_prior.share)
    noise = 0.7 * random.normal(key, center.shape, dtype=center.dtype)
    return {"success_probs": jax.nn.sigmoid(center + noise)}


OPTION_ITEMS = GROUP_ITEMS._replace(start=_option_start)
r"""Multiple-choice items with free option probabilities in every group (MC-DINA).

The items of the kernel are the steps :math:`s_{jgh} = P(X_j \ge h \mid X_j \ge h-1)` of the options
:math:`h = 0, \dots, H_j-1`, answered by the persons who reach them. With

.. math::

    p_{jg} \sim \mathrm{Dir}(a_0, \dots, a_{H_j-1}) \iff
    s_{jgh} \sim \mathrm{Beta}\Bigl(\sum_{k \ge h} a_k,\; a_{h-1}\Bigr) \text{ independently}

(Connor & Mosimann, 1969), drawing every step from
:math:`\mathrm{Beta}(\sum_{k \ge h}(a_k + n_{jgk}),\; a_{h-1} + n_{jg,h-1})` is drawing
:math:`p_{jg}` from its full conditional :math:`\mathrm{Dir}(a + n_{jg})`, with
:math:`n_{jgk}` the number of persons of group :math:`g` who chose option :math:`k`.
``GroupPrior.share`` holds the centers of the starting values."""


def _logit_start(key: Array, data: Data) -> dict[str, Array]:
    """Logits rising with the number of mastered attributes, from random ends."""
    rise = data.item_prior.rise
    ends = random.uniform(key, (2, rise.shape[0], 1), minval=0.001, maxval=0.499)
    low, high = logit(ends[0]), -logit(ends[1])
    return {"item_params": (low * (jnp.arange(rise.shape[1]) == 0)) + (high - low) * rise}


def _logits(item_params: Array, data: Data) -> Array:
    """Linear predictors of every item in every class, (J, L)."""
    return jnp.einsum("jlp,jp->jl", data.item_prior.design, item_params)


def _logit_draw(
    key: Array, params: dict[str, Array], classes: Array, data: Data
) -> dict[str, Array]:
    r"""Draw the coefficients :math:`\beta_j` of all items by Pólya-Gamma augmentation.

    With :math:`\operatorname{logit} P(x_{ij} = 1 \mid z_i = c) = \psi_{jc} = a_{jc}^\top\beta_j`
    and :math:`\beta_{jp} \sim \mathrm{N}(\mu_p, \sigma_p^2)`,

    .. math::

        \omega_{ij} \mid \cdot &\sim \mathrm{PG}(1, \psi_{jz_i}), \\
        \beta_j \mid \omega, \cdot &\sim \mathrm{N}(V_j h_j, V_j), \qquad
        V_j^{-1} = \sum_i w_{ij}\,\omega_{ij}\,a_{jz_i}a_{jz_i}^\top + \Sigma^{-1}, \quad
        h_j = \sum_i w_{ij}\,(x_{ij} - \tfrac12)\,a_{jz_i} + \Sigma^{-1}\mu

    (Balamuta & Culpepper, 2022, Appendix B, Eqs. B5-B7, for :math:`\mu = 0`; they draw the sum
    of the :math:`\omega_{ij}` of a class, :math:`\mathrm{PG}(n_c, \psi_{jc})`, which here is a
    sum of draws). The :math:`\omega_{ij}` are discarded. For a monotone item the coefficients
    are drawn one at a time from their normal full conditionals truncated to
    :math:`\beta_{jp} > L_{jp}` (Eqs. B9-B10); see :class:`LogitPrior` for the bounds. The
    coefficients are strongly correlated, so ``_ORDERED_SWEEPS`` sweeps over them are made for
    every draw of the :math:`\omega_{ij}` (the paper makes one); each leaves the conditional
    distribution invariant.
    """
    prior = data.item_prior
    beta = params["item_params"]
    pg_key, normal_key, ordered_key = random.split(key, 3)
    omega = polya_gamma(pg_key, _logits(beta, data).T[classes])
    members = jax.nn.one_hot(classes, prior.design.shape[1], dtype=omega.dtype)
    weight = ((data.correct + data.incorrect) * omega).T @ members
    kappa = 0.5 * (data.correct - data.incorrect).T @ members
    precision = jnp.einsum("jl,jlp,jlq->jpq", weight, prior.design, prior.design)
    precision = precision + jax.vmap(jnp.diag)(prior.precision)
    shift = jnp.einsum("jl,jlp->jp", kappa, prior.design) + prior.precision * prior.mean

    noise = random.normal(normal_key, beta.shape, dtype=beta.dtype)

    def joint_draw(precision: Array, shift: Array, noise: Array) -> Array:
        factor = jnp.linalg.cholesky(precision)
        half = jax.scipy.linalg.solve_triangular(factor, shift, lower=True)
        return jax.scipy.linalg.solve_triangular(factor, half + noise, lower=True, trans="T")

    joint = jax.vmap(joint_draw)(precision, shift, noise)
    if prior.increases.shape[1] == 0:  # no monotone item
        return {"item_params": joint}

    n_params = beta.shape[1]

    def draw_one(step: Array, beta: Array) -> Array:
        p = step % n_params
        others = beta.at[:, p].set(0.0)
        variance = 1 / precision[:, p, p]
        mean = variance * (shift[:, p] - jnp.einsum("jq,jq->j", precision[:, p], others))
        slack = jnp.einsum("jcq,jq->jc", prior.increases, others)
        bounds = jnp.where(prior.increases[:, :, p] > 0, -slack, -jnp.inf)
        new = truncated_normal(
            random.fold_in(ordered_key, step), mean, jnp.sqrt(variance), bounds.max(axis=1)
        )
        return beta.at[:, p].set(new)

    ordered = lax.fori_loop(0, _ORDERED_SWEEPS * n_params, draw_one, beta)
    return {"item_params": jnp.where(prior.monotone[:, None], ordered, joint)}


def _logit_log_probs(params: dict[str, Array], data: Data) -> tuple[Array, Array]:
    logits = _logits(params["item_params"], data)
    return jax.nn.log_sigmoid(logits), jax.nn.log_sigmoid(-logits)


LOGIT_ITEMS = ItemBlock(start=_logit_start, draw=_logit_draw, log_probs=_logit_log_probs)
"""Items with a linear predictor on the logit scale: LLM items and G-DINA items with the logit
link (the log-linear CDM)."""


def _saturated_start(key: Array, data: Data) -> dict[str, Array]:
    """Class proportions uniform on the simplex of the permitted classes."""
    ones = jnp.ones(data.class_mask.shape)
    return {"log_class_probs": draw_dirichlet(key, ones, data.class_mask)}


def _saturated_draw(
    key: Array, params: dict[str, Array], classes: Array, data: Data
) -> dict[str, Array]:
    r"""Draw the class proportions.

    With the prior :math:`\pi \sim \mathrm{Dir}(\delta, \dots, \delta)`,
    :math:`\pi \mid z \sim \mathrm{Dir}(\delta + n_1, \dots, \delta + n_C)`,
    :math:`n_c = \sum_i \mathbf{1}\{z_i = c\}` (Culpepper, 2015).
    """
    counts = jnp.bincount(classes, length=data.class_mask.shape[0])
    return {
        "log_class_probs": draw_dirichlet(key, data.class_concentration + counts, data.class_mask)
    }


def _saturated_draw_classes(
    key: Array, params: dict[str, Array], log_likelihoods: Array
) -> tuple[Array, Array, Array]:
    return draw_classes(key, params["log_class_probs"], log_likelihoods)


SATURATED_CLASSES = LatentBlock(
    start=_saturated_start, draw=_saturated_draw, draw_classes=_saturated_draw_classes
)
"""Unrestricted class proportions with a Dirichlet prior."""


def _transition_concentration(data: Data) -> Array:
    assert data.transition_concentration is not None
    return data.transition_concentration


_draw_dirichlet_rows = jax.vmap(jax.vmap(draw_dirichlet))


def _markov_start(key: Array, data: Data) -> dict[str, Array]:
    """Draw the initial proportions and the transition rows uniformly on the simplex."""
    initial_key, transition_key = random.split(key)
    n_pairs, n_classes = _transition_concentration(data).shape[0], data.class_mask.shape[0]
    ones = jnp.ones((n_pairs, n_classes, n_classes))
    return {
        "log_initial_probs": draw_dirichlet(initial_key, ones[0, 0], data.class_mask),
        "log_transition_probs": _draw_dirichlet_rows(
            random.split(transition_key, ones.shape[:2]), ones, ones > 0
        ),
    }


def _markov_draw(
    key: Array, params: dict[str, Array], classes: Array, data: Data
) -> dict[str, Array]:
    r"""Draw the initial class proportions and the transition matrices.

    With the priors :math:`\pi \sim \mathrm{Dir}(\delta, \dots, \delta)` and
    :math:`\tau^{(t)}_{c\cdot} \sim \mathrm{Dir}(\epsilon, \dots, \epsilon)`, independently for
    every row,

    .. math::

        \pi \mid z &\sim \mathrm{Dir}(\delta + n_1, \dots, \delta + n_C), \qquad
        n_c = \sum_i \mathbf{1}\{z_{i1} = c\}, \\
        \tau^{(t)}_{c\cdot} \mid z &\sim
        \mathrm{Dir}(\epsilon + n^{(t)}_{c1}, \dots, \epsilon + n^{(t)}_{cC}), \qquad
        n^{(t)}_{cc'} = \sum_i \mathbf{1}\{z_{it} = c, z_{i,t+1} = c'\}.
    """
    initial_key, transition_key = random.split(key)
    concentration = _transition_concentration(data)
    n_pairs, n_classes = concentration.shape[0], data.class_mask.shape[0]
    paths = classes.reshape(-1, n_pairs + 1)
    initial = jnp.bincount(paths[:, 0], length=n_classes)
    pairs = paths[:, :-1] * n_classes + paths[:, 1:]
    counts = jax.vmap(lambda pair: jnp.bincount(pair, length=n_classes**2), in_axes=1)(pairs)
    shapes = concentration[:, None, None] + counts.reshape(n_pairs, n_classes, n_classes)
    return {
        "log_initial_probs": draw_dirichlet(
            initial_key, data.class_concentration + initial, data.class_mask
        ),
        "log_transition_probs": _draw_dirichlet_rows(
            random.split(transition_key, shapes.shape[:2]), shapes, shapes > 0
        ),
    }


def _markov_draw_classes(
    key: Array, params: dict[str, Array], log_likelihoods: Array
) -> tuple[Array, Array, Array]:
    log_transition = params["log_transition_probs"]
    n_pairs, n_classes, _ = log_transition.shape
    classes, posterior, loglik = draw_paths(
        key,
        params["log_initial_probs"],
        log_transition,
        log_likelihoods.reshape(-1, n_pairs + 1, n_classes),
    )
    return classes.ravel(), posterior.reshape(-1, n_classes), loglik


MARKOV_CLASSES = LatentBlock(
    start=_markov_start, draw=_markov_draw, draw_classes=_markov_draw_classes
)
"""Classes that follow a first-order Markov chain over the time points (longitudinal models), with
unrestricted transition matrices per pair of time points and Dirichlet priors. The rows of the
data are the persons at every time point; see :class:`Data`."""


class _State(NamedTuple):
    items: dict[str, Array]
    latent: dict[str, Array]
    classes: Array
    posterior: Array
    loglik: Array


@partial(
    jax.jit,
    static_argnames=(
        "item_block",
        "latent_block",
        "n_chains",
        "n_warmup",
        "n_draws",
        "thin",
        "store_classes",
    ),
)
def run_chains(
    key: Array,
    data: Data,
    *,
    item_block: ItemBlock,
    latent_block: LatentBlock,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    thin: int,
    store_classes: bool,
) -> Draws:
    """Run all chains: ``n_warmup`` discarded sweeps, then ``n_draws * thin`` sweeps.

    A sweep draws the item parameters and the structural parameters given the class memberships
    (they are conditionally independent) and then the class memberships. The stored
    log-likelihood and the class probabilities averaged in ``posterior`` therefore belong to the
    parameters of the same draw. With ``data.relabelling`` a sweep starts with
    :func:`relabel_classes`.
    """

    def update_classes(key: Array, items: dict[str, Array], latent: dict[str, Array]) -> _State:
        log_p, log_1mp = item_block.log_probs(items, data)
        log_likelihoods = data.correct @ log_p + data.incorrect @ log_1mp
        return _State(items, latent, *latent_block.draw_classes(key, latent, log_likelihoods))

    def sweep(state: _State, key: Array) -> _State:
        item_key, latent_key, class_key = random.split(key, 3)
        classes = state.classes
        if data.relabelling is not None:
            assert item_block.log_marginal is not None
            relabel_key = random.fold_in(key, 3)
            classes = relabel_classes(relabel_key, classes, data, item_block.log_marginal)
        items = item_block.draw(item_key, state.items, classes, data)
        latent = latent_block.draw(latent_key, state.latent, classes, data)
        return update_classes(class_key, items, latent)

    def sweeps(state: _State, key: Array, n: int) -> _State:
        final: _State = lax.fori_loop(0, n, lambda i, s: sweep(s, random.fold_in(key, i)), state)
        return final

    def kept_draw(carry: tuple[_State, Array], key: Array) -> tuple[tuple[_State, Array], Any]:
        state, total = carry
        state = sweeps(state, key, thin)
        stored = state.classes.astype(jnp.int32) if store_classes else None
        out = (state.items, state.latent, state.loglik, stored)
        return (state, total + state.posterior), out

    def chain(key: Array) -> Draws:
        item_key, latent_key, class_key, warmup_key, draw_key = random.split(key, 5)
        state = update_classes(
            class_key, item_block.start(item_key, data), latent_block.start(latent_key, data)
        )
        state = sweeps(state, warmup_key, n_warmup)
        (_, total), (items, latent, loglik, classes) = lax.scan(
            kept_draw,
            (state, jnp.zeros_like(state.posterior)),
            random.split(draw_key, n_draws),
        )
        return Draws(items, latent, loglik, total / n_draws, classes)

    return jax.vmap(chain)(random.split(key, n_chains))
