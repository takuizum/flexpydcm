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
attributes", arXiv:2006.13790), not against the text of Culpepper (2015).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax, random
from jax.scipy.special import betainc, betaln, logsumexp, ndtri

__all__ = [
    "DINA_ITEMS",
    "SATURATED_CLASSES",
    "Data",
    "Draws",
    "ItemBlock",
    "LatentBlock",
    "TwoGroupPrior",
    "draw_classes",
    "draw_dirichlet",
    "group_counts",
    "run_chains",
    "truncated_beta",
]

_MAX_INVERSION_STEPS = 100
"""Limit on the safeguarded Newton steps of the inversion."""

_INVERSION_TOL = 1e-10
"""Relative change of the solution at which the inversion stops."""

_MIN_MASS = 1e-290
"""Mass below the truncation point under which the distribution function is not inverted."""

_TINY = 1e-300
_BELOW_ONE = 1.0 - 2.0**-53


class Data(NamedTuple):
    """Data, design and priors of one problem.

    ``correct`` is :math:`w_{ij}x_{ij}` and ``incorrect`` :math:`w_{ij}(1-x_{ij})`, each (N, J),
    where :math:`w_{ij}=0` for a missing response. ``H`` (J, L, G) maps the classes to the groups
    of every item that share a success probability, ``class_mask`` (L,) marks the classes
    permitted by the attribute hierarchy, ``item_prior`` is the prior the item block reads and
    ``class_concentration`` the symmetric Dirichlet concentration of the class proportions.
    """

    correct: Array
    incorrect: Array
    H: Array
    class_mask: Array
    item_prior: Any
    class_concentration: Array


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
    """

    start: Callable[[Array, Data], dict[str, Array]]
    draw: Callable[[Array, dict[str, Array], Array, Data], dict[str, Array]]
    log_probs: Callable[[dict[str, Array], Data], tuple[Array, Array]]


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


def truncated_beta(key: Array, a: Array, b: Array, upper: Array) -> Array:
    r"""Draw from :math:`\mathrm{Beta}(a,b)` truncated to :math:`(0,u)`, elementwise.

    Inversion of the distribution function :math:`F` (the regularized incomplete beta function),
    as in the sampler of Culpepper (2015):

    .. math::

        x = F^{-1}\bigl(v\,F(u)\bigr), \qquad v \sim \mathrm{U}(0,1).

    See :func:`_beta_quantile` for :math:`F^{-1}`. :math:`F(u)` underflows only where the
    truncation removes all but about :math:`10^{-290}` of the mass (a transient state far from
    the posterior); there the density near :math:`u` is replaced by the exponential with its
    log-derivative at :math:`u`.
    """
    a, b, upper = jnp.broadcast_arrays(a, b, jnp.minimum(upper, _BELOW_ONE))
    uniform_key, tail_key = random.split(key)
    mass = betainc(a, b, upper)
    uniform = random.uniform(uniform_key, upper.shape, dtype=upper.dtype, minval=_TINY)
    solution, _ = _beta_quantile(uniform * mass, a, b, upper)
    slope = jnp.maximum((a - 1) / upper - (b - 1) / (1 - upper), 1.0)
    tail = upper - random.exponential(tail_key, upper.shape, dtype=upper.dtype) / slope
    return jnp.clip(jnp.where(mass > _MIN_MASS, solution, tail), _TINY, upper)


def _beta_quantile(target: Array, a: Array, b: Array, upper: Array) -> tuple[Array, Array]:
    r"""Solve :math:`F(x) = t` on :math:`(0,u)` for the Beta distribution function; and the steps.

    Newton steps for :math:`\log F` as a function of :math:`\log x`, which is concave and close
    to linear in the lower tail, from the normal approximation, within a bracket that is
    bisected when a step leaves it. An element is settled when a step changes :math:`x` by less
    than ``_INVERSION_TOL`` relative to :math:`x`, or :math:`F(x)` equals :math:`t` up to
    rounding.
    """
    log_target = jnp.log(jnp.maximum(target, _TINY))
    log_norm = betaln(a, b)
    mean = a / (a + b)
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
            jnp.zeros_like(upper),
            upper,
            jnp.clip(start, 0.05 * upper, 0.99 * upper),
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
    cumulative = jnp.cumsum(posterior, axis=1)
    uniform = random.uniform(key, (joint.shape[0], 1), dtype=joint.dtype)
    # "<=" skips classes of probability 0; scaling by the total guards against rounding.
    classes = (cumulative <= uniform * cumulative[:, -1:]).sum(axis=1)
    return classes, posterior, normaliser.sum()


def group_counts(classes: Array, data: Data) -> tuple[Array, Array]:
    r"""Numbers of correct and incorrect responses in every group of every item, each (J, G).

    .. math::

        R_{jg} = \sum_i w_{ij} x_{ij} \mathbf{1}\{z_i \in g\}, \qquad
        U_{jg} = \sum_i w_{ij} (1-x_{ij}) \mathbf{1}\{z_i \in g\}
    """
    members = jax.nn.one_hot(classes, data.H.shape[1], dtype=data.correct.dtype)
    return (
        jnp.einsum("jl,jlg->jg", data.correct.T @ members, data.H),
        jnp.einsum("jl,jlg->jg", data.incorrect.T @ members, data.H),
    )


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
    parameters of the same draw.
    """

    def update_classes(key: Array, items: dict[str, Array], latent: dict[str, Array]) -> _State:
        log_p, log_1mp = item_block.log_probs(items, data)
        log_likelihoods = data.correct @ log_p + data.incorrect @ log_1mp
        return _State(items, latent, *latent_block.draw_classes(key, latent, log_likelihoods))

    def sweep(state: _State, key: Array) -> _State:
        item_key, latent_key, class_key = random.split(key, 3)
        items = item_block.draw(item_key, state.items, state.classes, data)
        latent = latent_block.draw(latent_key, state.latent, state.classes, data)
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
