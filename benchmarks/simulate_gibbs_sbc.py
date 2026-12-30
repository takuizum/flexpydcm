r"""Simulation-based calibration of the Gibbs samplers (Talts et al., 2018).

Parameters are drawn from the priors (the success probabilities of the groups of an item uniform
under the monotonicity constraint, for DINA and DINO :math:`g < 1 - s`; the coefficients of the
items on the logit scale normal, truncated to the constraint for the G-DINA model with the logit
link (``lcdm``) and the monotone LLM (``llm-monotone``), and with positive effects a priori for the
LLM without the constraint (``llm``), whose posterior would otherwise have modes with exchanged
classes; :math:`\pi \sim \mathrm{Dir}(1)`), responses of 100 persons to
6 items with 2 attributes (3 except for DINA and DINO, with items that require one, two and three
of them) from the model, and the posterior is sampled with one chain. If the sampler is right, the
rank of the true value among the 99 kept draws is uniform on 0, ..., 99 for every parameter.
The same holds for the marginal log-likelihood, which is ranked too: it depends on all parameters
and the responses, and shows whether the sampler uses all of the data (Modrak et al., 2023).
Prints a chi-square test of uniformity (20 bins) per parameter; the smallest p-value should not be
far below 1 / the number of parameters, and the test pooled over the parameters should not reject.

The pooled statistic is Fisher's, :math:`T = -2 \sum_k \log p_k` over the p-values of the
parameters. Its :math:`\chi^2_{2K}` distribution, also printed, takes the :math:`K` parameters as
independent, which they are not (a row of probabilities sums to 1). The p-value to use, "allowing
for dependence", replaces the truth of every data set by a random one of the 100 values, the truth
and its draws; see :func:`pooled_p_value`. It takes the draws as exchangeable with the truth:
autocorrelated draws of a chain started elsewhere make both tests reject too often. With
``--start truth`` the truth has a random position in a stationary chain, and the test is exact
however slowly the chain mixes.

    uv run python benchmarks/simulate_gibbs_sbc.py --model dina
    uv run python benchmarks/simulate_gibbs_sbc.py --model dino
    uv run python benchmarks/simulate_gibbs_sbc.py --model gdina
    uv run python benchmarks/simulate_gibbs_sbc.py --model lcdm --n-data-sets 200
    uv run python benchmarks/simulate_gibbs_sbc.py --model llm --n-data-sets 200
    uv run python benchmarks/simulate_gibbs_sbc.py --model llm-monotone --n-data-sets 200
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --no-forgetting
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --homogeneous
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --independent
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --start fit
    uv run python benchmarks/simulate_gibbs_sbc.py --model higher-order --slopes free
    uv run python benchmarks/simulate_gibbs_sbc.py --model gdina-free --relabel
    uv run python benchmarks/simulate_gibbs_sbc.py --model mcdina --start fit --relabel
    uv run python benchmarks/simulate_gibbs_sbc.py --model mcdina
    uv run python benchmarks/simulate_gibbs_sbc.py --model mcdina --start fit \
        --n-persons 5 --thin 40
    uv run python benchmarks/simulate_gibbs_sbc.py --model mc-rdina --effects free
    uv run python benchmarks/simulate_gibbs_sbc.py --model mc-sdt
    uv run python benchmarks/simulate_gibbs_sbc.py --model q-matrix --constraint two_identities
    uv run python benchmarks/simulate_gibbs_sbc.py --model general-q --thin 3
    uv run python benchmarks/simulate_gibbs_sbc.py --model general-q --thin 3 \
        --n-attributes 3

``longitudinal`` is the DINA model at three time points, with the initial class proportions and
every row of the two transition matrices from Dir(1); its transitions can be restricted:
``--no-forgetting`` of the first attribute, ``--homogeneous`` and ``--independent`` (uniform
learning and forgetting probabilities), in any combination. ``higher-order`` is the DINA model with
3 attributes and the higher-order distribution, with intercepts from N(0, 2²) and slopes from
N(0, 2²) truncated to positive values; ``--slopes`` may be ``free``, ``equal`` or ``fixed``.
``mc-rdina`` is the MC-rDINA model with 2 attributes and utilities from N(0, 2²); ``--effects`` may
be ``free`` or ``equal``. ``mc-sdt`` is the MC-SDT model with all parameters from N(0, 2²), the
discriminations truncated to positive values unless ``--unconstrained``, and uniform abilities.
``q-matrix`` is the DINA model with an unknown Q-matrix, uniform on the permitted set (7 items, 3
attributes). What is ranked does not depend on the order of the attributes, and includes the
log-likelihood; ``--constraint`` may be ``strict`` or ``two_identities``. ``general-q`` is the
saturated probit model with an unknown Q-matrix (7 items and 2 attributes, or 8 items and 3
attributes) and the default priors, with the log-likelihood. ``gdina-free`` is the G-DINA model
without the monotonicity constraint, whose posterior has modes with other labels of the classes,
like that of the MC-DINA model. About a minute each (G-DINA, lcdm, llm and longitudinal: three to
seven; with ``--relabel`` up to ten).
"""

from __future__ import annotations

import argparse
import itertools
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import betaln, expit
from scipy.stats import chi2, chisquare, kstest, norm

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, DINO, GDINA, LLM, HigherOrder, Model, NormalPrior  # noqa: E402
from flexpydcm._data import expand_responses  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402
from flexpydcm._mc_rdina import utility_design  # noqa: E402
from flexpydcm.experimental import (  # noqa: E402
    GibbsPriors,
    _gibbs,
    _gibbs_general_q,
    _gibbs_mc_sdt,
    _gibbs_q,
)
from flexpydcm.experimental.gibbs import (  # noqa: E402
    _ability_prior,
    _group_prior,
    _logit_prior,
    _option_prior,
    _option_probs,
    _pass_probs,
    _relabelling,
    _transition_prior,
    _utility_prior,
)
from flexpydcm.experimental.gibbs_general_q import make_data as general_data  # noqa: E402
from flexpydcm.experimental.gibbs_mc_sdt import _data as sdt_data  # noqa: E402
from flexpydcm.experimental.gibbs_mc_sdt import _option_probs as sdt_option_probs  # noqa: E402
from flexpydcm.experimental.gibbs_q import _candidates, make_data  # noqa: E402
from flexpydcm.mc_sdt import _prepare  # noqa: E402
from flexpydcm.priors import BetaPrior, DirichletPrior  # noqa: E402

Q_MATRIX = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
Q_THREE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1]])
MODELS = {"dina": DINA(), "dino": DINO(), "gdina": GDINA(monotone=True)}
MODELS |= {"gdina-free": GDINA()}
MODELS |= {"lcdm": GDINA(link="logit", monotone=True), "llm": LLM()}
MODELS |= {"llm-monotone": LLM(monotone=True)}
OPTION_VECTORS = {  # q-vectors of the options; the last is the key
    "i1": [[0, 0], [1, 0]],
    "i2": [[0, 0], [0, 0], [0, 1]],
    "i3": [[0, 0], [1, 0], [1, 1]],
    "i4": [[0, 0], [0, 1], [1, 1]],
    "i5": [[0, 0], [1, 0], [0, 1], [1, 1]],
}
PRIORS = {
    "lcdm": GibbsPriors(intercept=NormalPrior(-1, 1), effects=NormalPrior(0.5, 1)),
    "llm": GibbsPriors(intercept=NormalPrior(-1, 1), effects=NormalPrior(2, 0.5)),
    "llm-monotone": GibbsPriors(intercept=NormalPrior(-1, 1), effects=NormalPrior(0.5, 1)),
}
N_PERSONS, N_DRAWS, N_BINS = 100, 99, 20
N_TIMES = 3


def true_logliks(
    make: Any, truths: Any, item_block: _gibbs.ItemBlock, latent_block: _gibbs.LatentBlock
) -> np.ndarray:
    """Marginal log-likelihoods at the true parameters, (sets, 1), as the kernel computes them.

    The log-likelihood is a quantity of all parameters and the responses together. Without it the
    ranks do not detect a sampler that draws every parameter from the posterior given a part of the
    data only (Modrak et al., 2023).

    ``make(responses)`` is the kernel's data of one data set, and ``truths`` holds the responses,
    the item and the structural parameters of all of them.
    """

    def loglik(one: Any) -> jax.Array:
        responses, items, latent = one
        data = make(responses)
        log_p, log_1mp = item_block.log_probs(items, data)
        by_class = data.correct @ log_p + data.incorrect @ log_1mp
        return latent_block.draw_classes(jax.random.key(0), latent, by_class)[2]

    return np.asarray(jax.lax.map(loglik, jax.tree.map(jnp.asarray, truths)))[:, None]


def ordered_uniform(rng: np.random.Generator, n: int, n_groups: int) -> np.ndarray:
    """Uniform draws under the monotonicity constraint of one item, by rejection."""
    groups = np.arange(n_groups)
    low, high = np.nonzero((groups[:, None] & ~groups[None, :]) == 0)
    kept: list[np.ndarray] = []
    while sum(map(len, kept)) < n:  # 1 in 840 is kept for three attributes
        values = rng.random((200_000, n_groups))
        kept.append(values[(values[:, low] <= values[:, high]).all(axis=1)])
    return np.concatenate(kept)[:n]


def normal_coefficients(
    rng: np.random.Generator, n: int, prior: _gibbs.LogitPrior, j: int
) -> np.ndarray:
    """Draws of the coefficients of item ``j`` from its prior, truncated by rejection."""
    increases = np.asarray(prior.increases[j])
    mean, sd = np.asarray(prior.mean[j]), 1 / np.sqrt(np.asarray(prior.precision[j]))
    kept: list[np.ndarray] = []
    while sum(map(len, kept)) < n:
        values = rng.normal(mean, sd, (100_000, len(mean)))
        kept.append(values[(values @ increases.T >= 0).all(axis=1)])
    return np.concatenate(kept)[:n]


def sample_mc_dina(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the MC-DINA model: uniform Dirichlet priors on all option probabilities.

    Under this prior the options coded to a group are not its likely ones, so the posterior has
    modes with other labels of the classes (see ``enumerate_gibbs_modes.py``). With 100 persons a
    chain does not travel between them, and one that starts where ``fit_gibbs`` starts
    (``--start fit``) covers the posterior only with ``--relabel``. The ranks are exactly uniform
    without mixing when the truth has a random position in a chain (Besag & Clifford, 1989). The
    two halves of the chain start at the truth: the parameters form a reversible chain, as they
    and the classes are drawn in turn. With 5 persons chains from the usual start mix.
    """
    n_sets = args.n_data_sets
    index = [(item, h) for item, vectors in OPTION_VECTORS.items() for h in range(len(vectors))]
    q_matrix = pd.DataFrame(
        [vector for vectors in OPTION_VECTORS.values() for vector in vectors],
        index=pd.MultiIndex.from_tuples(index),
        columns=["A1", "A2"],
    )
    design = compile_design(Model.mc_dina(q_matrix=q_matrix))
    prior = _option_prior(design, GibbsPriors())
    relabelling = (
        _relabelling(Model.mc_dina(q_matrix=q_matrix), design, prior) if args.relabel else None
    )
    n_classes = design.H.shape[1]
    first = [int(np.flatnonzero(design.item_source == j)[0]) for j in range(len(OPTION_VECTORS))]
    rng = np.random.default_rng(args.seed)
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    options = np.full((n_sets, len(first), design.H.shape[2], 4), np.nan)
    correct, incorrect = np.zeros((2, n_sets, args.n_persons, len(design.item_step)))
    for r in range(n_sets):
        z = rng.choice(n_classes, args.n_persons, p=class_probs[r])
        chosen = np.zeros((args.n_persons, len(first)))
        for j, row in enumerate(first):
            n_groups, n_options = len(design.option_sets[row]), design.n_options(row)
            options[r, j, :n_groups, :n_options] = rng.dirichlet(np.ones(n_options), n_groups)
            probs = options[r, j, design.H[row].argmax(axis=1)[z], :n_options]
            position = (rng.random((args.n_persons, 1)) > probs.cumsum(axis=1)).sum(axis=1)
            chosen[:, j] = np.minimum(position, n_options - 1)
        x, observed = expand_responses(
            design, chosen, np.ones_like(chosen), np.zeros(args.n_persons, dtype=int)
        )
        correct[r], incorrect[r] = observed * x, observed * (1 - x)

    true_steps = np.full((n_sets, *design.H.shape[::2]), 0.5)
    for row, (j, step) in enumerate(zip(design.item_source, design.item_step, strict=True)):
        n_groups, n_options = len(design.option_sets[row]), design.n_options(row)
        tail = options[:, j, :n_groups, :n_options]
        true_steps[:, row, :n_groups] = tail[..., step:].sum(-1) / tail[..., step - 1 :].sum(-1)
    at_truth = args.start == "truth"

    def make(x: tuple[jax.Array, jax.Array]) -> _gibbs.Data:
        return _gibbs.Data(
            correct=x[0],
            incorrect=x[1],
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=prior,
            class_concentration=jnp.asarray(1.0),
            relabelling=relabelling,
        )

    def sample(
        key: jax.Array, x: tuple[jax.Array, jax.Array], steps: jax.Array, classes: jax.Array
    ) -> tuple[Any, Any, Any]:
        item_block, latent_block = _gibbs.OPTION_ITEMS, _gibbs.SATURATED_CLASSES
        if at_truth:
            item_block = item_block._replace(start=lambda key, data: {"success_probs": steps})
            latent_block = latent_block._replace(
                start=lambda key, data: {"log_class_probs": jnp.log(classes)}
            )
        out = _gibbs.run_chains(
            key,
            make(x),
            item_block=item_block,
            latent_block=latent_block,
            n_chains=2 if at_truth else 1,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        return out.items["success_probs"], jnp.exp(out.latent["log_class_probs"]), out.loglik

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    steps, drawn_classes, logliks = jax.device_get(
        jax.jit(jax.vmap(sample))(keys, (correct, incorrect), true_steps, class_probs)
    )
    if at_truth:  # the truth at a random position of a chain running in both directions
        at = random_position(rng, n_sets)
        steps, drawn_classes, logliks = steps[at], drawn_classes[at], logliks[at]
    else:
        steps, drawn_classes, logliks = steps[:, 0], drawn_classes[:, 0], logliks[:, 0]
    exists = np.isfinite(options[0])
    for j, row in enumerate(first):  # 1 minus the others: it would count twice in the pooled test
        exists[j, :, design.n_options(row) - 1] = False
    names = [
        *(f"option[{j + 1},{g},{h}]" for j, g, h in zip(*np.nonzero(exists), strict=True)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
        "loglik",
    ]
    truths = (
        (correct, incorrect),
        {"success_probs": true_steps},
        {"log_class_probs": np.log(class_probs)},
    )
    true_loglik = true_logliks(make, truths, _gibbs.OPTION_ITEMS, _gibbs.SATURATED_CLASSES)
    truth = np.concatenate([options[:, exists], class_probs, true_loglik], axis=1)
    drawn = _option_probs(design, steps)[..., exists]
    samples = np.concatenate([drawn, drawn_classes, logliks[..., None]], axis=2)
    return names, truth, samples


def sample_mc_rdina(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the MC-rDINA model, with all utilities from N(0, 2²).

    As for the MC-DINA model the posterior has modes with other labels of the classes. The chain is
    reversible: given the classes, the draw of the utilities is a data augmentation step.
    """
    n_sets = args.n_data_sets
    keys = [([1, 0], 4), ([0, 1], 4), ([1, 1], 3), ([1, 0], 3), ([0, 1], 2), ([1, 1], 4)]
    index = [(j, h) for j, (_, n_options) in enumerate(keys) for h in range(n_options)]
    rows = [key if h == 0 else [0, 0] for key, n_options in keys for h in range(n_options)]
    q_matrix = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=["A1", "A2"])
    spec = Model.mc_rdina(q_matrix=q_matrix, distractor_discrimination=args.effects)
    design = compile_design(spec)
    utilities = utility_design(spec, design)
    prior = _utility_prior(utilities, design, GibbsPriors())
    exists = utilities.kinds >= 0
    rng = np.random.default_rng(args.seed)
    n_classes = design.H.shape[1]
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    params = np.asarray(prior.mean) + rng.standard_normal((n_sets, *exists.shape)) / np.sqrt(
        np.asarray(prior.precision)
    )
    options = _option_probs(design, _pass_probs(utilities, params))
    responses = np.zeros((n_sets, 2, N_PERSONS, len(design.item_step)))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=class_probs[r])
        chosen = np.zeros((N_PERSONS, len(keys)))
        for j, (key, n_options) in enumerate(keys):
            is_master = (design.patterns[z] >= np.array(key)).all(axis=1).astype(int)
            probs = options[r, j, is_master, :n_options]
            position = (rng.random((N_PERSONS, 1)) > probs.cumsum(axis=1)).sum(axis=1)
            chosen[:, j] = np.minimum(position, n_options - 1)
        x, observed = expand_responses(
            design, chosen, np.ones_like(chosen), np.zeros(N_PERSONS, dtype=int)
        )
        responses[r] = observed * x, observed * (1 - x)
    at_truth = args.start == "truth"

    def make(x: jax.Array) -> _gibbs.Data:
        return _gibbs.Data(
            correct=x[0],
            incorrect=x[1],
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=prior,
            class_concentration=jnp.asarray(1.0),
        )

    def sample(key: jax.Array, x: jax.Array, start: Any, backward: bool) -> jax.Array:
        item_block = _gibbs.EXACT_UTILITY_ITEMS if args.exact else _gibbs.UTILITY_ITEMS
        latent_block = _gibbs.SATURATED_CLASSES
        if at_truth:
            item_block = item_block._replace(start=lambda key, data: start[0])
            latent_block = latent_block._replace(start=lambda key, data: start[1])
        out = _gibbs.run_chains(
            key,
            make(x),
            item_block=item_block,
            latent_block=latent_block,
            n_chains=1,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        drawn = out.items["item_params"][0][:, exists]
        classes, loglik = jnp.exp(out.latent["log_class_probs"][0]), out.loglik[0][:, None]
        return jnp.concatenate([drawn, classes, loglik], axis=1)

    start = ({"item_params": params}, {"log_class_probs": np.log(class_probs)})
    chain_keys = jax.random.split(jax.random.key(args.seed), n_sets)
    samples = run_all(sample, chain_keys, jnp.asarray(responses), start, rng if at_truth else None)
    names = [
        *(f"utility[{j + 1},{p}]" for j, p in zip(*np.nonzero(exists), strict=True)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
        "loglik",
    ]
    truths = (responses, *start)
    true_loglik = true_logliks(make, truths, _gibbs.UTILITY_ITEMS, _gibbs.SATURATED_CLASSES)
    return names, np.concatenate([params[:, exists], class_probs, true_loglik], axis=1), samples


def sample_mc_sdt(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the MC-SDT model; the ranks are those of the parameters, 5 abilities and
    the log-likelihood.

    The chain of the item parameters is reversible (a data augmentation step). The ability that the
    sampler draws goes into the next item parameters, so the pair is not. An ability drawn anew
    given the item parameters of the kept draw makes the pair exchangeable with the truth.

    The log-likelihood is a quantity of all items together (Modrak et al., 2023). Without it a
    sampler that ignores the ability when it draws the knowledge states passes: under the uniform
    prior of the ability it draws every item from its posterior given the responses to that item
    alone, and such a posterior is calibrated, too.
    """
    n_sets, n_options, n_ranked = args.n_data_sets, (4, 4, 3, 3, 2, 4), 5
    options = {f"i{j}": range(1, n + 1) for j, n in enumerate(n_options)}
    keys = dict.fromkeys(options, 1)
    normal, uniform = NormalPrior(0, 2), BetaPrior(1, 1)
    rng = np.random.default_rng(args.seed)

    def compiled(responses: np.ndarray) -> tuple[Any, Any]:
        frame = pd.DataFrame(responses, columns=list(options))
        _, design, *arrays = _prepare(frame, keys, options)
        return sdt_data(design, *arrays, normal, normal, uniform), design

    _, design = compiled(np.ones((N_PERSONS, len(options))))
    params = 2 * rng.standard_normal((n_sets, *design.kinds.shape))
    if not args.unconstrained:
        params = np.where(design.kinds == 1, abs(params), params)
    exists = design.kinds >= 0
    params = np.where(exists, params, 0.0)
    abilities = rng.uniform(size=(n_sets, N_PERSONS))
    probs = np.nan_to_num(sdt_option_probs(design, params))
    data = []
    for r in range(n_sets):
        states = (rng.random((N_PERSONS, len(options))) < abilities[r][:, None]).astype(int)
        cumulative = probs[r][np.arange(len(options)), states].cumsum(axis=-1)
        position = (rng.random((*states.shape, 1)) > cumulative).sum(axis=-1)
        data.append(compiled(1 + np.minimum(position, np.array(n_options) - 1))[0])
    reached, chosen = (jnp.stack([getattr(d, name) for d in data]) for name in data[0]._fields[:2])
    at_truth = args.start == "truth"

    def sample(key: jax.Array, x: jax.Array, start: jax.Array, backward: bool) -> jax.Array:
        chain_key, ability_key = jax.random.split(key)
        one = data[0]._replace(reached=x[0], chosen=x[1])
        out = _gibbs_mc_sdt.run_chains(
            chain_key,
            one,
            start if at_truth else None,
            monotone=not args.unconstrained,
            exact=args.exact,
            n_chains=1,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_abilities=False,
        )
        drawn = out.item_params[0]
        fresh = jax.vmap(lambda k, theta: _gibbs_mc_sdt.draw_knowledge(k, theta, one).abilities)(
            jax.random.split(ability_key, N_DRAWS), drawn
        )
        return jnp.concatenate(
            [drawn[:, exists], fresh[:, :n_ranked], out.loglik[0][:, None]], axis=1
        )

    chain_keys = jax.random.split(jax.random.key(args.seed), n_sets)
    rows = jnp.stack([reached, chosen], axis=1)
    samples = run_all(sample, chain_keys, rows, jnp.asarray(params), rng if at_truth else None)
    names = [
        *(f"param[{j + 1},{p}]" for j, p in zip(*np.nonzero(exists), strict=True)),
        *(f"ability[{i}]" for i in range(n_ranked)),
        "loglik",
    ]
    true_loglik = jax.lax.map(
        lambda one: (
            _gibbs_mc_sdt.draw_knowledge(
                jax.random.key(0), one[0], data[0]._replace(reached=one[1], chosen=one[2])
            ).loglik
        ),
        (jnp.asarray(params), reached, chosen),
    )
    truth = [params[:, exists], abilities[:, :n_ranked], np.asarray(true_loglik)[:, None]]
    return names, np.concatenate(truth, axis=1), samples


def backward_sweep(key: jax.Array, state: _gibbs_q.QState, data: _gibbs_q.QData) -> _gibbs_q.QState:
    """The sweep of the Q-matrix sampler in the opposite direction of time.

    The exchanges, whose pairs are random, come first, then the rows in the opposite order, the
    classes, and the parameters with the slip before the guessing probabilities (the draw of the
    kernel with guessing and slip, right and wrong, and the ideal responses 0 and 1 exchanged).
    """
    exchange_key, row_key, class_key, parameter_key = jax.random.split(key, 4)
    state = _gibbs_q.exchange_rows(exchange_key, state, data)
    items = jnp.arange(data.correct.shape[1])[::-1]
    state = _gibbs_q.draw_rows(row_key, state, data, items)
    state = _gibbs_q.draw_state_classes(class_key, state)
    mirrored = data._replace(
        correct=data.incorrect,
        incorrect=data.correct,
        ideal=1 - data.ideal,
        guessing_prior=data.slip_prior,
        slip_prior=data.guessing_prior,
    )
    drawn = _gibbs_q.draw_parameters(
        parameter_key, state._replace(guessing=state.slip, slip=state.guessing), mirrored
    )
    return drawn._replace(guessing=drawn.slip, slip=drawn.guessing)


def sample_q_matrix(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the DINA model with an unknown Q-matrix (7 items, 3 attributes).

    The true Q-matrix is uniform on the permitted set, by rejection. Counts get the same small
    random number in the truth and the draws, so that ties are broken at random.
    """
    n_sets, n_items, n_attributes = args.n_data_sets, 7, 3
    rng = np.random.default_rng(args.seed)
    candidates = _candidates(n_attributes)
    n_rows, n_classes = len(candidates), len(candidates) + 1

    def compiled(y: np.ndarray) -> _gibbs_q.QData:
        return make_data(
            y,
            1 - y,
            n_attributes,
            item_model=DINA(),
            constraint=args.constraint,
            guessing_prior=BetaPrior(),
            slip_prior=BetaPrior(),
            class_prior=DirichletPrior(),
        )

    data = compiled(np.ones((N_PERSONS, n_items)))
    features, minimum = np.asarray(data.features), np.asarray(data.minimum)
    kept: list[np.ndarray] = []
    while sum(map(len, kept)) < n_sets:
        proposed = rng.integers(n_rows, size=(200_000, n_items))
        totals = sum(features[proposed[:, j]] for j in range(n_items))
        kept.append(proposed[(totals >= minimum).all(axis=1)])
    rows = np.concatenate(kept)[:n_sets]
    success = np.stack([ordered_uniform(rng, n_sets, 2) for _ in range(n_items)], axis=1)
    guessing, slip = success[:, :, 0], 1 - success[:, :, 1]
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    ideal = np.asarray(data.ideal)
    responses = np.empty((n_sets, N_PERSONS, n_items))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=class_probs[r])
        eta = ideal[rows[r]][:, z].T
        p = eta * (1 - slip[r]) + (1 - eta) * guessing[r]
        responses[r] = rng.random(p.shape) < p
    at_truth = args.start == "truth"
    n_required = jnp.asarray(candidates.sum(axis=1))

    def quantities(rows: Any, guessing: Any, slip: Any, log_probs: Any, loglik: Any) -> jax.Array:
        """Vector of what is ranked, for one draw."""
        extreme = jnp.exp(log_probs[jnp.array([0, -1])])
        return jnp.concatenate([guessing, slip, n_required[rows], extreme, loglik[None]])

    def sample(key: jax.Array, y: jax.Array, start: Any, backward: bool) -> jax.Array:
        out = _gibbs_q.run_chains(
            key,
            data._replace(correct=y, incorrect=1 - y),
            start[0][None],
            start[1:] if at_truth else None,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            sweep=backward_sweep if backward else _gibbs_q.sweep,
        )
        return jax.vmap(quantities)(*(values[0] for values in out))

    start_rows = rows if at_truth else rows[:, rng.permutation(n_items)]
    start = tuple(jnp.asarray(x) for x in (start_rows, guessing, slip, np.log(class_probs)))
    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    y = jnp.asarray(responses)
    samples = run_all(sample, keys, y, start, rng if at_truth else None)

    def true_quantities(one: Any) -> jax.Array:
        y, rows, *parameters = one
        joint = _gibbs_q._log_joint(rows, *parameters, data._replace(correct=y, incorrect=1 - y))
        return quantities(rows, *parameters, jax.scipy.special.logsumexp(joint, axis=1).sum())

    truth_values = (y, jnp.asarray(rows), *start[1:])
    truth = np.asarray(jax.lax.map(true_quantities, truth_values))
    names = [f"{name}[{j + 1}]" for name in ("guessing", "slip", "n_required") for j in range(7)]
    names += ["class_probs[0]", "class_probs[7]", "loglik"]
    is_count = np.array([name.startswith("n_required") for name in names])
    truth = truth + 0.5 * is_count * rng.random(truth.shape)
    samples = samples + 0.5 * is_count * rng.random(samples.shape)
    return names, truth, samples


def backward_general_sweep(
    key: jax.Array, state: _gibbs_general_q.GeneralQState, data: _gibbs_general_q.GeneralQData
) -> _gibbs_general_q.GeneralQState:
    """The sweep of the general sampler in the opposite direction of time.

    An exchange followed by new classes is reversible. It comes first, then the inclusion
    probability, the coefficients in the opposite order and the class proportions.
    """
    exchange_key, class_key, inclusion_key, item_key, prob_key = jax.random.split(key, 5)
    state = _gibbs_general_q.exchange_items(exchange_key, state, data)
    state = _gibbs_general_q.draw_state_classes(class_key, state)
    state = _gibbs_general_q.draw_inclusion(inclusion_key, state, data)
    state = _gibbs_general_q.draw_coefficients(item_key, state, data, backward=True)
    state = _gibbs_general_q.draw_class_probs(prob_key, state, data)
    joint = _gibbs_general_q._log_joint(state.coefficients, state.log_class_probs, data)
    return state._replace(log_joint=joint)


def draw_general_prior(
    rng: np.random.Generator, n_sets: int, n_items: int, sd: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients, active ones and inclusion probabilities for two attributes, by rejection.

    All are drawn without the constraints, the inclusion probability from Beta(1, 1), and kept if
    all items are monotone and the pattern is permitted. The effects are those of attribute 2, of
    attribute 1 and of both.
    """
    kept = []
    while sum(len(k[0]) for k in kept) < n_sets:
        inclusion = rng.random(400_000)
        active = rng.random((len(inclusion), n_items, 3)) < inclusion[:, None, None]
        alone = active.sum(axis=2) == 1
        main = active[:, :, :2]
        permitted = (main.sum(axis=1) >= 3).all(axis=1)
        permitted &= ((main & alone[:, :, None]).sum(axis=1) >= 2).all(axis=1)
        active, inclusion = active[permitted], inclusion[permitted]
        effects = rng.normal(0, sd, active.shape) * active
        second, first, _ = np.moveaxis(effects, 2, 0)
        full = effects.sum(axis=2)
        needs_first = active[:, :, 1] | active[:, :, 2]
        needs_second = active[:, :, 0] | active[:, :, 2]
        monotone = (np.minimum(np.minimum(first, second), full) >= 0).all(axis=1)
        # The class with one attribute has fewer than required if the item needs the other.
        monotone &= (~needs_second | (full > first)).all(axis=1)
        monotone &= (~needs_first | (full > second)).all(axis=1)
        # A class with all required attributes has the probability of the class with both.
        kept.append((effects[monotone], active[monotone], inclusion[monotone]))
    effects, active, inclusion = (np.concatenate(k)[:n_sets] for k in zip(*kept, strict=True))
    intercept = rng.normal(0, sd, (n_sets, n_items, 1))
    ones = np.ones((n_sets, n_items, 1), dtype=bool)
    return np.append(intercept, effects, axis=2), np.append(ones, active, axis=2), inclusion


def draw_general_prior_3(
    rng: np.random.Generator, n_sets: int, sd: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same for eight items and three attributes, where plain rejection takes too long.

    Two items per attribute have its main effect only. They are placed at random, and the patterns
    of the other two items are drawn from all pairs. A pair has the prior probability of its number
    of active effects, with the inclusion probability integrated out, divided by the number of
    placements that give the same patterns. Then the coefficients are drawn and kept if all items
    are monotone, and the inclusion probability is drawn given the number of active effects.
    """
    classes = np.array(list(itertools.product((0, 1), repeat=3)))
    design = (classes[:, None] >= classes[None]).all(axis=2).astype(float)[:, 1:]
    effects = classes[1:]
    patterns = np.array(list(itertools.product((False, True), repeat=7)))
    mains = np.stack([patterns[:, (effects == unit).all(axis=1)][:, 0] for unit in np.eye(3)], 1)
    single = mains & (patterns.sum(axis=1) == 1)[:, None]
    covered = (mains[:, None] | mains[None]).all(axis=2)
    count = patterns.sum(axis=1)[:, None] + patterns.sum(axis=1)[None] + 6
    alone = 2 + single[:, None].astype(int) + single[None]
    weight = np.exp(betaln(1 + count, 1 + 56 - count)) * covered
    weight /= (alone * (alone - 1) // 2).prod(axis=2)
    units = np.repeat([np.flatnonzero(single[:, k]) for k in range(3)], 2)
    required = (patterns[:, :, None] * effects[None]).max(axis=1)
    full = (classes[None] >= required[:, None]).all(axis=2)
    others = ~full
    others[:, 0] = False
    kept: list[tuple[np.ndarray, np.ndarray]] = []
    while sum(len(k[0]) for k in kept) < n_sets:
        n = 200_000
        pair = rng.choice(weight.size, n, p=weight.ravel() / weight.sum())
        which = np.column_stack([np.tile(units, (n, 1)), *np.unravel_index(pair, weight.shape)])
        which = rng.permuted(which, axis=1)
        values = np.zeros((n, 8, 7))
        good = np.arange(n)
        for j in range(8):  # drop a data set at its first item that is not monotone
            item = which[good, j]
            values[good, j] = rng.normal(0, sd, (len(good), 7)) * patterns[item]
            change = values[good, j] @ design.T
            highest = np.where(others[item], change, -np.inf).max(axis=1)
            lowest = np.where(full[item], change, np.inf).min(axis=1)
            good = good[(change.min(axis=1) >= 0) & (highest < lowest)]
        kept.append((values[good], patterns[which[good]]))
    coefficients, active = (np.concatenate(k)[:n_sets] for k in zip(*kept, strict=True))
    n_active = active.sum(axis=(1, 2))
    inclusion = rng.beta(1 + n_active, 1 + 56 - n_active)
    intercept = rng.normal(0, sd, (n_sets, 8, 1))
    ones = np.ones((n_sets, 8, 1), dtype=bool)
    return np.append(intercept, coefficients, axis=2), np.append(ones, active, axis=2), inclusion


def sample_general_q(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the saturated probit model with an unknown Q-matrix: 7 items and 2
    attributes, or 8 items and 3 attributes.

    Counts get the same small random number in the truth and the draws, so that ties are broken at
    random.
    """
    n_sets, n_attributes = args.n_data_sets, args.n_attributes
    n_items = 7 if n_attributes == 2 else 8
    n_classes = 2**n_attributes
    rng = np.random.default_rng(args.seed)
    prior = NormalPrior()
    data = general_data(
        np.ones((N_PERSONS, n_items)),
        np.zeros((N_PERSONS, n_items)),
        n_attributes,
        effect_prior=prior,
        inclusion_prior=BetaPrior(),
        class_prior=DirichletPrior(),
    )
    if n_attributes == 2:
        coefficients, active, inclusion = draw_general_prior(rng, n_sets, n_items, prior.sd)
    else:
        coefficients, active, inclusion = draw_general_prior_3(rng, n_sets, prior.sd)
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    success = norm.cdf(coefficients @ np.asarray(data.design).T)
    responses = np.empty((n_sets, N_PERSONS, n_items))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=class_probs[r])
        responses[r] = rng.random((N_PERSONS, n_items)) < success[r][:, z].T
    at_truth = args.start == "truth"

    def quantities(b: Any, active: Any, inclusion: Any, log_probs: Any, loglik: Any) -> jax.Array:
        """Vector of what is ranked, for one draw."""
        without = active.at[:, 0].set(False)
        n_required = _gibbs_general_q.q_rows(without, data).sum(axis=1)
        scalars = [inclusion, without.sum(), *jnp.exp(log_probs[jnp.array([0, -1])]), loglik]
        return jnp.concatenate([b[:, 0], b.sum(axis=1), n_required, jnp.stack(scalars)])

    def sample(key: jax.Array, y: jax.Array, start: Any, backward: bool) -> jax.Array:
        out = _gibbs_general_q.run_chains(
            key,
            data._replace(correct=y, incorrect=1 - y),
            tuple(value[None] for value in start),
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            sweep=backward_general_sweep if backward else _gibbs_general_q.sweep,
        )
        return jax.vmap(quantities)(*(values[0] for values in out))

    values = (coefficients, active, inclusion, np.log(class_probs))
    start = tuple(jnp.asarray(x) for x in values)
    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    y = jnp.asarray(responses)
    order = np.arange(n_sets) if at_truth else rng.permutation(n_sets)  # another data set's values
    samples = run_all(sample, keys, y, tuple(x[order] for x in start), rng if at_truth else None)

    def true_quantities(one: Any) -> jax.Array:
        y, b, active, inclusion, log_probs = one
        joint = _gibbs_general_q._log_joint(b, log_probs, data._replace(correct=y, incorrect=1 - y))
        loglik = jax.scipy.special.logsumexp(joint, axis=1).sum()
        return quantities(b, active, inclusion, log_probs, loglik)

    truth = np.asarray(jax.lax.map(true_quantities, (y, *start)))
    groups = ("intercept", "all_effects", "n_required")
    names = [f"{name}[{j + 1}]" for name in groups for j in range(n_items)]
    names += ["inclusion", "n_active", "class_probs[0]", f"class_probs[{n_classes - 1}]", "loglik"]
    is_count = np.array([name.startswith("n_") for name in names])
    truth = truth + 0.5 * is_count * rng.random(truth.shape)
    samples = samples + 0.5 * is_count * rng.random(samples.shape)
    return names, truth, samples


def slip_first(
    key: jax.Array, params: dict[str, jax.Array], classes: jax.Array, data: _gibbs.Data
) -> dict[str, jax.Array]:
    """Draw of the DINA items with the slip before the guessing probabilities.

    It is the draw of the kernel with the two groups, and right and wrong, exchanged (the priors
    are uniform).
    """
    mirrored = data._replace(
        correct=data.incorrect, incorrect=data.correct, H=data.H[:, :, jnp.array([1, 0])]
    )
    exchanged = {"guessing": params["slip"], "slip": params["guessing"]}
    drawn = _gibbs.DINA_ITEMS.draw(key, exchanged, classes, mirrored)
    return {"guessing": drawn["slip"], "slip": drawn["guessing"]}


def random_position(rng: np.random.Generator, n_sets: int) -> tuple[np.ndarray, ...]:
    """Indices of the draws that give the truth a random position in its chain.

    Two chains start at the truth, one for each direction of time. Of the draws the first ``m``
    are taken from the forward and the others from the backward chain, with ``m`` uniform on
    0, ..., ``N_DRAWS``.
    """
    forward = np.arange(N_DRAWS) < rng.integers(N_DRAWS + 1, size=(n_sets, 1))
    draw = np.where(forward, np.arange(N_DRAWS), N_DRAWS - 1 - np.arange(N_DRAWS))
    return np.arange(n_sets)[:, None], np.where(forward, 0, 1), draw


def run_all(
    sample: Any, keys: jax.Array, rows: jax.Array, start: Any, rng: np.random.Generator | None
) -> np.ndarray:
    """Draws of all data sets by ``sample(key, responses, start, backward)``.

    With ``rng`` the chains start at the truth and give it a random position.
    """
    run = jax.jit(jax.vmap(sample, in_axes=(0, 0, 0, None)), static_argnums=3)
    if rng is None:
        return np.asarray(jax.device_get(run(keys, rows, start, False)))
    keys = jax.vmap(jax.random.split)(keys)
    both = [jax.device_get(run(keys[:, i], rows, start, i == 1)) for i in range(2)]
    drawn: np.ndarray = np.stack(both, axis=1)[random_position(rng, len(rows))]
    return drawn


def sample_higher_order(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    r"""The same for the DINA model with the higher-order distribution of 3 attributes.

    The chain is reversed as for the longitudinal model: given the classes, the draw of the
    intercepts and slopes is reversible, as its steps pick the parameters at random.
    """
    n_sets, (n_items, n_attributes) = args.n_data_sets, Q_THREE.shape
    spec = Model.uniform(DINA(), q_matrix=Q_THREE).with_latent(HigherOrder(slopes=args.slopes))
    design = compile_design(spec)
    prior = _ability_prior(design, GibbsPriors())
    rng = np.random.default_rng(args.seed)
    success = np.stack([ordered_uniform(rng, n_sets, 2) for _ in range(n_items)], axis=1)
    by_class = np.einsum("jlg,rjg->rjl", design.H[:, :, :2], success)
    intercepts = 2 * rng.standard_normal((n_sets, n_attributes))
    slopes = 2 * abs(rng.standard_normal((n_sets, n_attributes)))
    if args.slopes != "free":
        slopes = slopes[:, :1] if args.slopes == "equal" else np.ones((n_sets, 1))
        slopes = np.repeat(slopes, n_attributes, axis=1)
    responses = np.empty((n_sets, N_PERSONS, n_items))
    log_class_probs = np.empty((n_sets, len(design.patterns)))
    for r in range(n_sets):
        joint, log_class_probs[r] = _gibbs.ability_log_probs(intercepts[r], slopes[r], prior)
        _, z = np.divmod(
            rng.choice(joint.size, N_PERSONS, p=np.exp(joint).ravel() / np.exp(joint).sum()),
            joint.shape[1],
        )
        probs = by_class[r][:, z].T
        responses[r] = rng.random(probs.shape) < probs
    one = jnp.asarray(1.0)
    at_truth = args.start == "truth"
    n_slopes = {"free": n_attributes, "equal": 1, "fixed": 0}[args.slopes]

    def make(x: jax.Array) -> _gibbs.Data:
        return _gibbs.Data(
            correct=x,
            incorrect=1 - x,
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=_gibbs.TwoGroupPrior(one, one, one, one),
            class_concentration=one,
            ability=prior,
        )

    def sample(key: jax.Array, x: jax.Array, start: Any, backward: bool) -> jax.Array:
        item_block, latent_block = _gibbs.DINA_ITEMS, _gibbs.HIGHER_ORDER_CLASSES[args.slopes]
        if at_truth:
            item_block = item_block._replace(start=lambda key, data: start[0])
            latent_block = latent_block._replace(start=lambda key, data: start[1])
        if backward:
            item_block = item_block._replace(draw=slip_first)
        out = _gibbs.run_chains(
            key,
            make(x),
            item_block=item_block,
            latent_block=latent_block,
            n_chains=1,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        parts = (
            out.items["guessing"][0],
            1 - out.items["slip"][0],
            out.latent["attribute_intercepts"][0],
            out.latent["attribute_slopes"][0, :, :n_slopes],
            out.loglik[0][:, None],
        )
        return jnp.concatenate(parts, axis=1)

    latent_truth = {
        "attribute_intercepts": intercepts,
        "attribute_slopes": slopes,
        "log_class_probs": log_class_probs,
    }
    start = ({"guessing": success[:, :, 0], "slip": 1 - success[:, :, 1]}, latent_truth)
    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    samples = run_all(sample, keys, jnp.asarray(responses), start, rng if at_truth else None)
    names = [
        *(f"item[{j + 1},{g}]" for g in range(2) for j in range(n_items)),
        *(f"intercept[{k}]" for k in range(n_attributes)),
        *(f"slope[{k}]" for k in range(n_slopes)),
        "loglik",
    ]
    truths, latent_block = (responses, *start), _gibbs.HIGHER_ORDER_CLASSES[args.slopes]
    true_loglik = true_logliks(make, truths, _gibbs.DINA_ITEMS, latent_block)
    truth = [success[:, :, 0], success[:, :, 1], intercepts, slopes[:, :n_slopes], true_loglik]
    return names, np.concatenate(truth, axis=1), samples


def sample_longitudinal(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    r"""The same for the longitudinal DINA model with ``N_TIMES`` time points.

    With ``--start truth`` the truth has a random position in a stationary chain (Besag &
    Clifford, 1989). A sweep draws the paths, the guessing and then the slip probabilities; run
    backwards in time, the chain draws the paths, the slip and then the guessing probabilities.
    """
    n_sets, n_items = args.n_data_sets, len(Q_MATRIX)
    base = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    spec = base.longitudinal(
        times=N_TIMES,
        no_forgetting=["A1"] if args.no_forgetting else False,
        transitions="independent" if args.independent else "unrestricted",
        homogeneous=args.homogeneous,
    )
    design = compile_design(base)
    prior = _transition_prior(spec, design, GibbsPriors())
    patterns, allowed = np.asarray(prior.patterns), np.asarray(prior.allowed)
    can_forget, block = np.asarray(prior.can_forget), np.asarray(prior.block)
    n_blocks, n_classes = len(prior.concentration), design.H.shape[1]
    rng = np.random.default_rng(args.seed)
    success = np.stack([ordered_uniform(rng, n_sets, 2) for _ in range(n_items)], axis=1)
    by_class = np.einsum("jlg,rjg->rjl", design.H[:, :, :2], success)
    initial = rng.dirichlet(np.ones(n_classes), n_sets)
    if args.independent:
        learn = rng.random((n_sets, n_blocks, len(can_forget)))
        forget = np.where(can_forget, rng.random(learn.shape), 0.0)
        mastery = np.where(patterns == 1, 1 - forget[:, :, None], learn[:, :, None])
        mastery = mastery[:, :, :, None]  # P(attribute mastered next), (R, B, L, 1, K)
        transition = np.where(patterns == 1, mastery, 1 - mastery).prod(axis=-1)
    else:
        gamma = np.where(allowed, rng.standard_gamma(1.0, (n_sets, n_blocks, *allowed.shape)), 0.0)
        transition = gamma / gamma.sum(axis=-1, keepdims=True)
    responses = np.empty((n_sets, N_PERSONS, N_TIMES, n_items))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=initial[r])
        for t in range(N_TIMES):
            if t > 0:
                z = np.array([rng.choice(n_classes, p=transition[r, block[t - 1], c]) for c in z])
            probs = by_class[r][:, z].T
            responses[r, :, t] = rng.random(probs.shape) < probs
    one = jnp.asarray(1.0)
    at_truth = args.start == "truth"
    usual_block = _gibbs.INDEPENDENT_ATTRIBUTES if args.independent else _gibbs.MARKOV_CLASSES
    with np.errstate(divide="ignore"):  # forbidden moves
        latent_truth = {
            "log_initial_probs": np.log(initial),
            "log_transition_probs": np.log(transition[:, block]),
        }
        if args.independent:
            latent_truth["log_learning_probs"] = np.log(learn[:, block])
            latent_truth["log_forgetting_probs"] = np.log(forget[:, block])
    start = ({"guessing": success[:, :, 0], "slip": 1 - success[:, :, 1]}, latent_truth)

    def make(x: jax.Array) -> _gibbs.Data:
        return _gibbs.Data(
            correct=x,
            incorrect=1 - x,
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=_gibbs.TwoGroupPrior(one, one, one, one),
            class_concentration=one,
            transitions=prior,
        )

    def sample(key: jax.Array, x: jax.Array, start: Any, backward: bool) -> jax.Array:
        item_block, latent_block = _gibbs.DINA_ITEMS, usual_block
        if at_truth:
            item_block = item_block._replace(start=lambda key, data: start[0])
            latent_block = latent_block._replace(start=lambda key, data: start[1])
        if backward:
            item_block = item_block._replace(draw=slip_first)
        out = _gibbs.run_chains(
            key,
            make(x),
            item_block=item_block,
            latent_block=latent_block,
            n_chains=1,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        latent = {name: jnp.exp(values[0]) for name, values in out.latent.items()}
        if args.independent:
            moves = [latent["log_learning_probs"], latent["log_forgetting_probs"][:, :, can_forget]]
        else:
            moves = [latent["log_transition_probs"][:, :, allowed]]
        parts = (
            out.items["guessing"][0],
            1 - out.items["slip"][0],
            latent["log_initial_probs"],
            *(part[:, :n_blocks].reshape(N_DRAWS, -1) for part in moves),
            out.loglik[0][:, None],
        )
        return jnp.concatenate(parts, axis=1)

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    rows = jnp.asarray(responses.reshape(n_sets, N_PERSONS * N_TIMES, n_items))
    samples = run_all(sample, keys, rows, start, rng if at_truth else None)
    moves = [learn, forget[:, :, can_forget]] if args.independent else [transition[:, :, allowed]]
    truth = np.concatenate(
        [
            success[:, :, 0],
            success[:, :, 1],
            initial,
            *(part.reshape(n_sets, -1) for part in moves),
            true_logliks(make, (rows, *start), _gibbs.DINA_ITEMS, usual_block),
        ],
        axis=1,
    )
    names = [
        *(f"item[{j + 1},{g}]" for g in range(2) for j in range(n_items)),
        *(f"initial[{c}]" for c in range(n_classes)),
    ]
    if args.independent:
        names += [f"learn[{t},{k}]" for t, k in np.ndindex(n_blocks, len(can_forget))]
        names += [f"forget[{t},{k}]" for t in range(n_blocks) for k in np.flatnonzero(can_forget)]
        return [*names, "loglik"], truth, samples
    names += [
        f"transition[{t},{c},{d}]"
        for t, c, d in np.ndindex(n_blocks, n_classes, n_classes)
        if allowed[c, d]
    ]
    return [*names, "loglik"], truth, samples


def pooled_p_value(truth: np.ndarray, samples: np.ndarray, n_replicates: int = 1000) -> float:
    r"""P-value of Fisher's statistic that allows for dependent parameters.

    With :math:`p_k` the p-value of the chi-square test of the ranks of parameter :math:`k`,

    .. math::

        T = -2 \sum_{k=1}^{K} \log p_k .

    :math:`T \sim \chi^2_{2K}` holds for independent parameters only. Let :math:`v_{r0}` be the
    true parameters of data set :math:`r` and :math:`v_{r1}, \dots, v_{rM}` the draws, each a
    vector of all parameters. If the sampler is right and the draws are independent, or the truth
    has a random position in a stationary chain, every :math:`v_{rm}` is equally likely to be the
    truth. So for :math:`b = 1, \dots, B` one :math:`m_r` per data set is drawn uniformly from
    0, ..., M, :math:`T_b` is the statistic with the ranks of :math:`v_{r m_r}` among the other
    values, and

    .. math::

        p = \frac{1 + \#\{b : T_b \ge T\}}{1 + B} .

    The dependence of the parameters is kept, as the vectors stay whole.
    """
    values = np.concatenate([truth[:, None, :], samples], axis=1)  # (sets, 1 + draws, parameters)
    ranks = values.argsort(axis=1).argsort(axis=1) * N_BINS // values.shape[1]
    n_sets, n_values, n_parameters = values.shape
    rng = np.random.default_rng(0)

    def statistic(position: np.ndarray) -> float:
        bins = ranks[np.arange(n_sets), position] + N_BINS * np.arange(n_parameters)
        counts = np.bincount(bins.ravel(), minlength=N_BINS * n_parameters)
        p_values = chisquare(counts.reshape(n_parameters, N_BINS), axis=1).pvalue
        return float(-2 * np.log(p_values).sum())

    observed = statistic(np.zeros(n_sets, dtype=int))
    null = [statistic(rng.integers(n_values, size=n_sets)) for _ in range(n_replicates)]
    return (1 + sum(value >= observed for value in null)) / (1 + n_replicates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    models = (*MODELS, "mcdina", "mc-rdina", "mc-sdt", "q-matrix", "general-q")
    models += ("longitudinal", "higher-order")
    parser.add_argument("--model", choices=models, default="dina")
    parser.add_argument("--n-data-sets", type=int, default=300)
    parser.add_argument("--n-warmup", type=int, default=300)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--start",
        choices=("fit", "truth"),
        default="truth",
        help="start of the chains; ignored by dina, dino, gdina, gdina-free, lcdm and llm",
    )
    parser.add_argument(
        "--relabel", action="store_true", help="mcdina, gdina-free: redraw the labels every sweep"
    )
    parser.add_argument("--n-persons", type=int, default=N_PERSONS, help="mcdina only")
    parser.add_argument(
        "--slopes", choices=("free", "equal", "fixed"), default="free", help="higher-order"
    )
    parser.add_argument("--effects", choices=("free", "equal"), default="free", help="mc-rdina")
    parser.add_argument("--n-attributes", type=int, choices=(2, 3), default=2, help="general-q")
    parser.add_argument("--unconstrained", action="store_true", help="mc-sdt: also d < 0")
    parser.add_argument(
        "--exact", action="store_true", help='logit scale, mc-rdina, mc-sdt: polya_gamma="exact"'
    )
    parser.add_argument(
        "--constraint", choices=("strict", "two_identities"), default="strict", help="q-matrix"
    )
    restrictions = ("no_forgetting", "homogeneous", "independent")
    for name in restrictions:
        parser.add_argument(f"--{name.replace('_', '-')}", action="store_true", help="longitudinal")
    args = parser.parse_args()
    restricted = [name for name in restrictions if getattr(args, name)]
    if restricted and args.model != "longitudinal":
        parser.error("restrictions of the transitions need --model longitudinal")
    if args.relabel and args.model not in ("mcdina", "gdina-free"):
        parser.error("--relabel needs --model mcdina or gdina-free")
    if args.exact and args.model not in (*PRIORS, "mc-rdina", "mc-sdt"):
        parser.error("--exact needs a model with Pólya-Gamma variables")
    begin = time.perf_counter()
    n_sets = args.n_data_sets
    if args.model == "mcdina":
        names, truth, samples = sample_mc_dina(args)
    elif args.model == "longitudinal":
        names, truth, samples = sample_longitudinal(args)
    elif args.model == "higher-order":
        names, truth, samples = sample_higher_order(args)
        restricted = [args.slopes]
    elif args.model == "mc-rdina":
        names, truth, samples = sample_mc_rdina(args)
        restricted = [args.effects]
    elif args.model == "mc-sdt":
        names, truth, samples = sample_mc_sdt(args)
        restricted = ["unconstrained"] * args.unconstrained
    elif args.model == "q-matrix":
        names, truth, samples = sample_q_matrix(args)
        restricted = [args.constraint]
    elif args.model == "general-q":
        names, truth, samples = sample_general_q(args)
    else:
        names, truth, samples = sample_binary(args)
    ranks = (samples < truth[:, None, :]).sum(axis=1)  # 0, ..., N_DRAWS
    p_values = []
    for i, name in enumerate(names):
        counts = np.bincount(ranks[:, i] * N_BINS // (N_DRAWS + 1), minlength=N_BINS)
        p_values.append(chisquare(counts).pvalue)
        print(f"{name:16s} mean rank {ranks[:, i].mean():5.1f} (49.5)  p {p_values[-1]:.3f}")
    fisher = chi2.sf(-2 * np.log(p_values).sum(), 2 * len(p_values))
    print(
        f"{' '.join([args.model, *restricted])}{' relabelled' * args.relabel}"
        f"{' exact' * args.exact}, "
        f"seed {args.seed}: {n_sets} data sets, "
        f"smallest p {min(p_values):.3f} of {len(p_values)}, "
        f"Fisher's combined p {fisher:.3f} (allowing for dependence "
        f"{pooled_p_value(truth, samples):.3f}), uniformity of the p-values (KS) "
        f"{kstest(p_values, 'uniform').pvalue:.3f}; {time.perf_counter() - begin:.0f} s"
    )


def sample_binary(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Names, true values (sets, parameters) and draws (sets, draws, parameters)."""
    n_sets = args.n_data_sets
    is_gdina, is_logit = args.model.startswith("gdina"), args.model in PRIORS
    spec = Model.uniform(MODELS[args.model], q_matrix=Q_THREE if is_gdina or is_logit else Q_MATRIX)
    design = compile_design(spec)
    n_items, n_classes, n_groups = design.H.shape
    rng = np.random.default_rng(args.seed)

    exists = design.H.any(axis=1)
    one = jnp.asarray(1.0)
    if is_logit:
        item_block = _gibbs.EXACT_LOGIT_ITEMS if args.exact else _gibbs.LOGIT_ITEMS
        item_prior = _logit_prior(design, PRIORS[args.model])
        exists = np.asarray(design.mask, dtype=bool)
        item_truth = np.stack(
            [normal_coefficients(rng, n_sets, item_prior, j) for j in range(n_items)], axis=1
        )
        by_class = expit(np.einsum("jlp,rjp->rjl", item_prior.design, item_truth))
    else:
        item_block = _gibbs.GROUP_ITEMS if is_gdina else _gibbs.DINA_ITEMS
        item_prior = (
            _group_prior(spec, design, GibbsPriors())
            if is_gdina
            else _gibbs.TwoGroupPrior(one, one, one, one)
        )
        item_truth = np.zeros((n_sets, n_items, n_groups))
        for j, size in enumerate(exists.sum(axis=1)):
            item_truth[:, j, :size] = (
                rng.random((n_sets, size))
                if args.model == "gdina-free"
                else ordered_uniform(rng, n_sets, size)
            )
        by_class = np.einsum("jlg,rjg->rjl", design.H, item_truth)
    relabelling = _relabelling(spec, design, item_prior) if args.relabel else None
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    responses = np.empty((n_sets, N_PERSONS, n_items))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=class_probs[r])
        success = by_class[r][:, z].T
        responses[r] = rng.random(success.shape) < success

    def make(x: jax.Array) -> _gibbs.Data:
        return _gibbs.Data(
            correct=x,
            incorrect=1 - x,
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=item_prior,
            class_concentration=one,
            relabelling=relabelling,
        )

    def sample(key: jax.Array, x: jax.Array) -> tuple[jax.Array, ...]:
        out = _gibbs.run_chains(
            key,
            make(x),
            item_block=item_block,
            latent_block=_gibbs.SATURATED_CLASSES,
            n_chains=1,
            n_warmup=args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        items = out.items
        if is_logit:
            values = items["item_params"][0]
        elif is_gdina:
            values = items["success_probs"][0]
        else:
            values = jnp.stack([items["guessing"][0], 1 - items["slip"][0]], axis=-1)
        classes, loglik = jnp.exp(out.latent["log_class_probs"][0]), out.loglik[0][:, None]
        return values[:, exists], classes, loglik

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    draws = jax.device_get(jax.jit(jax.vmap(sample))(keys, jnp.asarray(responses)))
    names = [
        *(f"item[{j + 1},{g}]" for j, g in zip(*np.nonzero(exists), strict=True)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
        "loglik",
    ]
    if is_logit:
        true_items = {"item_params": item_truth}
    elif is_gdina:  # the probabilities of groups that do not exist have no effect
        true_items = {"success_probs": np.where(exists, item_truth, 0.5)}
    else:
        true_items = {"guessing": item_truth[:, :, 0], "slip": 1 - item_truth[:, :, 1]}
    truths = (responses, true_items, {"log_class_probs": np.log(class_probs)})
    true_loglik = true_logliks(make, truths, item_block, _gibbs.SATURATED_CLASSES)
    truth = np.concatenate([item_truth[:, exists], class_probs, true_loglik], axis=1)
    samples = np.concatenate(draws, axis=2)
    return names, truth, samples


if __name__ == "__main__":
    main()
