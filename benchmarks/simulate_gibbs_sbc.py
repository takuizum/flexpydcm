r"""Simulation-based calibration of the Gibbs samplers (Talts et al., 2018).

Parameters are drawn from the priors (the success probabilities of the groups of an item uniform
under the monotonicity constraint, for DINA and DINO :math:`g < 1 - s`; the coefficients of the
items on the logit scale normal, truncated to the constraint for the G-DINA model with the logit
link (``lcdm``) and with positive effects a priori for the LLM, whose posterior would otherwise
have modes with exchanged classes; :math:`\pi \sim \mathrm{Dir}(1)`), responses of 100 persons to
6 items with 2 attributes (3 except for DINA and DINO, with items that require one, two and three
of them) from the model, and the posterior is sampled with one chain. If the sampler is right, the
rank of the true value among the 99 kept draws is uniform on 0, ..., 99 for every parameter.
Prints a chi-square test of uniformity (20 bins) per parameter; the smallest p-value should not be
far below 1 / the number of parameters, and the test pooled over the parameters should not reject.

    uv run python benchmarks/simulate_gibbs_sbc.py --model dina
    uv run python benchmarks/simulate_gibbs_sbc.py --model dino
    uv run python benchmarks/simulate_gibbs_sbc.py --model gdina
    uv run python benchmarks/simulate_gibbs_sbc.py --model lcdm --n-data-sets 200
    uv run python benchmarks/simulate_gibbs_sbc.py --model llm --n-data-sets 200
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --no-forgetting
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --homogeneous
    uv run python benchmarks/simulate_gibbs_sbc.py --model longitudinal --independent
    uv run python benchmarks/simulate_gibbs_sbc.py --model gdina-free --relabel
    uv run python benchmarks/simulate_gibbs_sbc.py --model mcdina --start fit --relabel
    uv run python benchmarks/simulate_gibbs_sbc.py --model mcdina
    uv run python benchmarks/simulate_gibbs_sbc.py --model mcdina --start fit \
        --n-persons 5 --thin 40

``longitudinal`` is the DINA model at three time points, with the initial class proportions and
every row of the two transition matrices from Dir(1); its transitions can be restricted:
``--no-forgetting`` of the first attribute, ``--homogeneous`` and ``--independent`` (uniform
learning and forgetting probabilities), in any combination. ``gdina-free`` is the G-DINA model
without the monotonicity constraint, whose posterior has modes with other labels of the classes,
like that of the MC-DINA model. About a minute each (G-DINA, lcdm, llm and longitudinal: three to
seven; with ``--relabel`` up to ten).
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, chisquare, kstest

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, DINO, GDINA, LLM, Model, NormalPrior  # noqa: E402
from flexpydcm._data import expand_responses  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402
from flexpydcm.experimental import GibbsPriors, _gibbs  # noqa: E402
from flexpydcm.experimental.gibbs import (  # noqa: E402
    _group_prior,
    _logit_prior,
    _option_prior,
    _option_probs,
    _relabelling,
    _transition_prior,
)

Q_MATRIX = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
Q_THREE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1]])
MODELS = {"dina": DINA(), "dino": DINO(), "gdina": GDINA(monotone=True)}
MODELS |= {"gdina-free": GDINA()}
MODELS |= {"lcdm": GDINA(link="logit", monotone=True), "llm": LLM()}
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
}
N_PERSONS, N_DRAWS, N_BINS = 100, 99, 20
N_TIMES = 3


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

    def sample(
        key: jax.Array, x: tuple[jax.Array, jax.Array], steps: jax.Array, classes: jax.Array
    ) -> tuple[Any, Any]:
        item_block, latent_block = _gibbs.OPTION_ITEMS, _gibbs.SATURATED_CLASSES
        if at_truth:
            item_block = item_block._replace(start=lambda key, data: {"success_probs": steps})
            latent_block = latent_block._replace(
                start=lambda key, data: {"log_class_probs": jnp.log(classes)}
            )
        out = _gibbs.run_chains(
            key,
            _gibbs.Data(
                correct=x[0],
                incorrect=x[1],
                H=jnp.asarray(design.H),
                class_mask=jnp.asarray(design.class_mask),
                item_prior=prior,
                class_concentration=jnp.asarray(1.0),
                relabelling=relabelling,
            ),
            item_block=item_block,
            latent_block=latent_block,
            n_chains=2 if at_truth else 1,
            n_warmup=0 if at_truth else args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        return out.items["success_probs"], jnp.exp(out.latent["log_class_probs"])

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    steps, drawn_classes = jax.device_get(
        jax.jit(jax.vmap(sample))(keys, (correct, incorrect), true_steps, class_probs)
    )
    if at_truth:  # the truth at a random position of a chain running in both directions
        forward = np.arange(N_DRAWS) < rng.integers(N_DRAWS + 1, size=(n_sets, 1))
        rows = np.arange(n_sets)[:, None]
        chain = np.where(forward, 0, 1)
        draw = np.where(forward, np.arange(N_DRAWS), N_DRAWS - 1 - np.arange(N_DRAWS))
        steps, drawn_classes = steps[rows, chain, draw], drawn_classes[rows, chain, draw]
    else:
        steps, drawn_classes = steps[:, 0], drawn_classes[:, 0]
    exists = np.isfinite(options[0])
    for j, row in enumerate(first):  # 1 minus the others: it would count twice in the pooled test
        exists[j, :, design.n_options(row) - 1] = False
    names = [
        *(f"option[{j + 1},{g},{h}]" for j, g, h in zip(*np.nonzero(exists), strict=True)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
    ]
    truth = np.concatenate([options[:, exists], class_probs], axis=1)
    samples = np.concatenate([_option_probs(design, steps)[..., exists], drawn_classes], axis=2)
    return names, truth, samples


def sample_longitudinal(args: argparse.Namespace) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the longitudinal DINA model with ``N_TIMES`` time points."""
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

    def sample(key: jax.Array, x: jax.Array) -> jax.Array:
        out = _gibbs.run_chains(
            key,
            _gibbs.Data(
                correct=x,
                incorrect=1 - x,
                H=jnp.asarray(design.H),
                class_mask=jnp.asarray(design.class_mask),
                item_prior=_gibbs.TwoGroupPrior(one, one, one, one),
                class_concentration=one,
                transitions=prior,
            ),
            item_block=_gibbs.DINA_ITEMS,
            latent_block=(
                _gibbs.INDEPENDENT_ATTRIBUTES if args.independent else _gibbs.MARKOV_CLASSES
            ),
            n_chains=1,
            n_warmup=args.n_warmup,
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
        )
        return jnp.concatenate(parts, axis=1)

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    rows = jnp.asarray(responses.reshape(n_sets, N_PERSONS * N_TIMES, n_items))
    samples = jax.device_get(jax.jit(jax.vmap(sample))(keys, rows))
    moves = [learn, forget[:, :, can_forget]] if args.independent else [transition[:, :, allowed]]
    truth = np.concatenate(
        [
            success[:, :, 0],
            success[:, :, 1],
            initial,
            *(part.reshape(n_sets, -1) for part in moves),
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
        return names, truth, samples
    names += [
        f"transition[{t},{c},{d}]"
        for t, c, d in np.ndindex(n_blocks, n_classes, n_classes)
        if allowed[c, d]
    ]
    return names, truth, samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "mcdina", "longitudinal"), default="dina")
    parser.add_argument("--n-data-sets", type=int, default=300)
    parser.add_argument("--n-warmup", type=int, default=300)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--start", choices=("fit", "truth"), default="truth", help="mcdina: start of the chains"
    )
    parser.add_argument(
        "--relabel", action="store_true", help="mcdina, gdina-free: redraw the labels every sweep"
    )
    parser.add_argument("--n-persons", type=int, default=N_PERSONS, help="mcdina only")
    restrictions = ("no_forgetting", "homogeneous", "independent")
    for name in restrictions:
        parser.add_argument(f"--{name.replace('_', '-')}", action="store_true", help="longitudinal")
    args = parser.parse_args()
    restricted = [name for name in restrictions if getattr(args, name)]
    if restricted and args.model != "longitudinal":
        parser.error("restrictions of the transitions need --model longitudinal")
    if args.relabel and args.model not in ("mcdina", "gdina-free"):
        parser.error("--relabel needs --model mcdina or gdina-free")
    begin = time.perf_counter()
    n_sets = args.n_data_sets
    if args.model == "mcdina":
        names, truth, samples = sample_mc_dina(args)
    elif args.model == "longitudinal":
        names, truth, samples = sample_longitudinal(args)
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
        f"{' '.join([args.model, *restricted])}{' relabelled' * args.relabel}, "
        f"seed {args.seed}: {n_sets} data sets, "
        f"smallest p {min(p_values):.3f} of {len(p_values)}, "
        f"Fisher's combined p {fisher:.3f}, uniformity of the p-values (KS) "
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
        item_block, item_prior = _gibbs.LOGIT_ITEMS, _logit_prior(design, PRIORS[args.model])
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

    def sample(key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        data = _gibbs.Data(
            correct=x,
            incorrect=1 - x,
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=item_prior,
            class_concentration=one,
            relabelling=relabelling,
        )
        out = _gibbs.run_chains(
            key,
            data,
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
        return values[:, exists], jnp.exp(out.latent["log_class_probs"][0])

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    draws = jax.device_get(jax.jit(jax.vmap(sample))(keys, jnp.asarray(responses)))
    names = [
        *(f"item[{j + 1},{g}]" for j, g in zip(*np.nonzero(exists), strict=True)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
    ]
    truth = np.concatenate([item_truth[:, exists], class_probs], axis=1)
    samples = np.concatenate(draws, axis=2)
    return names, truth, samples


if __name__ == "__main__":
    main()
