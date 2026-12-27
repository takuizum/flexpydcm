r"""Simulation-based calibration of the Gibbs samplers (Talts et al., 2018).

Parameters are drawn from the priors (the success probabilities of the groups of an item uniform
under the monotonicity constraint, for DINA and DINO :math:`g < 1 - s`; :math:`\pi \sim
\mathrm{Dir}(1)`), responses of 100 persons to 6 items with 2 attributes (3 for G-DINA, with items
that require one, two and three of them) from the model, and the posterior is sampled with one
chain. If the sampler is right, the rank of the true value among the 99 kept draws is uniform on
0, ..., 99 for every parameter. Prints a chi-square test of uniformity (20 bins) per parameter;
the smallest p-value should not be far below 1 / the number of parameters, and the test pooled
over the parameters should not reject.

    uv run python benchmarks/simulate_gibbs_sbc.py --model dina
    uv run python benchmarks/simulate_gibbs_sbc.py --model dino
    uv run python benchmarks/simulate_gibbs_sbc.py --model gdina

About a minute each (G-DINA: three to four).
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2, chisquare, kstest

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, DINO, GDINA, Model  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402
from flexpydcm.experimental import GibbsPriors, _gibbs  # noqa: E402
from flexpydcm.experimental.gibbs import _group_prior  # noqa: E402

Q_MATRIX = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
Q_THREE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1]])
MODELS = {"dina": DINA(), "dino": DINO(), "gdina": GDINA(monotone=True)}
N_PERSONS, N_DRAWS, N_BINS = 100, 99, 20


def ordered_uniform(rng: np.random.Generator, n: int, n_groups: int) -> np.ndarray:
    """Uniform draws under the monotonicity constraint of one item, by rejection."""
    groups = np.arange(n_groups)
    low, high = np.nonzero((groups[:, None] & ~groups[None, :]) == 0)
    kept: list[np.ndarray] = []
    while sum(map(len, kept)) < n:  # 1 in 840 is kept for three attributes
        values = rng.random((200_000, n_groups))
        kept.append(values[(values[:, low] <= values[:, high]).all(axis=1)])
    return np.concatenate(kept)[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), default="dina")
    parser.add_argument("--n-data-sets", type=int, default=300)
    parser.add_argument("--n-warmup", type=int, default=300)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    begin = time.perf_counter()
    n_sets = args.n_data_sets
    is_gdina = args.model == "gdina"
    spec = Model.uniform(MODELS[args.model], q_matrix=Q_THREE if is_gdina else Q_MATRIX)
    design = compile_design(spec)
    n_items, n_classes, n_groups = design.H.shape
    rng = np.random.default_rng(args.seed)

    exists = design.H.any(axis=1)
    success_probs = np.zeros((n_sets, n_items, n_groups))
    for j, size in enumerate(exists.sum(axis=1)):
        success_probs[:, j, :size] = ordered_uniform(rng, n_sets, size)
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    by_class = np.einsum("jlg,rjg->rjl", design.H, success_probs)
    responses = np.empty((n_sets, N_PERSONS, n_items))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=class_probs[r])
        success = by_class[r][:, z].T
        responses[r] = rng.random(success.shape) < success

    one = jnp.asarray(1.0)
    item_block = _gibbs.GROUP_ITEMS if is_gdina else _gibbs.DINA_ITEMS
    item_prior = (
        _group_prior(spec, design, GibbsPriors())
        if is_gdina
        else _gibbs.TwoGroupPrior(one, one, one, one)
    )

    def sample(key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        data = _gibbs.Data(
            correct=x,
            incorrect=1 - x,
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=item_prior,
            class_concentration=one,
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
        success = (
            items["success_probs"][0]
            if is_gdina
            else jnp.stack([items["guessing"][0], 1 - items["slip"][0]], axis=-1)
        )
        return success[:, exists], jnp.exp(out.latent["log_class_probs"][0])

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    draws = jax.device_get(jax.jit(jax.vmap(sample))(keys, jnp.asarray(responses)))
    names = [
        *(f"success[{j + 1},{g}]" for j, g in zip(*np.nonzero(exists), strict=True)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
    ]
    truth = np.concatenate([success_probs[:, exists], class_probs], axis=1)
    samples = np.concatenate(draws, axis=2)
    ranks = (samples < truth[:, None, :]).sum(axis=1)  # 0, ..., N_DRAWS
    p_values = []
    for i, name in enumerate(names):
        counts = np.bincount(ranks[:, i] * N_BINS // (N_DRAWS + 1), minlength=N_BINS)
        p_values.append(chisquare(counts).pvalue)
        print(f"{name:16s} mean rank {ranks[:, i].mean():5.1f} (49.5)  p {p_values[-1]:.3f}")
    fisher = chi2.sf(-2 * np.log(p_values).sum(), 2 * len(p_values))
    print(
        f"{args.model}, seed {args.seed}: {n_sets} data sets, "
        f"smallest p {min(p_values):.3f} of {len(p_values)}, "
        f"Fisher's combined p {fisher:.3f}, uniformity of the p-values (KS) "
        f"{kstest(p_values, 'uniform').pvalue:.3f}; {time.perf_counter() - begin:.0f} s"
    )


if __name__ == "__main__":
    main()
