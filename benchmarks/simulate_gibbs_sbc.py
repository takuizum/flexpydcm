r"""Simulation-based calibration of the DINA and DINO Gibbs sampler (Talts et al., 2018).

Parameters are drawn from the priors (:math:`g, s` uniform on :math:`g < 1 - s`,
:math:`\pi \sim \mathrm{Dir}(1)`), responses of 100 persons to 6 items with 2 attributes from the
model, and the posterior is sampled with one chain. If the sampler is right, the rank of the
true value among the 99 kept draws is uniform on 0, ..., 99 for every parameter. Prints a
chi-square test of uniformity (20 bins) per parameter; with 16 parameters per model the
smallest p-value should not be far below 1/16, and the test pooled over the parameters should
not reject.

    uv run python benchmarks/simulate_gibbs_sbc.py --model dina
    uv run python benchmarks/simulate_gibbs_sbc.py --model dino

About a minute each.
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2, chisquare, kstest

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, DINO, Model  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402
from flexpydcm.experimental import _gibbs  # noqa: E402

Q_MATRIX = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
N_PERSONS, N_DRAWS, N_BINS = 100, 99, 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("dina", "dino"), default="dina")
    parser.add_argument("--n-data-sets", type=int, default=300)
    parser.add_argument("--n-warmup", type=int, default=300)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    begin = time.perf_counter()
    n_sets = args.n_data_sets
    item_model = DINA() if args.model == "dina" else DINO()
    design = compile_design(Model.uniform(item_model, q_matrix=Q_MATRIX))
    n_items, n_classes = design.H.shape[:2]
    rng = np.random.default_rng(args.seed)

    # The uniform distribution on the triangle g + s < 1, by reflection of the unit square.
    pair = rng.random((n_sets, n_items, 2))
    pair = np.where(pair.sum(axis=2, keepdims=True) > 1, 1 - pair, pair)
    guessing, slip = pair[..., 0], pair[..., 1]
    class_probs = rng.dirichlet(np.ones(n_classes), n_sets)
    able = design.H[:, :, 1]
    responses = np.empty((n_sets, N_PERSONS, n_items))
    for r in range(n_sets):
        z = rng.choice(n_classes, N_PERSONS, p=class_probs[r])
        success = np.where(able[:, z] == 1, 1 - slip[r][:, None], guessing[r][:, None]).T
        responses[r] = rng.random(success.shape) < success

    one = jnp.asarray(1.0)

    def sample(key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        data = _gibbs.Data(
            correct=x,
            incorrect=1 - x,
            H=jnp.asarray(design.H),
            class_mask=jnp.asarray(design.class_mask),
            item_prior=_gibbs.TwoGroupPrior(one, one, one, one),
            class_concentration=one,
        )
        out = _gibbs.run_chains(
            key,
            data,
            item_block=_gibbs.DINA_ITEMS,
            latent_block=_gibbs.SATURATED_CLASSES,
            n_chains=1,
            n_warmup=args.n_warmup,
            n_draws=N_DRAWS,
            thin=args.thin,
            store_classes=False,
        )
        return (
            out.items["guessing"][0],
            out.items["slip"][0],
            jnp.exp(out.latent["log_class_probs"][0]),
        )

    keys = jax.random.split(jax.random.key(args.seed), n_sets)
    draws = jax.device_get(jax.jit(jax.vmap(sample))(keys, jnp.asarray(responses)))
    names = [
        *(f"guessing[{j + 1}]" for j in range(n_items)),
        *(f"slip[{j + 1}]" for j in range(n_items)),
        *(f"class_probs[{c}]" for c in range(n_classes)),
    ]
    truth = np.concatenate([guessing, slip, class_probs], axis=1)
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
