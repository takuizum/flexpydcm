r"""Bias of the discrimination ``d`` of ``fit_mc_sdt`` by test length.

Responses of 1500 persons to items of 4 options are drawn from the softmax MC-SDT model
(DeCarlo, 2021) with :math:`\lambda_i \sim \mathrm{Beta}(2, 2)`,
:math:`b_{jh} \sim \mathcal{N}(0, 0.5^2)` and :math:`d_j \sim U(1.5, 3)`, 5 data sets per test
length, and fitted with the default priors. Prints the mean of estimate minus true ``d``, and
its range over the data sets.

Run with ``uv run python benchmarks/simulate_mc_sdt_bias.py`` (about a minute). With ``--gibbs``
it does the same for the posterior means of ``fit_mc_sdt_gibbs`` with up to 30 items (hours), with
the default uniform prior of the abilities and with the distribution they are drawn from,
Beta(2, 2). ``--n-sweeps``, ``--n-items`` and ``--matching-prior`` run a part of it with longer
chains.
"""

from __future__ import annotations

import argparse
import warnings

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import VB, BetaPrior, fit_mc_sdt  # noqa: E402
from flexpydcm.experimental import ExperimentalWarning, fit_mc_sdt_gibbs  # noqa: E402

N_PERSONS, N_OPTIONS, N_DATA_SETS = 1500, 4, 5
TEST_LENGTHS = (8, 15, 30, 60)


def simulate(n_items: int, seed: int) -> tuple[pd.DataFrame, dict[str, int], np.ndarray]:
    """Draw responses (option 1 is the key); return the data, the keys and the true ``d``."""
    rng = np.random.default_rng(seed)
    ability = rng.beta(2, 2, N_PERSONS)
    d = rng.uniform(1.5, 3.0, n_items)
    columns = {}
    for j in range(n_items):
        known = rng.random(N_PERSONS) < ability
        utility = np.tile(np.append(0.0, rng.normal(0, 0.5, N_OPTIONS - 1)), (N_PERSONS, 1))
        utility[:, 0] += d[j] * known
        # the largest utility plus Gumbel noise is a draw from the softmax
        columns[f"i{j + 1}"] = (utility + rng.gumbel(size=utility.shape)).argmax(axis=1) + 1
    return pd.DataFrame(columns), dict.fromkeys(columns, 1), d


def gibbs(test_lengths: list[int], priors: list[BetaPrior], n_sweeps: int) -> None:
    """Posterior means from two chains of ``n_sweeps`` discarded and ``n_sweeps`` kept sweeps."""
    warnings.simplefilter("ignore", ExperimentalWarning)
    for n_items in test_lengths:
        for prior in priors:
            bias, z = [], []
            for seed in range(N_DATA_SETS):
                data, keys, d = simulate(n_items, seed)
                table = fit_mc_sdt_gibbs(
                    data,
                    keys=keys,
                    key=jax.random.key(seed),
                    n_chains=2,
                    n_warmup=n_sweeps,
                    n_draws=n_sweeps,
                    ability_prior=prior,
                ).summary()
                drawn = table.loc["item_params"].filter(like="discrimination", axis=0)
                error = drawn["mean"].to_numpy() - d
                bias.append(float(error.mean()))
                z.append(error / drawn["sd"].to_numpy())
                rhat = table["rhat"].max()
                print(f"  {n_items} items, {prior}, seed {seed}: {bias[-1]:.2f}, R-hat {rhat:.3f}")
            print(
                f"{n_items:3d} items, {prior}: bias {np.mean(bias):.2f} "
                f"({min(bias):.2f} to {max(bias):.2f}), root mean square of error / sd "
                f"{np.sqrt(np.mean(np.concatenate(z) ** 2)):.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gibbs", action="store_true")
    parser.add_argument("--n-sweeps", type=int, default=500)
    parser.add_argument("--n-items", type=int, nargs="+", default=TEST_LENGTHS[:3])
    parser.add_argument("--matching-prior", action="store_true", help="only Beta(2, 2)")
    args = parser.parse_args()
    if args.gibbs:
        priors = [BetaPrior(1, 1), BetaPrior(2, 2)][args.matching_prior :]
        gibbs(args.n_items, priors, args.n_sweeps)
        return
    method = VB(tol=1e-4, max_iter=5000)
    for n_items in TEST_LENGTHS:
        for inference in ("collapsed", "mean_field"):
            bias = []
            for seed in range(N_DATA_SETS):
                data, keys, d = simulate(n_items, seed)
                result = fit_mc_sdt(data, keys=keys, inference=inference, method=method)
                assert result.converged
                estimates = result.parameters.query("param == 'discrimination'")["mean"]
                bias.append(float(np.mean(estimates.to_numpy() - d)))
            print(
                f"{n_items:3d} items, {inference:10s}: bias {np.mean(bias):.2f} "
                f"({min(bias):.2f} to {max(bias):.2f})"
            )


if __name__ == "__main__":
    main()
