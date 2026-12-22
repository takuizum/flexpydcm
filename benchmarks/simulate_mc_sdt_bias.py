r"""Bias of the discrimination ``d`` of ``fit_mc_sdt`` by test length.

Responses of 1500 persons to items of 4 options are drawn from the softmax MC-SDT model
(DeCarlo, 2021) with :math:`\lambda_i \sim \mathrm{Beta}(2, 2)`,
:math:`b_{jh} \sim \mathcal{N}(0, 0.5^2)` and :math:`d_j \sim U(1.5, 3)`, 5 data sets per test
length, and fitted with the default priors. Prints the mean of estimate minus true ``d``, and
its range over the data sets.

Run with ``uv run python benchmarks/simulate_mc_sdt_bias.py`` (about a minute).
"""

from __future__ import annotations

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import VB, fit_mc_sdt  # noqa: E402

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


def main() -> None:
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
