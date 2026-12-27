"""Posterior predictive checks of the DINA model over repeated data sets.

Simulates DINA data (500 persons, 14 items, 3 attributes, guessing and slip 0.2), fits the right
Q-matrix and one in which item 7 has a wrong attribute, and prints how often the p-values are
extreme: the overall p-value below 0.05, and for the pairs the share outside (0.025, 0.975).

    uv run python benchmarks/simulate_gibbs_predictive_checks.py --seed 0

About two minutes for 40 data sets.
"""

from __future__ import annotations

import argparse
import warnings

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, Model, simulate  # noqa: E402
from flexpydcm.experimental import fit_gibbs  # noqa: E402

SINGLE, PAIRS = np.eye(3, dtype=int), 1 - np.eye(3, dtype=int)
Q_MATRIX = np.vstack([SINGLE, SINGLE, PAIRS, PAIRS, np.ones((2, 3), dtype=int)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-data-sets", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    wrong = Q_MATRIX.copy()
    wrong[6] = [1, 0, 0]  # needs attributes 2 and 3
    true_model = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    for name, q_matrix in (("right Q-matrix", Q_MATRIX), ("wrong Q-matrix", wrong)):
        overall, extreme, item = [], [], []
        for r in range(args.n_data_sets):
            seed = 1000 * args.seed + r
            data = simulate(true_model, 500, guessing=0.2, slip=0.2, seed=seed).responses
            key = jax.random.key(seed)
            result = fit_gibbs(
                Model.uniform(DINA(), q_matrix=q_matrix),
                data,
                key=key,
                n_chains=2,
                n_warmup=200,
                n_draws=200,
            )
            check = result.posterior_predictive_check(data, key=key, n_replicates=200)
            overall.append(check.overall["ppp_log_odds_ratio"])
            extreme.append(1 - check.pairs["ppp_log_odds_ratio"].between(0.025, 0.975).mean())
            item.append(check.items["ppp_max_z_log_odds_ratio"][6])
        values = np.array(overall)
        print(
            f"{name}, seed {args.seed}, {len(values)} data sets: overall p < 0.05 in "
            f"{(values < 0.05).mean():.3f} (range {values.min():.3f}-{values.max():.3f}); extreme "
            f"pairs {np.mean(extreme):.3f}; item 7 p < 0.05 in {(np.array(item) < 0.05).mean():.3f}"
        )


if __name__ == "__main__":
    main()
