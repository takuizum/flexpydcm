"""Posterior predictive checks of the DINA model over repeated data sets.

Simulates DINA data (500 persons, 14 items, 3 attributes, guessing and slip 0.2), fits the right
Q-matrix and one in which item 7 has a wrong attribute, and prints how often the p-values are
extreme: the overall p-value below 0.05, and for the pairs the share outside (0.025, 0.975).

    uv run python benchmarks/simulate_gibbs_predictive_checks.py --seed 0
    uv run python benchmarks/simulate_gibbs_predictive_checks.py --longitudinal

With ``--longitudinal`` the persons answer the items at three time points and learn attributes in
between and never forget them, which the models know (``no_forgetting=True``). In the third condition
item 1 gets easier at the last time point (success probabilities 0.4 and 0.9), against the invariant
item parameters of the model. The last two have the right Q-matrix and unrestricted transitions, with
the Dirichlet concentrations 1 (the default) and 0.1: with 8 classes a uniform prior of every row
makes the classes less stable over time than they are. About two minutes for 40 data sets,
longitudinal fifteen.
"""

from __future__ import annotations

import argparse
import warnings

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, DirichletPrior, Model, simulate  # noqa: E402
from flexpydcm.experimental import GibbsPriors, fit_gibbs  # noqa: E402

SINGLE, PAIRS = np.eye(3, dtype=int), 1 - np.eye(3, dtype=int)
Q_MATRIX = np.vstack([SINGLE, SINGLE, PAIRS, PAIRS, np.ones((2, 3), dtype=int)])


def simulate_learners(seed: int, *, drift: bool) -> np.ndarray:
    """Responses at three time points, (500, 42); an attribute is learned with probability 0.3."""
    rng = np.random.default_rng(seed)
    mastered = rng.random((500, 3)) < 0.4
    columns = []
    for t in range(3):
        if t > 0:
            mastered = mastered | (rng.random((500, 3)) < 0.3)
        able = mastered @ Q_MATRIX.T == Q_MATRIX.sum(axis=1)
        probs = np.where(able, 0.8, 0.2)
        if drift and t == 2:
            probs[:, 0] = np.where(able[:, 0], 0.9, 0.4)
        columns.append(rng.random(probs.shape) < probs)
    return np.concatenate(columns, axis=1).astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-data-sets", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--longitudinal", action="store_true")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    wrong = Q_MATRIX.copy()
    wrong[6] = [1, 0, 0]  # needs attributes 2 and 3
    true_model = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    conditions = [("right Q-matrix", Q_MATRIX), ("wrong Q-matrix", wrong)]
    if args.longitudinal:
        conditions += [
            ("item 1 gets easier", Q_MATRIX),
            ("unrestricted, Dir(1)", Q_MATRIX),
            ("unrestricted, Dir(0.1)", Q_MATRIX),
        ]
    for name, q_matrix in conditions:
        overall, extreme, item, drifted = [], [], [], []
        for r in range(args.n_data_sets):
            seed = 1000 * args.seed + r
            model = Model.uniform(DINA(), q_matrix=q_matrix)
            if args.longitudinal:
                model = model.longitudinal(times=3, no_forgetting="unrestricted" not in name)
                data = simulate_learners(seed, drift=name.startswith("item 1"))
            else:
                data = simulate(true_model, 500, guessing=0.2, slip=0.2, seed=seed).responses
            key = jax.random.key(seed)
            result = fit_gibbs(
                model,
                data,
                key=key,
                n_chains=2,
                n_warmup=200,
                n_draws=200,
                priors=GibbsPriors(transitions=DirichletPrior(0.1 if "0.1" in name else 1.0)),
            )
            check = result.posterior_predictive_check(data, key=key, n_replicates=200)
            overall.append(check.overall["ppp_log_odds_ratio"])
            extreme.append(1 - check.pairs["ppp_log_odds_ratio"].between(0.025, 0.975).mean())
            item.append(check.items["ppp_max_z_log_odds_ratio"][6])
            if args.longitudinal:
                drifted.append(check.items["ppp_proportion"][28])
        values = np.array(overall)
        print(
            f"{name}, seed {args.seed}, {len(values)} data sets: overall p < 0.05 in "
            f"{(values < 0.05).mean():.3f} (range {values.min():.3f}-{values.max():.3f}); extreme "
            f"pairs {np.mean(extreme):.3f}; item 7 p < 0.05 in {(np.array(item) < 0.05).mean():.3f}"
            + (
                f"; proportion of item 1 at time 3 p < 0.025 in "
                f"{(np.array(drifted) < 0.025).mean():.3f}"
                if drifted
                else ""
            )
        )


if __name__ == "__main__":
    main()
