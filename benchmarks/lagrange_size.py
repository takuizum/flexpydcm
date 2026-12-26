"""Rejection rates of the score tests of item models when the DINA model holds.

``FitResult.lagrange(release="item_model")`` over simulated samples; the derivatives are compiled
once, so that a thousand samples take about a minute.

    uv run python benchmarks/lagrange_size.py --persons 500 --replications 1000
"""

import argparse
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from flexpydcm import DINA, EM, Model, fit, simulate
from flexpydcm._core import MIN_CLASS_PROBABILITY
from flexpydcm._problem import build_problem
from flexpydcm.lagrange import _item_model_tests, released_directions, score_statistic

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)


def p_values(n_persons: int, n_replications: int) -> dict[str, np.ndarray]:
    """P-values of all tests, by the information used."""
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    values: dict[str, list[float]] = {"opg": [], "hessian": []}
    derivatives = None
    for seed in range(1000, 1000 + n_replications):
        data = simulate(spec, n_persons, seed=seed).responses
        result = fit(spec, data, method=EM(tol=1e-5), se=None)
        released, tests = _item_model_tests(result, None)
        # The same reference class (the first) in every sample, so that nothing is recompiled.
        parameterization = replace(
            released.parameterization, references=np.array([0]), others=np.arange(1, 8)[None]
        )
        latent = result._latent_params
        log_odds = np.maximum(latent[1:], np.log(MIN_CLASS_PROBABILITY)) - latent[0]
        theta = np.concatenate([released.theta[: parameterization.n_item_params], log_odds])
        problem = build_problem(released.design, data.to_numpy(float), np.ones(data.shape))
        if derivatives is None:

            def logliks(point, problem, parameterization=parameterization):
                return parameterization.person_log_likelihoods(point, problem, 0.0, complete=True)

            derivatives = jax.jit(
                lambda point, problem: (
                    jax.jacfwd(logliks)(point, problem),
                    jax.hessian(lambda x: logliks(x, problem).sum())(point),
                )
            )
        scores, hessian = map(np.asarray, derivatives(jnp.asarray(theta), problem))
        for kind, information in (("opg", scores.T @ scores), ("hessian", -hessian)):
            for test in tests:
                directions = released_directions(released.basis, test.positions)
                x2, _ = score_statistic(scores.sum(0), information, released.basis, directions)
                values[kind].append(float(stats.chi2.sf(x2, directions.shape[1])))
    return {kind: np.array(p) for kind, p in values.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persons", type=int, default=500)
    parser.add_argument("--replications", type=int, default=1000)
    arguments = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    warnings.simplefilter("ignore")
    for kind, p in p_values(arguments.persons, arguments.replications).items():
        valid = p[~np.isnan(p)]
        print(
            f"{kind:8} {len(p)} tests, NaN {np.isnan(p).mean():.4f}, "
            f"p < 0.05: {(valid < 0.05).mean():.4f}, p < 0.01: {(valid < 0.01).mean():.4f}"
        )
