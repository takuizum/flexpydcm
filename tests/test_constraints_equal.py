"""Parameters equal across items.

Split from ``tests/test_constraints.py`` so that these fits run on their own xdist worker. CDM's
``delta.designmatrix`` does not reach the maximum likelihood, so these fits are checked by the
gradient of the marginal log-likelihood at the estimate. The reference file is written by
``benchmarks/compare_constraints.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm._problem import build_problem, is_complete
from flexpydcm.datasets import load_ecpe

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_constraints import CASES, COMPARED, our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "constraints.json").read_text())


def gradient_at_estimate(result):
    """Gradient of the marginal log-likelihood in the free parameters at the estimate."""
    data = load_ecpe().responses.to_numpy(dtype=float)
    problem = build_problem(result._design, data, np.ones_like(data))
    theta = jnp.asarray(result.free_parameters["estimate"].to_numpy())
    parameterization = result._parameterization
    return np.asarray(
        jax.grad(parameterization.log_likelihood)(
            theta, problem, result._method.probability_bound, complete=is_complete(problem)
        )
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "acdm_equal_lexical" else name
        for name in sorted(set(CASES) - set(COMPARED))
    ],
)
def test_equal_parameters_reach_a_maximum(name):
    r = REFERENCE["cases"][name]
    result = our_fit(name)
    assert result.converged
    assert result.n_params == r["npar"]  # CDM counts the same free parameters
    assert result.loglik > r["loglik"]  # and stops below flexpydcm's maximum
    item_part = result.free_parameters["block"].to_numpy() == "item"
    assert np.abs(gradient_at_estimate(result)[item_part]).max() < 1e-3


def test_equal_guessing_table():
    result = our_fit("dina_equal_guessing")
    table = result.parameters
    intercepts = table[table["param"] == "intercept"]
    assert len(intercepts) == 28
    assert np.ptp(intercepts["estimate"]) == 0 and np.ptp(intercepts["se"]) == 0
    assert result.n_params == 63 - 27
    free = result.free_parameters
    assert (free["param"] == "intercept").sum() == 1
