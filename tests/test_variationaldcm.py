"""Check variational Bayes against solutions of R variationalDCM 2.0.1.

The reference file is written by ``benchmarks/compare_variationaldcm.py --write-reference``.
variationalDCM cannot be given starting values and ends in other local optima than flexpydcm,
so the comparison is made at its solutions.
"""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import DINA, GDINA, VB, Model, _core, fit
from flexpydcm._data import prepare_responses
from flexpydcm._design import compile_design
from flexpydcm._problem import build_problem

REFERENCE = json.loads((Path(__file__).parent / "reference" / "variationaldcm.json").read_text())


@pytest.mark.parametrize(("name", "item_model"), [("dina", DINA()), ("satu", GDINA())])
def test_variationaldcm_solution_is_a_fixed_point(name, item_model):
    spec = Model.uniform(item_model, q_matrix=REFERENCE["q_matrix"])
    responses = np.array(REFERENCE["responses"], dtype=float)
    problem = build_problem(compile_design(spec), *prepare_responses(spec, responses)[:2])
    state = [jnp.asarray(REFERENCE[name][key]) for key in ("beta_a", "beta_b", "dirichlet")]
    state[2] = state[2][None]  # one row per population
    settings = {"prior_a": 1.0, "prior_b": 1.0, "prior_dirichlet": jnp.ones((1, 8)), "tol": 0.0}
    step = _core.cavi(problem, *state, max_iter=1, **settings)
    for new, old in zip(step[:3], state, strict=True):
        assert np.allclose(new, old, rtol=1e-6)

    elbo_there = float(_core.cavi(problem, *state, max_iter=0, **settings).elbo)
    if name == "satu":
        # variationalDCM's DINA bound has a different Dirichlet term and is not comparable.
        assert np.isclose(elbo_there, REFERENCE[name]["elbo_reported"], atol=1e-5)
    result = fit(spec, responses, method=VB(tol=1e-10))
    assert result.elbo >= elbo_there - 1e-6
