"""The E-step for data without missing responses must agree with the generic one."""

import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import ACDM, DINA, EM, GDINA, Model, _core, fit, simulate
from flexpydcm._data import prepare_responses
from flexpydcm._design import compile_design, starting_delta
from flexpydcm._problem import build_problem

from .conftest import numpy_loglik


@pytest.fixture
def setup(q_matrix):
    models = [GDINA()] * 7 + [DINA()] * 3 + [ACDM()] * 4
    spec = Model.from_items({f"q{j}": m for j, m in enumerate(models)}, q_matrix=q_matrix)
    responses = simulate(spec, 300, seed=11).responses
    design = compile_design(spec)
    return design, build_problem(design, *prepare_responses(spec, responses)[:2])


@pytest.mark.parametrize("max_iter", [0, 1, 5])
def test_em_complete_path_matches_generic(setup, max_iter):
    design, problem = setup
    start = (jnp.asarray(starting_delta(design)), jnp.full((1, 8), -np.log(8)))
    settings = {
        "tol": 0.0, "max_iter": max_iter, "bound": 1e-4, "n_newton": 3, "latent_kind": "saturated",
    }  # fmt: skip
    generic = _core.em(problem, *start, **settings, complete=False)
    fast = _core.em(problem, *start, **settings, complete=True)
    # At fixed parameters the paths agree to 1e-12. Over iterations the Newton line search of the
    # additive items amplifies rounding differences to about 1e-9, where they stay.
    assert np.isclose(fast.loglik, generic.loglik, rtol=1e-12 if max_iter == 0 else 1e-8, atol=0)
    for name in ("delta", "posterior", "item_class_probs", "log_class_probs"):
        assert np.allclose(getattr(fast, name), getattr(generic, name), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("max_iter", [0, 1, 5])
def test_cavi_complete_path_matches_generic(q_matrix, max_iter):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    responses = simulate(spec, 300, seed=12).responses
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    start = (
        jnp.full(design.H.shape[::2], 3.0),
        jnp.full(design.H.shape[::2], 2.0),
        jnp.ones((1, 8)),
    )
    start = (start[0] + jnp.arange(8.0), start[1], start[2] + 300 / 8)
    settings = {
        "prior_a": 1.0, "prior_b": 1.0, "prior_dirichlet": jnp.ones((1, 8)), "tol": 0.0,
        "max_iter": max_iter,
    }  # fmt: skip
    generic = _core.cavi(problem, *start, **settings, complete=False)
    fast = _core.cavi(problem, *start, **settings, complete=True)
    assert np.isclose(fast.elbo, generic.elbo, rtol=1e-12 if max_iter == 0 else 1e-8, atol=0)
    for name in ("beta_a", "beta_b", "dirichlet", "posterior"):
        assert np.allclose(getattr(fast, name), getattr(generic, name), rtol=1e-6, atol=1e-7)


def test_fit_uses_the_generic_path_with_missing_data(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    responses = simulate(spec, 500, seed=13).responses
    complete = fit(spec, responses, method=EM(tol=1e-9))
    assert np.isclose(complete.loglik, numpy_loglik(complete, responses), rtol=1e-12)
    one_missing = responses.copy()
    one_missing.iloc[0, 0] = np.nan
    result = fit(spec, one_missing, method=EM(tol=1e-9))
    assert np.isclose(result.loglik, numpy_loglik(result, one_missing), rtol=1e-12)
    assert abs(result.loglik - complete.loglik) < 5
    assert np.isfinite(result.parameters["se"]).all()
