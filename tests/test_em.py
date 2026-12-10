import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, LLM, RRUM, Model, _core, fit, simulate
from flexpydcm._problem import build_problem
from flexpydcm.errors import ConvergenceWarning

from .conftest import numpy_loglik


@pytest.mark.parametrize("item_model", [DINA(), DINO(), ACDM(), LLM(), RRUM(), GDINA()])
def test_recovery(q_matrix, item_model):
    spec = Model.uniform(item_model, q_matrix=q_matrix)
    sim = simulate(spec, 4000, guessing=0.15, slip=0.1, seed=1)
    result = fit(spec, sim.responses, se=None)
    assert result.converged
    assert np.isclose(result.loglik, numpy_loglik(result, sim.responses))
    assert np.abs(result.item_class_probs - sim.item_class_probs).max() < 0.08
    assert np.abs(result.attributes["prevalence"] - 0.5).max() < 0.05
    profiles = result.score(sim.responses, method="MAP")
    assert (profiles.to_numpy() == sim.attributes.to_numpy()).mean() > 0.85


def test_additive_m_step_reaches_a_stationary_point(q_matrix):
    spec = Model.uniform(LLM(), q_matrix=q_matrix)
    sim = simulate(spec, 2000, seed=3)
    method = EM(tol=1e-9)
    result = fit(spec, sim.responses, method=method, se=None)
    design = result._design
    x = sim.responses.to_numpy()
    problem = build_problem(design, x, np.ones_like(x))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"]
    gradient = jax.grad(_core.marginal_loglik)(
        jnp.asarray(delta), jnp.log(jnp.asarray(result.class_probs)), problem,
        method.probability_bound,
    )  # fmt: skip
    assert np.abs(np.asarray(gradient)[design.mask]).max() < 1e-3


def test_nested_models_and_information_criteria(q_matrix):
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 1500, seed=2).responses
    dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), data, se=None)
    gdina = fit(Model.uniform(GDINA(), q_matrix=q_matrix), data, se=None)
    assert gdina.loglik >= dina.loglik - 1e-6
    assert (dina.n_params, gdina.n_params) == (28 + 7, 52 + 7)
    assert dina.bic < gdina.bic


def test_gdina_links_give_the_same_fit(q_matrix):
    data = simulate(Model.uniform(GDINA(), q_matrix=q_matrix), 1000, seed=6).responses
    fits = [
        fit(Model.uniform(GDINA(link=link), q_matrix=q_matrix), data, se=None)
        for link in ("identity", "logit", "log")
    ]
    assert np.allclose([f.loglik for f in fits], fits[0].loglik)


def test_mixed_models_missing_data_and_column_order(q_matrix):
    models = [GDINA()] * 6 + [DINA(), DINO(), ACDM(), LLM(), RRUM(), GDINA(), DINA(), ACDM()]
    spec = Model.from_items({f"q{j}": m for j, m in enumerate(models)}, q_matrix=q_matrix)
    sim = simulate(spec, 2000, seed=4)
    data = sim.responses.mask(np.random.default_rng(0).random(sim.responses.shape) < 0.1)
    result = fit(spec, data, se=None)
    assert result.converged
    assert np.isclose(result.loglik, numpy_loglik(result, data))
    assert np.abs(result.item_class_probs - sim.item_class_probs).max() < 0.12
    shuffled = fit(spec, data[data.columns[::-1]], se=None)
    assert np.isclose(shuffled.loglik, result.loglik)


def test_standard_errors(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    sim = simulate(spec, 3000, seed=5)
    result = fit(spec, sim.responses)
    params = result.parameters
    assert list(params.columns) == ["item", "param", "estimate", "se"]
    assert np.isfinite(params["se"]).all() and params["se"].between(0, 0.1).all()
    z = (params["estimate"] - sim.parameters["value"]) / params["se"]
    assert (z.abs() < 4).mean() > 0.95


def test_result_tables_and_scoring(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    sim = simulate(spec, 500, seed=7)
    result = fit(spec, sim.responses, se=None)
    assert result.parameters["se"].isna().all()
    assert len(result.item_probabilities) == 6 * 2 + 6 * 4 + 2 * 8
    assert result.classes["pattern"].tolist()[:3] == ["000", "001", "010"]
    assert np.isclose(result.classes["proportion"].sum(), 1)
    eap = result.score(sim.responses)
    assert list(eap.columns) == ["A1", "A2", "A3"] and eap.index.equals(sim.responses.index)
    assert np.allclose(eap, result.posterior @ result._design.patterns)
    assert set(np.unique(result.score(sim.responses.to_numpy(), method="MLE"))) <= {0, 1}
    assert "log-likelihood" in repr(result)


def test_convergence_warning(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    sim = simulate(spec, 500, seed=8)
    with pytest.warns(ConvergenceWarning):
        fit(spec, sim.responses, method=EM(max_iter=2), se=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit(spec, sim.responses, se=None)
