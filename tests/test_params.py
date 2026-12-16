import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import DINA, GDINA, HigherOrder, Independent, LogLinear, Model, fit, simulate
from flexpydcm._problem import build_problem

from .conftest import numpy_loglik

LATENTS = {
    "saturated": None,
    "independent": Independent(),
    "log_linear": LogLinear(max_order=2),
    "higher_order": HigherOrder(slopes="free"),
}


def make_fit(q_matrix, latent, *, hierarchy=False, missing=False, se="hessian"):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    if latent is not None:
        spec = spec.with_latent(latent)
    if hierarchy:
        spec = spec.with_hierarchy([("A1", "A2")])
    data = simulate(spec, 1500, guessing=0.15, slip=0.1, seed=11).responses
    if missing:
        data = data.mask(np.random.default_rng(1).random(data.shape) < 0.1)
    return fit(spec, data, se=se), data


def problem_of(result, data):
    values = data.to_numpy(dtype=float)
    observed = ~np.isnan(values)
    return build_problem(result._design, np.where(observed, values, 0.0), observed.astype(float))


@pytest.mark.parametrize("latent", LATENTS)
@pytest.mark.parametrize(("hierarchy", "missing"), [(False, False), (True, True)])
def test_pack_unpack_and_loglik(q_matrix, latent, hierarchy, missing):
    result, data = make_fit(q_matrix, LATENTS[latent], hierarchy=hierarchy, missing=missing)
    parameterization = result._parameterization
    problem = problem_of(result, data)
    bound = result._method.probability_bound

    theta = parameterization.pack(result._delta, result._latent_params)
    assert len(theta) == parameterization.n_params == result.n_params
    assert np.array_equal(theta, result.free_parameters["estimate"].to_numpy())

    delta, log_class_probs = parameterization.unpack(jnp.asarray(theta), problem)
    mask = result._design.mask
    assert np.allclose(np.asarray(delta)[mask], result._delta[mask], rtol=0, atol=1e-12)
    assert np.allclose(np.exp(np.asarray(log_class_probs)), result.class_probs, atol=1e-12)
    if parameterization.saturated:  # otherwise pack takes the distribution's own parameters
        repacked = parameterization.pack(np.asarray(delta), np.asarray(log_class_probs))
        assert np.allclose(repacked, theta, atol=1e-10)

    loglik = float(parameterization.log_likelihood(jnp.asarray(theta), problem, bound))
    assert np.isclose(loglik, result.loglik, rtol=1e-10)
    assert np.isclose(loglik, numpy_loglik(result, data), rtol=1e-10)
    per_person = np.asarray(
        parameterization.person_log_likelihoods(jnp.asarray(theta), problem, bound)
    )
    assert per_person.shape == (len(data),)
    assert np.isclose(per_person.sum(), loglik, rtol=1e-12)


@pytest.mark.parametrize("latent", LATENTS)
def test_vcov_matches_reported_standard_errors(q_matrix, latent):
    result, _ = make_fit(q_matrix, LATENTS[latent])
    vcov = result.vcov
    assert result.se_method == "hessian"
    assert vcov.shape == (result.n_params, result.n_params)
    assert np.allclose(vcov, vcov.T, rtol=0, atol=1e-12 * np.abs(vcov).max())

    free = result.free_parameters
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(vcov))
    items = free["block"] == "item"
    assert list(free.columns) == ["block", "item", "param", "estimate"]
    assert (
        free.loc[items, ["item", "param"]]
        .reset_index(drop=True)
        .equals(result.parameters[["item", "param"]])
    )
    assert np.allclose(free.loc[items, "estimate"], result.parameters["estimate"], rtol=0, atol=0)
    assert np.allclose(se[items.to_numpy()], result.parameters["se"], rtol=1e-12, equal_nan=True)
    if latent == "saturated":
        assert free.loc[~items, "param"].str.fullmatch(r"log\(\d{3}/\d{3}\)").all()
    else:
        assert list(free.loc[~items, "param"]) == list(result.latent["param"])
        assert np.allclose(se[~items.to_numpy()], result.latent["se"], rtol=1e-12, equal_nan=True)


def test_saturated_reference_is_the_largest_class(q_matrix):
    result, _ = make_fit(q_matrix, None, hierarchy=True)
    (reference,) = result._parameterization.references
    assert reference == int(np.argmax(result.class_probs))
    latent = result.free_parameters.query("block == 'latent'")
    assert len(latent) == int(result._design.class_mask.sum()) - 1
    labels = result.classes["pattern"]
    assert latent["param"].str.endswith(f"/{labels[reference]})").all()


def test_no_standard_errors(q_matrix):
    result, _ = make_fit(q_matrix, None, se=None)
    assert result.vcov is None and result.se_method is None
    assert result.parameters["se"].isna().all()
    assert len(result.free_parameters) == result.n_params


def test_gdina_free_parameters(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 1500, seed=12).responses
    result = fit(spec, data)
    assert result.free_parameters.query("block == 'item'").shape[0] == len(result.parameters)
    assert np.isfinite(np.diag(result.vcov)).all()
