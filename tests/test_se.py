"""Outer-product-of-gradients and sandwich covariances.

The OPG covariance is checked against R GDINA 2.13.2 ``vcov(fit, SE.type = 3)``; the reference
file is written by ``benchmarks/compare_se.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import DINA, EM, GDINA, Model, _se, fit, simulate
from flexpydcm._problem import build_problem
from flexpydcm.errors import SpecificationError
from flexpydcm.fit import _scores

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_se import opg_item_block

REFERENCE = json.loads((Path(__file__).parent / "reference" / "se.json").read_text())


@pytest.mark.parametrize("model", ["DINA", "ACDM", "GDINA"])
def test_opg_matches_gdina(model):
    r = REFERENCE[model]
    ours = opg_item_block(
        model,
        np.array(REFERENCE["responses"], dtype=float),
        np.array(r["item_class_probs"]),
        np.array(r["class_probs"]),
    )
    theirs = np.array(r["vcov"])
    assert np.allclose(ours, theirs, rtol=1e-6, atol=1e-8 * np.abs(theirs).max())


def problem_of(result, data):
    values = np.asarray(data, dtype=float)
    observed = ~np.isnan(values)
    return build_problem(result._design, np.where(observed, values, 0.0), observed.astype(float))


@pytest.mark.parametrize("missing", [False, True])
def test_scores_are_gradients_and_sum_to_zero(q_matrix, missing):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 800, seed=3).responses
    if missing:
        data = data.mask(np.random.default_rng(1).random(data.shape) < 0.1)
    result = fit(spec, data, method=EM(tol=1e-10), se=None)
    problem = problem_of(result, data)
    theta = jnp.asarray(result.free_parameters["estimate"].to_numpy())
    parameterization = result._parameterization
    scores = _scores(parameterization, problem, theta, 0.0, complete=not missing)
    gradient = jax.grad(lambda t: parameterization.log_likelihood(t, problem, 0.0))(theta)
    assert np.allclose(scores.sum(axis=0), gradient, atol=1e-8)
    assert np.abs(scores.sum(axis=0)).max() < 1e-3  # at the maximum
    jacobian = jax.jacrev(lambda t: parameterization.person_log_likelihoods(t, problem, 0.0))(theta)
    assert np.allclose(scores, jacobian, atol=1e-10)


def test_kinds_agree_for_a_correct_model(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix[:12])
    data = simulate(spec, 6000, seed=8).responses
    data = data[list(spec.item_names)]
    fits = {kind: fit(spec, data, se=kind) for kind in ("hessian", "opg", "sandwich")}
    se = {kind: result.parameters["se"].to_numpy() for kind, result in fits.items()}
    for kind in ("opg", "sandwich"):
        assert fits[kind].se_method == kind
        assert np.allclose(se[kind], se["hessian"], rtol=0.15)
        assert np.allclose(fits[kind].vcov, fits[kind].vcov.T)
    # Same estimates whatever the covariance.
    assert np.array_equal(
        fits["opg"].parameters["estimate"], fits["hessian"].parameters["estimate"]
    )


def test_parameters_at_the_bound_keep_their_standard_error(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 300, guessing=0.01, slip=0.01, seed=1).responses
    result = fit(spec, data, se="opg")
    probs = result.item_class_probs
    bound = EM().probability_bound
    assert np.isclose(probs, bound).any() or np.isclose(probs, 1 - bound).any()
    assert np.isfinite(result.parameters["se"]).all()


def test_unknown_se(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 100, seed=1).responses
    with pytest.raises(SpecificationError, match="se="):
        fit(spec, data, se="bootstrap")


def test_batch_size_bounds_the_memory():
    # 20000 persons x 256 classes: all 335 directions at once would take 13.7 GB per array.
    n_values = 20000 * 256
    assert 1 <= _se.batch_size(n_values) <= _se.SCORE_BATCH
    assert _se.batch_size(n_values) * n_values <= _se.BATCH_VALUES
    assert _se.batch_size(None) == _se.SCORE_BATCH
    assert _se.batch_size(100) == _se.SCORE_BATCH
    assert _se.batch_size(10 * _se.BATCH_VALUES) == 1


@pytest.mark.parametrize("batch_values", [1, 7 * 800 * 8, 2**27])
def test_observed_information_is_the_hessian(q_matrix, monkeypatch, batch_values):
    """The batched columns equal ``jax.hessian``, whatever the batch (1, 7 or all at once)."""
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 800, seed=3).responses
    result = fit(spec, data, se=None)
    problem = problem_of(result, data)
    theta = jnp.asarray(result.free_parameters["estimate"].to_numpy())
    parameterization = result._parameterization

    def log_likelihood(values):
        return parameterization.log_likelihood(values, problem, 0.0)

    monkeypatch.setattr(_se, "BATCH_VALUES", batch_values)
    n_values = 800 * 8
    assert _se.batch_size(n_values) == min(_se.SCORE_BATCH, max(1, batch_values // n_values))
    information = _se.observed_information(log_likelihood, theta, n_values=n_values)
    expected = np.asarray(jax.hessian(lambda values: -log_likelihood(values))(theta))
    assert np.allclose(information, expected, rtol=1e-10, atol=1e-10 * np.abs(expected).max())
    scores = _se.person_scores(
        lambda values: parameterization.person_log_likelihoods(values, problem, 0.0),
        theta,
        n_values=n_values,
    )
    assert np.allclose(scores.sum(axis=0), jax.grad(log_likelihood)(theta), atol=1e-8)


@pytest.mark.parametrize("kind", ["hessian", "opg", "sandwich"])
def test_fit_batches_by_persons_times_classes(q_matrix, monkeypatch, kind):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 300, seed=2).responses
    seen = []
    batch_size = _se.batch_size

    def recording(n_values):
        seen.append(n_values)
        return batch_size(n_values)

    monkeypatch.setattr(_se, "batch_size", recording)
    fit(spec, data, se=kind)
    assert seen and set(seen) == {300 * 8}


def test_longitudinal_fit_batches_by_persons_times_time_points_times_classes(monkeypatch):
    spec = Model.uniform(DINA(), q_matrix=np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1]]))
    long = spec.longitudinal(times=2)
    data = simulate(long, 200, seed=4).responses
    seen = []
    batch_size = _se.batch_size

    def recording(n_values):
        seen.append(n_values)
        return batch_size(n_values)

    monkeypatch.setattr(_se, "batch_size", recording)
    fit(long, data)
    assert seen and set(seen) == {200 * 2 * 4}
