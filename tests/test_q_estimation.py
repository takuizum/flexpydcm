"""Q-matrix estimation of Oka & Okada (2023).

There is no reference implementation to compare numbers with (the authors' code is in Julia and
the method is random), so the tests check the recovery of the Q-matrix in simulated data, at
the level of the simulation study of the paper, and the reproducibility for a seed.
"""

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    VB,
    Model,
    QMatrixEstimate,
    StochasticVB,
    StochasticVBEstimate,
    _qvb,
    align_q_matrix,
    estimate_q_matrix,
    fit,
    simulate,
)
from flexpydcm._design import attribute_patterns
from flexpydcm.errors import SpecificationError

IDENTITY = np.eye(3, dtype=int)
TRUE_Q = np.vstack(
    [IDENTITY, IDENTITY, IDENTITY, [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 3, [[1, 1, 1]] * 2]
)
QUICK = {"n_runs": 3, "n_iter": 150, "n_discard": 50}


@pytest.fixture(scope="module")
def responses():
    # Oka & Okada (2023), small scale: K = 3, J = 20, N = 1000, guessing = slip = 0.2.
    return simulate(Model.uniform(DINA(), q_matrix=TRUE_Q), 1000, seed=1).responses


def test_recovers_the_q_matrix(responses):
    estimate = estimate_q_matrix(responses, n_attributes=3, method=StochasticVB(seed=0, **QUICK))
    assert isinstance(estimate, StochasticVBEstimate)
    assert isinstance(estimate, QMatrixEstimate)
    assert list(estimate.q_matrix.index) == list(responses.columns)
    assert list(estimate.q_matrix.columns) == ["A1", "A2", "A3"]
    aligned, order = align_q_matrix(estimate.q_matrix.to_numpy(), TRUE_Q)
    assert sorted(order) == [0, 1, 2]
    assert (aligned == TRUE_Q).mean() >= 0.95
    assert estimate.elbo.shape == (3,)
    assert estimate.run == int(np.argmax(estimate.elbo))
    assert np.array_equal(estimate.q_matrix.to_numpy(), estimate.mean_q.to_numpy() >= 0.5)
    assert "run" in repr(estimate)


def test_recovery_over_seeds_and_with_missing_responses(responses):
    recovered = []
    for seed in range(3):
        data = simulate(Model.uniform(DINA(), q_matrix=TRUE_Q), 1000, seed=10 + seed).responses
        data = data.mask(np.random.default_rng(seed).random(data.shape) < 0.05)
        estimate = estimate_q_matrix(data, n_attributes=3, method=StochasticVB(seed=seed, **QUICK))
        aligned, _ = align_q_matrix(estimate.q_matrix.to_numpy(), TRUE_Q)
        recovered.append((aligned == TRUE_Q).mean())
    assert np.mean(recovered) >= 0.93


def test_same_seed_same_result(responses):
    settings = {"n_runs": 2, "n_iter": 60, "n_discard": 20}
    first = estimate_q_matrix(responses, n_attributes=3, method=StochasticVB(seed=7, **settings))
    again = estimate_q_matrix(responses, n_attributes=3, method=StochasticVB(seed=7, **settings))
    other = estimate_q_matrix(responses, n_attributes=3, method=StochasticVB(seed=8, **settings))
    assert first.mean_q.equals(again.mean_q)
    assert np.array_equal(first.elbo, again.elbo)
    assert not np.array_equal(first.elbo, other.elbo)


def test_true_q_matrix_is_kept(responses):
    method = StochasticVB(seed=3, n_runs=1, n_iter=100, n_discard=0)
    estimate = estimate_q_matrix(responses, n_attributes=3, method=method, initial_q=TRUE_Q)
    assert np.array_equal(estimate.q_matrix.to_numpy(), TRUE_Q)
    assert (np.abs(estimate.mean_q.to_numpy() - TRUE_Q) < 0.1).all()


def test_update_uses_the_variational_bayes_fit_of_the_current_q(responses):
    # With all persons as the batch, the evidence lower bound is that of fit(..., VB()).
    X = jnp.asarray(responses.to_numpy(dtype=float))
    patterns = attribute_patterns(3)
    q_new, elbo = _qvb.update_q(
        jnp.asarray(TRUE_Q, dtype=float),
        X,
        jnp.ones_like(X),
        jnp.asarray(patterns, dtype=float),
        jnp.asarray(patterns[1:], dtype=float),
        prior_a=1.0,
        prior_b=1.0,
        prior_dirichlet=1.0,
        tol=1e-8,
        max_iter=5000,
    )
    result = fit(Model.uniform(DINA(), q_matrix=TRUE_Q), responses, method=VB(tol=1e-8))
    assert float(elbo) == pytest.approx(result.elbo, rel=1e-6)
    assert np.array_equal(np.asarray(q_new), TRUE_Q)


def test_candidate_ideal_responses():
    patterns = jnp.asarray(attribute_patterns(2), dtype=float)
    eta = _qvb.candidate_ideal_responses(patterns, jnp.asarray([[1.0, 0.0], [1.0, 1.0]]))
    mastered = np.asarray(patterns)
    assert np.array_equal(np.asarray(eta[0]), mastered[:, 0])
    assert np.array_equal(np.asarray(eta[1]), mastered[:, 0] * mastered[:, 1])


def test_align_q_matrix():
    reference = pd.DataFrame(TRUE_Q, columns=["add", "sub", "mul"])
    shuffled = pd.DataFrame(TRUE_Q[:, [2, 0, 1]], columns=["A1", "A2", "A3"])
    aligned, order = align_q_matrix(shuffled, reference)
    assert list(order) == [1, 2, 0]
    assert list(aligned.columns) == ["add", "sub", "mul"]
    assert np.array_equal(aligned.to_numpy(), TRUE_Q)
    noisy = TRUE_Q[:, [1, 0, 2]].copy()
    noisy[0, 0] = 1 - noisy[0, 0]
    aligned, order = align_q_matrix(noisy, TRUE_Q)
    assert list(order) == [1, 0, 2]
    assert (aligned != TRUE_Q).sum() == 1
    with pytest.raises(SpecificationError, match="same shape"):
        align_q_matrix(TRUE_Q, TRUE_Q[:, :2])


def test_arguments(responses):
    method = StochasticVB(seed=0, n_runs=1, n_iter=2, n_discard=0)
    for settings in ({"n_iter": 10, "n_discard": 10}, {"n_runs": 0}, {"tol": 0.0}):
        with pytest.raises(SpecificationError):
            StochasticVB(seed=0, **settings)
    with pytest.raises(SpecificationError, match="seed"):
        StochasticVB(seed=None)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="n_attributes"):
        estimate_q_matrix(responses, n_attributes=0, method=method)
    with pytest.raises(SpecificationError, match="StochasticVB"):
        estimate_q_matrix(responses, n_attributes=2, method=VB())  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="initial_q"):
        estimate_q_matrix(responses, n_attributes=2, method=method, initial_q=TRUE_Q)
    with pytest.raises(SpecificationError):
        estimate_q_matrix(responses.to_numpy() + 2, n_attributes=2, method=method)
    named = estimate_q_matrix(
        responses.to_numpy(),
        n_attributes=2,
        method=method,
        item_names=[f"q{j}" for j in range(20)],
        attribute_names=["x", "y"],
    )
    assert list(named.q_matrix.index)[:2] == ["q0", "q1"]
    assert list(named.q_matrix.columns) == ["x", "y"]
