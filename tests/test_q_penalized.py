"""Q-matrix estimation by penalised likelihood (Chen, Liu, Xu & Ying, 2015).

No R package implements the method, so the kernel is checked against other computations: the
unpenalised fit on a given pattern of zeros against ``fit()``, the M-step of one item against a
general-purpose optimiser, the stationarity conditions of the penalised likelihood, and the
recovery of the Q-matrix in the simulation design of the paper.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    Model,
    PenalizedEM,
    PenalizedEMEstimate,
    QMatrixEstimate,
    _core,
    _qpenalized,
    align_q_matrix,
    estimate_q_matrix,
    fit,
    simulate,
)
from flexpydcm.errors import SpecificationError
from flexpydcm.q_estimation import _starting_coefficients, saturated_terms

# Chen et al. (2015), simulation study 1: 18 items, 3 attributes, guessing = slip = 0.2.
TRUE_Q = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 3 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 3
)
DESIGN, CONTAINS = saturated_terms(3)
penalized_em = jax.jit(_qpenalized.penalized_em, static_argnames=("n_sweeps", "complete"))


@pytest.fixture(scope="module")
def responses():
    return simulate(Model.uniform(DINA(), q_matrix=TRUE_Q), 2000, seed=1).responses


def run(responses, active, weight, penalty_id, *, shape=3.7, tol=1e-10, beta=None, log_pi=None):
    X = jnp.asarray(responses.to_numpy(dtype=float))
    start = _starting_coefficients(TRUE_Q, CONTAINS) if beta is None else beta
    return penalized_em(
        X,
        jnp.ones_like(X),
        jnp.asarray(DESIGN),
        jnp.asarray(start),
        jnp.full(8, -np.log(8)) if log_pi is None else log_pi,
        jnp.asarray(active),
        weight=weight,
        shape=shape,
        penalty_id=penalty_id,
        tol=tol,
        max_iter=20000,
        n_sweeps=20,
        complete=True,
    )


def score(out, responses):
    """Derivative of the marginal log-likelihood with respect to the coefficients."""
    X = jnp.asarray(responses.to_numpy(dtype=float))
    P = jax.nn.sigmoid(out.beta @ jnp.asarray(DESIGN).T)
    posterior, _ = _core.class_posterior(
        jnp.log(P), jnp.log1p(-P), out.log_class_probs, X, jnp.ones_like(X)
    )
    R, N = _core.expected_counts(posterior, X, jnp.ones_like(X), complete=True)
    return np.asarray((R - N * P) @ jnp.asarray(DESIGN))


def test_saturated_terms():
    assert DESIGN.shape == (8, 8)
    assert CONTAINS.sum(axis=1).tolist() == [0, 1, 1, 1, 2, 2, 2, 3]
    assert np.array_equal(DESIGN[:, 0], np.ones(8))
    assert np.array_equal(DESIGN[-1], np.ones(8))  # the class with all attributes
    assert np.linalg.matrix_rank(DESIGN) == 8


def test_unpenalised_fit_on_the_true_pattern_is_the_gdina_fit(responses):
    # Coefficients of the terms within the q-vector only: the G-DINA model with the true Q.
    active = np.array([[all(q[term]) for term in CONTAINS] for q in TRUE_Q])
    out = run(responses, active, 0.0, _qpenalized.LASSO)
    result = fit(
        Model.uniform(GDINA(), q_matrix=TRUE_Q),
        responses,
        method=EM(tol=1e-10, max_iter=20000),
        se=None,
    )
    assert bool(out.converged)
    assert float(out.loglik) == pytest.approx(result.loglik, abs=1e-6)
    assert float(out.objective) == pytest.approx(float(out.loglik))
    probabilities = np.asarray(jax.nn.sigmoid(out.beta @ jnp.asarray(DESIGN).T))
    assert np.allclose(probabilities, result.item_class_probs, atol=1e-5)
    assert np.allclose(np.exp(np.asarray(out.log_class_probs)), result.class_probs, atol=1e-5)
    assert (np.asarray(out.beta)[~active] == 0).all()


@pytest.mark.parametrize("weight", [0.0, 0.01, 0.05])
def test_item_m_step_matches_a_general_optimiser(weight):
    rng = np.random.default_rng(3)
    N = rng.uniform(50, 400, size=8)
    R = N * rng.uniform(0.1, 0.9, size=8)
    threshold = np.r_[0.0, np.full(7, N.sum() * weight)]

    def objective(parts):  # beta = positive part - negative part, a smooth problem
        beta = parts[:8] - parts[8:]
        eta = DESIGN @ beta
        loglik = R @ eta - N @ np.logaddexp(0, eta)
        return -loglik + threshold @ (parts[:8] + parts[8:])

    solution = minimize(
        objective,
        np.zeros(16),
        method="L-BFGS-B",
        bounds=[(0, None)] * 16,
        options={"maxiter": 100000, "ftol": 1e-15, "gtol": 1e-10},
    )
    arrays = [jnp.asarray(R), jnp.asarray(N), jnp.asarray(threshold)]

    @jax.jit
    def sweeps(beta):
        def one(value, _):
            value = _qpenalized.sweep_item(
                value, *arrays, jnp.ones(8, dtype=bool), jnp.asarray(DESIGN)
            )
            return value, None

        return jax.lax.scan(one, beta, jnp.arange(5000))[0]

    beta = sweeps(jnp.zeros(8))
    ours = np.r_[np.maximum(beta, 0), np.maximum(-beta, 0)]
    assert objective(ours) <= solution.fun + 1e-6
    assert np.allclose(np.asarray(beta), solution.x[:8] - solution.x[8:], atol=2e-3)
    if weight == 0.05:
        assert (np.asarray(beta)[1:] == 0).any()


def test_lasso_solution_is_stationary(responses):
    weight = 0.02
    everything = np.ones((18, 8), dtype=bool)
    out = run(responses, everything, weight, _qpenalized.LASSO)
    assert bool(out.converged)
    beta, gradient = np.asarray(out.beta), score(out, responses)
    bound = len(responses) * weight
    assert np.abs(gradient[:, 0]).max() < 1e-4 * bound  # intercepts are not penalised
    nonzero = beta[:, 1:] != 0
    assert 18 <= nonzero.sum() < 18 * 7
    assert np.allclose(gradient[:, 1:][nonzero], bound * np.sign(beta[:, 1:][nonzero]), rtol=1e-4)
    assert (np.abs(gradient[:, 1:][~nonzero]) <= bound * (1 + 1e-6)).all()
    penalty = len(responses) * weight * np.abs(beta[:, 1:]).sum()
    assert float(out.objective) == pytest.approx(float(out.loglik) - penalty)


@pytest.mark.parametrize(
    ("penalty_id", "shape"), [(_qpenalized.SCAD, 3.7), (_qpenalized.TRUNCATED, 1.0)]
)
def test_nonconvex_solution_is_stationary(responses, penalty_id, shape):
    weight = 0.02
    everything = np.ones((18, 8), dtype=bool)
    lasso = run(responses, everything, weight, _qpenalized.LASSO, tol=1e-8)
    out = run(
        responses,
        everything,
        weight,
        penalty_id,
        shape=shape,
        beta=np.asarray(lasso.beta),
        log_pi=lasso.log_class_probs,
    )
    beta, gradient = np.asarray(out.beta), score(out, responses)
    assert float(out.objective) >= float(lasso.loglik) - len(responses) * float(
        _qpenalized.penalty_value(jnp.abs(lasso.beta[:, 1:]), weight, shape, penalty_id).sum()
    )
    nonzero = beta[:, 1:] != 0
    slope = len(responses) * np.asarray(
        _qpenalized.penalty_derivative(jnp.abs(out.beta[:, 1:]), weight, shape, penalty_id)
    )
    scale = len(responses) * weight
    assert np.allclose(
        gradient[:, 1:][nonzero], (slope * np.sign(beta[:, 1:]))[nonzero], atol=1e-3 * scale
    )
    assert (np.abs(gradient[:, 1:][~nonzero]) <= scale * (1 + 1e-6)).all()


def test_penalties():
    x = jnp.linspace(0.0, 2.0, 2001)
    step = float(x[1] - x[0])
    for penalty_id, shape in [(0, 3.7), (1, 3.7), (2, 0.9)]:
        value = np.asarray(_qpenalized.penalty_value(x, 0.3, shape, penalty_id))
        slope = np.asarray(_qpenalized.penalty_derivative(x, 0.3, shape, penalty_id))
        assert value[0] == 0
        smooth = np.abs(np.asarray(x)[:-1] - shape) > 2 * step  # the truncated lasso has a kink
        assert np.abs(np.diff(value) / step - slope[:-1])[smooth].max() < 2 * step
        assert np.all(np.diff(value) >= -1e-15)
    scad = np.asarray(_qpenalized.penalty_value(x, 0.3, 3.7, 1))
    assert scad[-1] == pytest.approx(0.3**2 * 4.7 / 2)  # constant beyond a * lambda
    truncated = np.asarray(_qpenalized.penalty_value(x, 0.3, 0.9, 2))
    assert truncated[-1] == pytest.approx(0.3 * 0.9)
    assert np.allclose(np.asarray(_qpenalized.penalty_value(x, 0.3, 3.7, 0)), 0.3 * np.asarray(x))


@pytest.mark.parametrize("penalty", ["scad", "lasso", "truncated_lasso"])
def test_recovers_the_q_matrix(responses, penalty):
    estimate = estimate_q_matrix(
        responses, n_attributes=3, method=PenalizedEM(seed=0, penalty=penalty, n_starts=3)
    )
    assert isinstance(estimate, PenalizedEMEstimate)
    assert isinstance(estimate, QMatrixEstimate)
    aligned, _ = align_q_matrix(estimate.q_matrix.to_numpy(), TRUE_Q)
    assert (aligned == TRUE_Q).mean() >= (1.0 if penalty != "lasso" else 0.95)
    path = estimate.path
    assert list(path.columns) == [
        "penalty_weight",
        "n_nonzero",
        "loglik",
        "bic",
        "converged",
        "selected",
    ]
    assert path["selected"].sum() == 1
    chosen = path[path["selected"]].iloc[0]
    assert chosen["bic"] == path["bic"].min() == estimate.bic
    assert chosen["penalty_weight"] == estimate.penalty_weight
    assert chosen["bic"] == pytest.approx(
        -2 * estimate.loglik + np.log(2000) * (chosen["n_nonzero"] + 7)
    )
    coefficients = estimate.coefficients
    assert list(coefficients.columns) == [
        "intercept", "A1", "A2", "A3", "A1:A2", "A1:A3", "A2:A3", "A1:A2:A3"
    ]  # fmt: skip
    assert (coefficients.to_numpy() != 0).sum() == chosen["n_nonzero"]
    implied = ((coefficients.to_numpy()[:, 1:, None] != 0) & CONTAINS[None, 1:, :]).any(axis=1)
    assert np.array_equal(implied.astype(int), estimate.q_matrix.to_numpy())
    assert estimate.class_probs.sum() == pytest.approx(1)
    assert list(estimate.class_probs.index[:3]) == ["000", "001", "010"]
    assert "penalty weight" in repr(estimate)


def test_refit_at_the_true_q_matrix_is_the_dina_fit(responses):
    # With the SCAD estimate equal to the true Q-matrix and two coefficients per item, the
    # refit is the DINA model.
    estimate = estimate_q_matrix(responses, n_attributes=3, method=PenalizedEM(seed=0, n_starts=3))
    aligned, _ = align_q_matrix(estimate.q_matrix.to_numpy(), TRUE_Q)
    assert np.array_equal(aligned, TRUE_Q)
    assert ((estimate.coefficients.to_numpy() != 0).sum(axis=1) == 2).all()
    result = fit(Model.uniform(DINA(), q_matrix=TRUE_Q), responses, method=EM(tol=1e-9), se=None)
    assert estimate.loglik == pytest.approx(result.loglik, abs=1e-3)


def test_general_model_and_initial_q():
    data = simulate(Model.uniform(GDINA(), q_matrix=TRUE_Q), 2000, seed=2).responses
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.03)
    estimate = estimate_q_matrix(data, n_attributes=3, method=PenalizedEM(seed=0, n_starts=3))
    aligned, _ = align_q_matrix(estimate.q_matrix.to_numpy(), TRUE_Q)
    assert (aligned == TRUE_Q).mean() >= 0.95
    method = PenalizedEM(seed=5, penalty_weights=[0.02])
    started = estimate_q_matrix(data, n_attributes=3, method=method, initial_q=TRUE_Q)
    assert (started.q_matrix.to_numpy() == TRUE_Q).mean() >= 0.95  # no relabelling needed
    assert len(started.path) == 1


def test_same_seed_same_result(responses):
    settings = {"penalty_weights": (0.02,), "n_starts": 2}
    first = estimate_q_matrix(responses, n_attributes=3, method=PenalizedEM(seed=4, **settings))
    again = estimate_q_matrix(responses, n_attributes=3, method=PenalizedEM(seed=4, **settings))
    assert first.coefficients.equals(again.coefficients)
    assert first.path.equals(again.path)


def test_arguments(responses):
    for settings in (
        {"penalty": "ridge"},
        {"penalty_weights": ()},
        {"penalty_weights": (0.0, 0.1)},
        {"scad_shape": 2.0},
        {"truncation": 0.0},
        {"n_starts": 0},
        {"tol": 0.0},
    ):
        with pytest.raises(SpecificationError):
            PenalizedEM(seed=0, **settings)
    with pytest.raises(SpecificationError, match="seed"):
        PenalizedEM(seed=1.5)  # type: ignore[arg-type]
    assert PenalizedEM(seed=0, penalty_weights=[0.01, 0.02]).penalty_weights == (0.01, 0.02)
    with pytest.raises(SpecificationError, match="at most 8"):
        estimate_q_matrix(responses, n_attributes=9, method=PenalizedEM(seed=0))
