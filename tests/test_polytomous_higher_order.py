"""Higher-order model of polytomous attributes (adjacent-category logits; issue #98).

R GDINA's ``att.dist = "higher.order"`` treats the levels as binary (its pattern probabilities
do not sum to one above level 1), and CDM has no polytomous higher-order model, so no DCM
package is a reference. The structural part is checked against R mirt: given class counts,
the M-step is the generalised partial credit model fitted to the attribute patterns weighted by
the counts (``tests/reference/polytomous_higher_order.json``, written by
``benchmarks/compare_polytomous_higher_order.py --write-reference``). The class proportions are
also checked against a direct computation that normalises every attribute separately, the
binary case against the logistic higher-order model, and the fit against simulated data.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from flexpydcm import EM, GDINA, HigherOrder, LogLinear, Model, _core, fit, lr_test, simulate
from flexpydcm._design import attribute_patterns, compile_design
from flexpydcm._problem import build_problem
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous_higher_order import differences, structural_mle

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "polytomous_higher_order.json").read_text()
)

LEVELS = (3, 2, 4)
Q = np.array(
    [
        [1, 0, 0], [2, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0],
        [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 1], [0, 0, 2], [0, 0, 3], [1, 1, 0],
        [2, 0, 2], [0, 1, 3], [2, 1, 0], [1, 0, 1], [0, 1, 2], [2, 0, 3],
    ]
)  # fmt: skip
STEPS = [[0.6, -0.7], [0.1], [0.8, 0.0, -0.9]]
SLOPES = [1.4, 1.0, 1.2]


def direct_class_probs(levels, steps, slopes, n_points=41):
    """Class proportions with every attribute normalised on its own at every node."""
    nodes = np.linspace(-6, 6, n_points)
    weights = np.exp(-0.5 * nodes**2)
    weights /= weights.sum()
    patterns = attribute_patterns(tuple(levels)).astype(int)
    probs = np.zeros(len(patterns))
    for node, weight in zip(nodes, weights, strict=True):
        level_probs = []
        for k, m_k in enumerate(levels):
            logits = np.array([m * slopes[k] * node + sum(steps[k][:m]) for m in range(m_k)])
            p = np.exp(logits - logits.max())
            level_probs.append(p / p.sum())
        probs += weight * np.prod(
            [level_probs[k][patterns[:, k]] for k in range(len(levels))], axis=0
        )
    return probs


def problem_for(spec):
    design = compile_design(spec)
    x = np.zeros((1, len(spec.item_names)))
    return design, build_problem(design, x, np.ones_like(x))


def latent_params(slopes_kind):
    flat = [d for row in STEPS for d in row]
    return np.array(flat + {"free": SLOPES, "equal": [1.2], "fixed": []}[slopes_kind])


@pytest.mark.parametrize("slopes", ["free", "equal", "fixed"])
def test_class_probs_match_direct_computation(slopes):
    spec = Model.uniform(GDINA(), q_matrix=Q, attribute_levels=LEVELS).with_latent(
        HigherOrder(slopes=slopes)
    )
    design, problem = problem_for(spec)
    params = latent_params(slopes)
    assert len(design.latent_param_names) == len(params)
    log_probs = np.asarray(_core.latent_log_probs(design.latent_kind, jnp.asarray(params), problem))
    slope_values = {"free": SLOPES, "equal": [1.2] * 3, "fixed": [1.0] * 3}[slopes]
    expected = direct_class_probs(LEVELS, STEPS, slope_values)
    assert np.exp(log_probs).sum() == pytest.approx(1.0)
    assert np.allclose(np.exp(log_probs), expected / expected.sum(), atol=1e-13)


def test_binary_attributes_are_the_logistic_higher_order_model():
    """With two levels every step is the intercept of P(alpha_k = 1 | theta) = σ(a θ + d)."""
    q = (Q > 0).astype(int)
    spec = Model.uniform(GDINA(), q_matrix=q).with_latent(HigherOrder())
    design, problem = problem_for(spec)
    intercepts, slopes = np.array([-0.4, 0.3, 1.1]), np.array([1.5, 0.7, 2.0])
    log_probs = _core.latent_log_probs(
        design.latent_kind, jnp.asarray(np.concatenate([intercepts, slopes])), problem
    )
    eta = problem.nodes[:, None] * slopes + intercepts
    patterns = attribute_patterns(3)
    log_joint = jax.nn.log_sigmoid(eta) @ patterns.T + jax.nn.log_sigmoid(-eta) @ (1 - patterns).T
    expected = jax.scipy.special.logsumexp(log_joint + problem.log_weights[:, None], axis=0)
    assert np.allclose(log_probs, expected - jax.scipy.special.logsumexp(expected), atol=1e-13)
    assert design.latent_param_names == (
        "intercept[A1]", "intercept[A2]", "intercept[A3]",
        "slope[A1]", "slope[A2]", "slope[A3]",
    )  # fmt: skip


def test_structural_m_step_matches_an_independent_optimiser():
    """Given expected class counts, the structural M-step maximises sum_c n_c log π_c."""
    spec = Model.uniform(GDINA(), q_matrix=Q, attribute_levels=LEVELS).with_latent(HigherOrder())
    design, problem = problem_for(spec)
    rng = np.random.default_rng(7)
    counts = direct_class_probs(LEVELS, STEPS, SLOPES) * 2000 + rng.uniform(0, 20, 24)
    means = jnp.asarray(counts / counts.sum())
    params = jnp.asarray(design.latent_start)
    for _ in range(30):
        params = _core._m_step_latent(design.latent_kind, params, means, problem, n_newton=5)

    def negative(x):
        steps = [list(x[0:2]), [x[2]], list(x[3:6])]
        probs = direct_class_probs(LEVELS, steps, x[6:])
        return -np.sum(counts * np.log(probs / probs.sum()))

    reference = minimize(negative, design.latent_start, method="BFGS", options={"gtol": 1e-9})
    assert np.allclose(np.asarray(params), reference.x, atol=1e-5)


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["name"])
def test_structural_estimates_match_mirt(case):
    """mirt's gpcm / 2PL fit of the attribute patterns weighted by the class counts.

    ``fixed_point`` holds the posterior class counts of a whole EM fit; flexpydcm's structural
    M-step on them reproduces that fit's structural estimates (see the benchmark).
    """
    ours = structural_mle(case["slopes"], np.asarray(case["counts"]))
    diff = differences(ours, REFERENCE["results"][case["name"]])
    assert diff["loglik"] < 1e-8
    assert diff["intercepts"] < 1e-5
    assert diff["slopes"] < 1e-5


@pytest.fixture(scope="module")
def simulated():
    spec = Model.uniform(GDINA(), q_matrix=Q, attribute_levels=LEVELS)
    truth = direct_class_probs(LEVELS, STEPS, SLOPES)
    data = simulate(spec, 6000, guessing=0.1, slip=0.1, class_probs=truth, seed=11)
    return spec, data, truth


def test_recovery_names_and_nesting(simulated):
    spec, data, truth = simulated
    method = EM(tol=1e-8, max_iter=20000)
    free = fit(spec.with_latent(HigherOrder()), data.responses, method=method)
    assert free.converged
    assert free.latent["param"].tolist() == [
        "intercept[A1=1]", "intercept[A1=2]", "intercept[A2]",
        "intercept[A3=1]", "intercept[A3=2]", "intercept[A3=3]",
        "slope[A1]", "slope[A2]", "slope[A3]",
    ]  # fmt: skip
    assert np.isfinite(free.latent["se"]).all()
    z = (free.latent["estimate"] - latent_params("free")) / free.latent["se"]
    assert (z.abs() < 4).all()
    assert np.abs(free.class_probs - truth).max() < 0.02
    assert "HigherOrder" in free.summary()
    assert free.score(data.responses, method="MAP").shape == (6000, 3)

    saturated = fit(spec, data.responses, method=method, se=None)
    equal = fit(spec.with_latent(HigherOrder(slopes="equal")), data.responses, method=method)
    assert equal.loglik <= free.loglik + 1e-4 <= saturated.loglik + 2e-4
    n_item = len(saturated.parameters)
    assert [r.n_params - n_item for r in (equal, free)] == [7, 9]
    assert lr_test(free, saturated).loc["full", "df"] == 23 - 9


def test_stationary_point(simulated):
    spec, data, _ = simulated
    result = fit(spec.with_latent(HigherOrder()), data.responses, method=EM(tol=1e-9), se=None)
    design = result._design
    x = data.responses.to_numpy()
    problem = build_problem(design, x, np.ones_like(x))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"]

    def loglik(params):
        log_class_probs = _core.latent_log_probs(design.latent_kind, params, problem)
        return _core.marginal_loglik(jnp.asarray(delta), log_class_probs, problem, 1e-4)

    gradient = jax.grad(loglik)(jnp.asarray(result.latent["estimate"].to_numpy()))
    assert np.abs(np.asarray(gradient)).max() < 1e-2


def test_other_structural_models_stay_unavailable():
    spec = Model.uniform(GDINA(), q_matrix=Q, attribute_levels=LEVELS)
    with pytest.raises(SpecificationError, match="saturated or higher-order"):
        spec.with_latent(LogLinear(max_order=1))
    with pytest.raises(SpecificationError, match="at least three attributes"):
        Model.uniform(
            GDINA(), q_matrix=[[1, 0], [2, 0], [0, 1], [2, 1]], attribute_levels=(3, 2)
        ).with_latent(HigherOrder())
