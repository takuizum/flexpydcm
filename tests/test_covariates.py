"""Structural models with person covariates (``Model.with_covariates``).

The structural M-step is checked against R nnet 7.3.20 (``multinom``) and ``glm`` (R 4.5.2);
the reference file is written by ``benchmarks/compare_covariates.py --write-reference``. The
unrestricted model (G-DINA items requiring every attribute) is checked against R poLCA 1.6.0.2
(``benchmarks/compare_covariates_polca.py --write-reference``). The whole model is also
checked by its reductions: with only an intercept it is the model without
covariates, and with a group indicator it is the multiple-group model.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    HigherOrder,
    Independent,
    LogLinear,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm._core import regression_log_priors
from flexpydcm._covariates import covariate_design
from flexpydcm._design import attribute_patterns, compile_design
from flexpydcm._problem import build_problem
from flexpydcm.errors import SpecificationError
from flexpydcm.fit import _fit_em

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_covariates import our_m_step

REFERENCE = json.loads((Path(__file__).parent / "reference" / "covariates.json").read_text())
Q = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2)
TIGHT = EM(tol=1e-10, max_iter=20000)


def simulate_covariates(
    n_persons: int = 2000, seed: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Responses of DINA items whose attributes follow logistic regressions on two covariates.

    Returns the responses, the covariates and the generating coefficients (intercept, x1, x2)
    of every attribute.
    """
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"x1": rng.normal(size=n_persons), "x2": rng.integers(0, 2, n_persons)})
    gamma = np.array([[0.3, 1.0, -0.5], [-0.2, 0.5, 0.8], [0.0, -0.7, 0.4]])
    logits = np.column_stack([np.ones(n_persons), x.to_numpy()]) @ gamma.T
    patterns = attribute_patterns(3)
    log_mastery = -np.logaddexp(0, -logits)
    log_non_mastery = -np.logaddexp(0, logits)
    class_probs = np.exp(log_mastery @ patterns.T + log_non_mastery @ (1 - patterns).T)
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = simulate(spec, n_persons, guessing=0.15, slip=0.15, class_probs=class_probs, seed=seed)
    return data.responses, x, gamma


@pytest.fixture(scope="module")
def simulated() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    return simulate_covariates()


@pytest.mark.parametrize("case", ["saturated", "independent", "loglinear"])
def test_m_step_matches_r(case):
    """The structural M-step at fixed posteriors is nnet::multinom / Poisson glm."""
    x, r = np.array(REFERENCE["x"]), np.array(REFERENCE["r"])
    ours = our_m_step(case, x, r)
    assert np.abs(ours["gradient"]).max() < 1e-6
    assert np.allclose(ours["estimate"], REFERENCE[case]["estimate"], rtol=0, atol=1e-6)
    assert np.allclose(ours["se"], REFERENCE[case]["se"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("latent", [Saturated(), Independent(), LogLinear(2)])
def test_intercept_only_is_the_model_without_covariates(latent, simulated):
    """With only the constant as covariate the model is the one without covariates."""
    responses, _, _ = simulated
    spec = Model.uniform(GDINA(), q_matrix=Q).with_latent(latent)
    plain = fit(spec, responses, method=TIGHT)
    design = compile_design(spec)
    covariate = covariate_design(spec, design)  # no covariates: the constant only
    values = responses.to_numpy(dtype=float)
    problem = build_problem(
        design,
        values,
        np.ones_like(values),
        regression=covariate.regression(np.ones((len(values), 1))),
    )
    regressed = _fit_em(spec, design, problem, TIGHT, "hessian", covariate=covariate)
    assert regressed.converged
    assert np.isclose(regressed.loglik, plain.loglik, rtol=0, atol=1e-7)
    assert regressed.n_params == plain.n_params
    assert np.allclose(regressed.class_probs, plain.class_probs, atol=1e-6)
    assert np.allclose(regressed.item_class_probs, plain.item_class_probs, atol=1e-6)
    assert np.allclose(regressed.parameters["se"], plain.parameters["se"], atol=1e-5)
    if not isinstance(latent, Saturated):  # the same parameters
        assert np.allclose(regressed.latent["estimate"], plain.latent["estimate"], atol=1e-5)
        assert np.allclose(regressed.latent["se"], plain.latent["se"], atol=1e-5)


def two_groups(n_per_group: int = 1500) -> tuple[pd.DataFrame, np.ndarray]:
    """Responses of two groups with different attribute distributions, and the labels."""
    spec = Model.uniform(DINA(), q_matrix=Q)
    mastery = attribute_patterns(3).sum(axis=1)
    parts = []
    for g, slope in enumerate([-0.4, 0.5]):
        probs = np.exp(slope * mastery + 0.3 * (attribute_patterns(3)[:, 0]))
        parts.append(
            simulate(spec, n_per_group, class_probs=probs / probs.sum(), seed=40 + g).responses
        )
    return pd.concat(parts, ignore_index=True), np.repeat(["g1", "g2"], n_per_group)


@pytest.mark.parametrize("latent", [Saturated(), Independent()])
def test_group_indicator_is_the_multiple_group_model(latent):
    """A group indicator as the only covariate gives the multiple-group model.

    For ``Saturated`` both are the saturated distribution in every group; for ``Independent``
    both are independent attributes with their own log-odds in every group, the intercept being
    the first group's log-odds and the slope the difference.
    """
    responses, labels = two_groups()
    base = Model.uniform(DINA(), q_matrix=Q)
    groups = fit(base.with_groups(g1=latent, g2=latent), responses, group=labels, method=TIGHT)
    covariates = pd.DataFrame({"g2": (labels == "g2").astype(float)})
    regressed = fit(
        base.with_latent(latent).with_covariates(["g2"]),
        responses,
        covariates=covariates,
        method=TIGHT,
    )
    assert regressed.converged
    assert np.isclose(regressed.loglik, groups.loglik, rtol=0, atol=1e-6)
    assert regressed.n_params == groups.n_params
    assert np.allclose(regressed.item_class_probs, groups.item_class_probs, atol=1e-6)
    assert np.allclose(regressed.parameters["se"], groups.parameters["se"], atol=1e-5)
    priors = regressed.prior_class_probs(pd.DataFrame({"g2": [0.0, 1.0]}))
    assert np.allclose(priors.to_numpy(), groups.class_probs, atol=1e-6)
    assert np.allclose(regressed.posterior, groups.posterior, atol=1e-6)
    if isinstance(latent, Independent):
        table = regressed.latent
        first = groups.latent[groups.latent["group"] == "g1"]["estimate"].to_numpy()
        second = groups.latent[groups.latent["group"] == "g2"]["estimate"].to_numpy()
        intercepts = table[table["covariate"] == "(intercept)"]
        slopes = table[table["covariate"] == "g2"]
        assert np.allclose(intercepts["estimate"], first, atol=1e-5)
        assert np.allclose(slopes["estimate"], second - first, atol=1e-5)
        # Delta method on the multiple-group covariance: var(b - a) = va + vb - 2 cov(a, b).
        latent = np.flatnonzero(groups.free_parameters["block"] == "latent")
        vcov = groups.vcov[np.ix_(latent, latent)]
        K = len(first)
        difference = np.hstack([-np.eye(K), np.eye(K)])
        assert np.allclose(intercepts["se"], np.sqrt(np.diag(vcov)[:K]), atol=1e-5)
        expected = np.sqrt(np.diag(difference @ vcov @ difference.T))
        assert np.allclose(slopes["se"], expected, atol=1e-5)


@pytest.mark.parametrize("latent", [Saturated(), Independent(), LogLinear(2)])
def test_estimates_are_a_stationary_point(latent, simulated):
    """The score of the marginal likelihood is 0, and the structural M-step does not move."""
    responses, covariates, _ = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_latent(latent).with_covariates(["x1", "x2"])
    result = fit(spec, responses, covariates=covariates, method=TIGHT, se=None)
    assert result.converged
    design = result._design
    covariate = covariate_design(spec, design)
    regression = covariate.regression(np.column_stack([np.ones(len(covariates)), covariates]))
    values = responses.to_numpy(dtype=float)
    problem = build_problem(design, values, np.ones_like(values), regression=regression)
    parameterization = result._parameterization
    theta = jnp.asarray(result.free_parameters["estimate"].to_numpy())
    gradient = jax.grad(lambda t: parameterization.log_likelihood(t, problem, 0.0))(theta)
    assert np.abs(np.asarray(gradient)).max() < 1e-3
    posterior = jnp.asarray(result.posterior)

    def structural(free: jax.Array) -> jax.Array:
        return jnp.sum(posterior * regression_log_priors(free, regression, problem.class_mask))

    structural_gradient = jax.grad(structural)(jnp.asarray(result._latent_params))
    assert np.abs(np.asarray(structural_gradient)).max() < 1e-4


def test_recovers_the_generating_coefficients(simulated):
    """Independent attributes with covariates: the logistic regressions are recovered."""
    responses, covariates, gamma = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_latent(Independent())
    result = fit(spec.with_covariates(["x1", "x2"]), responses, covariates=covariates)
    assert result.converged
    table = result.latent
    assert list(table.columns) == ["param", "covariate", "estimate", "se"]
    assert list(table["param"]) == [a for a in ("A1", "A2", "A3") for _ in range(3)]
    assert list(table["covariate"]) == ["(intercept)", "x1", "x2"] * 3
    z = (table["estimate"].to_numpy() - gamma.ravel()) / table["se"].to_numpy()
    assert np.abs(z).max() < 4
    assert result.n_params == len(table) + len(result.parameters)


def test_saturated_reference_and_labels(simulated):
    """The multinomial logit is against the pattern 000, and the classes average the persons."""
    responses, covariates, _ = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_covariates(["x1", "x2"])
    result = fit(spec, responses, covariates=covariates, se=None)
    params = result.latent["param"].unique()
    assert list(params) == [
        f"log({p}/000)" for p in ["001", "010", "011", "100", "101", "110", "111"]
    ]
    assert (
        result.free_parameters["param"].iloc[-3:]
        == [f"log(111/000) ~ {c}" for c in ("(intercept)", "x1", "x2")]
    ).all()
    priors = result.prior_class_probs(covariates)
    assert np.allclose(priors.mean(axis=0).to_numpy(), result.class_probs)
    assert np.allclose(result.classes["proportion"], result.class_probs)
    assert np.allclose(priors.sum(axis=1), 1)


def test_score_uses_the_persons_priors(simulated):
    responses, covariates, _ = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_latent(Independent()).with_covariates(["x1"])
    result = fit(spec, responses, covariates=covariates, se=None)
    eap = result.score(responses, covariates=covariates)
    assert np.allclose(eap.to_numpy(), result.posterior @ result._design.patterns, atol=1e-10)
    plain = fit(Model.uniform(DINA(), q_matrix=Q).with_latent(Independent()), responses, se=None)
    mle = result.score(responses, method="MLE")
    assert mle.shape == (len(responses), 3)
    assert not np.allclose(eap.to_numpy(), plain.score(responses).to_numpy())
    with pytest.raises(SpecificationError, match="covariates="):
        result.score(responses)
    with pytest.raises(SpecificationError, match="covariates are given"):
        plain.score(responses, covariates=covariates)


def test_diagnostics_need_shared_proportions(simulated):
    responses, covariates, _ = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_covariates(["x1"])
    result = fit(spec, responses, covariates=covariates, se=None)
    for call in (
        lambda: result.m2(responses),
        lambda: result.item_fit(responses),
        lambda: result.classification_accuracy(responses),
        lambda: result.person_fit(responses),
        lambda: result.item_model_tests(responses),
        lambda: result.validate_q_matrix(responses),
    ):
        with pytest.raises(SpecificationError, match="covariates"):
            call()


def test_specification_errors():
    base = Model.uniform(DINA(), q_matrix=Q)
    with pytest.raises(SpecificationError, match="at least one"):
        base.with_covariates([])
    with pytest.raises(SpecificationError, match="unique"):
        base.with_covariates(["x", "x"])
    with pytest.raises(SpecificationError, match="HigherOrder"):
        base.with_latent(HigherOrder()).with_covariates(["x"])
    with pytest.raises(SpecificationError, match="HigherOrder"):
        base.with_covariates(["x"]).with_latent(HigherOrder())
    with pytest.raises(SpecificationError, match="hierarchy"):
        base.with_hierarchy([("A1", "A2")]).with_covariates(["x"])
    with pytest.raises(SpecificationError, match="single-population"):
        base.with_groups(g1=Saturated(), g2=Saturated()).with_covariates(["x"])
    with pytest.raises(SpecificationError, match="longitudinal"):
        base.longitudinal(times=2).with_covariates(["x"])
    with pytest.raises(SpecificationError, match="single-population"):
        Model.uniform(DINA(), q_matrix=[[1], [2], [1]], attribute_levels=[3]).with_covariates(["x"])
    with pytest.raises(SpecificationError, match="single-level"):
        base.with_clusters(2).with_covariates(["x"])


def test_data_errors(simulated):
    responses, covariates, _ = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_covariates(["x1"])
    with pytest.raises(SpecificationError, match="covariates="):
        fit(spec, responses)
    with pytest.raises(SpecificationError, match="covariates are given"):
        fit(Model.uniform(DINA(), q_matrix=Q), responses, covariates=covariates)
    with pytest.raises(SpecificationError, match="VB"):
        fit(spec, responses, covariates=covariates, method=VB())
    with pytest.raises(SpecificationError, match="track=True"):
        fit(spec, responses, covariates=covariates, method=EM(track=True))
    with pytest.raises(SpecificationError, match="DataFrame"):
        fit(spec, responses, covariates=covariates.to_numpy())
    with pytest.raises(SpecificationError, match="lacks"):
        fit(spec, responses, covariates=covariates[["x2"]])
    with pytest.raises(SpecificationError, match="rows"):
        fit(spec, responses, covariates=covariates.iloc[:10])
    with pytest.raises(SpecificationError, match="index"):
        fit(spec, responses, covariates=covariates.iloc[::-1])
    with pytest.raises(SpecificationError, match="numeric"):
        fit(spec, responses, covariates=covariates.assign(x1="a"))
    with pytest.raises(SpecificationError, match="missing"):
        fit(spec, responses, covariates=covariates.assign(x1=np.nan))
    with pytest.raises(SpecificationError, match="collinear"):
        fit(spec, responses, covariates=covariates.assign(x1=2.0))
    collinear = Model.uniform(DINA(), q_matrix=Q).with_covariates(["x1", "x3"])
    with pytest.raises(SpecificationError, match="collinear"):
        fit(collinear, responses, covariates=covariates.assign(x3=2 * covariates["x1"]))
    # An array of responses has no index to check against.
    result = fit(spec, responses.to_numpy(), covariates=covariates.iloc[::-1], se=None)
    assert result.converged


def test_simulate_with_proportions_per_person():
    spec = Model.uniform(DINA(), q_matrix=Q)
    probs = np.zeros((4000, 8))
    probs[:2000, 0] = 1
    probs[2000:, [3, 7]] = 0.5
    data = simulate(spec, 4000, class_probs=probs, seed=1)
    patterns = data.attributes.to_numpy()
    assert (patterns[:2000] == 0).all()
    tail = patterns[2000:]
    assert (tail[:, 1:] == 1).all()
    assert 0.45 < tail[:, 0].mean() < 0.55
    with pytest.raises(SpecificationError, match="one such row per person"):
        simulate(spec, 10, class_probs=probs)


def test_summary_names_the_covariates(simulated):
    responses, covariates, _ = simulated
    spec = Model.uniform(DINA(), q_matrix=Q).with_covariates(["x1", "x2"])
    result = fit(spec, responses, covariates=covariates, se=None)
    assert "covariates: x1, x2" in result.summary()
    assert "attribute prevalence" in result.summary()


POLCA = json.loads((Path(__file__).parent / "reference" / "covariates_polca.json").read_text())


def test_unrestricted_model_matches_polca():
    """G-DINA items requiring every attribute with covariates: poLCA's latent class regression."""
    from compare_covariates_polca import our_fit, simulate_lca

    responses, covariates = simulate_lca()
    result = our_fit(responses, covariates)
    assert result.converged
    assert np.isclose(result.loglik, POLCA["loglik"], rtol=0, atol=1e-6)
    assert np.allclose(result.item_class_probs, POLCA["item_class_probs"], atol=1e-5)
    assert np.allclose(result.latent["estimate"], POLCA["coefficients"], atol=1e-5)
    assert np.allclose(result.latent["se"], POLCA["se"], rtol=1e-5)
