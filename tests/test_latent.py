import warnings

import jax
import jax.numpy as jnp
import numpy as np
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
    _core,
    fit,
    lr_test,
    simulate,
)
from flexpydcm._design import attribute_patterns, identified_columns, structure_columns
from flexpydcm._problem import build_problem
from flexpydcm.datasets import load_ecpe, load_fraction_subtraction
from flexpydcm.errors import IdentificationWarning, SpecificationError

from .conftest import numpy_loglik

PATTERNS = attribute_patterns(3)
TIGHT = EM(tol=1e-8)


def independent_probs(prevalence):
    prevalence = np.asarray(prevalence)
    return np.prod(np.where(PATTERNS == 1, prevalence, 1 - prevalence), axis=1)


def higher_order_probs(intercepts, slopes):
    theta = np.linspace(-6, 6, 201)
    weights = np.exp(-0.5 * theta**2)
    weights /= weights.sum()
    p = 1 / (1 + np.exp(-(theta[:, None] * np.asarray(slopes) + np.asarray(intercepts))))
    joint = np.prod(np.where(PATTERNS[None] == 1, p[:, None, :], 1 - p[:, None, :]), axis=2)
    return weights @ joint


def test_hierarchy_restricts_the_patterns(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_hierarchy([("A1", "A2"), ("A2", "A3")])
    sim = simulate(spec, 3000, guessing=0.15, slip=0.1, seed=1)
    assert set(sim.attributes.astype(str).agg("".join, axis=1)) == {"000", "100", "110", "111"}
    result = fit(spec, sim.responses)
    permitted = result.classes["pattern"].isin(["000", "100", "110", "111"])
    assert (result.classes.loc[~permitted, "proportion"] == 0).all()
    assert np.abs(result.classes.loc[permitted, "proportion"] - 0.25).max() < 0.03
    assert result.n_params == 28 + 3
    assert np.isclose(result.loglik, numpy_loglik(result, sim.responses))
    assert np.isfinite(result.parameters["se"]).all()
    for method in ("EAP", "MAP", "MLE"):
        scores = result.score(sim.responses, method=method).to_numpy()
        assert (scores[:, 1] <= scores[:, 0] + 1e-12).all()
        assert (scores[:, 2] <= scores[:, 1] + 1e-12).all()
    unrestricted = fit(Model.uniform(DINA(), q_matrix=q_matrix), sim.responses, se=None)
    assert unrestricted.loglik >= result.loglik - 1e-6

    vb = fit(spec, sim.responses, method=VB())
    assert (vb.class_probs[~permitted.to_numpy()] == 0).all()
    assert np.abs(vb.class_probs - result.class_probs).max() < 0.02
    assert np.isfinite(vb.elbo) and vb.elbo < result.loglik


def test_identified_columns_under_a_hierarchy():
    patterns = attribute_patterns(2)  # 00, 01, 10, 11
    design = structure_columns(patterns, "saturated")  # intercept, a1, a2, a1:a2
    assert identified_columns(design).all()
    # a2 is a prerequisite of a1: 10 is forbidden and the main effect of a1 is the interaction.
    assert identified_columns(design[[0, 1, 3]]).tolist() == [True, False, True, True]
    additive = structure_columns(patterns, "additive")
    assert identified_columns(additive[[0, 1, 3]]).all()


def test_hierarchy_leaves_out_unidentified_item_parameters():
    """Issue #78: ECPE, G-DINA, lexical -> cohesive -> morphosyntactic."""
    ecpe = load_ecpe()
    spec = Model.uniform(GDINA(), q_matrix=ecpe.q_matrix)
    linear = spec.with_hierarchy([("lexical", "cohesive"), ("cohesive", "morphosyntactic")])
    result = fit(linear, ecpe.responses)
    # 9 items require two attributes, and pattern 10 of each is forbidden.
    assert result.n_params == 77 - 9 == 68
    assert np.isclose(result.loglik, -42751.3149, atol=1e-3)  # the likelihood is unchanged
    assert np.isclose(result.loglik, numpy_loglik(result, ecpe.responses))
    probabilities = result.item_probabilities
    forbidden = probabilities["probability"].isna()
    assert forbidden.sum() == 9
    assert set(probabilities.loc[forbidden, "pattern"]) == {"10"}
    assert probabilities.loc[~forbidden, "probability"].notna().all()
    e1 = result.parameters.query("item == 'E1'")
    assert e1["param"].tolist() == ["intercept", "cohesive", "morphosyntactic:cohesive"]
    assert np.isfinite(result.parameters["se"]).all()
    unrestricted = fit(spec, ecpe.responses, se=None)
    assert lr_test(result, unrestricted).loc["full", "df"] == 13
    # The workaround of fixing the main effect is no longer needed, and says why.
    with pytest.raises(SpecificationError, match="forbidden by the attribute hierarchy"):
        fit(linear.fix(item="E1", morphosyntactic=0.0), ecpe.responses)
    # Wald tests use the permitted patterns 00, 01 and 11: DINA and DINO keep 2 of 3.
    tests = result.item_model_tests(items=["E1"])
    assert tests["df"].tolist() == [1, 1, 0, 0, 0]


def test_independent_recovers_prevalences_and_is_nested(q_matrix):
    base = Model.uniform(GDINA(), q_matrix=q_matrix)
    sim = simulate(base, 4000, class_probs=independent_probs([0.3, 0.5, 0.7]), seed=2)
    independent = fit(base.with_latent(Independent()), sim.responses, method=TIGHT)
    assert independent.converged
    assert np.abs(independent.attributes["prevalence"] - [0.3, 0.5, 0.7]).max() < 0.04
    assert np.allclose(
        independent.class_probs, independent_probs(independent.attributes["prevalence"]), atol=1e-8
    )
    assert independent.latent["param"].tolist() == ["A1", "A2", "A3"]
    assert np.isfinite(independent.latent["se"]).all()
    log_odds = np.log(np.array([0.3, 0.5, 0.7]) / np.array([0.7, 0.5, 0.3]))
    assert (np.abs(independent.latent["estimate"] - log_odds) / independent.latent["se"] < 4).all()

    pairwise = fit(base.with_latent(LogLinear(max_order=2)), sim.responses, method=TIGHT, se=None)
    full = fit(base.with_latent(LogLinear(max_order=3)), sim.responses, method=TIGHT, se=None)
    saturated = fit(base, sim.responses, method=TIGHT, se=None)
    assert independent.loglik <= pairwise.loglik + 1e-6 <= full.loglik + 2e-6
    assert np.isclose(full.loglik, saturated.loglik, atol=1e-4)
    assert np.allclose(full.class_probs, saturated.class_probs, atol=1e-4)
    n_item = len(saturated.parameters)
    assert [r.n_params - n_item for r in (independent, pairwise, full, saturated)] == [3, 6, 7, 7]
    assert independent.bic < saturated.bic


@pytest.mark.parametrize(
    "latent", [Independent(), LogLinear(max_order=2), HigherOrder(slopes="equal")]
)
def test_latent_m_step_reaches_a_stationary_point(q_matrix, latent):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_latent(latent)
    sim = simulate(spec, 2000, class_probs=higher_order_probs([-0.5, 0, 0.5], [1.5] * 3), seed=3)
    result = fit(spec, sim.responses, method=TIGHT, se=None)
    assert result.converged
    design = result._design
    x = sim.responses.to_numpy()
    problem = build_problem(design, x, np.ones_like(x))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"]

    def loglik(latent_params):
        log_class_probs = _core.latent_log_probs(design.latent_kind, latent_params, problem)
        return _core.marginal_loglik(jnp.asarray(delta), log_class_probs, problem, 1e-4)

    gradient = jax.grad(loglik)(jnp.asarray(result.latent["estimate"].to_numpy()))
    assert np.abs(np.asarray(gradient)).max() < 1e-2
    assert np.isclose(result.loglik, numpy_loglik(result, sim.responses))


def test_higher_order_recovery_and_nesting(q_matrix):
    base = Model.uniform(DINA(), q_matrix=q_matrix)
    truth = higher_order_probs([-0.5, 0.0, 0.5], [1.5, 1.5, 1.5])
    sim = simulate(base, 6000, guessing=0.1, slip=0.1, class_probs=truth, seed=4)
    equal = fit(base.with_latent(HigherOrder(slopes="equal")), sim.responses, method=TIGHT)
    assert equal.converged
    assert equal.latent["param"].tolist() == [
        "intercept[A1]", "intercept[A2]", "intercept[A3]", "slope",
    ]  # fmt: skip
    assert np.isfinite(equal.latent["se"]).all()
    z = (equal.latent["estimate"] - [-0.5, 0.0, 0.5, 1.5]) / equal.latent["se"]
    assert (z.abs() < 4).all()
    assert np.abs(equal.class_probs - truth).max() < 0.03

    fixed = fit(base.with_latent(HigherOrder(slopes="fixed")), sim.responses, se=None)
    free = fit(base.with_latent(HigherOrder(slopes="free")), sim.responses, se=None)
    independent = fit(base.with_latent(Independent()), sim.responses, se=None)
    saturated = fit(base, sim.responses, se=None)
    assert fixed.loglik <= equal.loglik + 1e-4
    assert independent.loglik <= equal.loglik + 1e-4  # slope 0 is independence
    assert equal.loglik <= free.loglik + 1e-3 <= saturated.loglik + 2e-3
    n_item = len(saturated.parameters)
    assert [r.n_params - n_item for r in (fixed, equal, free)] == [3, 4, 6]
    assert "HigherOrder" in repr(equal)


def test_invalid_latent_specifications(q_matrix):
    base = Model.uniform(DINA(), q_matrix=q_matrix)
    two = Model.uniform(DINA(), q_matrix=[[1, 0], [0, 1], [1, 1]])
    for build in (
        lambda: base.with_latent("saturated"),
        lambda: base.with_latent(LogLinear(max_order=4)),
        lambda: LogLinear(max_order=0),
        lambda: HigherOrder(slopes="rasch"),
        lambda: two.with_latent(HigherOrder(slopes="free")),
        lambda: base.with_hierarchy([("A1", "A9")]),
        lambda: base.with_hierarchy([("A1", "A1")]),
    ):
        with pytest.raises(SpecificationError):
            build()
    data = simulate(base, 100, seed=0).responses
    with pytest.raises(SpecificationError, match="Saturated"):
        fit(base.with_latent(Independent()), data, method=VB())


def test_unidentified_and_diverging_structural_parameters_warn():
    """Issue #82: fraction subtraction with DINA items, eight attributes, 536 persons."""
    frac = load_fraction_subtraction()
    spec = Model.uniform(DINA(), q_matrix=frac.q_matrix)
    with pytest.warns(IdentificationWarning, match="18 of 76 free parameters") as record:
        result = fit(spec.with_latent(LogLinear(max_order=2)), frac.responses)
    assert result.latent["se"].isna().sum() == 18
    assert "convert_whole" in str(record[0].message)
    with pytest.warns(IdentificationWarning, match="beyond ±20") as record:
        result = fit(spec.with_latent(HigherOrder(slopes="free")), frac.responses)
    assert "intercept[subtract_numerators], slope[subtract_numerators]" in str(record[0].message)
    assert (result.latent["estimate"].abs() > 20).sum() == 2


def test_identified_structural_model_does_not_warn():
    ecpe = load_ecpe()
    spec = Model.uniform(GDINA(), q_matrix=ecpe.q_matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for latent in (LogLinear(max_order=2), HigherOrder(slopes="free")):
            fit(spec.with_latent(latent), ecpe.responses)
