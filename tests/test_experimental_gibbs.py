"""Gibbs sampling of the DINA and DINO models (flexpydcm.experimental).

No R package with a sampler of this model is installed for reference values, and MCMC output would
not be one (CONTRIBUTING.md): the draws are checked against the exact posterior of small
problems, computed by enumeration without the kernel, and against EM and VB in a large sample.
The diagnostics are checked against the R package posterior.
"""

import itertools
import json
import sys
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import betainc, betaln, gammaln, logsumexp
from scipy.stats import beta, kstest

from flexpydcm import (
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    VB,
    BetaPrior,
    DirichletPrior,
    HigherOrder,
    Model,
    fit,
    simulate,
)
from flexpydcm.errors import ConvergenceWarning, PrecisionError, SpecificationError
from flexpydcm.experimental import (
    ExperimentalWarning,
    GibbsPriors,
    MissingDependencyError,
    _gibbs,
    diagnostics,
    fit_gibbs,
)
from tests.conftest import Q_MATRIX

pytestmark = pytest.mark.filterwarnings(
    "ignore::flexpydcm.experimental.ExperimentalWarning",
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "gibbs_diagnostics.json").read_text())


# --- the exact posterior of a small problem -------------------------------------------------


@cache
def item_integrals(shapes):
    r"""Log normaliser, E[g] and E[s] of the truncated pair g < 1 - s with these Beta shapes.

    The integral over s is an incomplete beta function; with integer shapes the remaining
    integrand is a polynomial in g, which 40 Gauss-Legendre nodes integrate exactly.
    """
    a_g, b_g, a_s, b_s = shapes
    nodes, weights = np.polynomial.legendre.leggauss(40)
    g, w = (nodes + 1) / 2, weights / 2
    density = w * g ** (a_g - 1) * (1 - g) ** (b_g - 1)
    slip = np.exp(betaln(a_s, b_s)) * betainc(a_s, b_s, 1 - g)
    slip_first = np.exp(betaln(a_s + 1, b_s)) * betainc(a_s + 1, b_s, 1 - g)
    total = density @ slip
    return np.log(total), (density * g) @ slip / total, density @ slip_first / total


def exact_posterior(x, eta, priors):
    """Posterior means by summing over every assignment of the persons to the classes.

    ``eta`` (J, C) are the ideal responses of the permitted classes.
    """
    n_persons, n_classes = x.shape[0], eta.shape[1]
    observed = ~np.isnan(x)
    prior_g, prior_s = priors.guessing, priors.slip
    delta = priors.class_probs.concentration
    log_weights, guessing, slip, proportions, assignments = [], [], [], [], []
    for assignment in itertools.product(range(n_classes), repeat=n_persons):
        z = np.array(assignment)
        counts = np.bincount(z, minlength=n_classes)
        log_weight = gammaln(delta + counts).sum()
        g_means, s_means = [], []
        for j in range(x.shape[1]):
            able = eta[j, z] == 1
            seen = observed[:, j]
            right = x[:, j] == 1
            shapes = (
                prior_g.a + int((seen & ~able & right).sum()),
                prior_g.b + int((seen & ~able & ~right).sum()),
                prior_s.a + int((seen & able & ~right).sum()),
                prior_s.b + int((seen & able & right).sum()),
            )
            log_total, g_mean, s_mean = item_integrals(shapes)
            log_weight += log_total
            g_means.append(g_mean)
            s_means.append(s_mean)
        log_weights.append(log_weight)
        guessing.append(g_means)
        slip.append(s_means)
        proportions.append((delta + counts) / (n_classes * delta + n_persons))
        assignments.append(z)
    weights = np.exp(np.array(log_weights) - logsumexp(log_weights))
    members = np.array(assignments)[:, :, None] == np.arange(n_classes)
    return {
        "guessing": weights @ np.array(guessing),
        "slip": weights @ np.array(slip),
        "class_probs": weights @ np.array(proportions),
        "posterior": np.einsum("a,anc->nc", weights, members),
    }


SMALL_X = np.array(
    [[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, np.nan], [1, 0, 1], [0, 0, 1], [1, np.nan, 1]]
)
SMALL_Q = np.array([[1, 0], [0, 1], [1, 1]])
INFORMATIVE = GibbsPriors(
    guessing=BetaPrior(2, 5), slip=BetaPrior(1, 3), class_probs=DirichletPrior(2.0)
)
SMALL_CASES = {
    "dina": (DINA(), False, GibbsPriors()),
    "dino_informative": (DINO(), False, INFORMATIVE),
    "dina_hierarchy": (DINA(), True, INFORMATIVE),
}


@pytest.mark.parametrize("case", SMALL_CASES)
def test_draws_match_the_exact_posterior(case):
    """Posterior means within 5 Monte Carlo standard errors, with missing responses."""
    item_model, hierarchy, priors = SMALL_CASES[case]
    spec = Model.uniform(item_model, q_matrix=SMALL_Q)
    if hierarchy:
        spec = spec.with_hierarchy([("A1", "A2")])
    result = fit_gibbs(
        spec, SMALL_X, key=jax.random.key(1), n_warmup=500, n_draws=5000, priors=priors
    )
    patterns = result.patterns[result.class_mask]
    mastered = patterns @ SMALL_Q.T
    eta = (mastered == SMALL_Q.sum(1)) if isinstance(item_model, DINA) else (mastered > 0)
    exact = exact_posterior(SMALL_X, eta.T.astype(int), priors)
    for name in ("guessing", "slip", "class_probs"):
        draws = result.draws[name]
        if name == "class_probs":
            assert (draws[..., ~result.class_mask] == 0).all()
            draws = draws[..., result.class_mask]
        for i, expected in enumerate(exact[name]):
            error = diagnostics.mcse_mean(draws[..., i])
            assert error < 0.005
            assert abs(draws[..., i].mean() - expected) < 5 * error, (name, i)
    np.testing.assert_allclose(
        result.posterior[:, result.class_mask], exact["posterior"], atol=0.015
    )


# --- large samples: EM and VB ---------------------------------------------------------------


@pytest.fixture(scope="module", params=[DINA(), DINO()], ids=["dina", "dino"])
def large(request):
    spec = Model.uniform(request.param, q_matrix=Q_MATRIX)
    sim = simulate(spec, 3000, guessing=0.2, slip=0.15, seed=3)
    result = fit_gibbs(
        spec, sim.responses, key=jax.random.key(0), n_chains=4, n_warmup=200, n_draws=700
    )
    return spec, sim, result


def test_large_sample_agrees_with_em(large):
    """Means and SDs of the posterior approach the ML estimates and their standard errors."""
    spec, sim, result = large
    em = fit(spec, sim.responses, method=EM(tol=1e-8))
    summary = result.summary()
    success = em.item_class_probs[:, [0, -1]]  # classes 000 and 111
    # Free parameters: intercept and effect of every item; 1 - s is their sum.
    vcov = em.vcov[:28, :28].reshape(14, 2, 14, 2)
    block = vcov[np.arange(14), :, np.arange(14), :]
    for name, estimate, se in (
        ("guessing", success[:, 0], np.sqrt(block[:, 0, 0])),
        ("slip", 1 - success[:, 1], np.sqrt(block.sum(axis=(1, 2)))),
    ):
        rows = summary.loc[name]
        assert (np.abs(rows["mean"].to_numpy() - estimate) < 0.25 * se).all()
        np.testing.assert_allclose(rows["sd"], se, rtol=0.12)
    np.testing.assert_allclose(summary.loc["class_probs", "mean"], em.class_probs, atol=0.003)
    assert (summary["rhat"] < 1.03).all()
    assert (summary["q2.5"] < summary["q50"]).all() and (summary["q50"] < summary["q97.5"]).all()


def test_large_sample_agrees_with_vb(large):
    """The same uniform priors; the truncation is not active here. VB understates the SDs."""
    spec, sim, result = large
    vb = fit(spec, sim.responses, method=VB(tol=1e-8))
    np.testing.assert_allclose(
        result.draws["guessing"].mean(axis=(0, 1)), vb.item_class_probs[:, 0], atol=0.003
    )
    np.testing.assert_allclose(
        1 - result.draws["slip"].mean(axis=(0, 1)), vb.item_class_probs[:, -1], atol=0.003
    )
    np.testing.assert_allclose(
        result.draws["class_probs"].mean(axis=(0, 1)), vb.class_probs, atol=0.003
    )
    sd = result.draws["guessing"].std(axis=(0, 1))
    vb_sd = np.sqrt(vb.beta_a * vb.beta_b / (vb.beta_a + vb.beta_b) ** 2)[:, 0]
    vb_sd /= np.sqrt(vb.beta_a + vb.beta_b + 1)[:, 0]
    assert np.mean(vb_sd / sd) < 1


def test_profiles_and_loglik(large):
    spec, sim, result = large
    np.testing.assert_allclose(result.posterior.sum(axis=1), 1)
    eap = result.profiles()
    pattern = result.profiles(method="MAP")
    assert list(eap.columns) == list(spec.attribute_names)
    assert ((eap > 0.5) == pattern).to_numpy().mean() > 0.95
    assert (pattern.to_numpy() == sim.attributes.to_numpy()).mean() > 0.85
    with pytest.raises(SpecificationError, match="MLE"):
        result.profiles(method="MLE")
    # The stored log-likelihood belongs to the parameters of the same draw.
    x = sim.responses.to_numpy()
    success = np.where(
        fit(spec, sim.responses, se=None).item_class_probs > 0.5,
        1 - result.draws["slip"][1, 5][:, None],
        result.draws["guessing"][1, 5][:, None],
    )
    likelihood = np.exp(x @ np.log(success) + (1 - x) @ np.log1p(-success))
    expected = np.log(likelihood @ result.draws["class_probs"][1, 5]).sum()
    assert result.loglik[1, 5] == pytest.approx(expected, abs=1e-6)


# --- the building blocks --------------------------------------------------------------------

truncated_beta = jax.jit(_gibbs.truncated_beta)


@pytest.mark.parametrize(
    ("a", "b", "upper"),
    [
        (30.0, 70.0, 0.9),  # hardly truncated
        (30.0, 70.0, 0.15),  # far below the mean
        (1.0, 1.0, 0.05),
        (0.5, 0.5, 0.3),
        (2.0, 400.0, 0.001),
    ],
)
def test_truncated_beta_distribution(a, b, upper):
    x = np.asarray(
        truncated_beta(
            jax.random.key(2), jnp.full(4000, a), jnp.full(4000, b), jnp.full(4000, upper)
        )
    )
    assert (x > 0).all() and (x < upper).all()
    mass = beta.cdf(upper, a, b)
    assert kstest(x, lambda v: beta.cdf(v, a, b) / mass).pvalue > 1e-3


def test_truncated_beta_stays_finite_when_the_mass_underflows():
    x = np.asarray(
        truncated_beta(
            jax.random.key(0), jnp.full(4000, 5000.0), jnp.full(4000, 50.0), jnp.full(4000, 0.3)
        )
    )
    assert np.isfinite(x).all() and (x > 0).all() and (x <= 0.3).all() and x.mean() > 0.29


def test_draw_classes_skips_impossible_classes():
    log_probs = jnp.log(jnp.array([0.0, 0.3, 0.0, 0.7, 0.0]))
    classes, posterior, loglik = _gibbs.draw_classes(
        jax.random.key(0), log_probs, jnp.zeros((20000, 5))
    )
    frequency = np.bincount(np.asarray(classes), minlength=5) / 20000
    np.testing.assert_allclose(frequency, [0, 0.3, 0, 0.7, 0], atol=0.015)
    assert (frequency[[0, 2, 4]] == 0).all()
    np.testing.assert_allclose(posterior[0], [0, 0.3, 0, 0.7, 0], atol=1e-12)
    assert float(loglik) == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("case", REFERENCE["values"])
def test_diagnostics_match_r_posterior(case):
    draws = np.array(REFERENCE["draws"][case])
    for name, expected in REFERENCE["values"][case].items():
        assert getattr(diagnostics, name)(draws) == pytest.approx(expected, rel=1e-8), name


# --- the interface --------------------------------------------------------------------------

SHORT = {"n_chains": 2, "n_warmup": 20, "n_draws": 30}


@pytest.fixture(scope="module")
def small():
    spec = Model.from_items(
        {"i1": DINA(), "i2": DINO(), "i3": DINA(), "i4": DINO()},
        q_matrix=np.array([[1, 0], [0, 1], [1, 1], [1, 1]]),
    )
    return spec, simulate(spec, 60, seed=5).responses


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_same_key_reproduces_the_draws(small):
    spec, data = small
    first, again, other = (fit_gibbs(spec, data, key=jax.random.key(k), **SHORT) for k in (0, 0, 1))
    for name in first.draws:
        np.testing.assert_array_equal(first.draws[name], again.draws[name])
        assert not np.array_equal(first.draws[name], other.draws[name])
    np.testing.assert_array_equal(first.posterior, again.posterior)
    assert not np.array_equal(first.draws["slip"][0], first.draws["slip"][1])  # the chains differ
    assert (first.draws["guessing"] < 1 - first.draws["slip"]).all()


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_stored_classes_thinning_and_inference_data(small):
    spec, data = small
    result = fit_gibbs(spec, data, key=jax.random.key(0), store_classes=True, thin=3, **SHORT)
    assert result.classes.shape == (2, 30, 60)
    assert result.settings == {**SHORT, "thin": 3}
    assert "2 chains x 30 draws" in repr(result)
    pytest.importorskip("arviz")
    data_tree = result.to_inference_data()
    posterior = data_tree["posterior"]
    assert posterior["slip"].dims == ("chain", "draw", "item")
    assert posterior["class_probs"].dims == ("chain", "draw", "class")
    assert list(posterior["class_probs"].coords["class"].values) == ["00", "01", "10", "11"]
    assert posterior["classes"].dims == ("chain", "draw", "person")
    np.testing.assert_array_equal(posterior["slip"].values, result.draws["slip"])
    np.testing.assert_array_equal(data_tree["sample_stats"]["loglik"].values, result.loglik)
    assert posterior.attrs["prior_slip_a"] == 1.0


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_missing_arviz_is_explained(small, monkeypatch):
    spec, data = small
    result = fit_gibbs(spec, data, key=jax.random.key(0), **SHORT)
    monkeypatch.setitem(sys.modules, "arviz", None)
    with pytest.raises(MissingDependencyError, match=r"flexpydcm\[arviz\]"):
        result.to_inference_data()


def test_warnings(small):
    spec, data = small
    with pytest.warns(ExperimentalWarning), pytest.warns(ConvergenceWarning, match="R-hat"):
        fit_gibbs(spec, data, key=jax.random.key(0), **SHORT)


Q2 = np.array([[1, 0], [0, 1], [1, 1]])
UNSUPPORTED = {
    "GDINA": Model.uniform(GDINA(), q_matrix=Q2),
    "ACDM": Model.uniform(ACDM(), q_matrix=Q2),
    "HigherOrder": Model.uniform(DINA(), q_matrix=Q2).with_latent(HigherOrder(slopes="equal")),
    "mixture": Model.uniform(DINA(), q_matrix=Q2).with_mixture(2),
    "fixed": Model.uniform(DINA(), q_matrix=Q2).fix(item="item1", intercept=0.2),
    "polytomous": Model.uniform(
        DINA(), q_matrix=np.array([[2, 0], [0, 1], [1, 1]]), attribute_levels=3
    ),
}


@pytest.mark.parametrize("what", UNSUPPORTED)
def test_unsupported_models_are_rejected(what):
    with pytest.raises(SpecificationError, match=what):
        fit_gibbs(UNSUPPORTED[what], np.zeros((4, 3)), key=jax.random.key(0))


def test_invalid_settings_are_rejected(small):
    spec, data = small
    key = jax.random.key(0)
    for setting in ({"n_chains": 0}, {"n_warmup": -1}, {"n_draws": 1.5}, {"thin": 0}):
        with pytest.raises(SpecificationError, match=next(iter(setting))):
            fit_gibbs(spec, data, key=key, **setting)
    with pytest.raises(SpecificationError, match="GibbsPriors"):
        fit_gibbs(spec, data, key=key, priors=BetaPrior())
    with pytest.raises(SpecificationError, match="slip"):
        GibbsPriors(slip=DirichletPrior())
    with pytest.raises(SpecificationError, match="class_probs"):
        GibbsPriors(class_probs=BetaPrior())


def test_requires_x64(small):
    spec, data = small
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(PrecisionError):
            fit_gibbs(spec, data, key=jax.random.key(0))
    finally:
        jax.config.update("jax_enable_x64", True)
