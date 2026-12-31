"""Gibbs sampling of the DINA, DINO, G-DINA and LLM models (flexpydcm.experimental).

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
from scipy.special import betainc, betaln, expit, gammaln, logsumexp
from scipy.stats import beta, kstest, truncnorm

from flexpydcm import (
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    LLM,
    VB,
    BetaPrior,
    DirichletPrior,
    LogLinear,
    Model,
    NormalPrior,
    errors,
    fit,
    simulate,
)
from flexpydcm._polya_gamma import polya_gamma, polya_gamma_mean, polya_gamma_sum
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


SMALL_X = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, np.nan], [1, 0, 1], [1, np.nan, 1]])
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


@cache
def ordered_integrals(counts):
    r"""Log normaliser and means of theta_00 <= theta_01, theta_10 <= theta_11, uniform prior.

    ``counts`` are (correct, incorrect) for the groups 00, 01, 10, 11. Given the outer two, the
    inner two are independent between them; the outer integral over 0 < x < y < 1 is a polynomial
    in (x / y, y), which 40 x 40 Gauss-Legendre nodes integrate exactly.
    """
    nodes, weights = np.polynomial.legendre.leggauss(40)
    nodes, weights = (nodes + 1) / 2, weights / 2
    y = nodes[:, None]
    x = y * nodes[None, :]
    w = weights[:, None] * weights[None, :] * y

    def outer(value, right, wrong):
        return value**right * (1 - value) ** wrong

    def between(right, wrong):
        a, b = right + 1, wrong + 1
        return np.exp(betaln(a, b)) * (betainc(a, b, y) - betainc(a, b, x))

    (r0, w0), (r1, w1), (r2, w2), (r3, w3) = counts
    base = w * outer(x, r0, w0) * outer(y, r3, w3)
    total = (base * between(r1, w1) * between(r2, w2)).sum()
    means = [
        (base * x * between(r1, w1) * between(r2, w2)).sum(),
        (base * between(r1 + 1, w1) * between(r2, w2)).sum(),
        (base * between(r1, w1) * between(r2 + 1, w2)).sum(),
        (base * y * between(r1, w1) * between(r2, w2)).sum(),
    ]
    return np.log(total), np.array(means) / total


@cache
def free_integrals(counts):
    """The same without the order constraint, and for the single pair of a one-attribute item."""
    shapes = np.array(counts) + 1
    return betaln(*shapes.T).sum(), shapes[:, 0] / shapes.sum(axis=1)


@pytest.mark.parametrize("monotone", [True, False])
def test_gdina_draws_match_the_exact_posterior(monotone):
    """A G-DINA item with two attributes next to DINA items, against enumeration."""
    items = {"i1": DINA(), "i2": DINA(), "i3": GDINA(monotone=monotone)}
    spec = Model.from_items(items, q_matrix=SMALL_Q)
    result = fit_gibbs(spec, SMALL_X, key=jax.random.key(3), n_warmup=500, n_draws=5000)
    assert result.group_labels == (("0", "1"), ("0", "1"), ("00", "01", "10", "11"))
    success = result.draws["success_probs"]
    assert np.isnan(success[:, :, :2, 2:]).all() and np.isfinite(success[:, :, 2]).all()
    observed = ~np.isnan(SMALL_X)
    groups = np.array([result.patterns[:, 0], result.patterns[:, 1], [0, 1, 2, 3]]).astype(int)
    log_weights, means = [], []
    for assignment in itertools.product(range(4), repeat=len(SMALL_X)):
        z = np.array(assignment)
        log_weight = gammaln(1 + np.bincount(z, minlength=4)).sum()
        mean = []
        for j in range(3):
            counts = tuple(
                (
                    int((observed[:, j] & (groups[j, z] == g) & (SMALL_X[:, j] == 1)).sum()),
                    int((observed[:, j] & (groups[j, z] == g) & (SMALL_X[:, j] == 0)).sum()),
                )
                for g in range(4 if j == 2 else 2)
            )
            if j < 2:
                (r0, w0), (r1, w1) = counts
                log_total, g_mean, s_mean = item_integrals((1 + r0, 1 + w0, 1 + w1, 1 + r1))
                values = np.array([g_mean, 1 - s_mean])
            else:
                log_total, values = (ordered_integrals if monotone else free_integrals)(counts)
            log_weight += log_total
            mean.append(values)
        log_weights.append(log_weight)
        means.append(np.concatenate(mean))
    weights = np.exp(np.array(log_weights) - logsumexp(log_weights))
    exact = weights @ np.array(means)
    drawn = [*success[:, :, 0, :2].T, *success[:, :, 1, :2].T, *success[:, :, 2].T]
    for draws, expected in zip(drawn, exact, strict=True):
        error = diagnostics.mcse_mean(draws.T)
        assert error < 0.006
        assert abs(draws.mean() - expected) < 5 * error
    ordered = (success[:, :, 2, 0] <= success[:, :, 2, 1:3].min(axis=2)) & (
        success[:, :, 2, 3] >= success[:, :, 2, 1:3].max(axis=2)
    )
    assert ordered.all() == monotone


LOGIT_PRIORS = GibbsPriors(intercept=NormalPrior(-0.5, 1.0), effects=NormalPrior(1.0, 1.0))


@pytest.mark.parametrize(
    "item_model", [LLM(), LLM(monotone=True), GDINA(link="logit", monotone=True)], ids=str
)
@pytest.mark.parametrize("method", ["approximate", "exact"])
def test_logit_draws_match_the_exact_posterior(item_model, method):
    """Items on the logit scale against enumeration of the classes.

    The integrals over the coefficients are averages over 200,000 draws from the prior (truncated
    by rejection), the same for every assignment, which adds an error of about 0.003.
    """
    spec = Model.uniform(item_model, q_matrix=SMALL_Q)
    result = fit_gibbs(
        spec,
        SMALL_X,
        key=jax.random.key(3),
        n_warmup=500,
        n_draws=6000,
        priors=LOGIT_PRIORS,
        polya_gamma=method,
    )
    assert result.settings["exact_polya_gamma"] == (method == "exact")
    is_llm = isinstance(item_model, LLM)
    main = ("intercept", "A1", "A2")
    assert result.param_names[2] == (main if is_llm else (*main, "A1:A2"))
    one = np.array([[1, 0], [1, 1]])
    two = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    designs = [one, one, two[:, :3] if is_llm else two]
    rng = np.random.default_rng(0)
    log_p, coefficients = [], []
    for design in designs:
        draws = rng.normal(1.0, 1.0, (600_000, design.shape[1]))
        draws[:, 0] -= 1.5
        if item_model.monotone:
            logits = draws @ design.T
            pairs = [(0, 1)] if len(design) == 2 else [(0, 1), (0, 2), (1, 3), (2, 3)]
            draws = draws[np.all([logits[:, a] <= logits[:, b] for a, b in pairs], axis=0)]
        draws = draws[:200_000]
        assert len(draws) == 200_000
        logits = draws @ design.T
        log_p.append((np.log(expit(logits)), np.log(expit(-logits))))
        coefficients.append(draws)

    @cache
    def integrals(j, counts):
        right, wrong = np.array(counts).T
        weights = np.exp(log_p[j][0] @ right + log_p[j][1] @ wrong)
        return np.log(weights.mean()), weights @ coefficients[j] / weights.sum()

    observed = ~np.isnan(SMALL_X)
    groups = np.array([result.patterns[:, 0], result.patterns[:, 1], [0, 1, 2, 3]]).astype(int)
    log_weights, means = [], []
    for assignment in itertools.product(range(4), repeat=len(SMALL_X)):
        z = np.array(assignment)
        log_weight = gammaln(1 + np.bincount(z, minlength=4)).sum()
        mean = []
        for j, design in enumerate(designs):
            member = observed[:, j] & (groups[j, z] == np.arange(len(design))[:, None])
            counts = tuple(
                (int((m & (SMALL_X[:, j] == 1)).sum()), int((m & (SMALL_X[:, j] == 0)).sum()))
                for m in member
            )
            log_total, values = integrals(j, counts)
            log_weight += log_total
            mean.append(values)
        log_weights.append(log_weight)
        means.append(np.concatenate(mean))
    weights = np.exp(np.array(log_weights) - logsumexp(log_weights))
    exact = weights @ np.array(means)
    params = result.draws["item_params"]
    drawn = [params[:, :, j, i] for j in range(3) for i in range(designs[j].shape[1])]
    for draws, expected in zip(drawn, exact, strict=True):
        error = diagnostics.mcse_mean(draws)
        assert error < 0.02
        assert abs(draws.mean() - expected) < 4.5 * error + 0.01


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")  # short chains
def test_monotone_llm_draws_satisfy_the_constraint():
    """No main effect is negative, although the data of the last item ask for negative ones."""
    q_matrix = np.array([[1, 0], [0, 1]] * 3 + [[1, 1]])
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 200, seed=4).responses
    data.iloc[:, 6] = 1 - data.iloc[:, 6]
    settings = {"key": jax.random.key(0), "n_chains": 2, "n_warmup": 100, "n_draws": 100}
    drawn = {
        monotone: fit_gibbs(
            Model.uniform(LLM(monotone=monotone), q_matrix=q_matrix), data, **settings
        ).draws
        for monotone in (True, False)
    }
    effects = drawn[True]["item_params"][..., 1:]
    assert (effects[~np.isnan(effects)] >= 0).all()
    success = drawn[True]["success_probs"][:, :, 6]  # groups 00, 01, 10, 11
    assert (np.diff(success[..., [0, 1, 3]]) >= 0).all()
    assert (np.diff(success[..., [0, 2, 3]]) >= 0).all()
    assert (drawn[False]["item_params"][:, :, 6, 1:].mean(axis=(0, 1)) < 0).any()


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


@pytest.fixture(scope="module")
def large_gdina():
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    sim = simulate(spec, 5000, guessing=0.15, slip=0.15, seed=3)
    settings = {"n_chains": 4, "n_warmup": 200, "n_draws": 700}
    free = fit_gibbs(spec, sim.responses, key=jax.random.key(0), **settings)
    ordered = fit_gibbs(
        Model.uniform(GDINA(monotone=True), q_matrix=Q_MATRIX),
        sim.responses,
        key=jax.random.key(0),
        **settings,
    )
    return spec, sim, free, ordered


def by_group(fit_table, result):
    """Values of an EM or VB table in the layout of the summary rows of ``success_probs``."""
    names = fit_table["item"] + "[" + fit_table["pattern"] + "]"
    return fit_table.set_index(names).loc[result.summary().loc["success_probs"].index]


def test_large_sample_gdina_agrees_with_em_and_vb(large_gdina):
    """Without the constraint: ML estimates and standard errors, and VB with the same prior."""
    spec, sim, free, _ = large_gdina
    rows = free.summary().loc["success_probs"]
    em = fit(spec, sim.responses, method=EM(tol=1e-8))
    vb = fit(spec, sim.responses, method=VB(tol=1e-8))
    # The covariance matrix starts with the item parameters, in item order.
    design, start, ses = em._design, 0, []
    for j, labels in enumerate(design.reduced_labels):
        stop = start + len(labels)
        contrast = design.M[j][design.reduced_patterns(j)[1]][:, : len(labels)]
        ses.append(np.sqrt(np.diag(contrast @ em.vcov[start:stop, start:stop] @ contrast.T)))
        start = stop
    se = np.concatenate(ses)
    estimate = by_group(em.item_probabilities, free)["probability"].to_numpy()
    assert (np.abs(rows["mean"].to_numpy() - estimate) < 0.35 * se).all()
    np.testing.assert_allclose(rows["sd"], se, rtol=0.15)
    vb_mean = by_group(vb.item_probabilities, free)["probability"].to_numpy()
    assert (np.abs(rows["mean"].to_numpy() - vb_mean) < 0.25 * se).all()
    assert (free.summary()["rhat"] < 1.03).all()


def test_large_sample_gdina_monotone(large_gdina):
    """The constraint holds in every draw and changes little where the order is clear."""
    _, _, free, ordered = large_gdina
    for j, labels in enumerate(ordered.group_labels):
        draws = ordered.draws["success_probs"][:, :, j]
        for g, h in itertools.permutations(range(len(labels)), 2):
            if g & ~h == 0:
                assert (draws[..., g] <= draws[..., h]).all()
    np.testing.assert_allclose(
        ordered.draws["class_probs"].mean(axis=(0, 1)),
        free.draws["class_probs"].mean(axis=(0, 1)),
        atol=0.004,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "item_model", [LLM(), LLM(monotone=True), GDINA(link="logit", monotone=True)], ids=str
)
def test_large_sample_logit_items_agree_with_em(item_model):
    """Coefficients against the ML estimates and standard errors, with a wide prior.

    EM does not fit the monotone LLM; the ML estimates of the LLM are far from its constraint.
    """
    q_matrix = Q_MATRIX[Q_MATRIX.sum(axis=1) < 3]
    spec = Model.uniform(item_model, q_matrix=q_matrix)
    sim = simulate(spec, 2000, guessing=0.15, slip=0.15, seed=3)
    wide = NormalPrior(0, 10)
    result = fit_gibbs(
        spec,
        sim.responses,
        key=jax.random.key(0),
        n_chains=2,
        n_warmup=150,
        n_draws=600,
        priors=GibbsPriors(intercept=wide, effects=wide),
    )
    em_spec = Model.uniform(LLM(), q_matrix=q_matrix) if isinstance(item_model, LLM) else spec
    em = fit(em_spec, sim.responses, method=EM(tol=1e-8))
    rows = result.summary().loc["item_params"]
    estimates = em.parameters
    assert list(rows.index) == list(estimates["item"] + "[" + estimates["param"] + "]")
    se = estimates["se"].to_numpy()
    if isinstance(item_model, LLM):
        assert (np.abs(rows["mean"].to_numpy() - estimates["estimate"]) < 0.45 * se).all()
        np.testing.assert_allclose(rows["sd"], se, rtol=0.2)
    else:  # the constraint is close to active: compare the success probabilities
        success = by_group(em.item_probabilities, result)["probability"].to_numpy()
        drawn = result.summary().loc["success_probs"]
        assert (np.abs(drawn["mean"].to_numpy() - success) < 0.8 * drawn["sd"].to_numpy()).all()
    np.testing.assert_allclose(
        result.draws["class_probs"].mean(axis=(0, 1)), em.class_probs, atol=0.006
    )


def test_one_attribute_gdina_items_agree_with_dina():
    """With one attribute per item the monotone G-DINA model is the DINA model."""
    q_matrix = np.array([[1, 0], [0, 1]] * 4)
    dina = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(dina, 400, guessing=0.2, slip=0.2, seed=2).responses
    settings = {"n_warmup": 300, "n_draws": 2000}
    first = fit_gibbs(dina, data, key=jax.random.key(0), **settings)
    second = fit_gibbs(
        Model.uniform(GDINA(monotone=True), q_matrix=q_matrix),
        data,
        key=jax.random.key(1),
        **settings,
    )
    pairs = [
        (first.draws["guessing"], second.draws["success_probs"][..., 0]),
        (1 - first.draws["slip"], second.draws["success_probs"][..., 1]),
        (first.draws["class_probs"], second.draws["class_probs"]),
    ]
    for one, other in pairs:
        for i in range(one.shape[2]):
            error = np.hypot(
                diagnostics.mcse_mean(one[..., i]), diagnostics.mcse_mean(other[..., i])
            )
            assert abs(one[..., i].mean() - other[..., i].mean()) < 4.5 * error
            assert one[..., i].std() == pytest.approx(other[..., i].std(), rel=0.1)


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


@pytest.mark.parametrize(
    ("a", "b", "lower", "upper"),
    [
        (30.0, 70.0, 0.1, 0.9),
        (30.0, 70.0, 0.45, 0.5),  # above the mean: drawn by reflection
        (30.0, 70.0, 0.1, 0.15),  # below the mean
        (1.0, 1.0, 0.95, 1.0),
        (400.0, 2.0, 0.9999, 1.0),
    ],
)
def test_beta_truncated_on_both_sides(a, b, lower, upper):
    x = np.asarray(
        truncated_beta(
            jax.random.key(4), jnp.full(4000, a), jnp.full(4000, b), jnp.asarray(upper), lower
        )
    )
    assert (x >= lower).all() and (x <= upper).all() and (x < 1).all()
    # From the upper tail, where the distribution function of the last case is near 1.
    start, mass = beta.sf(upper, a, b), beta.sf(lower, a, b) - beta.sf(upper, a, b)
    assert kstest(x, lambda v: 1 - (beta.sf(v, a, b) - start) / mass).pvalue > 1e-3


def test_beta_truncated_far_in_the_upper_tail():
    """The mass above 0.7 underflows; the draws stay in the interval, near its lower end."""
    x = np.asarray(
        truncated_beta(
            jax.random.key(0), jnp.full(4000, 50.0), jnp.full(4000, 5000.0), jnp.asarray(0.71), 0.7
        )
    )
    assert (x >= 0.7).all() and (x <= 0.71).all() and x.mean() < 0.701


def test_truncated_beta_stays_finite_when_the_mass_underflows():
    x = np.asarray(
        truncated_beta(
            jax.random.key(0), jnp.full(4000, 5000.0), jnp.full(4000, 50.0), jnp.full(4000, 0.3)
        )
    )
    assert np.isfinite(x).all() and (x > 0).all() and (x <= 0.3).all() and x.mean() > 0.29


draw_polya_gamma = {
    "approximate": jax.jit(polya_gamma_sum),
    "exact": jax.jit(lambda key, n, c: polya_gamma(key, c)),
}


@pytest.mark.parametrize(
    ("method", "n"), [*(("approximate", n) for n in (1, 2, 7, 300)), ("exact", 1)]
)
@pytest.mark.parametrize("c", [0.0, 0.03, -1.0, 2.5, 8.0, 40.0])
def test_polya_gamma_sums(c, method, n):
    r"""Mean and variance, and the Laplace transform (cosh(c/2) / cosh(sqrt(c^2/4 + s/2)))^n."""
    n_draws = 100_000
    counts, tilts = jnp.full(n_draws, n), jnp.full(n_draws, c)
    x = np.asarray(draw_polya_gamma[method](jax.random.key(5), counts, tilts))
    assert (x > 0).all()
    mean = np.tanh(c / 2) / (2 * c) if c else 1 / 4
    variance = (np.sinh(c) - c) / (4 * c**3 * np.cosh(c / 2) ** 2) if c else 1 / 24
    assert float(polya_gamma_mean(jnp.asarray(c))) == pytest.approx(mean, rel=1e-12)
    assert abs(x.mean() - n * mean) < 4.5 * np.sqrt(n * variance / n_draws)
    fourth = ((x - x.mean()) ** 4).mean()
    assert abs(x.var() - n * variance) < 4.5 * np.sqrt((fourth - (n * variance) ** 2) / n_draws)
    for s in np.array([0.5, 4.0, 30.0]) / n:
        transform = np.exp(-s * x)
        expected = (np.cosh(c / 2) / np.cosh(np.sqrt(c**2 / 4 + s / 2))) ** n
        assert abs(transform.mean() - expected) < 4.5 * transform.std() / np.sqrt(n_draws)


def test_polya_gamma_sum_of_nothing_is_zero():
    x = polya_gamma_sum(jax.random.key(0), jnp.array([0, 3, 0]), jnp.array([0.0, 1.0, 5.0]))
    assert (np.asarray(x) > 0).tolist() == [False, True, False]


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_polya_gamma_option():
    """Unknown values raise; models without Pólya-Gamma variables do not depend on the option."""
    settings = {"key": jax.random.key(0), "n_chains": 1, "n_warmup": 2, "n_draws": 4}
    for model in (LLM(), DINA()):
        spec = Model.uniform(model, q_matrix=SMALL_Q)
        with pytest.raises(SpecificationError, match="'approximate' or 'exact'"):
            fit_gibbs(spec, SMALL_X, **settings, polya_gamma="fast")
        draws = [
            fit_gibbs(spec, SMALL_X, **settings, polya_gamma=method).draws["class_probs"]
            for method in ("approximate", "exact")
        ]
        assert np.array_equal(*draws) == isinstance(model, DINA)


def test_truncated_normal():
    draw = jax.jit(_gibbs.truncated_normal)
    for mean, sd, lower in ((0.5, 2.0, -np.inf), (0.0, 1.0, 0.5), (-3.0, 0.5, 1.0)):
        x = np.asarray(draw(jax.random.key(0), jnp.full(4000, mean), sd, lower))
        assert (x >= lower).all()
        reference = truncnorm((lower - mean) / sd, np.inf, loc=mean, scale=sd)
        assert kstest(x, reference.cdf).pvalue > 1e-3
    x = np.asarray(draw(jax.random.key(0), jnp.full(4000, -50.0), 1.0, 0.0))  # mass underflows
    assert (x >= 0).all() and x.mean() == pytest.approx(1 / 50, rel=0.1)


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
    assert result.settings == {**SHORT, "thin": 3, "relabel": 0}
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
    assert MissingDependencyError is errors.MissingDependencyError  # one class, two names
    with pytest.raises(errors.MissingDependencyError, match=r"flexpydcm\[arviz\]"):
        result.to_inference_data()


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_gdina_with_a_hierarchy_and_inference_data():
    """The pattern 01 of item 3 is forbidden: NaN in the draws and absent from the summary."""
    spec = Model.from_items(
        {"i1": DINA(), "i2": GDINA(), "i3": GDINA(monotone=True)}, q_matrix=SMALL_Q
    ).with_hierarchy([("A1", "A2")])
    priors = GibbsPriors(success=BetaPrior(2, 3))
    result = fit_gibbs(spec, SMALL_X, key=jax.random.key(0), priors=priors, **SHORT)
    success = result.draws["success_probs"]
    assert np.isnan(success[:, :, 2, 1]).all()
    assert (np.diff(success[:, :, 2][:, :, [0, 2, 3]], axis=2) >= 0).all()
    names = list(result.summary().loc["success_probs"].index)
    assert names == ["i1[0]", "i1[1]", "i2[0]", "i2[1]", "i3[00]", "i3[10]", "i3[11]"]
    pytest.importorskip("arviz")
    data_tree = result.to_inference_data()
    assert data_tree["posterior"]["success_probs"].dims == ("chain", "draw", "item", "group")
    labels = data_tree["constant_data"]["group_labels"].values
    assert labels.tolist() == [["0", "1", "", ""], ["0", "1", "", ""], ["00", "01", "10", "11"]]
    assert data_tree["posterior"].attrs["prior_success_b"] == 3.0


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_logit_items_with_a_hierarchy_and_inference_data():
    """Coefficients that only forbidden classes use are left out, and the constraint holds."""
    spec = Model.from_items(
        {"i1": LLM(), "i2": GDINA(link="logit"), "i3": GDINA(link="logit", monotone=True)},
        q_matrix=SMALL_Q,
    ).with_hierarchy([("A1", "A2")])
    priors = GibbsPriors(effects=NormalPrior(0.5, 1.5))
    first, again = (
        fit_gibbs(spec, SMALL_X, key=jax.random.key(0), priors=priors, **SHORT) for _ in range(2)
    )
    np.testing.assert_array_equal(first.draws["item_params"], again.draws["item_params"])
    params, success = first.draws["item_params"], first.draws["success_probs"]
    assert first.param_names[2] == ("intercept", "A1", "A1:A2")
    assert np.isnan(params[:, :, 0, 2]).all() and np.isnan(success[:, :, 2, 1]).all()
    assert (params[:, :, 2, 1:] >= 0).all()
    np.testing.assert_allclose(success[:, :, 2, 3], expit(params[:, :, 2].sum(axis=2)))
    names = list(first.summary().loc["item_params"].index)
    assert names[-3:] == ["i3[intercept]", "i3[A1]", "i3[A1:A2]"]
    pytest.importorskip("arviz")
    data_tree = first.to_inference_data()
    assert data_tree["posterior"]["item_params"].dims == ("chain", "draw", "item", "param")
    assert data_tree["constant_data"]["param_names"].values[0].tolist() == ["intercept", "A1", ""]
    assert data_tree["posterior"].attrs["prior_effects_sd"] == 1.5


def test_warnings(small):
    spec, data = small
    with pytest.warns(ExperimentalWarning), pytest.warns(ConvergenceWarning, match="R-hat"):
        fit_gibbs(spec, data, key=jax.random.key(0), **SHORT)


Q2 = np.array([[1, 0], [0, 1], [1, 1]])
UNSUPPORTED = {
    "link='log'": Model.uniform(GDINA(link="log"), q_matrix=Q2),
    "together with other items": Model.from_items(
        {"a": LLM(), "b": DINA(), "c": GDINA()}, q_matrix=Q2
    ),
    "ACDM": Model.uniform(ACDM(), q_matrix=Q2),
    "LogLinear": Model.uniform(DINA(), q_matrix=Q2).with_latent(LogLinear()),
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
    with pytest.raises(SpecificationError, match="effects"):
        GibbsPriors(effects=BetaPrior())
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
