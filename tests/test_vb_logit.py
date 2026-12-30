"""Variational Bayes with normal priors on the logit scale: LLM and log-linear CDM.

R has no reference. The lower bound is computed here from its definition, with the Pólya-Gamma
variables integrated numerically, and maximised by a general optimiser; the exact evidence comes
from enumeration and quadrature. In larger samples the posterior is compared with EM and with
Gibbs sampling.
"""

import itertools
import warnings

import jax
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln, logsumexp
from scipy.stats import norm

from flexpydcm import (
    ACDM,
    EM,
    FAM,
    GDINA,
    LLM,
    VB,
    DirichletPrior,
    HigherOrder,
    LogitVBFitResult,
    Model,
    NormalPrior,
    Saturated,
    VBFitResult,
    fit,
    simulate,
)
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import fit_gibbs

Q = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]], columns=["A", "B"]
)
PATTERNS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
PRIORS = VB(
    intercept_prior=NormalPrior(-1.0, 1.5),
    effect_prior=NormalPrior(1.0, 0.8),
    class_prior=DirichletPrior(1.7),
    logit_prior="normal",
    tol=1e-11,
    max_iter=20000,
)


# --- the lower bound, from its definition --------------------------------------------------


def item_designs(q, *, interactions=False):
    """Class design (intercept, main effects, interaction) of every item, without the package."""
    designs = []
    for row in np.asarray(q):
        X = np.column_stack([np.ones(4), PATTERNS[:, row > 0]])
        if interactions and row.sum() == 2:
            X = np.column_stack([X, PATTERNS.prod(axis=1)])
        designs.append(X)
    return designs


def polya_gamma_density(omega):
    """Density of PG(1, 0) by its alternating series (Polson, Scott & Windle, 2013)."""
    n = np.arange(200)[:, None]
    terms = (2 * n + 1) * np.exp(-((2 * n + 1) ** 2) / (8 * omega))
    return ((-1.0) ** n * terms).sum(axis=0) / np.sqrt(2 * np.pi * omega**3)


def expected_log_factor(x, mu, square):
    """Best value of E[log p(x, omega | psi)] - E[log q(omega)] over the tilts of PG(1, 0)."""
    grid = np.exp(np.linspace(np.log(1e-3), np.log(12.0), 20001))
    c = np.sqrt(square)
    tilted = np.cosh(c / 2) * np.exp(-(c**2) * grid / 2) * polya_gamma_density(grid)
    assert np.isclose(np.trapezoid(tilted, grid), 1, atol=1e-7)
    # log p(omega) - log q(omega) = c^2 omega / 2 - log cosh(c / 2)
    log_ratio = c**2 * grid / 2 - np.log(np.cosh(c / 2))
    inner = -np.log(2) + (x - 0.5) * mu - grid * square / 2 + log_ratio
    return np.trapezoid(tilted * inner, grid)


def kl_normal(mean, cov, prior_mean, prior_sd):
    precision = np.diag(1 / prior_sd**2)
    gap = mean - prior_mean
    return 0.5 * (
        np.trace(precision @ cov)
        + gap @ precision @ gap
        - len(mean)
        + 2 * np.log(prior_sd).sum()
        - np.linalg.slogdet(cov)[1]
    )


def kl_dirichlet(alpha, prior):
    return (
        gammaln(alpha.sum())
        - gammaln(alpha).sum()
        - gammaln(prior.sum())
        + gammaln(prior).sum()
        + (alpha - prior) @ (digamma(alpha) - digamma(alpha.sum()))
    )


def item_prior(method, n_params):
    a, b = method.intercept_prior, method.effect_prior
    mean = np.r_[a.mean, np.full(n_params - 1, b.mean)]
    return mean, np.r_[a.sd, np.full(n_params - 1, b.sd)]


def lower_bound(x, designs, means, covs, alpha, method, *, closed=False):
    """ELBO at given q(delta) and q(pi), with the best q(z, omega); NaN is a missing response."""
    log_joint = np.tile(digamma(alpha) - digamma(alpha.sum()), (len(x), 1))
    penalty = kl_dirichlet(alpha, np.full(4, method.class_prior.concentration))
    for j, X in enumerate(designs):
        mu = X @ means[j]
        square = mu**2 + np.einsum("lp,pq,lq->l", X, covs[j], X)
        for value in (0, 1):
            if closed:
                row = (value - 0.5) * mu - np.log(2 * np.cosh(np.sqrt(square) / 2))
            else:
                pairs = zip(mu, square, strict=True)
                row = np.array([expected_log_factor(value, m, s) for m, s in pairs])
            log_joint += np.where(x[:, [j]] == value, row, 0.0)
        penalty += kl_normal(means[j], covs[j], *item_prior(method, X.shape[1]))
    return logsumexp(log_joint, axis=1).sum() - penalty


def unpack(result, designs):
    sizes = [X.shape[1] for X in designs]
    means = [result.mean[j, :n] for j, n in enumerate(sizes)]
    return means, [result.cov[j, :n, :n] for j, n in enumerate(sizes)]


@pytest.fixture(scope="module", params=["llm", "lcdm"])
def small(request):
    q = Q.iloc[:4]
    saturated = request.param == "lcdm"
    spec = Model.uniform(GDINA(link="logit") if saturated else LLM(), q_matrix=q)
    data = simulate(spec, 60, seed=3).responses.astype(float)
    data = data.mask(np.random.default_rng(1).random(data.shape) < 0.1)
    return data, item_designs(q, interactions=saturated), fit(spec, data, method=PRIORS)


def test_elbo_equals_the_numerical_bound(small):
    data, designs, result = small
    assert isinstance(result, LogitVBFitResult)
    assert result.converged
    means, covs = unpack(result, designs)
    bound = lower_bound(data.to_numpy(), designs, means, covs, result.dirichlet, PRIORS)
    np.testing.assert_allclose(result.elbo, bound, atol=1e-5)
    closed = lower_bound(
        data.to_numpy(), designs, means, covs, result.dirichlet, PRIORS, closed=True
    )
    np.testing.assert_allclose(result.elbo, closed, atol=1e-9)


def test_a_general_optimiser_finds_the_same_solution(small):
    """BFGS over the means, Cholesky factors and Dirichlet parameters, from another start."""
    data, designs, result = small
    x = data.to_numpy()
    sizes = [X.shape[1] for X in designs]

    def split(free):
        means, covs, at = [], [], 0
        for n in sizes:
            means.append(free[at : at + n])
            at += n
            L = np.zeros((n, n))
            lower = np.tril_indices(n)
            L[lower] = free[at : at + len(lower[0])]
            L[np.diag_indices(n)] = np.exp(np.diag(L))
            covs.append(L @ L.T)
            at += len(lower[0])
        return means, covs, np.exp(free[at:])

    start = []
    for n in sizes:
        L = np.diag(np.full(n, np.log(0.4)))
        start += [np.r_[-1.0, np.full(n - 1, 1.5)], L[np.tril_indices(n)]]
    start.append(np.log(np.full(4, 15.0)))
    best = minimize(
        lambda free: -lower_bound(x, designs, *split(free), PRIORS, closed=True),
        np.concatenate(start),
        method="BFGS",
        options={"gtol": 1e-4, "maxiter": 2000},
    )
    assert abs(-best.fun - result.elbo) < 1e-5
    means, covs, alpha = split(best.x)
    ours = unpack(result, designs)
    for j in range(len(designs)):
        np.testing.assert_allclose(means[j], ours[0][j], atol=5e-3)
        np.testing.assert_allclose(covs[j], ours[1][j], atol=5e-3)
    np.testing.assert_allclose(alpha, result.dirichlet, rtol=5e-3)


def test_elbo_is_below_the_exact_log_evidence():
    """Sum over all class assignments; the item integrals by quadrature."""
    q = Q.iloc[1:3]
    x = np.array([[1, 1], [0, 0], [1, 1], [0, 1], [1, 0]])
    method = VB(tol=1e-11, max_iter=20000)
    result = fit(Model.uniform(LLM(), q_matrix=q), x, method=method)
    nodes, weights = np.polynomial.hermite_e.hermegauss(30)
    log_items = []
    assignments = np.array(list(itertools.product(range(4), repeat=len(x))))
    for j, X in enumerate(item_designs(q)):
        n = X.shape[1]
        mean, sd = item_prior(method, n)
        grid = np.array(list(itertools.product(nodes, repeat=n))) * sd + mean
        log_w = np.log(np.array(list(itertools.product(weights, repeat=n)))).sum(axis=1)
        log_w -= n * 0.5 * np.log(2 * np.pi)
        sign = np.where(x[:, j] == 1, 1, -1)
        logs = -np.logaddexp(0, -(grid @ X.T)[:, None, :] * sign[None, :, None])  # node, i, l
        total = sum(logs[:, i, assignments[:, i]] for i in range(len(x)))
        log_items.append(logsumexp(total + log_w[:, None], axis=0))
    counts = np.array([np.bincount(z, minlength=4) for z in assignments])
    log_prior = gammaln(1 + counts).sum(axis=1) - gammaln(4 + len(x)) + gammaln(4)
    log_evidence = logsumexp(log_prior + sum(log_items))
    assert log_evidence - 3 < result.elbo < log_evidence


def test_elbo_never_decreases(small):
    data, _, final = small
    elbos = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n_iter in range(1, 40):
            method = VB(
                intercept_prior=PRIORS.intercept_prior,
                effect_prior=PRIORS.effect_prior,
                class_prior=PRIORS.class_prior,
                logit_prior="normal",
                tol=1e-12,
                max_iter=n_iter,
            )
            elbos.append(fit(final.spec, data, method=method).elbo)
    assert (np.diff(elbos) > -1e-9).all()
    assert elbos[-1] - elbos[0] > 0.5
    assert elbos[-1] <= final.elbo + 1e-9


# --- estimates ------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=[LLM(), GDINA(link="logit")], ids=["llm", "lcdm"])
def large(request):
    spec = Model.uniform(request.param, q_matrix=pd.concat([Q, Q], ignore_index=True))
    sim = simulate(spec, 20000, guessing=0.15, slip=0.1, seed=11)
    return spec, sim, fit(spec, sim.responses, method=VB(tol=1e-7, logit_prior="normal"))


def test_large_sample_agrees_with_em(large):
    spec, sim, vb = large
    em = fit(spec, sim.responses, method=EM(tol=1e-8)).parameters
    ours = vb.parameters
    assert list(ours.columns) == ["item", "param", "mean", "sd"]
    assert (ours[["item", "param"]] == em[["item", "param"]]).all(axis=None)
    assert ((ours["mean"] - em["estimate"]).abs() / em["se"]).max() < 0.2
    assert (ours["sd"] < em["se"]).all()  # the uncertainty of the classes is ignored
    assert vb.elbo < fit(spec, sim.responses, se=None).loglik


def test_recovery(large):
    _, sim, vb = large
    truth = sim.parameters["value"].to_numpy()
    assert np.abs(vb.parameters["mean"].to_numpy() - truth).max() < 0.2
    assert np.abs(vb.item_class_probs - sim.item_class_probs).max() < 0.03
    assert np.abs(vb.class_probs - sim.class_probs).max() < 0.02
    profiles = vb.score(sim.responses, method="MAP")
    assert (profiles.to_numpy() == sim.attributes.to_numpy()).mean() > 0.93


@pytest.mark.slow
@pytest.mark.parametrize("item_model", [LLM(), GDINA(link="logit")], ids=["llm", "lcdm"])
def test_agrees_with_gibbs(item_model):
    """The same default priors: near means, and standard deviations that are too small."""
    spec = Model.uniform(item_model, q_matrix=pd.concat([Q, Q], ignore_index=True))
    data = simulate(spec, 1000, guessing=0.15, slip=0.1, seed=5).responses
    vb = fit(spec, data, method=VB(tol=1e-8, logit_prior="normal")).parameters
    draws = fit_gibbs(spec, data, key=jax.random.key(0), n_draws=1000).summary().loc["item_params"]
    names = [f"{item}[{param}]" for item, param in zip(vb["item"], vb["param"], strict=True)]
    mean, sd = draws.loc[names, "mean"].to_numpy(), draws.loc[names, "sd"].to_numpy()
    assert (np.abs(vb["mean"].to_numpy() - mean) / sd).max() < 0.5
    ratio = vb["sd"].to_numpy() / sd
    assert ratio.max() < 1.05
    assert 0.5 < np.median(ratio) < 0.95


def test_probabilities_are_posterior_moments(small):
    _, designs, result = small
    table = result.item_probabilities.set_index(["item", "pattern"])
    means, covs = unpack(result, designs)
    item = result.spec.item_names[2]
    x = designs[2][1]  # pattern 01
    center, sd = x @ means[2], np.sqrt(x @ covs[2] @ x)

    def moment(power):
        def integrand(t):
            return expit(t) ** power * norm.pdf(t, center, sd)

        return quad(integrand, center - 12 * sd, center + 12 * sd, epsabs=1e-12)[0]

    first = moment(1)
    np.testing.assert_allclose(table.loc[(item, "01"), "probability"], first, atol=1e-9)
    np.testing.assert_allclose(
        table.loc[(item, "01"), "sd"], np.sqrt(moment(2) - first**2), atol=1e-8
    )
    np.testing.assert_allclose(result.item_class_probs[2, 1], first, atol=1e-9)
    assert "ELBO" in repr(result)
    assert (result.classes["sd"] > 0).all()


def test_scores_of_the_fitted_persons(small):
    data, _, result = small
    expected = result.posterior @ PATTERNS
    np.testing.assert_allclose(result.score(data).to_numpy(), expected, atol=1e-10)


def test_hierarchy():
    """Forbidden classes stay empty, and an effect that no permitted class identifies is out."""
    spec = Model.uniform(LLM(), q_matrix=Q).with_hierarchy([("A", "B")])
    sim = simulate(spec, 3000, seed=2)
    vb = fit(spec, sim.responses, method=VB(tol=1e-7))
    em = fit(spec, sim.responses)
    forbidden = np.flatnonzero((PATTERNS == [0, 1]).all(axis=1))[0]
    assert vb.class_probs[forbidden] == 0
    assert (vb.posterior[:, forbidden] == 0).all()
    gap = np.abs(vb.parameters["mean"] - em.parameters["estimate"]) / em.parameters["se"]
    assert gap.max() < 0.5
    assert vb.item_probabilities.loc[lambda t: t["pattern"] == "01", "probability"].isna().all()


def test_equal_models_give_the_same_fit():
    """The FAM with the logit link is the LLM; an item with one attribute is the same in both."""
    data = simulate(Model.uniform(LLM(), q_matrix=Q), 200, seed=4).responses
    models = [LLM() if row.sum() == 2 else GDINA(link="logit") for row in Q.to_numpy()]
    mixed = Model.from_items(dict(zip(data.columns, models, strict=True)), q_matrix=Q)
    llm = fit(Model.uniform(LLM(), q_matrix=Q), data, method=VB(tol=1e-9))
    for spec in (mixed, Model.uniform(FAM(link="logit"), q_matrix=Q)):
        same = fit(spec, data, method=VB(tol=1e-9, logit_prior="normal"))
        np.testing.assert_allclose(same.elbo, llm.elbo, atol=1e-9)
        np.testing.assert_allclose(same.mean, llm.mean, atol=1e-9)


# --- limits ---------------------------------------------------------------------------------


@pytest.mark.parametrize("item_model", [GDINA(link="logit"), LLM()])
def test_saturated_models_keep_the_beta_prior_by_default(item_model):
    """Also an LLM of one-attribute items, which is saturated; logit_prior changes both."""
    q = Q if isinstance(item_model, GDINA) else Q.iloc[[0, 1, 4, 5]]
    spec = Model.uniform(item_model, q_matrix=q)
    data = simulate(spec, 300, seed=1).responses
    result = fit(spec, data, method=VB())
    assert type(result) is VBFitResult
    np.testing.assert_allclose(
        result.elbo, fit(Model.uniform(GDINA(), q_matrix=q), data, method=VB()).elbo
    )
    with pytest.raises(SpecificationError, match="logit_prior='normal'"):
        _ = result.parameters
    normal = fit(spec, data, method=VB(logit_prior="normal"))
    assert type(normal) is LogitVBFitResult
    assert normal.parameters["sd"].gt(0).all()


def test_logit_prior_does_not_change_items_with_the_identity_link():
    spec = Model.uniform(GDINA(), q_matrix=Q)
    data = simulate(spec, 300, seed=1).responses
    normal = fit(spec, data, method=VB(logit_prior="normal"))
    assert type(normal) is VBFitResult
    assert normal.elbo == fit(spec, data, method=VB()).elbo


def test_unsupported_models():
    spec = Model.uniform(LLM(), q_matrix=Q)
    data = simulate(spec, 100, seed=1).responses
    names = list(spec.item_names)

    def mixed(other):
        models = {name: LLM() for name in names} | {names[3]: other}
        return Model.from_items(models, q_matrix=Q)

    cases = [
        (mixed(GDINA()), VB(), {}, "together with other items yet, got GDINA"),
        (mixed(GDINA(link="logit")), VB(), {}, r"use VB\(logit_prior='normal'\)"),
        (mixed(GDINA()), VB(logit_prior="normal"), {}, "got GDINA with link='identity'"),
        (
            Model.uniform(GDINA(link="logit"), q_matrix=Q),
            VB(logit_prior="normal", track=True),
            {},
            "track=True",
        ),
        (mixed(ACDM()), VB(), {}, "got ACDM"),
        (spec.with_latent(HigherOrder(slopes="equal")), VB(), {}, "Saturated"),
        (spec, VB(track=True), {}, "track=True"),
        (
            spec.with_groups(a=Saturated(), b=Saturated()),
            VB(),
            {"group": np.repeat(["a", "b"], 50)},
            "multiple groups with normal",
        ),
        (spec.fix(item=names[0], intercept=-1.0), VB(), {}, "fixed or equal"),
        (Model.uniform(LLM(monotone=True), q_matrix=Q), VB(), {}, "fit_gibbs"),
    ]
    for model, method, options, message in cases:
        with pytest.raises(SpecificationError, match=message):
            fit(model, data, method=method, **options)
    with pytest.raises(SpecificationError, match="effect_prior"):
        VB(effect_prior=DirichletPrior())
    with pytest.raises(SpecificationError, match="logit_prior"):
        VB(logit_prior="gaussian")


def test_longitudinal_models_keep_the_beta_prior():
    spec = Model.uniform(GDINA(link="logit"), q_matrix=Q).longitudinal(times=["pre", "post"])
    data = np.random.default_rng(0).integers(0, 2, (50, 16))
    with pytest.raises(SpecificationError, match="longitudinal"):
        fit(spec, data, method=VB(logit_prior="normal"))
