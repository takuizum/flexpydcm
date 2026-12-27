"""Gibbs sampling of the higher-order model (flexpydcm.experimental).

No reference sampler: the draws are checked against the exact posterior of small problems, for
which every assignment of the persons to the classes is enumerated and the intercepts and slopes
are integrated by quasi-Monte Carlo over their prior, and against EM in a large sample.
"""

import itertools
from functools import cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import norm, qmc, truncnorm

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    LLM,
    DirichletPrior,
    HigherOrder,
    LogLinear,
    Model,
    NormalPrior,
    fit,
)
from flexpydcm._core import latent_log_probs
from flexpydcm._design import compile_design
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import GibbsPriors, _gibbs, fit_gibbs, mcse_mean
from flexpydcm.experimental.gibbs import _ability_prior
from tests.test_experimental_gibbs import item_integrals

pytestmark = pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning")

PRIORS = GibbsPriors(
    attribute_intercepts=NormalPrior(0.3, 1.0), attribute_slopes=NormalPrior(1.0, 0.8)
)
integrals = cache(item_integrals)


def patterns(n_attributes):
    return np.array(list(itertools.product((0, 1), repeat=n_attributes)))


def class_probs(d, a, n_points=41):
    """Class proportions for rows of intercepts and slopes, written out."""
    theta = np.linspace(-6, 6, n_points)
    weights = norm.pdf(theta) / norm.pdf(theta).sum()
    total = 0
    for node, weight in zip(theta, weights, strict=True):
        p = 1 / (1 + np.exp(-(a * node + d)))[:, None, :]
        alpha = patterns(d.shape[1])[None]
        total = total + weight * (p**alpha * (1 - p) ** (1 - alpha)).prod(axis=2)
    return total


def exact_posterior(x, q_matrix, slopes, priors):
    """Posterior means of the intercepts, the slopes, guessing and slip."""
    n_persons, n_attributes = len(x), q_matrix.shape[1]
    eta = (patterns(n_attributes) @ q_matrix.T == q_matrix.sum(axis=1)).T.astype(int)  # (J, C)
    n_slopes = {"free": n_attributes, "equal": 1, "fixed": 0}[slopes]
    u = qmc.Sobol(n_attributes + n_slopes, seed=0).random_base2(16)
    prior_d, prior_a = priors.attribute_intercepts, priors.attribute_slopes
    d = norm.ppf(u[:, :n_attributes], prior_d.mean, prior_d.sd)
    lower = -prior_a.mean / prior_a.sd
    a = truncnorm.ppf(u[:, n_attributes:], lower, np.inf, prior_a.mean, prior_a.sd)
    a = np.broadcast_to(a if n_slopes else 1.0, d.shape)
    log_pi = np.log(class_probs(d, a))

    z = np.array(list(itertools.product(range(2**n_attributes), repeat=n_persons)))
    counts = (z[:, :, None] == np.arange(2**n_attributes)).sum(axis=1)
    log_weights, items = np.zeros(len(z)), []
    for j in range(len(q_matrix)):
        able, right, seen = eta[j][z] == 1, x[:, j] == 1, ~np.isnan(x[:, j])
        cells = [~able & right, ~able & ~right & seen, able & ~right & seen, able & right]
        shapes = 1 + np.stack([cell.sum(axis=1) for cell in cells], axis=1)
        unique, where = np.unique(shapes, axis=0, return_inverse=True)
        values = np.array([integrals(tuple(row)) for row in unique.tolist()])[where.ravel()]
        log_weights += values[:, 0]
        items.append(values[:, 1:])
    unique, where = np.unique(counts, axis=0, return_inverse=True)
    prior_mass = np.exp(log_pi @ unique.T)  # (prior draws, counts)
    marginal = prior_mass.mean(axis=0)
    log_weights += np.log(marginal)[where.ravel()]
    weights = np.exp(log_weights - logsumexp(log_weights))
    by_counts = np.bincount(where.ravel(), weights) / marginal
    parameter_weights = prior_mass @ by_counts / len(d)
    return {
        "attribute_intercepts": parameter_weights @ d,
        "attribute_slopes": parameter_weights @ a,
        "class_probs": parameter_weights @ np.exp(log_pi),
        "guessing": np.array([weights @ item[:, 0] for item in items]),
        "slip": np.array([weights @ item[:, 1] for item in items]),
    }


@pytest.mark.parametrize("slopes", ["free", "equal", "fixed"])
def test_draws_match_the_exact_posterior(slopes):
    n_attributes = 3 if slopes == "free" else 2
    q_matrix = np.vstack([np.eye(n_attributes, dtype=int), np.ones((1, n_attributes), dtype=int)])
    n_persons = 5 if slopes == "free" else 6
    x = np.random.default_rng(1).integers(0, 2, (n_persons, len(q_matrix))).astype(float)
    x[0, 1] = np.nan
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_latent(HigherOrder(slopes=slopes))
    result = fit_gibbs(
        spec, x, key=jax.random.key(0), n_chains=8, n_warmup=500, n_draws=4000, priors=PRIORS
    )
    for name, exact in exact_posterior(x, q_matrix, slopes, PRIORS).items():
        if name not in result.draws:
            assert (name, slopes) == ("attribute_slopes", "fixed")
            continue
        draws = result.draws[name]
        for i, value in enumerate(exact):
            error = 5 * mcse_mean(draws[..., i])
            assert abs(draws[..., i].mean() - value) < error + 1e-3, (name, i)
            assert error < 0.06


@pytest.mark.parametrize("slopes", ["free", "equal", "fixed"])
def test_class_proportions_are_those_of_em(slopes):
    spec = Model.uniform(DINA(), q_matrix=np.vstack([np.eye(3, dtype=int)] * 2))
    design = compile_design(spec.with_latent(HigherOrder(slopes=slopes, n_points=21)))
    rng = np.random.default_rng(0)
    d, a = rng.normal(size=3), rng.uniform(0.5, 2, 3)
    a = {"free": a, "equal": np.full(3, a[0]), "fixed": np.ones(3)}[slopes]
    _, computed = _gibbs.ability_log_probs(
        jnp.asarray(d), jnp.asarray(a), _ability_prior(design, PRIORS)
    )
    params = np.concatenate([d, {"free": a, "equal": a[:1], "fixed": a[:0]}[slopes]])
    problem = _problem(spec.with_latent(HigherOrder(slopes=slopes, n_points=21)), design)
    np.testing.assert_allclose(
        computed, latent_log_probs(design.latent_kind, jnp.asarray(params), problem), rtol=1e-12
    )
    np.testing.assert_allclose(np.exp(computed), class_probs(d[None], a[None], 21)[0], rtol=1e-12)


def _problem(spec, design):
    return SimpleNamespace(
        patterns=jnp.asarray(design.patterns, dtype=float),
        latent_design=jnp.asarray(design.latent_design),
        nodes=jnp.asarray(design.nodes),
        log_weights=jnp.asarray(design.log_weights),
        class_mask=jnp.asarray(design.class_mask),
    )


@pytest.mark.slow
@pytest.mark.parametrize("slopes", ["free", "equal", "fixed"])
def test_one_draw_keeps_the_joint_distribution(slopes):
    """Parameters from the prior and classes given them: a draw may not change the joint moments."""
    spec = Model.uniform(DINA(), q_matrix=np.vstack([np.eye(3, dtype=int)] * 2))
    design = compile_design(spec.with_latent(HigherOrder(slopes=slopes)))
    prior = _ability_prior(design, GibbsPriors())
    data = SimpleNamespace(ability=prior)

    def statistics(d, a, classes):
        mastered = prior.patterns[classes].mean(axis=0)
        parts = [d, d**2, jnp.tanh(d), a, a**2, jnp.log(a), a * d, mastered * d, mastered * a]
        return jnp.stack(parts)

    def change(key):
        keys = jax.random.split(key, 4)
        d = 2 * jax.random.normal(keys[0], (3,))
        a = 2 * abs(jax.random.normal(keys[1], (3,)))
        a = {"free": a, "equal": jnp.full(3, a[0]), "fixed": jnp.ones(3)}[slopes]
        log_class_probs = _gibbs.ability_log_probs(d, a, prior)[1]
        z = jax.random.categorical(keys[2], log_class_probs, shape=(100,))
        params = {"attribute_intercepts": d, "attribute_slopes": a}
        draw = _gibbs.HIGHER_ORDER_CLASSES[slopes].draw(keys[3], params, z, data)
        new = statistics(draw["attribute_intercepts"], draw["attribute_slopes"], z)
        return new - statistics(d, a, z)

    keys = jax.random.split(jax.random.key(0), (20, 2000))
    changes = np.concatenate([jax.jit(jax.vmap(change))(k) for k in keys])
    error = changes.std(axis=0) / np.sqrt(len(changes))
    assert (abs(changes.mean(axis=0)) <= 4 * error + 1e-12).all()


Q = np.vstack([np.eye(4, dtype=int)] * 3 + [[[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]])
SLOPES, INTERCEPTS = np.array([1.0, 1.5, 2.0, 1.2]), np.array([0.5, 0.0, -0.5, 0.3])


def simulate_ability(n_persons, seed, slopes=SLOPES):
    """Responses that rise with the share of the required attributes (guessing and slip 0.15)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n_persons, 1)) * slopes + INTERCEPTS
    alpha = (rng.random(logits.shape) < 1 / (1 + np.exp(-logits))).astype(int)
    share = alpha @ Q.T / Q.sum(axis=1)
    x = (rng.random(share.shape) < 0.15 + 0.7 * share).astype(float)
    x[rng.random(x.shape) < 0.03] = np.nan
    return x


@pytest.mark.slow
@pytest.mark.parametrize(
    ("item_model", "slopes"),
    [(DINA(), "free"), (DINA(), "equal"), (GDINA(monotone=True), "fixed"), (LLM(), "free")],
)
def test_large_sample_agrees_with_em(item_model, slopes):
    x = simulate_ability(3000, seed=2, slopes=SLOPES if slopes == "free" else np.ones(4))
    if isinstance(item_model, DINA):
        x = x[:, :12]
    q_matrix = Q[: x.shape[1]]
    spec = Model.uniform(item_model, q_matrix=q_matrix).with_latent(HigherOrder(slopes=slopes))
    wide = NormalPrior(0, 10)
    priors = GibbsPriors(
        attribute_intercepts=wide, attribute_slopes=wide, intercept=wide, effects=wide
    )
    result = fit_gibbs(
        spec, x, key=jax.random.key(0), n_warmup=500, n_draws=1000, thin=2, priors=priors
    )
    em = fit(spec, x, method=EM(tol=1e-9, max_iter=5000))
    table = result.summary()
    latent = em.latent.set_index("param")
    for ours, theirs in (("attribute_intercepts", "intercept"), ("attribute_slopes", "slope")):
        rows = latent[latent.index.str.startswith(theirs)]
        if ours == "attribute_slopes" and slopes == "fixed":
            assert not len(rows) and ours not in table.index
            continue
        drawn = table.loc[ours]
        assert len(drawn) == len(rows)
        assert (abs(drawn["mean"] - rows["estimate"].to_numpy()) < 0.5 * drawn["sd"]).all()
        np.testing.assert_allclose(drawn["sd"], rows["se"], rtol=0.25)
    np.testing.assert_allclose(
        result.draws["class_probs"].mean(axis=(0, 1)), em.class_probs, atol=0.01
    )


@pytest.mark.slow
def test_mc_dina_model_agrees_with_em():
    vectors = [
        [[0, 0], [1, 0]],
        [[0, 0], [0, 1]],
        [[0, 0], [1, 0], [1, 1]],
        [[0, 0], [0, 1], [1, 1]],
    ]
    vectors = vectors * 3
    index = [(f"i{j}", h) for j, item in enumerate(vectors) for h in range(len(item))]
    q_matrix = pd.DataFrame(
        [vector for item in vectors for vector in item],
        index=pd.MultiIndex.from_tuples(index),
        columns=["A1", "A2"],
    )
    spec = Model.mc_dina(q_matrix=q_matrix).with_latent(HigherOrder(slopes="equal"))
    rng = np.random.default_rng(3)
    logits = 1.5 * rng.normal(size=(3000, 1)) + np.array([0.4, -0.4])
    alpha = (rng.random(logits.shape) < 1 / (1 + np.exp(-logits))).astype(int)
    x = np.empty((3000, len(vectors)))
    for j, item in enumerate(vectors):
        fits = (alpha[:, None] >= np.array(item)[None]).all(axis=2)
        best = len(item) - 1 - fits[:, ::-1].argmax(axis=1)
        guess = rng.integers(0, len(item), 3000)
        x[:, j] = np.where(rng.random(3000) < 0.75, best, guess)
    wide = NormalPrior(0, 10)
    priors = GibbsPriors(attribute_intercepts=wide, attribute_slopes=wide)
    result = fit_gibbs(spec, x, key=jax.random.key(0), n_warmup=500, n_draws=1000, priors=priors)
    latent = fit(spec, x, method=EM(tol=1e-9, max_iter=5000)).latent
    drawn = result.summary().loc[["attribute_intercepts", "attribute_slopes"]]
    assert (abs(drawn["mean"] - latent["estimate"].to_numpy()) < 0.5 * drawn["sd"]).all()
    np.testing.assert_allclose(drawn["sd"], latent["se"], rtol=0.25)


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_result_names_checks_and_inference_data():
    x = simulate_ability(150, seed=0)[:, :12]
    base = Model.uniform(DINA(), q_matrix=Q[:12])
    settings = {"key": jax.random.key(0), "n_chains": 2, "n_warmup": 50, "n_draws": 50}
    free = fit_gibbs(base.with_latent(HigherOrder()), x, **settings)
    again = fit_gibbs(base.with_latent(HigherOrder()), x, **settings)
    np.testing.assert_array_equal(free.draws["attribute_slopes"], again.draws["attribute_slopes"])
    assert (free.draws["attribute_slopes"] > 0).all()
    d, a = (free.draws[f"attribute_{name}"][0, :1] for name in ("intercepts", "slopes"))
    np.testing.assert_allclose(free.draws["class_probs"][0, 0], class_probs(d, a)[0], rtol=1e-10)
    assert free.summary().loc["attribute_slopes"].index.tolist() == ["A1", "A2", "A3", "A4"]
    assert free.label_switching().permutations.shape == (2, 50, 16)
    check = free.posterior_predictive_check(x, key=jax.random.key(1), n_replicates=20)
    assert check.n_replicates == 20
    equal = fit_gibbs(base.with_latent(HigherOrder(slopes="equal")), x, **settings)
    assert equal.summary().loc["attribute_slopes"].index.tolist() == ["*"]
    assert np.ptp(equal.draws["attribute_slopes"], axis=-1).max() == 0
    fixed = fit_gibbs(base.with_latent(HigherOrder(slopes="fixed")), x, **settings)
    assert "attribute_slopes" not in fixed.draws
    pytest.importorskip("arviz")
    data = free.to_inference_data()["posterior"]
    assert data["attribute_intercepts"].dims == ("chain", "draw", "attribute")
    assert data.attrs["prior_attribute_slopes_sd"] == 2.0


def test_unsupported_combinations():
    x = simulate_ability(20, seed=0)[:, :12]
    base = Model.uniform(DINA(), q_matrix=Q[:12])
    key = jax.random.key(0)
    with pytest.raises(SpecificationError, match="attribute hierarchy"):
        spec = base.with_latent(HigherOrder()).with_hierarchy([("A1", "A2")])
        fit_gibbs(spec, x, key=key)
    with pytest.raises(SpecificationError, match="LogLinear"):
        fit_gibbs(base.with_latent(LogLinear()), x, key=key)
    with pytest.raises(SpecificationError, match="saturated"):
        spec = Model.uniform(GDINA(), q_matrix=Q[:12]).with_latent(HigherOrder())
        fit_gibbs(spec, x, key=key, relabel=True)
    with pytest.raises(SpecificationError, match="attribute_slopes must be a NormalPrior"):
        GibbsPriors(attribute_slopes=DirichletPrior(1))
