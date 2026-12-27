"""Gibbs sampling of the MC-DINA model (flexpydcm.experimental).

No reference sampler: the draws are checked against the exact posterior of a small problem
(enumeration with Dirichlet-multinomial terms, without the kernel and its sequential form), against
EM and VB in a large sample, and against the G-DINA sampler for items with two options.
"""

import itertools

import jax
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln, logsumexp

from flexpydcm import EM, GDINA, VB, DirichletPrior, Model, NormalPrior, fit
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import GibbsPriors, fit_gibbs
from tests.test_vb_mcdina import Q_OPTIONS, item_groups, simulate_options

pytestmark = pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning")


def options_frame(vectors):
    index = [(item, h + 1) for item, rows in vectors.items() for h in range(len(rows))]
    return pd.DataFrame(
        [row for rows in vectors.values() for row in rows],
        index=pd.MultiIndex.from_tuples(index),
        columns=["A1", "A2"],
    )


SMALL = Model.mc_dina(
    q_matrix=options_frame(
        {
            "i1": [[0, 0], [1, 0], [1, 1]],
            "i2": [[0, 1], [0, 0], [0, 0]],  # the key comes first
            "i3": [[0, 0], [1, 0]],
        }
    )
)
SMALL_X = np.array([[3, 1, 2], [1, 2, 1], [2, 3, 2], [1, np.nan, 1], [3, 1, 2], [np.nan, 1, 1]])


def exact_posterior(spec, x, option_prior, class_prior):
    """Posterior means by summing over every assignment of the persons to the classes."""
    groups = [group for group, _ in item_groups(spec)]
    sizes = [
        (len(sets), len(codes))
        for (_, sets), codes in zip(item_groups(spec), spec.options, strict=True)
    ]
    log_weights, means, proportions, assignments = [], [], [], []
    for assignment in itertools.product(range(4), repeat=len(x)):
        z = np.array(assignment)
        class_counts = np.bincount(z, minlength=4)
        log_weight = gammaln(class_prior + class_counts).sum()
        tables = []
        for j, size in enumerate(sizes):
            seen = ~np.isnan(x[:, j])
            alpha = np.full(size, option_prior)
            np.add.at(alpha, (groups[j][z[seen]], x[seen, j].astype(int) - 1), 1)
            log_weight += (gammaln(alpha).sum(axis=1) - gammaln(alpha.sum(axis=1))).sum()
            tables.append((alpha / alpha.sum(axis=1, keepdims=True)).ravel())
        log_weights.append(log_weight)
        means.append(np.concatenate(tables))
        proportions.append((class_prior + class_counts) / (4 * class_prior + len(x)))
        assignments.append(z)
    weights = np.exp(np.array(log_weights) - logsumexp(log_weights))
    members = np.array(assignments)[:, :, None] == np.arange(4)
    return (
        weights @ np.array(means),
        weights @ np.array(proportions),
        np.einsum("a,anc->nc", weights, members),
    )


@pytest.mark.parametrize(("option_prior", "class_prior"), [(1.0, 1.0), (0.7, 2.0)])
def test_draws_match_the_exact_posterior(option_prior, class_prior):
    priors = GibbsPriors(
        options=DirichletPrior(option_prior), class_probs=DirichletPrior(class_prior)
    )
    result = fit_gibbs(
        SMALL,
        SMALL_X,
        key=jax.random.key(5),
        n_chains=8,
        n_warmup=500,
        n_draws=8000,
        priors=priors,
    )
    options, class_probs, posterior = exact_posterior(SMALL, SMALL_X, option_prior, class_prior)
    table = result.summary()
    drawn = table.loc["option_probs"]
    assert len(drawn) == len(options) == 9 + 6 + 4
    assert (abs(drawn["mean"] - options) < 5 * drawn["mcse_mean"]).all()
    drawn = table.loc["class_probs"]
    assert (abs(drawn["mean"] - class_probs) < 5 * drawn["mcse_mean"]).all()
    np.testing.assert_allclose(result.posterior, posterior, atol=0.02)


@pytest.fixture(scope="module")
def large():
    spec = Model.mc_dina(q_matrix=Q_OPTIONS)
    data = simulate_options(spec, 3000, seed=11)[0]
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.05)
    result = fit_gibbs(spec, data, key=jax.random.key(1), n_chains=2, n_warmup=300, n_draws=1000)
    return spec, data, result


def test_large_sample_agrees_with_em_and_vb(large):
    spec, data, result = large
    drawn = result.summary().loc["option_probs"]
    ml = fit(spec, data, method=EM(tol=1e-10)).parameters
    vb = fit(spec, data, method=VB(tol=1e-10)).parameters
    names = [f"{r.item}[{r.group}]:{r.option}" for r in ml.itertuples()]
    assert list(drawn.index) == names
    sd = drawn["sd"].to_numpy()
    assert (drawn["rhat"] < 1.05).all()
    assert (abs(drawn["mean"].to_numpy() - ml["estimate"]) < 0.4 * sd).all()
    assert (abs(drawn["mean"].to_numpy() - vb["mean"]) < 0.4 * sd).all()
    np.testing.assert_allclose(sd, ml["se"], rtol=0.15)
    # VB ignores the uncertainty of the classes, so its standard deviations are smaller.
    assert (vb["sd"].to_numpy() < 1.1 * sd).all()


def test_option_probabilities_and_loglik(large):
    """They sum to 1, and the log-likelihood follows from them without the sequential form."""
    spec, data, result = large
    probs = result.draws["option_probs"]
    exists = ~np.isnan(probs[0, 0])
    np.testing.assert_allclose(np.nansum(probs, axis=-1)[..., exists.any(axis=-1)], 1, rtol=1e-12)
    m, s = 1, 700
    log_joint = np.tile(np.log(result.draws["class_probs"][m, s]), (len(data), 1))
    for j, (group, _) in enumerate(item_groups(spec)):
        x = data.iloc[:, j].to_numpy()
        seen = ~np.isnan(x)
        log_joint[seen] += np.log(probs[m, s, j][group][:, x[seen].astype(int) - 1]).T
    expected = logsumexp(log_joint, axis=1).sum()
    np.testing.assert_allclose(result.loglik[m, s], expected, rtol=1e-12)


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_two_option_items_are_gdina_items_of_one_attribute():
    """With one required attribute both samplers have the same posterior."""
    vectors = {f"i{j}": [[0, 0], [[1, 0], [0, 1]][j % 2]] for j in range(6)}
    mc = Model.mc_dina(q_matrix=options_frame(vectors))
    binary = Model.uniform(GDINA(), q_matrix=np.array([[1, 0], [0, 1]] * 3))
    data = simulate_options(mc, 800, seed=2)[0]
    settings = {"n_chains": 2, "n_warmup": 300, "n_draws": 1500}
    first = fit_gibbs(mc, data, key=jax.random.key(0), **settings).summary()
    second = fit_gibbs(binary, data.to_numpy() - 1, key=jax.random.key(1), **settings).summary()
    chosen = first.loc["option_probs"].iloc[1::2]  # the second option of every group
    other = second.loc["success_probs"]
    error = np.hypot(chosen["mcse_mean"].to_numpy(), other["mcse_mean"].to_numpy())
    assert (abs(chosen["mean"].to_numpy() - other["mean"].to_numpy()) < 5 * error).all()


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_hierarchy_key_and_inference_data():
    spec = SMALL.with_hierarchy([("A1", "A2")])
    data = pd.DataFrame(np.tile(SMALL_X, (5, 1)), columns=list(spec.response_items))
    runs = [
        fit_gibbs(spec, data[columns], key=jax.random.key(0), n_warmup=20, n_draws=30)
        for columns in (["i1", "i2", "i3"], ["i3", "i1", "i2"])
    ]
    np.testing.assert_array_equal(*(run.draws["option_probs"] for run in runs))
    assert runs[0].option_codes == ((1, 2, 3), (1, 2, 3), (1, 2))
    assert (runs[0].draws["class_probs"][..., 1] == 0).all()  # 01 is forbidden
    assert runs[0].profiles().shape == (30, 2)
    for check in (
        runs[0].label_switching,
        lambda: runs[0].posterior_predictive_check(data, key=jax.random.key(0)),
    ):
        with pytest.raises(SpecificationError, match="do not support MC-DINA models"):
            check()
    pytest.importorskip("arviz")
    tree = runs[0].to_inference_data()
    assert tree["posterior"]["option_probs"].dims == ("chain", "draw", "item", "group", "option")
    constant = tree["constant_data"]
    assert constant["option_codes"].values.tolist() == [["1", "2", "3"]] * 2 + [["1", "2", ""]]
    assert constant["q_matrix"].values.tolist() == [[1, 1], [0, 1], [1, 0]]
    assert tree["posterior"].attrs["prior_options_concentration"] == 1.0


def test_invalid_input():
    with pytest.raises(SpecificationError, match="options must be a DirichletPrior"):
        GibbsPriors(options=NormalPrior())
    with pytest.raises(SpecificationError):
        fit_gibbs(SMALL, np.full((5, 3), 4.0), key=jax.random.key(0))
    restricted = Model.mc_rdina(
        q_matrix=options_frame({"i1": [[0, 0], [1, 0]], "i2": [[0, 0], [0, 1]]})
    )
    with pytest.raises(SpecificationError, match="MC-rDINA models"):
        fit_gibbs(restricted, np.ones((5, 2)), key=jax.random.key(0))
