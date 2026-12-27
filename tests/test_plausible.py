"""Plausible values and Rubin's rules.

The draws are checked against posteriors computed independently with NumPy (for longitudinal
models, by enumerating every path), the pooling against hand calculation and against R mitools
``MIcombine()`` and mice ``pool.scalar()`` (``benchmarks/compare_plausible_pooling.py``).
"""

import itertools
import json
import warnings
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    Model,
    PooledEstimate,
    Saturated,
    fit,
    pool_plausible_values,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from tests.test_mc_rdina import Q_SMALL

REFERENCE = json.loads((Path(__file__).parent / "reference" / "plausible_pooling.json").read_text())
Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
M = 20000
"""Draws of the frequency checks."""
TOLERANCE = 0.018
"""Five binomial standard errors at ``M`` draws."""


def spec_of(item_model=None):
    return Model.uniform(item_model or GDINA(), q_matrix=Q)


@pytest.fixture(scope="module")
def data():
    return simulate(spec_of(), 500, seed=1).responses


@pytest.fixture(scope="module")
def em(data):
    return fit(spec_of(), data, se=None)


def posterior_of(probs, priors, responses):
    """Posterior class probabilities without JAX: probs (J, L), priors (N, L)."""
    x = np.asarray(responses, dtype=float)
    observed = ~np.isnan(x)
    x = np.where(observed, x, 0)
    loglik = (observed * x) @ np.log(probs) + (observed * (1 - x)) @ np.log1p(-probs)
    joint = priors * np.exp(loglik)
    return joint / joint.sum(axis=1, keepdims=True)


def frequencies(draws, patterns):
    """Relative frequency of every pattern over the draws, shape (N, len(patterns))."""
    values = draws.to_numpy().reshape(len(draws), -1, len(patterns[0]))
    return np.stack([(values == p).all(axis=2).mean(axis=1) for p in patterns], axis=1)


def patterns_of(result):
    return result._design.patterns.astype(int)


def test_frequencies_converge_to_the_posterior(data, em):
    persons = data.iloc[:8].copy()
    persons.iloc[0, 1] = np.nan
    draws = em.score(persons, method="PV", n_draws=M, key=jax.random.key(0))
    assert draws.index.equals(persons.index)
    assert draws.columns.names == ["draw", "attribute"]
    assert list(draws[1].columns) == ["A1", "A2"]
    assert set(np.unique(draws.to_numpy())) <= {0, 1}
    priors = np.tile(em.class_probs, (len(persons), 1))
    expected = posterior_of(em.item_class_probs, priors, persons)
    assert np.allclose(frequencies(draws, patterns_of(em)), expected, atol=TOLERANCE)


def test_draws_are_reproducible(data, em):
    first = em.score(data, method="PV", key=jax.random.key(3))
    assert first.shape == (500, 10)  # 5 draws of 2 attributes by default
    assert first.equals(em.score(data, method="PV", key=jax.random.key(3)))
    assert not first.equals(em.score(data, method="PV", key=jax.random.key(4)))
    raw = em.score(data, method="PV", key=jax.random.PRNGKey(3))
    assert raw.equals(em.score(data, method="PV", key=jax.random.PRNGKey(3)))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"method": "PV"}, "explicit JAX PRNG key"),
        ({"method": "PV", "key": 1}, "PRNG key"),
        ({"method": "PV", "key": "keys", "n_draws": 0}, "n_draws"),
        ({"method": "PV", "key": "keys", "n_draws": 1.5}, "n_draws"),
        ({"key": "keys"}, "only used with"),
    ],
)
def test_arguments(data, em, kwargs, message):
    if kwargs.get("key") == "keys":
        kwargs = {**kwargs, "key": jax.random.key(0)}
    with pytest.raises(SpecificationError, match=message):
        em.score(data, **kwargs)


def test_reliability_has_no_plausible_values(data, em):
    with pytest.raises(SpecificationError, match="Unknown method"):
        em.reliability(data, method="PV")


def test_covariates_give_each_person_a_prior():
    spec = spec_of(DINA()).with_covariates(["x"])
    x = pd.DataFrame({"x": np.random.default_rng(0).standard_normal(600)})
    responses = simulate(spec_of(DINA()), 600, seed=2).responses
    responses.loc[x["x"] > 0.5, :] = simulate(spec_of(DINA()), 600, slip=0.05, seed=3).responses
    result = fit(spec, responses, covariates=x, se=None)
    same = responses.iloc[[0, 0]].reset_index(drop=True)
    covariates = pd.DataFrame({"x": [-2.0, 2.0]})
    draws = result.score(same, covariates=covariates, method="PV", n_draws=M, key=jax.random.key(0))
    priors = result.prior_class_probs(covariates).to_numpy()
    expected = posterior_of(result.item_class_probs, priors, same)
    assert np.abs(expected[0] - expected[1]).max() > 5 * TOLERANCE
    assert np.allclose(frequencies(draws, patterns_of(result)), expected, atol=TOLERANCE)
    with pytest.raises(SpecificationError, match="covariates"):
        result.score(same, method="PV", key=jax.random.key(0))


def test_multiple_groups_use_the_group_prior(data):
    spec = spec_of().with_groups(a=Saturated(), b=Saturated())
    group = np.repeat(["a", "b"], 250)
    result = fit(spec, data, group=group, se=None)
    same = data.iloc[[0, 0]].reset_index(drop=True)
    draws = result.score(same, group=["a", "b"], method="PV", n_draws=M, key=jax.random.key(0))
    expected = posterior_of(result.item_class_probs, result.class_probs, same)
    assert np.allclose(frequencies(draws, patterns_of(result)), expected, atol=TOLERANCE)


@pytest.mark.parametrize("case", ["vb", "mixture", "hierarchy"])
def test_other_cross_sectional_results(data, case):
    spec, method = spec_of(DINA()), EM()
    if case == "vb":
        method = VB()
    elif case == "mixture":
        spec = spec.with_mixture(2)
    else:
        spec = spec.with_hierarchy([("A1", "A2")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        result = fit(spec, data, method=method, **({} if case == "vb" else {"se": None}))
    persons = data.iloc[:4]
    draws = result.score(persons, method="PV", n_draws=M, key=jax.random.key(0))
    patterns = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    drawn = frequencies(draws, patterns)
    # The marginals of the draws are the EAP probabilities of the same posterior.
    eap = result.score(persons).to_numpy()
    assert np.allclose(drawn @ patterns, eap, atol=TOLERANCE)
    if case == "hierarchy":
        assert np.all(drawn[:, 2] == 0)  # A2 without A1 is not permitted


def test_polytomous_attributes_draw_levels():
    spec = Model.uniform(GDINA(), q_matrix=np.array([[1], [2], [1], [2]]), attribute_levels=3)
    responses = simulate(spec, 300, seed=5).responses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        result = fit(spec, responses, se=None)
    persons = responses.iloc[:4]
    draws = result.score(persons, method="PV", n_draws=M, key=jax.random.key(0))
    eap = result.score(persons)
    for level in range(3):
        assert np.allclose(
            (draws.to_numpy() == level).mean(axis=1), eap[("A1", level)], atol=TOLERANCE
        )


@pytest.mark.parametrize("method", [EM(), VB()])
def test_longitudinal_draws_whole_paths(method):
    spec = spec_of(DINA()).longitudinal(times=["pre", "mid", "post"])
    responses = simulate(spec, 400, seed=3).responses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        result = fit(spec, responses, method=method)
    persons = responses.iloc[:3].copy()
    persons.iloc[1, len(Q) : 2 * len(Q)] = np.nan  # a missed time point
    draws = result.score(persons, method="PV", n_draws=M, key=jax.random.key(0))
    assert draws.columns.names == ["draw", "time", "attribute"]
    assert list(draws[1].columns.get_level_values("time").unique()) == ["pre", "mid", "post"]
    assert draws.equals(result.score(persons, method="PV", n_draws=M, key=jax.random.key(0)))

    log_p, log_1mp, log_initial, log_transition = result._log_parameters()
    x = persons.to_numpy(dtype=float).reshape(3, 3, len(Q))
    observed = ~np.isnan(x)
    emission = np.exp(
        (observed * np.nan_to_num(x)) @ log_p + (observed * (1 - np.nan_to_num(x))) @ log_1mp
    )  # (N, T, L)
    paths = list(itertools.product(range(4), repeat=3))
    joint = np.stack(
        [
            np.exp(log_initial[a] + log_transition[0][a, b] + log_transition[1][b, c])
            * emission[:, 0, a]
            * emission[:, 1, b]
            * emission[:, 2, c]
            for a, b, c in paths
        ],
        axis=1,
    )
    expected = joint / joint.sum(axis=1, keepdims=True)
    patterns = patterns_of(result)
    path_patterns = [np.concatenate(patterns[list(path)]) for path in paths]
    assert np.allclose(frequencies(draws, path_patterns), expected, atol=TOLERANCE)
    with pytest.raises(SpecificationError, match="'EAP' or 'PV'"):
        result.score(persons, method="MAP")


def test_pooling_matches_rubins_rules_by_hand():
    estimates = np.array([1.0, 2.0, 3.0])
    pooled = pool_plausible_values(estimates, [0.5, 0.6, 0.7])
    assert isinstance(pooled, PooledEstimate)
    # Qbar = 2, Ubar = 0.6, B = 1, T = 0.6 + (4/3) 1; df = 2 (T / ((4/3) B))^2
    total = 0.6 + 4 / 3
    assert pooled.estimate == pytest.approx([2.0])
    assert pooled.se == pytest.approx([np.sqrt(total)])
    df = 2 * (total / (4 / 3)) ** 2
    assert pooled.df == pytest.approx([df])
    r = (4 / 3) / 0.6
    assert pooled.relative_increase == pytest.approx([r])
    assert pooled.fraction_missing == pytest.approx([(r + 2 / (df + 3)) / (r + 1)])
    row = pooled.summary().loc["q1"]
    assert row["t"] == pytest.approx(2 / np.sqrt(total))
    assert row["ci_lower"] < 2 < row["ci_upper"]


def test_pooling_matches_mitools_and_mice():
    estimates = pd.DataFrame(REFERENCE["estimates"], columns=["a", "b", "c"])
    variances = np.array(REFERENCE["variances"])
    pooled = pool_plausible_values(estimates, variances)
    assert pooled.names == ("a", "b", "c")
    assert np.allclose(pooled.estimate, REFERENCE["estimate"])
    assert np.allclose(np.diag(pooled.total), REFERENCE["total"])
    assert np.allclose(pooled.df, REFERENCE["df"])
    small = pool_plausible_values(estimates, variances, df_complete=REFERENCE["df_complete"])
    assert np.allclose(small.df, REFERENCE["df_barnard_rubin"])
    matrices = np.stack([np.diag(row) for row in variances])
    assert np.allclose(pool_plausible_values(estimates, matrices).total, pooled.total)


def test_pooling_a_regression_on_plausible_values(data, em):
    draws = em.score(data, method="PV", n_draws=10, key=jax.random.key(0))
    estimates, variances = [], []
    for m in range(1, 11):
        a1 = draws[m]["A1"].to_numpy()
        estimates.append(a1.mean())
        variances.append(a1.var(ddof=1) / len(a1))
    pooled = pool_plausible_values(estimates, variances, names=["prevalence"])
    assert pooled.estimate[0] == pytest.approx(np.mean(estimates))
    assert pooled.se[0] > np.sqrt(np.mean(variances))


@pytest.mark.parametrize(
    ("estimates", "variances", "kwargs", "message"),
    [
        ([1.0], [1.0], {}, "at least two"),
        ([1.0, 2.0], [1.0], {}, "shape"),
        ([1.0, 2.0], [-1.0, 1.0], {}, "non-negative"),
        ([1.0, np.nan], [1.0, 1.0], {}, "finite"),
        ([1.0, 2.0], [1.0, 1.0], {"df_complete": 0}, "df_complete"),
        ([1.0, 2.0], [1.0, 1.0], {"names": ["a", "b"]}, "names"),
    ],
)
def test_pooling_errors(estimates, variances, kwargs, message):
    with pytest.raises(SpecificationError, match=message):
        pool_plausible_values(estimates, variances, **kwargs)


def test_mc_rdina_results_draw_from_their_posterior():
    spec = Model.mc_rdina(q_matrix=Q_SMALL)
    rng = np.random.default_rng(6)
    codes = {item: rng.choice(spec.options[j], 300) for j, item in enumerate(spec.response_items)}
    responses = pd.DataFrame(codes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        result = fit(spec, responses, method=VB())
    persons = responses.iloc[:4]
    draws = result.score(persons, method="PV", n_draws=M, key=jax.random.key(0))
    drawn = draws.to_numpy().reshape(4, M, 3).mean(axis=1)
    assert np.allclose(drawn, result.score(persons), atol=TOLERANCE)
