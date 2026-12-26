"""Attribute reliability: R functions of measr 2.1.0, hand calculation and simulation.

The reference file is written by ``benchmarks/compare_reliability.py --write-reference``, which
evaluates measr's R functions at flexpydcm's posterior probabilities.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpydcm import DINA, EM, GDINA, VB, Independent, Model, Saturated, fit, simulate
from flexpydcm._reliability import _tetrachoric, attribute_reliability, retest_tables
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_reliability import differences

REFERENCE = json.loads((Path(__file__).parent / "reference" / "reliability.json").read_text())


@pytest.mark.parametrize("name", ["dina", "gdina"])
def test_matches_the_functions_of_measr(name):
    closed, tetrachoric = differences(REFERENCE[name])
    assert closed < 1e-8
    assert tetrachoric < 1e-4  # tolerance of optimize() in measr


def test_one_item_by_hand():
    # One attribute with P(alpha = 1) = 0.5 and one item with g = s = 0.2: half of the persons
    # answer correctly, and their posterior mastery probability is 0.8, that of the others 0.2.
    # The thresholds of the tables are 0, where P(1, 1) = 1/4 + arcsin(rho) / (2 pi).
    values = attribute_reliability(
        np.array([[0.2, 0.8], [0.8, 0.2]]),
        np.array([[1.0], [0.0]]),
        np.array([0.5, 0.5]),
        np.array([[0], [1]]),
    )
    expected = {
        "retest_reliability": np.sin(2 * np.pi * (0.34 - 0.25)),  # (0.8^2 + 0.2^2) / 2 = 0.34
        "accuracy": 0.8,
        "accuracy_kappa": 0.6,
        "accuracy_lambda": 0.6,
        "accuracy_youden": 0.6,
        "accuracy_tetrachoric": np.sin(2 * np.pi * (0.4 - 0.25)),
        "sensitivity": 0.8,
        "specificity": 0.8,
        "consistency": 0.68,  # 0.8^2 + 0.2^2
        "consistency_kappa": 0.36,
        "consistency_lambda": 0.36,
        "consistency_tetrachoric": np.sin(2 * np.pi * (0.34 - 0.25)),
    }
    assert list(values) == list(expected)
    for name, value in expected.items():
        assert np.isclose(values[name][0], value, atol=1e-10), name


def test_retest_correlation_solves_its_equation():
    p = np.random.default_rng(1).beta(0.4, 0.7, size=(200, 2))
    table = retest_tables(p)
    assert np.allclose(table[:, 1, 1], (p**2).mean(axis=0))
    assert np.allclose(table[:, 1, 0], (p * (1 - p)).mean(axis=0))
    assert np.allclose(table.sum(axis=(1, 2)), 1)
    for k, rho in enumerate(_tetrachoric(table)):
        threshold = stats.norm.ppf(p[:, k].mean())
        both = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([threshold] * 2)
        assert np.isclose(both, table[k, 1, 1], atol=1e-7)


@pytest.fixture(scope="module")
def large_sample():
    q = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] + [[1, 1, 1]]
    )
    spec = Model.uniform(DINA(), q_matrix=q)
    sim = simulate(spec, 40000, guessing=0.2, slip=0.15, seed=4)
    return spec, sim, fit(spec, sim.responses, se=None)


def tetrachoric(first, second):
    """Tetrachoric correlation of two binary vectors."""
    table = np.array(
        [[np.mean((first == a) & (second == b)) for b in (0, 1)] for a in (0, 1)], dtype=float
    )
    return _tetrachoric(table[None])[0]


def test_two_administrations(large_sample):
    spec, sim, result = large_sample
    table = result.reliability(sim.responses)
    truth = sim.attributes.to_numpy()
    classes = (truth[:, None, :] == result._design.patterns[None]).all(axis=2).argmax(axis=1)
    rng = np.random.default_rng(5)
    again = (rng.random((len(truth), spec.n_items)) < sim.item_class_probs[:, classes].T) * 1.0
    first = result.score(sim.responses).to_numpy()
    second = result.score(again, item_names=spec.item_names).to_numpy() >= 0.5
    estimated = first >= 0.5
    # The two occasions of Templin & Bradshaw draw the status from the same posterior.
    draws = rng.random((2, *first.shape)) < first
    for k in range(3):
        row = table.iloc[k]
        a, b, t = estimated[:, k], second[:, k], truth[:, k]

        def kappa(x, y):
            chance = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
            return ((x == y).mean() - chance) / (1 - chance)

        simulated = {
            "retest_reliability": tetrachoric(draws[0, :, k], draws[1, :, k]),
            "accuracy": (a == t).mean(),
            "accuracy_kappa": kappa(a, t),
            "accuracy_tetrachoric": tetrachoric(a, t),
            "sensitivity": a[t == 1].mean(),
            "specificity": 1 - a[t == 0].mean(),
            "consistency": (a == b).mean(),
            "consistency_kappa": kappa(a, b),
            "consistency_tetrachoric": tetrachoric(a, b),
        }
        for name, value in simulated.items():
            assert abs(row[name] - value) < 0.025, (name, k, row[name], value)


@pytest.mark.parametrize("method", ["MAP", "MLE"])
def test_agreement_is_that_of_classification_accuracy(large_sample, method):
    _, sim, result = large_sample
    data = sim.responses.iloc[:2000]
    table = result.reliability(data, method=method)
    reference = result.classification_accuracy(data, method=method).attributes
    for column in ("attribute", "accuracy", "consistency"):
        assert (table[column] == reference[column]).all()


def test_more_items_are_more_reliable():
    q = np.array([[1, 0], [0, 1], [1, 1]])
    tables = []
    for copies in (2, 6):
        spec = Model.uniform(DINA(), q_matrix=np.tile(q, (copies, 1)))
        data = simulate(spec, 3000, guessing=0.2, slip=0.2, seed=copies).responses
        tables.append(fit(spec, data, se=None).reliability(data).set_index("attribute"))
    assert (tables[1] > tables[0]).all(axis=None)


def test_missing_data_hierarchy_and_vb(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_hierarchy([("A1", "A2")])
    data = simulate(spec, 1500, seed=3).responses
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.1)
    em = fit(spec, data, se=None).reliability(data).set_index("attribute")
    vb = fit(spec, data, method=VB()).reliability(data).set_index("attribute")
    assert em.notna().all(axis=None) and (em <= 1).all(axis=None)
    assert np.allclose(em, vb, atol=0.05)


def test_undefined_measures_are_nan():
    # Everybody is a master for certain.
    values = attribute_reliability(
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0], [1.0]]),
        np.array([0.0, 1.0]),
        np.array([[0], [1]]),
    )
    assert values["accuracy"][0] == values["consistency"][0] == values["sensitivity"][0] == 1
    for name in ("retest_reliability", "accuracy_kappa", "accuracy_lambda", "specificity"):
        assert np.isnan(values[name][0])


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.FlexpydcmWarning")
@pytest.mark.parametrize("kind", ["multiple-group", "covariates", "polytomous"])
def test_unsupported_models(q_matrix, kind):
    spec = Model.uniform(DINA(), q_matrix=q_matrix[:12])
    responses = simulate(spec, 400, seed=1).responses
    persons = {}
    if kind == "multiple-group":
        spec = spec.with_groups(a=Saturated(), b=Saturated())
        persons = {"group": np.repeat(["a", "b"], 200)}
    elif kind == "covariates":
        spec = spec.with_latent(Independent()).with_covariates(["z"])
        values = np.random.default_rng(0).normal(size=400)
        persons = {"covariates": pd.DataFrame({"z": values}, index=responses.index)}
    else:
        measured = q_matrix[:12, :2].any(axis=1)
        responses = responses.loc[:, measured]
        spec = Model.uniform(
            GDINA(),
            q_matrix=q_matrix[:12][measured, :2],
            items=responses.columns,
            attribute_levels=3,
        )
    result = fit(spec, responses, se=None, method=EM(max_iter=3), **persons)
    with pytest.raises(SpecificationError, match=rf"reliability\(\).*{kind}"):
        result.reliability(responses)


def test_unknown_method(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 200, seed=1).responses
    with pytest.raises(SpecificationError, match="method"):
        fit(spec, data, se=None).reliability(data, method="mode")
