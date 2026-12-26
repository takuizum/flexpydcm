"""Discrimination indices, checked against R GDINA 2.13.2 and CDM 8.3.14.

The reference file is written by ``benchmarks/compare_discrimination.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, DINO, EM, GDINA, VB, Independent, Model, Saturated, fit, simulate
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_discrimination import differences

REFERENCE = json.loads((Path(__file__).parent / "reference" / "discrimination.json").read_text())


@pytest.mark.parametrize("name", ["dina", "gdina", "gdina_hierarchy"])
def test_matches_r_at_its_estimates(name):
    for key, value in differences(REFERENCE[name]).items():
        assert value < 1e-8, key


@pytest.mark.parametrize(("name", "item_model"), [("dina", DINA()), ("gdina", GDINA())])
def test_own_fit_matches_gdina(name, item_model):
    spec = Model.uniform(item_model, q_matrix=np.array(REFERENCE["q_matrix"]))
    result = fit(spec, np.array(REFERENCE["responses"], dtype=float), se=None)
    table = result.discrimination()
    gdina = REFERENCE[name]["gdina"]
    assert np.allclose(table["gdi"][:-1], gdina["gdi"], atol=1e-4)
    assert np.allclose(table["probability_difference"][:-1], gdina["difference"], atol=1e-3)


def naive_indices(probs, patterns):
    """CDI and attribute indices by a loop over all ordered pairs of classes."""

    def shrink(p):
        return (p + 1e-7) / (1 + 2e-7)

    total, weight = 0.0, 0.0
    sums, counts = np.zeros(patterns.shape[1]), np.zeros(patterns.shape[1])
    for u in range(len(patterns)):
        for v in range(len(patterns)):
            if u == v:
                continue
            p, r = shrink(probs[u]), shrink(probs[v])
            information = p * np.log(p / r) + (1 - p) * np.log((1 - p) / (1 - r))
            differs = np.flatnonzero(patterns[u] != patterns[v])
            total += information / len(differs)
            weight += 1 / len(differs)
            if len(differs) == 1:
                sums[differs[0]] += information
                counts[differs[0]] += 1
    with np.errstate(invalid="ignore"):
        return total / weight, sums / counts


@pytest.mark.parametrize("hierarchy", [[], [("A1", "A2")]])
def test_public_table_follows_the_definitions(q_matrix, hierarchy):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    if hierarchy:
        spec = spec.with_hierarchy(hierarchy)
    data = simulate(spec, 1500, seed=3).responses
    result = fit(spec, data, se=None)
    table = result.discrimination()
    assert list(table.columns) == [
        "item", "gdi", "probability_difference", "cdi", "cdi_A1", "cdi_A2", "cdi_A3",
    ]  # fmt: skip
    assert list(table["item"]) == [*spec.item_names, "(test)"]
    permitted = result._design.class_mask
    patterns = result._design.patterns[permitted]
    weights = result.class_probs[permitted]
    for j in range(spec.n_items):
        probs = result.item_class_probs[j, permitted]
        cdi, attributes = naive_indices(probs, patterns)
        assert np.isclose(table["cdi"][j], cdi, rtol=1e-9)
        assert np.allclose(table.loc[j, ["cdi_A1", "cdi_A2", "cdi_A3"]].astype(float), attributes)
        variance = weights @ probs**2 - (weights @ probs) ** 2
        assert np.isclose(table["gdi"][j], variance)
    total = table.iloc[-1]
    assert np.isnan(total["gdi"]) and np.isnan(total["probability_difference"])
    cdi_columns = table.columns[3:]
    assert np.allclose(total[cdi_columns].astype(float), table[cdi_columns][:-1].sum())


@pytest.mark.parametrize("item_model", [DINA(), DINO()])
def test_difference_is_one_minus_slip_minus_guessing(q_matrix, item_model):
    spec = Model.uniform(item_model, q_matrix=q_matrix)
    result = fit(spec, simulate(spec, 1500, seed=1).responses, se=None)
    table = result.discrimination()
    probabilities = result.item_probabilities.groupby("item", sort=False)["probability"]
    guessing, one_minus_slip = probabilities.first(), probabilities.last()
    assert np.allclose(table["probability_difference"][:-1], one_minus_slip - guessing)
    required = np.asarray(q_matrix, dtype=bool)
    by_attribute = table[["cdi_A1", "cdi_A2", "cdi_A3"]][:-1].to_numpy()
    assert np.all(by_attribute[~required] == 0) and np.all(by_attribute[required] > 0)


def test_equals_the_variance_of_q_validation(q_matrix):
    # For a G-DINA item that requires every attribute, the M-step estimates are the success
    # probabilities that validate_q_matrix() computes from the posterior.
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 1500, seed=2).responses
    result = fit(spec, data, se=None)
    variance = result.validate_q_matrix(data).pvaf.query("pattern == '111'")["variance"]
    assert np.allclose(result.discrimination()["gdi"][12:14], variance[12:14], atol=1e-5)


def test_attribute_that_never_varies_alone_is_nan():
    # A1 -> A2 and A2 -> A1: the two attributes are always mastered together or not at all.
    from flexpydcm._discrimination import attribute_kl_discrimination

    values = attribute_kl_discrimination(np.array([[0.2, 0.8]]), np.array([[0, 0], [1, 1]]))
    assert np.isnan(values).all()


def test_variational_bayes_and_boundary(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 1500, seed=3).responses
    em = fit(spec, data, se=None).discrimination()
    vb = fit(spec, data, method=VB()).discrimination()
    assert np.allclose(em["gdi"][:-1], vb["gdi"][:-1], atol=0.01)

    from flexpydcm._discrimination import kl_discrimination

    assert np.isfinite(kl_discrimination(np.array([[0.0, 1.0]]), np.array([[0], [1]]))).all()


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.FlexpydcmWarning")
@pytest.mark.parametrize("kind", ["multiple-group", "covariates", "sequential", "polytomous"])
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
    elif kind == "sequential":
        steps = pd.MultiIndex.from_tuples([("I1", 1), ("I1", 2), ("I2", 1), ("I3", 1)])
        q = pd.DataFrame([[1, 0], [0, 1], [1, 0], [0, 1]], index=steps, columns=["A1", "A2"])
        spec = Model.sequential(DINA(), q_matrix=q)
        responses = simulate(spec, 400, seed=1).responses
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
    with pytest.raises(SpecificationError, match=rf"discrimination\(\).*{kind}"):
        result.discrimination()
