"""Item-level Wald and likelihood ratio tests of reduced models, and ``lr_test``.

Checked against R GDINA 2.13.2: ``modelcomp(method = "Wald", Wald.args = list(SE.type = 3))``
and the deviances of reduced models refitted by ``GDINA()``. The reference file is written by
``benchmarks/compare_item_model_tests.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, LLM, RRUM, VB, Model, fit, lr_test, simulate
from flexpydcm._core import _inverse_link, _link
from flexpydcm._design import LINK_IDS, attribute_patterns, structure_columns
from flexpydcm._padjust import adjust_p
from flexpydcm._wald import restriction_matrix, wald_statistic
from flexpydcm.datasets import load_ecpe
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_item_model_tests import MODELS, wald_at

REFERENCE = json.loads((Path(__file__).parent / "reference" / "item_model_tests.json").read_text())
RESPONSES = np.array(REFERENCE["responses"], dtype=float)
Q_REFERENCE = np.array(REFERENCE["q_matrix"])


def test_wald_matches_gdina_at_its_estimates():
    ours = wald_at(REFERENCE["item_class_probs"], REFERENCE["class_probs"], RESPONSES)
    assert np.array_equal(ours[..., 1], REFERENCE["wald_df"])
    assert np.allclose(ours[..., 0], REFERENCE["wald_x2"], rtol=1e-6, atol=0)
    assert np.allclose(ours[..., 2], REFERENCE["wald_p"], rtol=1e-5, atol=1e-300)


@pytest.fixture(scope="module")
def reference_fit():
    spec = Model.uniform(GDINA(), q_matrix=Q_REFERENCE)
    return fit(spec, RESPONSES, method=EM(tol=1e-8), se="opg")


def test_wald_from_own_fit(reference_fit):
    table = reference_fit.item_model_tests(models=MODELS)
    shape = np.shape(REFERENCE["wald_x2"])
    names = [f"item{j + 1}" for j in REFERENCE["items"]]
    assert list(table["item"]) == [name for name in names for _ in MODELS]
    assert list(table["model"]) == REFERENCE["models"] * len(names)
    assert np.array_equal(table["df"].to_numpy().reshape(shape), REFERENCE["wald_df"])
    assert np.allclose(table["x2"].to_numpy().reshape(shape), REFERENCE["wald_x2"], rtol=1e-4)
    # Holm over all items and models jointly, as GDINA.
    p = np.array(REFERENCE["wald_p"]).ravel()
    assert np.allclose(adjust_p(p, "holm"), np.ravel(REFERENCE["wald_adj_p"]), rtol=1e-10)


def test_lr_matches_gdina_refits(reference_fit):
    assert np.isclose(reference_fit.deviance, REFERENCE["deviance"], rtol=0, atol=1e-6)
    table = reference_fit.item_model_tests(RESPONSES, test="lr", models=MODELS)
    expected = np.array(REFERENCE["deviance_reduced"]) - REFERENCE["deviance"]
    assert np.allclose(table["x2"].to_numpy().reshape(expected.shape), expected, atol=1e-6)
    n_required = Q_REFERENCE[REFERENCE["items"]].sum(axis=1)
    reduced_params = {"DINA": 2, "DINO": 2, "ACDM": n_required + 1}
    for name, count in reduced_params.items():
        assert np.array_equal(table.loc[table["model"] == name, "df"], 2**n_required - count)


@pytest.mark.parametrize("structure", ["conjunctive", "disjunctive", "additive"])
@pytest.mark.parametrize("n_required", [2, 3])
@pytest.mark.parametrize("link", ["identity", "logit", "log"])
def test_restriction_vanishes_under_the_reduced_model(structure, n_required, link):
    design = structure_columns(attribute_patterns(n_required), structure)
    R = restriction_matrix(structure, n_required)
    rank = {"conjunctive": 2, "disjunctive": 2, "additive": n_required + 1}[structure]
    assert R.shape == (2**n_required - rank, 2**n_required)
    assert np.allclose(R @ R.T, np.eye(len(R)))
    rng = np.random.default_rng(n_required)
    delta = rng.uniform(-0.3, 0.1, size=design.shape[1])
    delta[0] = {"identity": 0.3, "logit": -1.0, "log": -1.5}[link]
    link_id = np.array(LINK_IDS[link])
    probabilities = np.asarray(_inverse_link(design @ delta, link_id))
    assert np.allclose(R @ np.asarray(_link(probabilities, link_id)), 0, atol=1e-12)
    # A saturated item violates it.
    assert not np.allclose(R @ rng.uniform(0.1, 0.9, size=2**n_required), 0)


def test_wald_statistic_is_invariant_to_the_restriction_basis():
    rng = np.random.default_rng(0)
    estimate = rng.normal(size=8)
    root = rng.normal(size=(8, 8))
    vcov = root @ root.T
    R = restriction_matrix("conjunctive", 3)
    mixed = rng.normal(size=(len(R), len(R))) @ R
    x2, df = wald_statistic(estimate, vcov, R)
    assert df == 6
    assert np.isclose(wald_statistic(estimate, vcov, mixed)[0], x2)


def test_wald_detects_the_generating_model(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 3000, seed=2).responses
    table = fit(spec, data, se="opg").item_model_tests(models=[DINA(), DINO()])
    assert set(table["item"]) == {f"item{j}" for j in range(7, 15)}  # single attributes left out
    assert (table.loc[table["model"] == "DINA", "adj_p"] > 0.01).all()
    assert (table.loc[table["model"] == "DINO", "adj_p"] < 1e-6).all()


def test_link_of_the_saturated_model_does_not_matter(q_matrix):
    data = simulate(Model.uniform(ACDM(), q_matrix=q_matrix), 1500, seed=4).responses
    tables = [
        fit(
            Model.uniform(GDINA(link=link), q_matrix=q_matrix), data, method=EM(tol=1e-9)
        ).item_model_tests(models=[DINA(), ACDM(), LLM(), RRUM()])
        for link in ("identity", "logit")
    ]
    assert np.allclose(tables[0]["x2"], tables[1]["x2"], rtol=1e-3)


def test_lr_test_of_nested_fits(q_matrix):
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 1000, seed=5).responses
    dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), data, se=None)
    gdina = fit(Model.uniform(GDINA(), q_matrix=q_matrix), data, se=None)
    table = lr_test(dina, gdina)
    assert list(table.index) == ["restricted", "full"]
    assert table.loc["full", "df"] == gdina.n_params - dina.n_params
    assert np.isclose(table.loc["full", "x2"], dina.deviance - gdina.deviance)
    assert np.isnan(table.loc["restricted", "x2"])
    assert table.loc["full", "p"] > 0.001
    with pytest.raises(SpecificationError, match="fewer"):
        lr_test(gdina, dina)
    with pytest.raises(SpecificationError, match="persons"):
        lr_test(fit(Model.uniform(DINA(), q_matrix=q_matrix), data[:500], se=None), gdina)
    with pytest.raises(SpecificationError, match="FitResult"):
        lr_test(fit(Model.uniform(DINA(), q_matrix=q_matrix), data, method=VB()), gdina)


def test_lr_keeps_the_latent_model_and_missing_data(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix).with_hierarchy([("A1", "A2")])
    data = simulate(spec, 800, seed=6).responses
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.1)
    result = fit(spec, data, se=None)
    table = result.item_model_tests(data, test="lr", items=["item13"], models=[DINA()])
    reduced = fit(
        Model.from_items(
            {name: DINA() if name == "item13" else GDINA() for name in spec.item_names},
            q_matrix=q_matrix,
        ).with_hierarchy([("A1", "A2")]),
        data,
        se=None,
    )
    assert np.isclose(table["x2"].iloc[0], 2 * (result.loglik - reduced.loglik))
    # 8 patterns, 2 forbidden by the hierarchy: 6 identified G-DINA parameters, 2 DINA.
    assert table["df"].iloc[0] == 4


def test_wald_at_the_bound_is_nan_with_a_warning():
    """Issue #79: in ECPE, P(E12 | 10) is at the lower bound and LLM and RRUM gave x2 = 0."""
    ecpe = load_ecpe()
    result = fit(Model.uniform(GDINA(), q_matrix=ecpe.q_matrix), ecpe.responses)
    with pytest.warns(FlexpydcmWarning, match="not valid for E12:"):
        table = result.item_model_tests()
    invalid = table["x2"].isna()
    assert set(table.loc[invalid, "item"]) == {"E12"}
    assert table.loc[invalid, "p"].isna().all()
    assert table.loc[invalid, "adj_p"].isna().all()
    assert (table.loc[~invalid, "x2"] >= 0).all()


def test_errors(q_matrix):
    spec = Model.from_items(
        {f"item{j + 1}": DINA() if j == 13 else GDINA() for j in range(14)}, q_matrix=q_matrix
    )
    data = simulate(spec, 300, seed=1).responses
    result = fit(spec, data, se="opg")
    with pytest.raises(SpecificationError, match="item14"):
        result.item_model_tests(items=["item14"])
    with pytest.raises(SpecificationError, match="not item1"):
        result.item_model_tests(items=["item1"])
    with pytest.raises(SpecificationError, match="Unknown items"):
        result.item_model_tests(items=["nope"])
    with pytest.raises(SpecificationError, match="reduced item models"):
        result.item_model_tests(models=[GDINA()])
    with pytest.raises(SpecificationError, match="test="):
        result.item_model_tests(test="score")
    with pytest.raises(SpecificationError, match="needs data"):
        result.item_model_tests(test="lr")
    with pytest.raises(SpecificationError, match="se="):
        fit(spec, data, se=None).item_model_tests()
    with pytest.raises(SpecificationError, match="No GDINA item"):
        fit(Model.uniform(DINO(), q_matrix=q_matrix), data, se="opg").item_model_tests()
