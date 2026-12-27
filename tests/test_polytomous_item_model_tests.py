"""Tests of reduced item models with polytomous attributes (issue #187).

The statistics are checked against R GDINA ``modelcomp()`` and ``GDINA()`` refits; the reference
file is written by ``benchmarks/compare_polytomous_item_model_tests.py --write-reference``. R has
no sp-CDM: its case is GDINA's G-DINA on the dummy attributes :math:`1\\{\\alpha_k \\ge m\\}`.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    FAM,
    GDINA,
    GDM,
    SPCDM,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous_item_model_tests import case_data, our_fit, reference_table

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "polytomous_item_model_tests.json").read_text()
)
CASES = ("pgdina", "pgdina_groups", "spcdm")


def reference(name):
    case = REFERENCE["data"][name]
    return case, reference_table(case, REFERENCE["results"][name])


@pytest.mark.parametrize("name", CASES)
def test_wald_matches_gdina(name):
    case, r = reference(name)
    table = our_fit(case).item_model_tests().set_index(["item", "model"])
    assert set(table.index) == set(r.index)
    r = r.loc[table.index]
    assert np.allclose(table["x2"], r["wald"], rtol=1e-4)
    assert list(table["df"]) == list(r["df"])


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_likelihood_ratio_matches_gdina(name):
    case, r = reference(name)
    responses, group = case_data(case)
    table = our_fit(case).item_model_tests(responses, group=group, test="lr")
    table = table.set_index(["item", "model"])
    r = r.loc[table.index]
    known = r["lr"].notna()  # GDINA fails for one refit
    assert known.sum() >= len(r) - 1
    assert np.allclose(table["x2"][known], r["lr"][known], rtol=0, atol=1e-5)
    assert list(table["df"]) == list(r["df"])


@pytest.fixture(scope="module")
def spcdm():
    return our_fit(REFERENCE["data"]["spcdm"])


def test_which_models_are_special_cases(spcdm):
    # A1 with 3 levels, required level 1: the fA-M is the sp-CDM, the pG-DINA is not.
    single = spcdm.item_model_tests(items=["item1"])
    assert list(single["model"]) == ["GDINA"]
    assert list(single["df"]) == [1]
    # The other special cases of the sp-CDM on two attributes (9 parameters), levels (2, 1).
    models = [DINA(), ACDM(), GDM(), FAM(required_level="maximum"), FAM(required_level="minimum")]
    table = spcdm.item_model_tests(items=["item11"], models=models)
    assert list(table["model"]) == [
        "DINA",
        "ACDM",
        "GDM",
        "FAM(required_level='maximum')",
        "FAM(required_level='minimum')",
    ]
    assert list(table["df"]) == [7, 6, 6, 5, 5]
    # The levels are not a special case of the indicators of the required levels.
    pgdina = our_fit(REFERENCE["data"]["pgdina"])
    with pytest.raises(SpecificationError, match=r"FAM\(link='log'\) is not a special case"):
        pgdina.item_model_tests(models=[DINA(), FAM(link="log")])
    for result, model in ((pgdina, GDINA()), (pgdina, SPCDM()), (spcdm, SPCDM())):
        with pytest.raises(SpecificationError, match="reduced item models"):
            result.item_model_tests(models=[model])
    with pytest.raises(SpecificationError, match="not item1"):
        pgdina.item_model_tests(items=["item1"])
    with pytest.raises(SpecificationError, match="not item1"):
        spcdm.item_model_tests(items=["item1"], models=[FAM()])


def test_binary_attributes_give_the_tests_of_the_gdina_model():
    q = np.array([[1, 0], [0, 1], [1, 1]] * 4)
    data = simulate(Model.uniform(DINA(), q_matrix=q), 1000, seed=3).responses
    tables = [
        fit(Model.uniform(model, q_matrix=q), data, se="opg").item_model_tests()
        for model in (GDINA(), SPCDM())
    ]
    pd.testing.assert_frame_equal(*tables, rtol=1e-6)
    assert list(tables[0]["model"][:5]) == ["DINA", "DINO", "ACDM", "LLM", "RRUM"]


@pytest.mark.slow
def test_hierarchy_and_items_free_across_groups():
    """Only the permitted patterns restrict; a freed item has the restrictions of every group."""
    q = np.array([[1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1]] * 2)
    spec = Model.uniform(SPCDM(), q_matrix=q, attribute_levels=3)
    truth = Model.uniform(GDINA(), q_matrix=q, attribute_levels=3)
    hierarchy = [("A1", "A2"), ("A1>=2", "A2>=2")]  # A2 never exceeds A1: 6 patterns
    data = simulate(truth.with_hierarchy(hierarchy), 4000, guessing=0.15, slip=0.15, seed=9)
    responses = data.responses
    group = np.repeat(["g1", "g2"], 2000)
    spec = (
        spec.with_hierarchy(hierarchy)
        .with_groups(g1=Saturated(), g2=Saturated())
        .free_across_groups(items=["item5"])
    )
    method = EM(tol=1e-8, max_iter=20000)
    result = fit(spec, responses, group=group, method=method, se="opg")
    wald = result.item_model_tests(items=["item5", "item11"], models=[GDINA(), FAM()])
    lr = result.item_model_tests(
        responses, group=group, test="lr", items=["item5", "item11"], models=[GDINA(), FAM()]
    )
    # 6 probabilities; 3 patterns of the indicators (1, 1); 5 columns of the fA-M.
    assert list(wald["df"]) == list(lr["df"]) == [6, 2, 3, 1]
    assert np.allclose(wald["x2"], lr["x2"], rtol=0.2, atol=1)
    assert (wald.loc[wald["model"] == "GDINA", "p"] > 0.001).all()
