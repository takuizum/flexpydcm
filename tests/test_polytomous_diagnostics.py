"""Item fit and DIF tests with polytomous attributes (issue #187).

The statistics are checked against R GDINA ``itemfit()``, ``dif()`` and ``GDINA(group = )``;
the reference file is written by ``benchmarks/compare_polytomous_diagnostics.py
--write-reference``. R has no sp-CDM: its case is GDINA's G-DINA on the dummy attributes
:math:`1\\{\\alpha_k \\ge m\\}` with a linear hierarchy.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import (
    DINA,
    EM,
    FAM,
    GDINA,
    GDM,
    Model,
    Saturated,
    dif_screen,
    fit,
    simulate,
)
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous_diagnostics import (
    CASES,
    DIF_ITEMS,
    block_wald,
    case_data,
    item_fit_differences,
    our_fits,
)

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "polytomous_diagnostics.json").read_text()
)


@pytest.mark.parametrize("name", CASES)
def test_item_fit_matches_gdina(name):
    case, r = REFERENCE["data"][name], REFERENCE["results"][name]
    result, _ = our_fits(name, case)
    assert result.loglik == pytest.approx(r["loglik"], abs=1e-6)
    differences = item_fit_differences(name, case, r)
    assert differences["observed"] < 1e-10
    # GDINA simulates 4e6 persons for the expected values.
    assert differences["expected p"] < 2e-3
    assert differences["expected r"] < 3e-3
    assert differences["expected logOR"] < 1.5e-2
    assert differences["|z|"] < 0.15


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_likelihood_ratio_dif_matches_gdina(name):
    case, r = REFERENCE["data"][name], REFERENCE["results"][name]
    _, shared = our_fits(name, case)
    responses, labels = case_data(case)
    table = shared.dif(responses, group=labels, test="lr").set_index("item")
    assert np.allclose(table["x2"], r["lr_x2"], rtol=0, atol=1e-5)
    assert list(table["df"]) == r["lr_df"]
    assert (table.loc[list(DIF_ITEMS), "adj_p"] < 0.05).all()


@pytest.mark.parametrize(
    ("name", "item"),
    [("GDINA", "item6"), ("GDINA", "item8"), ("DINA", "item1"), ("DINA", "item9")],
)
def test_wald_dif_matches_gdina(name, item):
    case, r = REFERENCE["data"][name], REFERENCE["results"][name]
    x2, df, _ = block_wald(name, case, item)
    j = int(item.removeprefix("item")) - 1
    assert x2 == pytest.approx(r["wald_x2"][j], rel=1e-5)
    assert df == r["wald_df"][j]
    # The method adds the covariances between the groups to the same statistic.
    _, shared = our_fits(name, case)
    responses, labels = case_data(case)
    row = shared.dif(responses, group=labels, items=[item]).iloc[0]
    assert row["df"] == df
    assert row["x2"] == pytest.approx(x2, rel=0.2)


@pytest.mark.slow
@pytest.mark.parametrize("model", [FAM(link="logit"), GDM()], ids=["FAM", "GDM"])
def test_dif_of_models_of_the_levels(model):
    """Wald and likelihood ratio tests agree, on data from the model with DIF in one item."""
    q = np.array([[1, 0], [0, 1], [2, 0], [0, 2], [1, 1], [2, 2]] * 2)
    spec = Model.uniform(model, q_matrix=q, attribute_levels=3)
    slips = [np.full(12, 0.15), np.where(np.arange(12) == 4, 0.35, 0.15)]
    responses = np.vstack(
        [
            simulate(spec, 2000, guessing=0.15, slip=slip, seed=seed).responses.to_numpy()
            for seed, slip in enumerate(slips)
        ]
    )
    labels = np.repeat(["g1", "g2"], 2000)
    groups = spec.with_groups(g1=Saturated(), g2=Saturated())
    result = fit(groups, responses, group=labels, method=EM(tol=1e-8, max_iter=20000), se="opg")
    items = ["item5", "item6"]  # DIF, no DIF; both require A1 and A2
    wald = result.dif(responses, group=labels, items=items)
    lr = result.dif(responses, group=labels, items=items, test="lr")
    assert list(wald["df"]) == list(lr["df"]) == [5 if isinstance(model, FAM) else 3] * 2
    assert np.allclose(wald["x2"], lr["x2"], rtol=0.2, atol=0.5)
    assert lr["p"][0] < 1e-4 < 0.01 < lr["p"][1]


@pytest.mark.slow
def test_dif_screen_uses_the_same_tests():
    case = REFERENCE["data"]["DINA"]
    _, shared = our_fits("DINA", case)
    responses, labels = case_data(case)
    screen = dif_screen(
        shared.spec,
        responses,
        group=labels,
        items=["item6", "item10"],
        scheme="drop",
        se="opg",
        method=EM(tol=1e-10, max_iter=50000),
    )
    assert screen.flagged_items == ["item6"]
    direct = shared.dif(responses, group=labels, items=["item10"])
    x2 = screen.table.set_index("item").loc["item10", "x2"]
    assert x2 == pytest.approx(direct["x2"][0], rel=1e-4)


def test_item_fit_with_a_hierarchy_uses_the_permitted_patterns():
    q = np.array([[1, 0], [2, 0], [0, 1], [0, 2]] * 3)
    spec = Model.uniform(GDINA(), q_matrix=q, attribute_levels=3)
    spec = spec.with_hierarchy([("A1>=2", "A2")])
    responses = simulate(spec, 1500, guessing=0.15, slip=0.15, seed=5).responses
    result = fit(spec, responses, se=None)
    table = result.item_fit(responses)
    classes = result.classes.set_index("pattern")["proportion"]
    probabilities = result.item_probabilities.set_index(["item", "pattern"])["probability"]
    for j, item in enumerate(spec.item_names):
        k = int(q[j, 0] == 0)
        mastery = sum(p for pattern, p in classes.items() if int(pattern[k]) >= q[j, k])
        expected = mastery * probabilities[item, "1"] + (1 - mastery) * probabilities[item, "0"]
        assert table["expected_proportion"][j] == pytest.approx(expected, abs=1e-8)
    assert (table["adj_p_max_z_correlation"] > 0.001).all()


def test_item_fit_needs_one_group():
    case = REFERENCE["data"]["DINA"]
    _, shared = our_fits("DINA", case)
    responses, _ = case_data(case)
    with pytest.raises(SpecificationError, match="group"):
        shared.item_fit(responses)
    single = Model.uniform(DINA(), q_matrix=shared.spec.q_matrix, attribute_levels=3)
    with pytest.raises(SpecificationError, match="multiple-group"):
        fit(single, responses, se=None).dif(responses, group=None)
