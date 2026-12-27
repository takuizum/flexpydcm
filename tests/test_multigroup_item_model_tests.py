"""Item-level tests of reduced models in multiple-group fits.

Checked against R GDINA 2.13.2 (``benchmarks/compare_multigroup_item_model_tests.py
--write-reference``), and, with every item free across groups, against the groups fitted
separately: the likelihood is then the product of the groups' likelihoods, so the joint statistics
are the sums of the groups' statistics.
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
    GDINA,
    LLM,
    FitResult,
    Independent,
    ItemModel,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_multigroup_item_model_tests import CASES, MODELS, as_matrix, our_fit

DIRECTORY = Path(__file__).parent / "reference"
REFERENCE = json.loads((DIRECTORY / "multigroup_item_model_tests.json").read_text())
DATA = json.loads((DIRECTORY / "multigroup.json").read_text())
RESPONSES = np.array(DATA["responses"], dtype=float)
LABELS = np.array(DATA["groups"])
Q = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1], [1, 1]])


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    return REFERENCE[request.param], our_fit(request.param, RESPONSES, LABELS)


def test_wald_matches_gdina(case):
    expected, result = case
    assert np.isclose(result.deviance, expected["deviance"], rtol=0, atol=1e-6)
    table = result.item_model_tests(models=MODELS)
    names = [f"item{j + 1}" for j in REFERENCE["items"]]
    assert list(table["item"]) == [name for name in names for _ in MODELS]
    assert np.array_equal(as_matrix(table, "df"), expected["wald_df"])
    assert np.allclose(as_matrix(table, "x2"), expected["wald_x2"], rtol=1e-4, atol=0)


def test_lr_matches_gdina(case):
    expected, result = case
    # A shared item and an item that is free across groups in the case "freed".
    items = [6, 7]
    rows = [REFERENCE["items"].index(j) for j in items]
    table = result.item_model_tests(
        RESPONSES,
        group=LABELS,
        test="lr",
        items=[f"item{j + 1}" for j in items],
        models=[MODELS[0], MODELS[3]],
    )
    shape = (2, 2)
    x2 = np.array(expected["lr_x2"])[np.ix_(rows, [0, 3])]
    df = np.array(expected["wald_df"])[np.ix_(rows, [0, 3])]
    assert np.allclose(table["x2"].to_numpy().reshape(shape), x2, rtol=0, atol=1e-5)
    assert np.array_equal(table["df"].to_numpy().reshape(shape), df)


def groups_data(spec, n=700):
    """Data of two groups from the same model."""
    parts = [simulate(spec, n, seed=seed).responses for seed in (1, 2)]
    return parts, np.repeat(["a", "b"], n)


@pytest.mark.parametrize("sequential", [False, True])
def test_all_items_free_is_the_sum_over_separate_fits(sequential):
    if sequential:  # item "s" has two steps, both requiring two attributes
        spec = Model.sequential(
            GDINA(),
            q_matrix=pd.DataFrame(
                Q,
                index=pd.MultiIndex.from_tuples(
                    [("i1", 1), ("i2", 1), ("i3", 1), ("i4", 1), ("s", 1), ("s", 2), ("t", 1)],
                    names=["item", "step"],
                ),
                columns=["A1", "A2"],
            ),
        )
    else:
        spec = Model.uniform(GDINA(), q_matrix=Q)
    parts, labels = groups_data(spec)
    data = np.vstack([part.to_numpy() for part in parts])
    method = EM(tol=1e-10, max_iter=20000)
    models = [DINA(), ACDM(), LLM()]
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(
        items=spec.response_items
    )
    joint = fit(grouped, data, group=labels, method=method, se="opg")
    separate = [fit(spec, part, method=method, se="opg") for part in parts]
    keys = ["item", "step", "model"] if sequential else ["item", "model"]
    for test in ("wald", "lr"):
        table = joint.item_model_tests(data, group=labels, test=test, models=models)
        each = [
            result.item_model_tests(part, test=test, models=models)
            for result, part in zip(separate, parts, strict=True)
        ]
        assert table[keys].equals(each[0][keys])
        assert np.array_equal(table["df"], each[0]["df"] + each[1]["df"])
        assert np.allclose(table["x2"], each[0]["x2"] + each[1]["x2"], rtol=1e-4, atol=1e-5)


def test_integer_weights_are_repeated_rows():
    spec = Model.uniform(GDINA(), q_matrix=Q)
    parts, labels = groups_data(spec, 400)
    data = np.vstack([part.to_numpy() for part in parts])
    weights = np.random.default_rng(0).integers(1, 4, size=len(data))
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item6"])
    # The sandwich estimator of a weighted fit is not that of repeated rows; the Hessian is.
    with pytest.warns(FlexpydcmWarning, match="weights"):
        weighted = fit(
            grouped, data, group=labels, weights=weights, se="hessian", method=EM(tol=1e-10)
        )
    repeated = fit(
        grouped,
        np.repeat(data, weights, axis=0),
        group=np.repeat(labels, weights),
        se="hessian",
        method=EM(tol=1e-10),
    )
    ours = weighted.item_model_tests(models=[DINA(), LLM()])
    expected = repeated.item_model_tests(models=[DINA(), LLM()])
    assert np.allclose(ours["x2"], expected["x2"], rtol=1e-4)
    assert np.array_equal(ours["df"], expected["df"])
    with pytest.raises(SpecificationError, match="sampling weights"):
        weighted.item_model_tests(data, group=labels, test="lr")


def test_loaded_result_and_user_defined_model():
    class MyDINA(ItemModel):
        structure = "conjunctive"
        link = "identity"

    spec = Model.uniform(GDINA(), q_matrix=Q)
    parts, labels = groups_data(spec, 300)
    data = np.vstack([part.to_numpy() for part in parts])
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item6"])
    result = fit(grouped, data, group=labels, se="opg")
    loaded = FitResult.from_json(result.to_json())
    for test in ("wald", "lr"):
        expected = result.item_model_tests(data, group=labels, test=test, models=[DINA()])
        again = loaded.item_model_tests(data, group=labels, test=test, models=[DINA()])
        pd.testing.assert_frame_equal(again, expected)
        mine = result.item_model_tests(data, group=labels, test=test, models=[MyDINA()])
        assert np.allclose(mine["x2"], expected["x2"], rtol=1e-8)
        assert np.array_equal(mine["df"], expected["df"])


def test_three_groups_multiply_the_degrees_of_freedom():
    spec = Model.uniform(GDINA(), q_matrix=Q).with_groups(
        a=Independent(), b=Independent(), c=Independent()
    )
    spec = spec.free_across_groups(items=["item6"])
    data = simulate(Model.uniform(GDINA(), q_matrix=Q), 900, seed=3).responses
    result = fit(spec, data, group=np.repeat(["a", "b", "c"], 300), se="opg")
    df = result.item_model_tests(models=[DINA()]).set_index("item")["df"]
    assert df.to_dict() == {"item5": 2, "item6": 6, "item7": 2}


def test_bound_in_one_group_is_nan():
    spec = Model.uniform(GDINA(), q_matrix=Q)
    parts, labels = groups_data(spec, 400)
    data = np.vstack([part.to_numpy() for part in parts])
    data[labels == "b", 5] = 1.0  # every person of group b answers item6 correctly
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item6"])
    result = fit(grouped, data, group=labels, se="opg")
    with pytest.warns(FlexpydcmWarning, match="not valid for item6:"):
        table = result.item_model_tests(models=[DINA()]).set_index("item")
    assert table["x2"].isna().to_dict() == {"item5": False, "item6": True, "item7": False}


def test_errors():
    spec = Model.uniform(GDINA(), q_matrix=Q)
    parts, labels = groups_data(spec, 200)
    data = np.vstack([part.to_numpy() for part in parts])
    grouped = fit(spec.with_groups(a=Saturated(), b=Saturated()), data, group=labels, se="opg")
    with pytest.raises(SpecificationError, match="needs data"):
        grouped.item_model_tests(test="lr", group=labels)
    with pytest.raises(SpecificationError, match="group="):
        grouped.item_model_tests(data, test="lr")
    with pytest.raises(SpecificationError, match="no groups"):
        fit(spec, data, se="opg").item_model_tests(data, group=labels, test="lr")
    mixture = fit(
        spec.with_mixture(2).free_across_groups(items=["item6"]),
        data,
        se=None,
        method=EM(n_starts=1),
    )
    with pytest.raises(SpecificationError, match="mixture"):
        mixture.item_model_tests()
