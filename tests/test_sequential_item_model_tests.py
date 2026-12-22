"""Item-level tests of reduced models for the steps of a sequential model.

Checked against R GDINA 2.13.2 ``modelcomp()`` on its ``sim21seqDINA`` data; the reference
file is written by ``benchmarks/compare_sequential_item_model_tests.py --write-reference``.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpydcm import DINA, DINO, GDINA, Model, fit, simulate
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_sequential_item_model_tests import CASES, MODELS, case_data, our_fit, wald_at

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "sequential_item_model_tests.json").read_text()
)["cases"]


@pytest.mark.parametrize("name", CASES)
def test_wald_matches_gdina_at_its_estimates(name):
    r = REFERENCE[name]
    ours = wald_at(name, r)
    assert np.allclose(ours[..., 0], r["wald_x2"], rtol=1e-6)
    assert np.array_equal(ours[..., 1], r["wald_df"])
    assert np.allclose(ours[..., 2], r["wald_p"], atol=1e-8)


@pytest.mark.parametrize("name", CASES)
def test_wald_table(name):
    r = REFERENCE[name]
    spec, _ = case_data(name)
    table = our_fit(name).item_model_tests(models=MODELS)
    assert list(table.columns) == ["item", "step", "model", "x2", "df", "p", "adj_p"]
    shape = np.shape(r["wald_x2"])
    rows = np.repeat(r["rows"], shape[1])
    assert list(table["item"]) == [spec.item_names[j] for j in rows]
    assert list(table["step"]) == [spec.steps[j] for j in rows]
    assert list(table["model"]) == r["models"] * shape[0]
    # The two programs stop at slightly different estimates.
    assert np.allclose(table["x2"].to_numpy().reshape(shape), r["wald_x2"], rtol=1e-4)
    assert np.array_equal(table["df"].to_numpy().reshape(shape), r["wald_df"])
    assert np.allclose(table["adj_p"], np.ravel(r["wald_adj_p"]), atol=1e-6)  # Holm, all rows


@pytest.mark.slow
def test_lr_matches_gdina():
    r = REFERENCE["complete"]
    result = our_fit("complete")
    spec, responses = case_data("complete")
    # item12 has two steps to test (three and two attributes), item6 one.
    table = result.item_model_tests(responses, test="lr", items=["item12", "item6"], models=MODELS)
    assert list(table["item"]) == ["item12"] * 10 + ["item6"] * 5
    assert list(table["step"]) == [1] * 5 + [2] * 5 + [2] * 5
    rows = [
        r["rows"].index(j)
        for name in ("item12", "item6")
        for j in r["rows"]
        if spec.item_names[j] == name
    ]
    expected = (np.asarray(r["deviance_reduced"]) - r["deviance"])[rows]
    assert abs(result.deviance - r["deviance"]) < 1e-5
    assert np.allclose(table["x2"].to_numpy().reshape(expected.shape), expected, atol=1e-4)
    assert np.array_equal(
        table["df"].to_numpy().reshape(expected.shape), np.asarray(r["lr_df"])[rows]
    )
    assert np.allclose(table["p"], stats.chi2.sf(table["x2"], table["df"]))


Q_MATRIX = pd.DataFrame(
    [[1, 0], [1, 1], [1, 1], [0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
    index=pd.MultiIndex.from_tuples(
        [("a", 1), ("a", 2), ("b", 1), ("c", 1), ("c", 2), ("d", 1), ("e", 1), ("f", 1), ("g", 1)],
        names=["item", "step"],
    ),
    columns=["A1", "A2"],
)


@pytest.fixture(scope="module")
def small():
    spec = Model.sequential({name: GDINA() for name in "abcdefg"}, q_matrix=Q_MATRIX)
    responses = simulate(spec, 1500, guessing=0.2, slip=0.15, seed=7).responses
    return spec, responses, fit(spec, responses, se="opg")


def test_one_step_items_reproduce_the_binary_tests():
    """A sequential model whose items all have one step is a model of binary items."""
    q = Q_MATRIX.loc[["b", "d", "e", "f", "g"]]
    q = pd.concat([q, q.rename(index={"b": "h"}, level="item").loc[["h"]]])
    binary = Model.uniform(GDINA(), q_matrix=q.droplevel("step"))
    responses = simulate(binary, 1500, guessing=0.2, slip=0.15, seed=7).responses
    expected = fit(binary, responses, se="opg").item_model_tests(models=[DINA(), DINO()])
    result = fit(Model.sequential(GDINA(), q_matrix=q), responses, se="opg")
    table = result.item_model_tests(models=[DINA(), DINO()])
    assert list(table["step"]) == [1] * 4
    assert list(table["item"]) == ["b", "b", "h", "h"]
    pd.testing.assert_frame_equal(table.drop(columns="step"), expected, rtol=1e-8)


def test_lr_replaces_one_step_only(small):
    spec, responses, result = small
    table = result.item_model_tests(responses, test="lr", items=["a"], models=[DINA()])
    assert list(table["step"]) == [2]
    items = tuple(
        (name, DINA() if row == 1 else model) for row, (name, model) in enumerate(spec.items)
    )
    reduced = fit(replace(spec, items=items), responses, se=None)
    assert np.isclose(table["x2"].iloc[0], 2 * (result.loglik - reduced.loglik))
    assert table["df"].iloc[0] == 2


def test_items_select_the_steps_that_can_be_tested(small):
    _, _, result = small
    table = result.item_model_tests(items=["c", "a", "c"], models=[DINA()])
    assert list(zip(table["item"], table["step"], strict=True)) == [("c", 2), ("a", 2)]
    assert len(result.item_model_tests(models=[DINA()])) == 3
    with pytest.raises(SpecificationError, match="not d"):
        result.item_model_tests(items=["a", "d"])
    with pytest.raises(SpecificationError, match="Unknown items"):
        result.item_model_tests(items=["nope"])
