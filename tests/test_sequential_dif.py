"""Group-specific items and DIF tests of sequential models, checked against R GDINA 2.13.2.

The reference file is written by ``benchmarks/compare_sequential_dif.py --write-reference``;
the data are GDINA's ``sim21seqDINA`` in two random groups, with item 14 lowered in the second.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, GDINA, Model, Saturated, fit, simulate
from flexpydcm._dif import group_wald_test
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_sequential_dif import (
    DIF_ITEM,
    freed_fit,
    grouped_data,
    shared_fit,
    step_statistics,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "sequential_dif.json").read_text())[
    "cases"
]
ITEMS = ["item6", DIF_ITEM, "item21"]  # two steps, three steps, one step


def reference_item(model, item):
    return REFERENCE[model]["items"][int(item.removeprefix("item")) - 1]


@pytest.mark.slow
@pytest.mark.parametrize("model", ["DINA", "GDINA"])
def test_matches_gdina(model):
    r = REFERENCE[model]
    responses, _, labels = grouped_data()
    base = shared_fit(model)
    assert np.isclose(base.loglik, r["loglik_shared"], atol=1e-5)
    assert base.n_params == r["npar_shared"]
    joint = []
    for item in ITEMS:
        r_item = reference_item(model, item)
        refit = freed_fit(model, item)
        assert np.isclose(refit.loglik, r_item["loglik_freed"], atol=1e-5)
        assert refit.n_params == r_item["npar_freed"]
        # GDINA tests every step by itself, without the covariances between the groups.
        steps = step_statistics(model, item)
        assert np.allclose(steps[:, 0], r_item["step_x2"], rtol=1e-4)
        assert np.array_equal(steps[:, 1], r_item["step_df"])
        # All steps with the whole covariance, from GDINA's estimates and covariance.
        x2, df, _ = group_wald_test(refit, item)
        assert np.isclose(x2, r_item["joint_x2"], rtol=1e-4)
        assert df == sum(r_item["step_df"])
        joint.append(x2)
    table = base.dif(responses, group=labels, items=ITEMS)
    assert list(table["item"]) == ITEMS
    assert np.allclose(table["x2"], joint, rtol=1e-6)
    lr = base.dif(responses, group=labels, items=ITEMS, test="lr")
    expected = [
        2 * (reference_item(model, item)["loglik_freed"] - r["loglik_shared"]) for item in ITEMS
    ]
    assert np.allclose(lr["x2"], expected, atol=1e-5)
    assert np.array_equal(lr["df"], table["df"])
    for result in (table, lr):
        assert list(result.loc[result["adj_p"] < 0.05, "item"]) == [DIF_ITEM]


Q_MATRIX = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [0, 1], [1, 0], [1, 1], [0, 1], [1, 0], [1, 0], [0, 1]],
    index=pd.MultiIndex.from_tuples(
        [("a", 1), ("a", 2), ("b", 1), ("c", 1), ("c", 2), ("c", 3)]
        + [(name, 1) for name in "defg"],
        names=["item", "step"],
    ),
    columns=["A1", "A2"],
)


@pytest.fixture(scope="module")
def small():
    spec = Model.sequential(DINA(), q_matrix=Q_MATRIX)
    data = pd.concat(
        [simulate(spec, 1500, guessing=0.2, slip=0.15, seed=seed).responses for seed in (3, 4)],
        ignore_index=True,
    )
    data.iloc[::11, 2] = np.nan
    labels = np.repeat(["x", "y"], 1500)
    return spec.with_groups(x=Saturated(), y=Saturated()), data, labels


def test_freed_item_has_every_step_in_every_group(small):
    spec, data, labels = small
    freed = spec.free_across_groups(items=["c"]).free_across_groups(items=["c", "a"])
    assert freed.free_items == ("a", "c")
    result = fit(freed, data, group=labels, se="opg")
    base = fit(spec, data, group=labels, se=None)
    assert result.n_params == base.n_params + 2 * (2 + 3)
    assert result.loglik >= base.loglik
    table = result.parameters
    rows = table[table["item"] == "c"]
    assert list(rows["step"]) == [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    assert list(rows["group"]) == ["x", "x", "y", "y"] * 3
    assert table.loc[table["item"] == "b", "group"].isna().all()
    assert np.isfinite(table["se"]).all()


def test_all_items_freed_are_separate_fits(small):
    spec, data, labels = small
    freed = fit(
        spec.free_across_groups(items=list(spec.response_items)), data, group=labels, se=None
    )
    single = Model.sequential(DINA(), q_matrix=Q_MATRIX)
    separate = [fit(single, data[labels == g], se=None) for g in ("x", "y")]
    assert np.isclose(freed.loglik, sum(result.loglik for result in separate), atol=1e-3)
    for g, result in zip(("x", "y"), separate, strict=True):
        ours = freed.parameters[freed.parameters["group"] == g]["estimate"].to_numpy()
        assert np.allclose(ours, result.parameters["estimate"], atol=2e-3)


def test_dif_table(small):
    spec, data, labels = small
    result = fit(spec, data, group=labels, se="opg")
    table = result.dif(data, group=labels)
    assert list(table["item"]) == list("abcdefg")  # once per item, not per step
    assert list(table["df"]) == [4, 2, 6, 2, 2, 2, 2]
    lr = result.dif(data, group=labels, items=["c", "c", "a"], test="lr")
    assert list(lr["item"]) == ["c", "a"]
    assert list(lr["df"]) == [6, 4]
    with pytest.raises(SpecificationError, match="Unknown items"):
        result.dif(data, group=labels, items=["z"])
    freed = fit(spec.free_across_groups(items=["c"]), data, group=labels, se=None)
    with pytest.raises(SpecificationError, match="already freed"):
        freed.dif(data, group=labels, items=["c"])


def test_one_step_items_reproduce_the_binary_tests():
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
    binary = Model.uniform(GDINA(), q_matrix=q)
    data = pd.concat(
        [simulate(binary, 1000, seed=seed).responses for seed in (8, 9)], ignore_index=True
    )
    labels = np.repeat(["x", "y"], 1000)
    index = pd.MultiIndex.from_arrays([binary.item_names, [1] * len(q)], names=["item", "step"])
    sequential = Model.sequential(
        GDINA(), q_matrix=pd.DataFrame(q, index=index, columns=binary.attribute_names)
    )
    tables = [
        fit(spec.with_groups(x=Saturated(), y=Saturated()), data, group=labels, se="opg").dif(
            data, group=labels, items=["item1", "item3"], test=test
        )
        for spec in (binary, sequential)
        for test in ("wald", "lr")
    ]
    pd.testing.assert_frame_equal(tables[0], tables[2], rtol=1e-6)
    pd.testing.assert_frame_equal(tables[1], tables[3], rtol=1e-6, atol=1e-8)
