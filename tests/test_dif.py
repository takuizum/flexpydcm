"""DIF tests across groups, checked against R GDINA 2.13.2 ``dif()`` and CDM 8.3.14.

The reference file is written by ``benchmarks/compare_dif.py --write-reference``; the data are
those of ``tests/reference/multigroup.json`` (items 7 and 13 work differently in the second
group).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, Model, Saturated, fit, simulate
from flexpydcm._dif import group_contrast
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_dif import wald_statistics
from compare_multigroup import our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "dif.json").read_text())
DATA = json.loads((Path(__file__).parent / "reference" / "multigroup.json").read_text())
RESPONSES = np.array(DATA["responses"], dtype=float)
LABELS = np.array(DATA["groups"])
ITEMS = ["item1", "item7", "item10", "item13", "item14"]


@pytest.mark.parametrize("model", ["DINA", "GDINA"])
def test_wald_matches_gdina(model):
    r = REFERENCE[model]
    index = [int(name.removeprefix("item")) - 1 for name in ITEMS]
    wald = wald_statistics(model, RESPONSES, LABELS, ITEMS)
    full, block = wald[:, 0], wald[:, 1]
    # GDINA leaves out the covariances between the groups' parameters.
    assert np.allclose(block[:, 0], np.array(r["wald_x2"])[index], rtol=1e-5)
    assert np.array_equal(block[:, 1], np.array(r["wald_df"])[index])
    assert np.array_equal(full[:, 1], block[:, 1])
    # With them the statistic is the default of FitResult.dif().
    base = our_fit(model, "all", RESPONSES, LABELS)
    table = base.dif(RESPONSES, group=LABELS, items=ITEMS[:2])
    assert np.allclose(table["x2"], full[:2, 0], rtol=1e-6)


def test_lr_matches_cdm_and_finds_the_dif_items():
    r = REFERENCE["GDINA"]
    base = our_fit("GDINA", "all", RESPONSES, LABELS)
    assert np.isclose(base.loglik, r["loglik_shared"], atol=1e-6)
    table = base.dif(RESPONSES, group=LABELS, test="lr")
    expected = 2 * (np.array(r["loglik_freed"]) - r["loglik_shared"])
    assert np.allclose(table["x2"], expected, atol=1e-6)
    assert table["converged"].all()
    q_matrix = np.array(DATA["q_matrix"])
    assert np.array_equal(table["df"], 2 ** q_matrix.sum(axis=1))
    assert list(table.loc[table["adj_p"] < 0.05, "item"]) == ["item7", "item13"]


def test_group_contrast():
    R = group_contrast(2, 3)
    beta = np.array([1.0, 2.0, 1.5, 2.0, 0.5, 3.0])  # groups 1, 2, 3
    assert np.allclose(R @ beta, [0.5, 0.0, -0.5, 1.0])


def test_no_dif_without_group_differences(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = pd.concat(
        [simulate(spec, 1000, seed=seed).responses for seed in (8, 9)], ignore_index=True
    )
    labels = np.repeat(["a", "b"], 1000)
    grouped = spec.with_groups(a=Saturated(), b=Saturated())
    result = fit(grouped, data, group=labels, se="opg")
    table = result.dif(data, group=labels, items=["item1", "item7", "item13"])
    assert np.array_equal(table["df"], [2, 2, 2])
    assert (table["adj_p"] > 0.01).all()


def test_errors(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 300, seed=1).responses
    labels = np.repeat(["a", "b"], 150)
    with pytest.raises(SpecificationError, match="multiple-group"):
        fit(spec, data, se=None).dif(data, group=labels)
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item2"])
    result = fit(grouped, data, group=labels, se=None)
    with pytest.raises(SpecificationError, match="Unknown items"):
        result.dif(data, group=labels, items=["nope"])
    with pytest.raises(SpecificationError, match="already freed"):
        result.dif(data, group=labels, items=["item2"])
    with pytest.raises(SpecificationError, match="test="):
        result.dif(data, group=labels, test="score")
