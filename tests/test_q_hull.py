"""Hull method and identifiability conditions, checked against R cdmTools.

The reference file is written by ``benchmarks/compare_q_hull.py --write-reference``; the
responses are those of ``tests/reference/q_validation.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import EM, GDINA, Model, check_identifiability, fit
from flexpydcm._qmatrix import hull_statistics, suggest_by_hull
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_q_hull import hull_at, st_array

REFERENCE = json.loads((Path(__file__).parent / "reference" / "q_hull.json").read_text())
VALIDATION = json.loads((Path(__file__).parent / "reference" / "q_validation.json").read_text())
RESPONSES = np.array(VALIDATION["responses"], dtype=float)


@pytest.mark.parametrize("index", ["pvaf", "r2"])
def test_hull_matches_cdmtools_at_gdina_estimates(index):
    theirs = REFERENCE[index]
    values, best, statistics, suggested = hull_at(
        REFERENCE["item_class_probs"], REFERENCE["class_probs"], RESPONSES, index
    )
    assert np.allclose(values, theirs["index"], rtol=1e-6, atol=1e-7)  # GDINA rounds the PVAF
    assert np.allclose(best, theirs["best"], rtol=1e-6, atol=1e-7)
    st = st_array(theirs["st"])
    assert np.array_equal(np.isnan(statistics), np.isnan(st))
    assert np.allclose(statistics, st, rtol=1e-4, equal_nan=True)
    assert np.array_equal(suggested, theirs["suggested"])


@pytest.mark.parametrize("index", ["pvaf", "r2"])
def test_own_fit_gives_the_suggestion_of_cdmtools(index):
    spec = Model.uniform(GDINA(), q_matrix=np.array(VALIDATION["wrong_q"]))
    result = fit(spec, RESPONSES, method=EM(tol=1e-9), se=None)
    validation = result.validate_q_matrix(RESPONSES, method="hull", hull_index=index)
    assert np.array_equal(validation.q_matrix.to_numpy(), REFERENCE[index]["suggested"])
    hull = validation.hull
    assert hull is not None
    assert list(hull.columns) == ["item", "n_attributes", "pattern", "index", "st", "selected"]
    assert (hull.groupby("item")["selected"].sum() == 1).all()
    chosen = hull[hull["selected"]].set_index("item")["pattern"]
    labels = ["".join(map(str, row)) for row in validation.q_matrix.to_numpy()]
    assert list(chosen[list(spec.item_names)]) == labels
    assert result.validate_q_matrix(RESPONSES).hull is None


def test_hull_statistics_by_hand():
    # Points (0, 0), (2, 0.6), (4, 0.9), (8, 1): slopes 0.3, 0.15, 0.025.
    st = hull_statistics(np.array([[0.6, 0.9, 1.0]]))
    assert np.allclose(st, [[2.0, 6.0, np.nan]], equal_nan=True)
    # (2, 0.1) lies below the segment from the origin to (4, 0.9) and is removed.
    st = hull_statistics(np.array([[0.1, 0.9, 1.0]]))
    assert np.allclose(st, [[np.nan, 9.0, np.nan]], equal_nan=True)
    # Only the end points remain: all attributes.
    st = hull_statistics(np.array([[0.1, 0.2, 1.0]]))
    assert np.allclose(st, [[np.nan, np.nan, 1.0]], equal_nan=True)
    # No gain after one attribute: infinite ratio, one attribute is selected.
    values = np.array([[1.0, 0.2, 0.2, 1.0, 1.0, 0.3, 1.0]])
    suggested, _, _, st = suggest_by_hull(values, 3)
    assert np.isinf(st[0, 0])
    assert suggested.tolist() == [[1, 0, 0]]


def test_hull_arguments(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    result = fit(spec, RESPONSES[:, : len(q_matrix)], se=None)
    with pytest.raises(SpecificationError, match="hull_index"):
        result.validate_q_matrix(RESPONSES[:, : len(q_matrix)], method="hull", hull_index="aic")


def test_strict_conditions_match_cdmtools():
    flags = np.array(REFERENCE["identifiability"])
    ours = [check_identifiability(q) for q in REFERENCE["q_matrices"]]
    ran = flags[:, 0] >= 0
    assert ran.sum() > 200
    assert [int(o.strict) for o, r in zip(ours, ran, strict=True) if r] == flags[ran, 0].tolist()
    assert 20 < flags[ran, 0].sum() < ran.sum() - 20


def test_dina_examples_of_gu_and_xu():
    # Gu & Xu (2021), Example 3: Conditions A and B hold, C does not.
    not_local = check_identifiability([[1, 0], [0, 1], [1, 1], [0, 1]])
    assert (not_local.strict, not_local.generic) == (False, False)
    for q in ([[1, 0], [0, 1]] * 2, [[1, 0], [0, 1], [1, 0], [0, 1], [0, 1]]):
        result = check_identifiability(q)
        assert (result.strict, result.generic) == (False, True)
        assert result.conditions == {
            "completeness": True,
            "distinctness": True,
            "repetition": False,
        }
    # Twelve items identify eight attributes.
    extra = [
        [0, 0, 1, 1, 1, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 1, 1],
        [1, 0, 0, 0, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 0, 1],
    ]
    q = np.vstack([np.eye(8, dtype=int), extra])
    assert check_identifiability(q).strict
    assert check_identifiability(np.vstack([q, np.zeros((2, 8), dtype=int)])).strict
    # Distinctness fails with two attributes: (1, 0), (0, 1) and rows (1, 1).
    result = check_identifiability([[1, 0], [0, 1], [1, 1], [1, 1]])
    assert (result.strict, result.generic) == (False, False)
    assert not result.conditions["distinctness"]
    # No identity, or an attribute required by one item.
    assert check_identifiability([[1, 1], [1, 0], [1, 1]]).generic is False
    assert check_identifiability([[1, 0], [0, 1], [1, 0], [1, 0]]).generic is False
    # Three attributes, an attribute required by two items of which one requires more:
    # the theorems give local identifiability only.
    q = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 1], [0, 0, 1]]
    assert check_identifiability(q).generic is None


@pytest.mark.parametrize("model", ["dina", "general"])
@pytest.mark.parametrize("level", ["option", "step"])
def test_identifiability_needs_one_row_per_item(level, model):
    # The options of one item: its 7 free response probabilities cannot identify 8 classes,
    # but the rows would satisfy the conditions if they were items.
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    q = pd.DataFrame(np.vstack([q, [1, 1, 1]]), columns=["A1", "A2", "A3"])
    rows = q.set_axis(pd.MultiIndex.from_product([["q1"], range(1, 9)], names=["item", level]))
    with pytest.raises(SpecificationError, match="one row per item"):
        check_identifiability(rows, model=model)
    # As eight items the same rows do satisfy them, whatever their labels.
    expected = check_identifiability(q.to_numpy(), model=model)
    assert expected.generic
    assert check_identifiability(q, model=model) == expected
    assert check_identifiability(q.set_axis(["q1"] * 8), model=model) == expected


def test_general_examples_of_gu_and_xu():
    # Gu & Xu (2021), Example 4: Condition C holds, D and E do not.
    for q in ([[1, 1]] * 3, [[1, 0], [0, 1], [1, 1], [1, 1]], [[1, 1]] * 4):
        result = check_identifiability(q, model="general")
        assert (result.strict, result.generic) == (False, False)
        assert not result.conditions["double_generic_completeness"]
    result = check_identifiability([[1, 1]] * 5, model="general")
    assert (result.strict, result.generic) == (False, True)
    # Condition C is necessary; generic completeness is necessary.
    q = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 0]]
    assert check_identifiability(q, model="general").generic is False
    q = [[1, 1, 1, 1]] * 3
    result = check_identifiability(q, model="general")
    assert result.conditions["repetition"] and not result.conditions["generic_completeness"]
    assert result.generic is False
    # Two blocks with ones on the diagonal and a row for every attribute.
    block = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    result = check_identifiability(block * 2 + [[1, 1, 1]], model="general")
    assert (result.strict, result.generic) == (False, True)
    # Necessary conditions hold, the sufficient ones do not: undecided.
    result = check_identifiability(block * 2, model="general")
    assert result.generic is None
    # A, B and C are necessary for strict identifiability and decide nothing when they hold.
    q = np.vstack([np.eye(3, dtype=int)] * 3)
    result = check_identifiability(q, model="general")
    assert (result.strict, result.generic) == (None, True)


def test_identifiability_arguments():
    with pytest.raises(SpecificationError, match="model"):
        check_identifiability([[1, 0], [0, 1]], model="gdina")
    with pytest.raises(SpecificationError, match="0 and 1"):
        check_identifiability([[2, 0], [0, 1]])
    with pytest.raises(SpecificationError, match="0 and 1"):
        check_identifiability([1, 0])
