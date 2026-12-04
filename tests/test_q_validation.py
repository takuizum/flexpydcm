"""Q-matrix validation, checked against R GDINA 2.13.2 ``Qval(method = "PVAF" / "wald")``.

The reference file is written by ``benchmarks/compare_q_validation.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import DINA, EM, GDINA, Model, QMatrixValidation, Saturated, fit, simulate
from flexpydcm._qmatrix import attribute_restrictions, candidate_q_vectors, suggest_q_vectors
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_q_validation import pvaf_at, stepwise_at

REFERENCE = json.loads((Path(__file__).parent / "reference" / "q_validation.json").read_text())
RESPONSES = np.array(REFERENCE["responses"], dtype=float)


def test_candidates_follow_gdina_order():
    labels = ["".join(map(str, row)) for row in candidate_q_vectors(3)]
    assert labels == REFERENCE["candidates"]


def test_matches_gdina_at_its_estimates():
    variance, values = pvaf_at(REFERENCE["item_class_probs"], REFERENCE["class_probs"], RESPONSES)
    assert np.allclose(variance, REFERENCE["variance"], rtol=1e-6)
    assert np.allclose(values, REFERENCE["pvaf"], rtol=1e-6)
    assert np.array_equal(suggest_q_vectors(values, 3, 0.95), REFERENCE["suggested"])


def test_stepwise_wald_matches_gdina_at_its_estimates():
    suggested, first = stepwise_at(
        REFERENCE["item_class_probs"], REFERENCE["class_probs"], RESPONSES
    )
    theirs = np.array(REFERENCE["wald_first_step"])
    assert np.array_equal(first[:, :4], theirs[:, :4])
    # The p-values span many orders of magnitude; compare their logarithms.
    assert np.allclose(np.log(first[:, 4:]), np.log(theirs[:, 4:]), rtol=1e-6)
    assert np.array_equal(suggested, REFERENCE["wald_suggested"])


def test_attribute_restrictions():
    first, second = attribute_restrictions(2)  # patterns 00, 01, 10, 11
    p = np.array([0.1, 0.4, 0.3, 0.6])  # second attribute adds 0.3, first 0.2
    assert np.allclose(first @ p, [-0.2, -0.2])
    assert np.allclose(second @ p, [-0.3, -0.3])
    assert [R.shape for R in attribute_restrictions(3)] == [(4, 8)] * 3


def test_own_fit_restores_the_true_q_matrix():
    spec = Model.uniform(GDINA(), q_matrix=np.array(REFERENCE["wrong_q"]))
    result = fit(spec, RESPONSES, method=EM(tol=1e-9), se=None)
    validation = result.validate_q_matrix(RESPONSES)
    assert isinstance(validation, QMatrixValidation)
    values = validation.pvaf["pvaf"].to_numpy().reshape(np.shape(REFERENCE["pvaf"]))
    assert np.allclose(values, REFERENCE["pvaf"], rtol=1e-3, atol=1e-6)
    assert np.array_equal(validation.q_matrix.to_numpy(), REFERENCE["suggested"])
    assert np.array_equal(validation.q_matrix.to_numpy(), REFERENCE["true_q"])
    assert list(validation.changed["item"]) == ["item1", "item8", "item13"]
    assert list(validation.q_matrix.index) == list(spec.item_names)
    assert "3 entries changed" in repr(validation)
    wald = result.validate_q_matrix(RESPONSES, method="stepwise_wald")
    assert np.array_equal(wald.q_matrix.to_numpy(), REFERENCE["wald_suggested"])
    assert np.array_equal(wald.q_matrix.to_numpy(), REFERENCE["true_q"])
    assert wald.pvaf.equals(validation.pvaf)


def test_pvaf_properties(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 3000, seed=9).responses
    data = data.mask(np.random.default_rng(1).random(data.shape) < 0.1)
    result = fit(spec, data, se=None)
    validation = result.validate_q_matrix(data)
    table = validation.pvaf.pivot(index="item", columns="pattern", values="pvaf")
    assert np.allclose(table["111"], 1)
    # Requiring more attributes never accounts for less variance.
    candidates = candidate_q_vectors(3)
    labels = ["".join(map(str, row)) for row in candidates]
    for small, larger in [(a, b) for a in range(7) for b in range(7)]:
        if (candidates[small] <= candidates[larger]).all():
            assert (table[labels[larger]] >= table[labels[small]] - 1e-12).all()
    assert validation.changed.empty
    assert repr(validation) == "QMatrixValidation: no change suggested"
    assert result.validate_q_matrix(data, method="stepwise_wald").changed.empty


def test_errors(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 300, seed=1).responses
    result = fit(spec, data, se=None)
    with pytest.raises(SpecificationError, match="pvaf_cutoff"):
        result.validate_q_matrix(data, pvaf_cutoff=1.0)
    with pytest.raises(SpecificationError, match="alpha"):
        result.validate_q_matrix(data, method="stepwise_wald", alpha=0)
    with pytest.raises(SpecificationError, match="method="):
        result.validate_q_matrix(data, method="gdi")
    dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), data, se=None)
    with pytest.raises(SpecificationError, match="GDINA"):
        dina.validate_q_matrix(data, method="stepwise_wald")
    assert dina.validate_q_matrix(data).q_matrix.shape == q_matrix.shape
    hierarchy = fit(spec.with_hierarchy([("A1", "A2")]), data, se=None)
    with pytest.raises(SpecificationError, match="hierarchy"):
        hierarchy.validate_q_matrix(data, method="stepwise_wald")
    grouped = spec.with_groups(a=Saturated(), b=Saturated())
    labels = np.repeat(["a", "b"], 150)
    with pytest.raises(SpecificationError, match="multiple-group"):
        fit(grouped, data, group=labels, se=None).validate_q_matrix(data)
