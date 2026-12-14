"""Q-matrix validation of sequential models (``FitResult.validate_q_matrix``).

Checked against R GDINA 2.13.2 ``Qval()`` on its ``sim21seqDINA`` data; the reference file is
written by ``benchmarks/compare_sequential_q_validation.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, GDINA, Model, fit, simulate
from flexpydcm._qmatrix import candidate_q_vectors
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_sequential_q_validation import (
    CASES,
    WRONG_ROWS,
    case_data,
    our_fit,
    true_q_matrix,
    validation_at,
)

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "sequential_q_validation.json").read_text()
)["cases"]


@pytest.mark.parametrize("name", CASES)
def test_matches_gdina_at_its_estimates(name):
    r = REFERENCE[name]
    labels = ["".join(map(str, row)) for row in candidate_q_vectors(5)]
    assert labels == r["candidates"]
    variance, values, suggested, wald, first = validation_at(name, r)
    assert np.allclose(variance, np.transpose(r["variance"]), rtol=1e-6)
    assert np.allclose(values, np.transpose(r["pvaf"]), rtol=1e-6)
    assert np.array_equal(suggested, r["suggested"])
    theirs = np.array(r["wald_first_step"])
    assert np.array_equal(first[:, :4], theirs[:, :4])
    # The p-values span many orders of magnitude; compare their logarithms.
    assert np.allclose(np.log(first[:, 4:]), np.log(theirs[:, 4:]), rtol=1e-6)
    assert np.array_equal(wald, r["wald_suggested"])


@pytest.mark.parametrize("name", CASES)
def test_own_fit_matches_gdina(name):
    r = REFERENCE[name]
    spec, responses = case_data(name)
    result = our_fit(name)
    validation = result.validate_q_matrix(responses)
    assert list(validation.pvaf.columns) == ["item", "step", "pattern", "variance", "pvaf"]
    assert list(validation.pvaf["item"][::31]) == list(spec.item_names)
    assert list(validation.pvaf["step"][::31]) == list(spec.steps)
    values = validation.pvaf["pvaf"].to_numpy().reshape(40, 31)
    assert np.allclose(values, np.transpose(r["pvaf"]), atol=1e-6)
    assert np.array_equal(validation.q_matrix.to_numpy(), r["suggested"])
    wald = result.validate_q_matrix(responses, method="stepwise_wald")
    assert np.array_equal(wald.q_matrix.to_numpy(), r["wald_suggested"])
    assert wald.pvaf.equals(validation.pvaf)
    # The stepwise Wald method returns the Q-matrix the data were simulated with.
    truth = true_q_matrix()
    assert wald.q_matrix.index.equals(truth.index)
    assert np.array_equal(wald.q_matrix.to_numpy(), truth.to_numpy())


def test_wrong_steps_are_listed():
    _, responses = case_data("wrong")
    wald = our_fit("wrong").validate_q_matrix(responses, method="stepwise_wald")
    assert list(wald.changed.columns) == ["item", "step", "attribute", "original", "suggested"]
    changed = wald.changed.set_index(["item", "step"])
    assert sorted(set(changed.index)) == sorted(WRONG_ROWS)
    assert changed.loc[("item1", 2), ["attribute", "original", "suggested"]].tolist() == [
        "A3",
        1,
        0,
    ]
    assert f"{len(changed)} entries changed" in repr(wald)
    # The suggestion has the form Model.sequential takes.
    assert Model.sequential(GDINA(), q_matrix=wald.q_matrix).steps == case_data("wrong")[0].steps


def test_only_persons_who_reached_a_step_count():
    _, responses = case_data("true")
    result = our_fit("true")
    table = result.validate_q_matrix(responses).pvaf
    # Step 2 of item1 as a binary item of its own: 1{X = 2} among those with X >= 1.
    reached = (responses["item1"] >= 1).to_numpy()
    posterior = result.posterior[reached]
    x = (responses["item1"].to_numpy()[reached] == 2).astype(float)
    p = (x @ posterior) / posterior.sum(axis=0)
    pi = result.class_probs
    full = pi @ (p - pi @ p) ** 2
    rows = table[(table["item"] == "item1") & (table["step"] == 2)]
    assert np.isclose(rows["variance"].iloc[-1], full, rtol=1e-8)
    assert np.isclose(rows["pvaf"].iloc[-1], 1.0)


def test_one_step_items_reproduce_the_binary_validation():
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
    binary = Model.uniform(GDINA(), q_matrix=q)
    data = simulate(binary, 1500, guessing=0.15, slip=0.15, seed=5).responses
    index = pd.MultiIndex.from_arrays([binary.item_names, [1] * len(q)], names=["item", "step"])
    sequential = Model.sequential(
        GDINA(), q_matrix=pd.DataFrame(q, index=index, columns=binary.attribute_names)
    )
    one, two = fit(binary, data, se=None), fit(sequential, data, se=None)
    for method in ("pvaf", "stepwise_wald"):
        a = one.validate_q_matrix(data, method=method)
        b = two.validate_q_matrix(data, method=method)
        assert np.array_equal(a.q_matrix.to_numpy(), b.q_matrix.to_numpy())
        assert b.q_matrix.index.equals(index)
        pd.testing.assert_frame_equal(a.pvaf, b.pvaf.drop(columns="step"))
        pd.testing.assert_frame_equal(a.changed, b.changed.drop(columns="step"))


def test_errors():
    _, responses = case_data("true")
    result = our_fit("true")
    with pytest.raises(SpecificationError, match="hull"):
        result.validate_q_matrix(responses, method="hull")
    dina = fit(Model.sequential(DINA(), q_matrix=true_q_matrix()), responses, se=None)
    with pytest.raises(SpecificationError, match="GDINA"):
        dina.validate_q_matrix(responses, method="stepwise_wald")
    assert dina.validate_q_matrix(responses).q_matrix.shape == (40, 5)
