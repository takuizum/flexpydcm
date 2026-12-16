"""MC-NPC and the Q-matrix refinement method, checked against R NPCDTools.

The reference file is written by ``benchmarks/compare_mcnpc_qr.py --write-reference``.
NPCDTools draws among ties at random, so MC-NPC classes are compared where there is no tie, and
QR step by step from NPCDTools' own Q-matrices and classes.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINO, MCNPC, NPC, Model, classify, refine_q_matrix, simulate
from flexpydcm._design import attribute_patterns
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.nonparametric import candidate_ideal_responses, residual_sums

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_mcnpc_qr import QR_TRUE_Q, option_q_matrix, qr_datasets, r_order

REFERENCE = json.loads((Path(__file__).parent / "reference" / "mcnpc_qr.json").read_text())


def _codes(classes):
    return np.array([int(label, 2) for label in classes])


@pytest.mark.parametrize("name", ["k3h4", "k4h5"])
def test_mcnpc_matches_npcdtools(name):
    theirs = REFERENCE["mcnpc"][name]
    q, keys = option_q_matrix(theirs["mcq"], theirs["H"])
    order = r_order(theirs["pattern"], q.shape[1])
    result = classify(np.asarray(theirs["dat"], dtype=float), q_matrix=q, method=MCNPC(keys=keys))
    expected = np.empty((len(theirs["dat"]), len(order)))
    expected[:, order] = np.asarray(theirs["distance"])
    assert np.allclose(result.distances.to_numpy(), expected, rtol=0, atol=1e-12)
    n_tie = np.asarray(theirs["n_tie"])
    assert np.array_equal(result.n_tied.to_numpy(), n_tie)
    untied = n_tie == 1
    classes = order[np.asarray(theirs["class"]) - 1]
    assert np.array_equal(_codes(result.classes)[untied], classes[untied])


def _hand_q():
    index = [("i1", 1), ("i1", 2), ("i1", 3), ("i1", 4), ("i2", 1), ("i2", 2), ("i2", 3)]
    index += [("i3", 1), ("i3", 2)]
    rows = [[1, 1], [1, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 0], [1, 0], [0, 1]]
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=["A", "B"])


def test_mcnpc_by_hand():
    # i1: key 1 = AB, distractor 2 = A, two non-coded options (weight (4 - 2 + 1) / 4).
    # i2: key 2 = B only (weight 1). i3: key 1 = A, distractor 2 = B not nested in the key,
    # every option coded (weight 0).
    q = _hand_q()
    responses = np.array([[3, 2, 2], [1, 1, np.nan]])
    result = classify(responses, q_matrix=q, method=MCNPC(keys={"i3": 1}))
    ideal = result.ideal_responses
    assert np.array_equal(ideal["i1"].to_numpy(), [np.nan, np.nan, 2, 1], equal_nan=True)
    assert np.array_equal(ideal["i2"].to_numpy(), [np.nan, 2, np.nan, 2], equal_nan=True)
    assert np.array_equal(ideal["i3"].to_numpy(), [np.nan, 2, 1, 1], equal_nan=True)
    assert np.allclose(result.item_weights["i1"], [0.75, 0.75, 1, 1])
    assert np.allclose(result.item_weights["i2"], 1)
    assert np.allclose(result.item_weights["i3"], [0, 1, 1, 1])
    assert np.allclose(result.distances.to_numpy(), [[1, 0, 3, 2], [0.75, 1.75, 1, 1]])
    assert list(result.classes) == ["01", "00"]
    assert result.keys.to_dict() == {"i1": 1, "i2": 2, "i3": 1}
    assert "MC-NPC" in repr(result) and "items: 3" in repr(result)


def test_mcnpc_keys_default_to_the_containing_option():
    q = _hand_q().drop(index="i3", level=0)
    frame = pd.DataFrame({"i2": [2, 1], "i1": [1, np.nan]}, index=["a", "b"])
    result = classify(frame, q_matrix=q, method=MCNPC())
    assert result.keys.to_dict() == {"i1": 1, "i2": 2}
    assert list(result.classes.index) == ["a", "b"]
    assert list(result.classes) == ["11", "00"]


def test_mcnpc_inputs_are_validated():
    q = _hand_q()
    with pytest.raises(SpecificationError, match="keys"):
        classify(np.array([[1, 2, 1]]), q_matrix=q, method=MCNPC())
    method = MCNPC(keys={"i3": 1})
    with pytest.raises(SpecificationError, match="one of its options"):
        classify(np.array([[5, 2, 1]]), q_matrix=q, method=method)
    with pytest.raises(SpecificationError, match="not one of its options"):
        classify(np.array([[1, 2, 1]]), q_matrix=q, method=MCNPC(keys={"i3": 7}))
    with pytest.raises(SpecificationError, match="not in the q_matrix"):
        classify(np.array([[1, 2, 1]]), q_matrix=q, method=MCNPC(keys={"i9": 1, "i3": 1}))
    with pytest.raises(SpecificationError, match="indexed by"):
        classify(np.array([[1, 2, 1]]), q_matrix=q.to_numpy(), method=method)
    with pytest.raises(SpecificationError, match="3 items"):
        classify(np.array([[1, 2]]), q_matrix=q, method=method)
    with pytest.raises(SpecificationError, match="must be a mapping"):
        MCNPC(keys=[1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["simulated", "ecpe"])
def test_qr_steps_match_npcdtools(name):
    # From NPCDTools' Q-matrix and classes of every recorded step: the RSS of the items and of
    # every candidate q-vector of the item updated, and the update where it is unique.
    responses, _ = qr_datasets()[name]
    theirs = REFERENCE["qr"][name]
    n_attributes = 3
    order = r_order(theirs["pattern"], n_attributes)
    candidates = order[1:] - 1
    patterns = attribute_patterns(n_attributes)
    table = candidate_ideal_responses(patterns, "and")
    observed = np.ones_like(responses, dtype=float)
    assert len(theirs["steps"]) >= 6
    for step in theirs["steps"]:
        q = np.asarray(step["q"]).reshape(-1, n_attributes)
        classes = order[np.asarray(step["class"]) - 1]
        ideal = (patterns @ q.T == q.sum(axis=1)).astype(float)
        assert np.array_equal(residual_sums(responses, observed, ideal[classes]), step["rss"])
        item = step["item"] - 1
        column = slice(item, item + 1)
        candidate_rss = residual_sums(responses[:, column], observed[:, column], table[classes])
        expected = np.empty(len(candidates))
        expected[candidates] = step["update_rss"]
        assert np.array_equal(candidate_rss, expected)
        best = np.flatnonzero(candidate_rss == candidate_rss.min())
        if len(best) == 1:
            assert best[0] == candidates[step["chosen"] - 1]


def test_qr_final_q_matrix_matches_npcdtools():
    responses, provisional = qr_datasets()["simulated"]
    assert np.array_equal(responses, REFERENCE["qr_simulated_responses"])
    theirs = REFERENCE["qr"]["simulated"]
    assert theirs["seed_invariant"]
    result = refine_q_matrix(responses, q_matrix=provisional)
    final = np.asarray(theirs["final_q"]).reshape(provisional.shape)
    assert np.array_equal(result.q_matrix.to_numpy(), final)
    # The four misspecified entries are corrected and nothing else changes.
    assert np.array_equal(final, QR_TRUE_Q)
    assert len(result.modified) == 4
    assert result.converged
    history = result.history
    assert not history.loc[history["sweep"] == result.n_iter, "changed"].any()
    for _, sweep in history.groupby("sweep"):
        assert sorted(sweep["item"]) == sorted(result.q_matrix.index)
    assert history["total_rss"].iloc[0] > result.rss.sum()
    assert "QR" in repr(result)


def test_qr_rss_skips_missing_responses():
    responses, provisional = qr_datasets()["simulated"]
    responses = responses.astype(float)
    responses[np.random.default_rng(1).random(responses.shape) < 0.1] = np.nan
    result = refine_q_matrix(responses, q_matrix=provisional)
    assert np.array_equal(result.q_matrix.to_numpy(), QR_TRUE_Q)
    q = result.q_matrix.to_numpy()
    patterns = np.array([[int(c) for c in label] for label in result.classes])
    ideal = (patterns @ q.T == q.sum(axis=1)).astype(float)
    expected = np.nansum((responses - ideal) ** 2, axis=0)
    assert np.allclose(result.rss.to_numpy(), expected)


def test_qr_disjunctive_gate():
    data = simulate(Model.uniform(DINO(), q_matrix=QR_TRUE_Q), 500, guessing=0.1, slip=0.1, seed=8)
    provisional = QR_TRUE_Q.copy()
    provisional[[2, 12], [0, 2]] = 1 - provisional[[2, 12], [0, 2]]
    result = refine_q_matrix(data.responses, q_matrix=provisional, method=NPC(gate="or"))
    assert np.array_equal(result.q_matrix.to_numpy(), QR_TRUE_Q)
    table = candidate_ideal_responses(attribute_patterns(2), "or")
    assert np.array_equal(table, [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])


def test_qr_names_and_warnings():
    responses, provisional = qr_datasets()["simulated"]
    items = [f"q{j + 1}" for j in range(len(provisional))]
    q = pd.DataFrame(provisional, index=items, columns=["x", "y", "z"])
    frame = pd.DataFrame(responses, columns=items)
    with pytest.warns(ConvergenceWarning):
        result = refine_q_matrix(frame, q_matrix=q, max_iter=1)
    assert not result.converged and result.n_iter == 1
    assert set(result.modified["item"]) == {"q4", "q11", "q14", "q16"}
    assert list(result.q_matrix.columns) == ["x", "y", "z"]
    assert result.initial_q_matrix.equals(q)


def test_qr_inputs_are_validated():
    q = np.array([[1, 0], [0, 1], [1, 1]])
    y = np.array([[1, 0, 0], [0, 1, 1]])
    with pytest.raises(SpecificationError, match="method must be NPC"):
        refine_q_matrix(y, q_matrix=q, method=MCNPC())  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="max_iter"):
        refine_q_matrix(y, q_matrix=q, max_iter=0)
    with pytest.raises(SpecificationError, match="binary"):
        refine_q_matrix(y, q_matrix=np.array([[2, 0], [0, 1], [1, 1]]))
    with pytest.raises(SpecificationError, match="seed"):
        refine_q_matrix(y, q_matrix=q, seed=0.5)  # type: ignore[arg-type]
