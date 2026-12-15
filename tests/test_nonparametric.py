"""Nonparametric classification (NPC, GNPC), checked against R NPCDTools.

The reference file is written by ``benchmarks/compare_nonparametric.py --write-reference``.
NPCDTools draws among tied patterns at random, so classes are compared where there is no tie,
and GNPC iteration by iteration from NPCDTools' own classes.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import ACDM, DINA, EM, GNPC, NPC, Model, classify, fit, simulate
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.nonparametric import MAX_ITEM_WEIGHT, _assign, _Problem, gnpc_ideal_responses

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_nonparametric import (
    GNPC_SETTINGS,
    NPC_SETTINGS,
    SIMULATED_Q,
    datasets,
    pattern_order,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "nonparametric.json").read_text())


def _data(name):
    if name == "simulated":
        return np.array(REFERENCE["simulated_responses"], dtype=float), SIMULATED_Q
    responses, q = datasets()[name]
    return responses.astype(float), q


def _codes(result):
    return np.array([int(label, 2) for label in result.classes])


@pytest.mark.parametrize("name", ["ecpe", "fraction", "simulated"])
@pytest.mark.parametrize("setting", list(NPC_SETTINGS))
def test_npc_matches_npcdtools(name, setting):
    responses, q = _data(name)
    theirs = REFERENCE[name][setting]
    order = pattern_order(theirs["pattern"], q.shape[1])
    result = classify(responses, q_matrix=q, method=NPC_SETTINGS[setting])
    distances = result.distances.to_numpy()
    head = np.empty((10, len(order)))
    head[:, order] = np.asarray(theirs["loss_head"])
    assert np.allclose(distances[:10], head, rtol=1e-12, atol=1e-11)
    assert np.allclose(distances.min(axis=1), theirs["min_loss"], rtol=1e-12, atol=1e-11)
    n_tie = np.asarray(theirs["n_tie"])
    assert np.array_equal(result.n_tied.to_numpy(), np.where(n_tie == 0, 1, n_tie))
    untied = n_tie == 0
    classes = order[np.asarray(theirs["class"]) - 1]
    assert np.array_equal(_codes(result)[untied], classes[untied])


@pytest.mark.parametrize("setting", list(GNPC_SETTINGS))
def test_gnpc_iterations_match_npcdtools(setting):
    responses, q = _data("simulated")
    theirs = REFERENCE["simulated"][setting]
    order = pattern_order(theirs["pattern"], q.shape[1])
    problem = _Problem.build(Model.uniform(DINA(), q_matrix=q), responses, np.ones_like(responses))
    history = order[np.asarray(theirs["history_class"]).reshape(theirs["n_iter"], -1) - 1]
    for t in range(1, theirs["n_iter"]):
        ideal = gnpc_ideal_responses(problem, history[t - 1])
        expected = np.empty_like(ideal)
        expected[order] = np.asarray(theirs["history_ideal"][t])
        assert np.allclose(ideal, expected, rtol=0, atol=1e-14)
        classes, n_tied = _assign(problem.distances(ideal, 2), np.random.default_rng(0))
        untied = n_tied == 1
        assert np.array_equal(classes[untied], history[t][untied])


@pytest.mark.parametrize(
    ("name", "setting"), [("ecpe", "gnpc"), ("simulated", "gnpc_proportional")]
)
def test_gnpc_final_classes_match_npcdtools(name, setting):
    # Cases without ties, where NPCDTools gives the same result for every seed.
    responses, q = _data(name)
    theirs = REFERENCE[name][setting]
    assert theirs["seed_invariant"]
    order = pattern_order(theirs["pattern"], q.shape[1])
    result = classify(responses, q_matrix=q, method=GNPC_SETTINGS[setting])
    assert (result.n_tied == 1).all()
    assert result.converged and result.n_iter == theirs["n_iter"]
    assert np.array_equal(_codes(result), order[np.asarray(theirs["class"]) - 1])
    ideal = np.empty((len(order), q.shape[0]))
    ideal[order] = np.asarray(theirs["ideal"])
    assert np.allclose(result.ideal_responses.to_numpy(), ideal, rtol=0, atol=1e-14)
    assert np.isclose(result.history["total_distance"].iloc[-1], theirs["total_distance"][-1])


def test_gnpc_stops_where_npcdtools_cycles_between_ties():
    # Fraction subtraction from the proportional start: NPCDTools redraws tied persons in
    # every iteration and stops at max.iter; keeping the current class among the ties
    # converges, at the same total distance.
    responses, q = _data("fraction")
    theirs = REFERENCE["fraction"]["gnpc_proportional"]
    assert not theirs["converged"]
    result = classify(responses, q_matrix=q, method=GNPC(start="proportional"))
    assert result.converged
    assert np.isclose(result.history["total_distance"].iloc[-1], theirs["total_distance"][-1])


def test_npc_by_hand():
    q = np.array([[1, 0], [0, 1], [1, 1]])
    responses = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 1]])
    result = classify(responses, q_matrix=q, method=NPC(gate="and"))
    # Ideal responses of 00, 01, 10, 11: 000, 010, 100, 111.
    expected = np.array([[1, 2, 0, 2], [3, 2, 2, 0], [1, 2, 2, 2]])
    assert np.array_equal(result.distances.to_numpy(), expected)
    assert list(result.classes) == ["10", "11", "00"]
    assert list(result.n_tied) == [1, 1, 1]
    disjunctive = classify(responses, q_matrix=q, method=NPC(gate="or"))
    assert np.array_equal(
        disjunctive.ideal_responses.to_numpy(), [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]]
    )
    penalized = classify(responses, q_matrix=q, method=NPC(guess_weight=0.5, slip_weight=3.0))
    # Person 1 (100) against 01 (010): one guess (item 1) and one slip (item 2).
    assert penalized.distances.iloc[0, 1] == pytest.approx(3.5)


def test_weighted_hamming_weights():
    responses, q = _data("simulated")
    responses = responses.copy()
    responses[:, 0] = 1.0  # everyone correct: the largest weight
    responses[:5, 1] = np.nan
    result = classify(responses, q_matrix=q, method=NPC(distance="weighted_hamming"))
    p = np.nanmean(responses, axis=0)
    with np.errstate(divide="ignore"):
        expected = np.minimum(1 / (p * (1 - p)), MAX_ITEM_WEIGHT)
    assert np.allclose(result.item_weights.to_numpy(), expected)
    assert result.item_weights.iloc[0] == MAX_ITEM_WEIGHT


@pytest.mark.parametrize("method", [NPC(distance="weighted_hamming", slip_weight=2.0), GNPC()])
def test_missing_responses_drop_out_of_the_distance(method):
    responses, q = _data("simulated")
    responses = responses.copy()
    rng = np.random.default_rng(3)
    responses[rng.random(responses.shape) < 0.1] = np.nan
    result = classify(responses, q_matrix=q, method=method)
    observed = ~np.isnan(responses)
    ideal = result.ideal_responses.to_numpy()
    weights = result.item_weights.to_numpy() if isinstance(method, NPC) else np.ones(q.shape[0])
    power = 1 if isinstance(method, NPC) else 2
    guess, slip = (method.guess_weight, method.slip_weight) if isinstance(method, NPC) else (1, 1)
    for i in range(0, len(responses), 37):
        y, keep = responses[i, observed[i]], observed[i]
        loss = (
            weights[keep]
            * (guess * y * (1 - ideal[:, keep]) ** power + slip * (1 - y) * ideal[:, keep] ** power)
        ).sum(axis=1)
        assert np.allclose(result.distances.iloc[i].to_numpy(), loss)


def test_gnpc_ideal_responses_are_group_proportions():
    responses, q = _data("simulated")
    responses = responses.copy()
    responses[np.random.default_rng(4).random(responses.shape) < 0.1] = np.nan
    with pytest.warns(ConvergenceWarning):
        result = classify(responses, q_matrix=q, method=GNPC(max_iter=3), seed=1)
    problem = _Problem.build(
        Model.uniform(DINA(), q_matrix=q),
        np.nan_to_num(responses),
        (~np.isnan(responses)).astype(float),
    )
    rng = np.random.default_rng(0)
    classes = rng.integers(0, 16, size=len(responses))
    ideal = gnpc_ideal_responses(problem, classes)
    patterns = problem.patterns
    for j in (0, 8, 16, 22):
        for m in range(16):
            required = q[j] == 1
            mastered = patterns[m, required]
            if mastered.all() or not mastered.any():
                assert ideal[m, j] == float(mastered.all())
                continue
            same = (patterns[classes][:, required] == mastered).all(axis=1)
            values = responses[same, j]
            values = values[~np.isnan(values)]
            assert ideal[m, j] == pytest.approx(values.mean() if len(values) else 0.01)
    assert result.ideal_responses.shape == (16, len(q))


def test_gnpc_decreases_the_total_distance_to_a_fixed_point():
    responses, q = _data("fraction")
    result = classify(responses, q_matrix=q, method=GNPC())
    total = result.history["total_distance"].to_numpy()
    assert result.converged and result.history["changed"].iloc[-1] == 0
    assert (np.diff(total) <= 1e-9).all()
    # One more pair of steps leaves the classification unchanged.
    problem = _Problem.build(Model.uniform(DINA(), q_matrix=q), responses, np.ones_like(responses))
    classes = _codes(result)
    ideal = gnpc_ideal_responses(problem, classes)
    assert np.allclose(ideal, result.ideal_responses.to_numpy())
    again, _ = _assign(problem.distances(ideal, 2), np.random.default_rng(9), current=classes)
    assert np.array_equal(again, classes)


def test_ties_are_reproducible_with_the_seed():
    responses, q = _data("fraction")
    first = classify(responses, q_matrix=q, seed=5)
    assert first.classes.equals(classify(responses, q_matrix=q, seed=5).classes)
    assert (first.n_tied > 1).any()
    tied = first.n_tied.to_numpy() > 1
    other = classify(responses, q_matrix=q, seed=6)
    assert first.classes[~tied].equals(other.classes[~tied])
    assert not first.classes[tied].equals(other.classes[tied])


def test_dataframes_are_matched_by_name():
    responses, q = _data("simulated")
    items = [f"q{j + 1}" for j in range(q.shape[0])]
    frame = pd.DataFrame(responses, columns=items, index=[f"p{i}" for i in range(len(responses))])
    q_frame = pd.DataFrame(q, index=items, columns=["add", "sub", "mul", "div"])
    result = classify(frame[items[::-1]], q_matrix=q_frame, method=GNPC())
    plain = classify(responses, q_matrix=q, method=GNPC())
    assert result.classes.tolist() == plain.classes.tolist()
    assert list(result.patterns.columns) == ["add", "sub", "mul", "div"]
    assert list(result.patterns.index[:2]) == ["p0", "p1"]
    assert list(result.ideal_responses.columns) == items
    assert (result.patterns.to_numpy() == plain.patterns.to_numpy()).all()
    text = repr(result)
    assert "GNPC" in text and "persons: 400" in text


def test_recovers_dina_and_acdm_patterns():
    q = SIMULATED_Q
    dina = simulate(Model.uniform(DINA(), q_matrix=q), 1000, guessing=0.1, slip=0.1, seed=2)
    truth = dina.attributes.to_numpy()
    for method in (NPC(), GNPC()):
        estimate = classify(dina.responses, q_matrix=q, method=method).patterns.to_numpy()
        assert (estimate == truth).all(axis=1).mean() > 0.9
    acdm = simulate(Model.uniform(ACDM(), q_matrix=q), 1000, guessing=0.15, slip=0.15, seed=3)
    truth = acdm.attributes.to_numpy()
    rates = {}
    for label, method in (("npc", NPC()), ("gnpc", GNPC())):
        estimate = classify(acdm.responses, q_matrix=q, method=method).patterns.to_numpy()
        rates[label] = (estimate == truth).all(axis=1).mean()
    em = fit(Model.uniform(ACDM(), q_matrix=q), acdm.responses, method=EM(), se=None)
    rates["em"] = (em.score(acdm.responses, method="MAP").to_numpy() == truth).all(axis=1).mean()
    # The DINA ideal responses do not fit A-CDM items; the estimated ones do, nearly as well
    # as the maximum likelihood classification.
    assert rates["gnpc"] > rates["npc"] + 0.1
    assert rates["gnpc"] > rates["em"] - 0.05


def test_max_iter_warns():
    responses, q = _data("fraction")
    with pytest.warns(ConvergenceWarning):
        result = classify(responses, q_matrix=q, method=GNPC(max_iter=1))
    assert not result.converged and result.n_iter == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"gate": "xor"}, "gate"),
        ({"distance": "euclidean"}, "distance"),
        ({"guess_weight": 0.0}, "guess_weight"),
        ({"slip_weight": float("inf")}, "slip_weight"),
    ],
)
def test_npc_settings_are_validated(kwargs, message):
    with pytest.raises(SpecificationError, match=message):
        NPC(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"start": "hamming"}, "start"), ({"tol": 1.0}, "tol"), ({"max_iter": 0}, "max_iter")],
)
def test_gnpc_settings_are_validated(kwargs, message):
    with pytest.raises(SpecificationError, match=message):
        GNPC(**kwargs)


def test_inputs_are_validated():
    q = np.array([[1, 0], [0, 1], [1, 1]])
    with pytest.raises(SpecificationError, match="0, 1 or NaN"):
        classify(np.array([[1, 2, 0]]), q_matrix=q)
    with pytest.raises(SpecificationError, match="method"):
        classify(np.array([[1, 0, 0]]), q_matrix=q, method="npc")  # type: ignore[call-overload]
    with pytest.raises(SpecificationError, match="seed"):
        classify(np.array([[1, 0, 0]]), q_matrix=q, seed=1.5)  # type: ignore[call-overload]
    with pytest.raises(SpecificationError):
        classify(np.array([[1, 0, 0]]), q_matrix=np.array([[1, 0], [0, 0], [1, 1]]))
    with pytest.raises(SpecificationError, match="no persons"):
        classify(np.zeros((0, 3)), q_matrix=q)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        classify(np.array([[1, 0, np.nan]]), q_matrix=q, method=GNPC())
