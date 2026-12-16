"""Simulation of MC-DINA and longitudinal (hidden Markov) models."""

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, GDINA, Model, fit, simulate
from flexpydcm.errors import SpecificationError

Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])


def mc_q() -> pd.DataFrame:
    """Three items with 4, 3 and 2 options; the last option of each is the key."""
    rows = {
        ("item1", 1): [0, 0],
        ("item1", 2): [1, 0],
        ("item1", 3): [0, 1],
        ("item1", 4): [1, 1],
        ("item2", 5): [0, 0],
        ("item2", 7): [0, 0],
        ("item2", 9): [0, 1],
        ("item3", 0): [0, 0],
        ("item3", 1): [1, 0],
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["A1", "A2"]).set_axis(
        pd.MultiIndex.from_tuples(rows), axis=0
    )


def option_probs(sim, spec, item: int) -> np.ndarray:
    """Generating option probabilities of an item in every class, shape (n_options, L)."""
    steps = sim.item_class_probs[[j for j, (name, _) in enumerate(spec.items) if name == item]]
    reach = np.vstack([np.ones(steps.shape[1]), np.cumprod(steps, axis=0)])
    return reach * np.vstack([1 - steps, np.ones(steps.shape[1])])


def test_mc_dina_options_follow_the_coding():
    spec = Model.mc_dina(q_matrix=mc_q())
    sim = simulate(spec, 60000, slip=[0.1, 0.2, 0.3], seed=1)
    assert list(sim.responses.columns) == ["item1", "item2", "item3"]
    assert list(sim.parameters.columns) == ["item", "group", "option", "value"]
    classes = sim.attributes.to_numpy() @ np.array([2, 1])
    for name, codes in zip(spec.response_items, spec.options, strict=True):
        assert set(sim.responses[name]) <= set(codes)
        expected = option_probs(sim, spec, name)
        np.testing.assert_allclose(expected.sum(axis=0), 1.0)
        for c in range(4):
            chosen = sim.responses.loc[classes == c, name].to_numpy()
            observed = np.array([(chosen == code).mean() for code in codes])
            np.testing.assert_allclose(observed, expected[:, c], atol=0.015)
    # item1: masters of both attributes choose the key (4) with 1 - slip, the others evenly.
    both = option_probs(sim, spec, "item1")[:, 3]
    np.testing.assert_allclose(both, [0.1 / 3, 0.1 / 3, 0.1 / 3, 0.9])
    # item2: non-masters of A2 are coded to the two options with a zero q-vector.
    np.testing.assert_allclose(option_probs(sim, spec, "item2")[:, 0], [0.4, 0.4, 0.2])
    # The table of the generating values holds the same probabilities.
    table = sim.parameters
    key = table[(table["item"] == "item3") & (table["option"] == 1)]
    assert sorted(np.round(key["value"], 10)) == [0.3, 0.7]


def test_mc_dina_recovery_and_seed():
    spec = Model.mc_dina(q_matrix=mc_q())
    sim = simulate(spec, 20000, slip=0.15, seed=2)
    again = simulate(spec, 20000, slip=0.15, seed=2)
    pd.testing.assert_frame_equal(sim.responses, again.responses)
    result = fit(spec, sim.responses, method=EM(tol=1e-8), se=None)
    merged = result.parameters.merge(sim.parameters, on=["item", "group", "option"])
    assert len(merged) == len(sim.parameters)
    assert np.abs(merged["estimate"] - merged["value"]).max() < 0.05


def test_mc_dina_errors():
    spec = Model.mc_dina(q_matrix=mc_q())
    with pytest.raises(SpecificationError, match="0 < slip < 1"):
        simulate(spec, 10, slip=1.0)
    with pytest.raises(SpecificationError, match="one value per item"):
        simulate(spec, 10, slip=[0.1, 0.2])
    simulate(spec, 10, guessing=0.9, slip=0.5)  # guessing is not used


@pytest.mark.parametrize("invariant", [True, False])
def test_longitudinal_follows_the_chain(invariant):
    base = Model.uniform(DINA(), q_matrix=Q)
    spec = base.longitudinal(times=3, invariant=invariant)
    rng = np.random.default_rng(0)
    transition = rng.dirichlet(np.ones(4), size=(2, 4))
    initial = np.array([0.4, 0.3, 0.2, 0.1])
    n_rows = 8 if invariant else 24
    guessing = np.linspace(0.1, 0.3, n_rows)
    sim = simulate(
        spec,
        80000,
        guessing=guessing,
        slip=0.1,
        class_probs=initial,
        transition_probs=transition,
        seed=3,
    )
    assert list(sim.responses.columns) == list(spec.response_items)
    assert sim.attributes.columns.names == ["time", "attribute"]
    assert sim.attributes.shape == (80000, 6)
    np.testing.assert_allclose(sim.transition_probs, transition)
    assert sim.item_class_probs.shape == (n_rows, 4)
    classes = sim.attributes.to_numpy().reshape(-1, 3, 2) @ np.array([2, 1])
    np.testing.assert_allclose(np.bincount(classes[:, 0]) / 80000, initial, atol=0.01)
    for t in range(2):
        for c in range(4):
            moved = np.bincount(classes[classes[:, t] == c, t + 1], minlength=4)
            np.testing.assert_allclose(moved / moved.sum(), transition[t, c], atol=0.02)
    responses = sim.responses.to_numpy().reshape(-1, 3, 8)
    for t in range(3):
        rows = np.arange(8) + (0 if invariant else 8 * t)
        for c in range(4):
            observed = responses[classes[:, t] == c, t].mean(axis=0)
            np.testing.assert_allclose(observed, sim.item_class_probs[rows, c], atol=0.03)
    # Non-masters guess with the probability of their design row.
    np.testing.assert_allclose(sim.item_class_probs[:, 0], guessing)


def test_longitudinal_default_transition_and_recovery():
    spec = Model.uniform(GDINA(), q_matrix=Q).longitudinal(times=2)
    sim = simulate(spec, 6000, guessing=0.15, slip=0.1, seed=4)
    transition = sim.transition_probs[0]
    np.testing.assert_allclose(transition.sum(axis=1), 1.0)
    # Attributes change independently: acquired with 0.3, lost with 0.1.
    np.testing.assert_allclose(transition[0], [0.49, 0.21, 0.21, 0.09])
    np.testing.assert_allclose(transition[3], [0.01, 0.09, 0.09, 0.81])
    np.testing.assert_allclose(sim.class_probs, 0.25)
    result = fit(spec, sim.responses, method=EM(tol=1e-7), se=None)
    assert result.converged
    assert np.abs(result.item_class_probs - sim.item_class_probs).max() < 0.06
    assert np.abs(result.initial_probs - sim.class_probs).max() < 0.05
    assert np.abs(result.transition_probs - sim.transition_probs).max() < 0.08
    # One matrix is used for every pair of time points.
    three = simulate(spec.measurement_model().longitudinal(times=3), 10, seed=1)
    np.testing.assert_allclose(three.transition_probs[0], three.transition_probs[1])


def test_longitudinal_errors():
    base = Model.uniform(DINA(), q_matrix=Q)
    spec = base.longitudinal(times=3)
    with pytest.raises(SpecificationError, match="only for longitudinal"):
        simulate(base, 10, transition_probs=np.eye(4))
    with pytest.raises(SpecificationError, match="must have shape"):
        simulate(spec, 10, transition_probs=np.ones((3, 4, 4)))
    with pytest.raises(SpecificationError, match="must have shape"):
        simulate(spec, 10, transition_probs=np.zeros((4, 4)))
    assert simulate(base, 10, seed=1).transition_probs is None
