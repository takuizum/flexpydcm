"""Label switching and posterior predictive checks of Gibbs draws (flexpydcm.experimental).

No reference implementation: switched labels are made by permuting the classes of draws, and the
predictive distribution is compared with an independent simulation in NumPy.
"""

import jax
import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, GDINA, Model, fit, simulate
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import fit_gibbs
from flexpydcm.experimental._checks import find_label_switching
from tests.conftest import Q_MATRIX

pytestmark = [
    pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning"),
    pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning"),
]

LABELS = ["000", "001", "010", "011", "100", "101", "110", "111"]
FLIP_FIRST = np.array([4, 5, 6, 7, 0, 1, 2, 3])  # mastery of the first attribute reversed


@pytest.fixture(scope="module")
def good():
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    data = simulate(spec, 800, guessing=0.2, slip=0.2, seed=3).responses
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.05)
    return data, fit_gibbs(spec, data, key=jax.random.key(0), n_chains=3, n_warmup=200, n_draws=300)


# --- label switching ------------------------------------------------------------------------


def test_no_switching_in_a_well_separated_model(good):
    _, result = good
    found = result.label_switching()
    assert not found.within and not found.between
    assert (found.chains["n_switches"] == 0).all() and (found.chains["labels"] == "").all()
    assert (found.permutations == np.arange(8)).all()
    assert found.permutations.shape == (3, 300, 8)


def test_switch_along_a_chain_is_found(good):
    _, result = good
    success, class_probs = result._item_class_probs().copy(), result.draws["class_probs"].copy()
    success[1, 180:] = success[1, 180:][..., FLIP_FIRST]
    class_probs[1, 180:] = class_probs[1, 180:][..., FLIP_FIRST]
    found = find_label_switching(success, class_probs, 800, LABELS)
    assert found.within and not found.between
    assert found.chains["n_switches"].tolist() == [0, 1, 0]
    assert found.chains["share_switched"].tolist() == pytest.approx([0, 0.4, 0])
    assert (found.permutations[1, 180:] == FLIP_FIRST).all()
    assert (found.permutations[1, :180] == np.arange(8)).all()


def test_switch_between_chains_is_found(good):
    """A cyclic permutation: the direction of the reported mapping matters."""
    _, result = good
    success, class_probs = result._item_class_probs().copy(), result.draws["class_probs"].copy()
    cycle = np.array([1, 2, 0, 3, 4, 5, 6, 7])  # class 0 of the chain is class 1 elsewhere
    success[0], class_probs[0] = success[0][..., cycle], class_probs[0][..., cycle]
    found = find_label_switching(success, class_probs, 800, LABELS)
    assert found.between and not found.within
    assert found.chains["labels"].tolist() == ["000>001, 001>010, 010>000", "", ""]
    assert (found.permutations[0] == cycle).all()


def test_switching_of_an_unconstrained_model_disappears_with_the_constraint():
    """Few persons and noisy items: chains of the unconstrained model reverse attributes."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    data = simulate(spec, 200, guessing=0.3, slip=0.3, seed=3).responses
    settings = {"key": jax.random.key(0), "n_warmup": 200, "n_draws": 300}
    free = fit_gibbs(spec, data, **settings).label_switching()
    assert free.within and free.between
    ordered = Model.uniform(GDINA(monotone=True), q_matrix=Q_MATRIX)
    constrained = fit_gibbs(ordered, data, **settings).label_switching()
    assert not constrained.within and not constrained.between


def test_forbidden_classes_keep_their_labels():
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX).with_hierarchy([("A1", "A2")])
    data = simulate(spec, 300, seed=1).responses
    result = fit_gibbs(spec, data, key=jax.random.key(0), n_chains=2, n_warmup=50, n_draws=50)
    found = result.label_switching()
    assert (found.permutations == np.arange(8)).all()


# --- posterior predictive checks ------------------------------------------------------------


def test_true_model_is_not_flagged(good):
    data, result = good
    check = result.posterior_predictive_check(data, key=jax.random.key(1), n_replicates=300)
    assert check.n_replicates == 300
    assert check.items["ppp_proportion"].between(0.2, 0.8).all()
    assert (check.items[["ppp_max_z_correlation", "ppp_max_z_log_odds_ratio"]] > 0.02).all(
        axis=None
    )
    assert (check.overall > 0.1).all()
    assert check.pairs["ppp_log_odds_ratio"].between(0.001, 0.999).all()
    # The observed statistics are those of item_pair_fit(), the predicted ones near its
    # expectations at the ML estimates.
    pairs = fit(result.spec, data, se=None).item_pair_fit(data)
    pd.testing.assert_series_equal(check.pairs["log_odds_ratio"], pairs["log_odds_ratio"])
    np.testing.assert_allclose(check.items["proportion"], data.mean(), rtol=1e-12)
    np.testing.assert_allclose(
        check.pairs["predicted_correlation"], pairs["expected_correlation"], atol=0.02
    )


def test_p_values_match_an_independent_simulation(good):
    """The p-value of a log odds ratio, from replicates drawn with NumPy."""
    data, result = good
    check = result.posterior_predictive_check(data, key=jax.random.key(1), n_replicates=900)
    success = result._item_class_probs().reshape(900, 14, 8)
    class_probs = result.draws["class_probs"].reshape(900, 8)
    rng = np.random.default_rng(1)
    rows = [0, 40, 70, 90]
    names = list(data.columns)
    values = np.empty((900, len(rows)))
    for r in range(900):
        z = rng.choice(8, len(data), p=class_probs[r] / class_probs[r].sum())
        x = np.where(data.isna(), np.nan, rng.random(data.shape) < success[r][:, z].T)
        for i, row in enumerate(rows):
            a = x[:, names.index(check.pairs["item_1"][row])]
            b = x[:, names.index(check.pairs["item_2"][row])]
            n = [[((a == s) & (b == t)).sum() for t in (0, 1)] for s in (0, 1)]
            values[r, i] = np.log(n[0][0] * n[1][1] / (n[0][1] * n[1][0]))
    expected = (values > check.pairs["log_odds_ratio"][rows].to_numpy()).mean(axis=0)
    np.testing.assert_allclose(check.pairs["ppp_log_odds_ratio"][rows], expected, atol=0.09)
    np.testing.assert_allclose(
        check.pairs["predicted_log_odds_ratio"][rows], values.mean(axis=0), atol=0.04
    )


def test_wrong_q_matrix_is_flagged(good):
    """Item 7 needs attributes 1 and 2, but the model says attribute 3."""
    data, _ = good
    wrong = Q_MATRIX.copy()
    wrong[6] = [0, 0, 1]
    spec = Model.uniform(DINA(), q_matrix=wrong)
    result = fit_gibbs(spec, data, key=jax.random.key(0), n_chains=2, n_warmup=200, n_draws=300)
    check = result.posterior_predictive_check(data, key=jax.random.key(1), n_replicates=300)
    assert (check.overall < 0.01).all()
    assert check.items["ppp_max_z_log_odds_ratio"][6] < 0.01
    worst = check.pairs.nsmallest(5, "ppp_log_odds_ratio")
    assert ((worst["item_1"] == "item7") | (worst["item_2"] == "item7")).sum() >= 3
    assert check.items["ppp_proportion"].between(0.2, 0.8).all()  # it sees nothing


def test_same_key_and_invalid_input(good):
    data, result = good
    first, again, other = (
        result.posterior_predictive_check(data, key=jax.random.key(k), n_replicates=20)
        for k in (0, 0, 1)
    )
    pd.testing.assert_frame_equal(first.pairs, again.pairs)
    assert not first.pairs.equals(other.pairs)
    with pytest.raises(SpecificationError, match="at most the 900 draws"):
        result.posterior_predictive_check(data, key=jax.random.key(0), n_replicates=901)
    with pytest.raises(SpecificationError, match="800 persons"):
        result.posterior_predictive_check(data.iloc[:10], key=jax.random.key(0))
