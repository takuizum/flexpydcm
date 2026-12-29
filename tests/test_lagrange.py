"""``FitResult.lagrange()``: score tests of releasing constraints.

No R package has score tests of these constraints for diagnostic models. The score and the
information are checked against numerical derivatives of a likelihood computed without the
library's kernels, the statistic against its textbook formula in a model compiled for one test,
and the tests against likelihood ratio and Wald tests in ``tests/test_lagrange_lr.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import (
    DINA,
    DINO,
    EM,
    GDINA,
    LLM,
    BetaPrior,
    DirichletPrior,
    Model,
    fit,
    simulate,
)
from flexpydcm._problem import build_problem
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.lagrange import (
    _fixed_at_bound,
    release_constraints,
    released_directions,
    score_and_information,
    score_statistic,
)

from .conftest import Q_MATRIX

TIGHT = EM(tol=1e-8, max_iter=5000)
DINA_SPEC = Model.uniform(DINA(), q_matrix=Q_MATRIX)


@pytest.fixture(scope="module")
def small():
    """Restricted fit of a small two-item-type model, with missing data."""
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
    spec = (
        Model.uniform(LLM(), q_matrix=q)
        .fix(item="item1", intercept=-1.2)
        .equal_across_items(items=["item2", "item5"], params=["intercept"])
    )
    data = simulate(Model.uniform(LLM(), q_matrix=q), 400, seed=5).responses
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.05)
    return fit(spec, data, method=TIGHT, se=None), data


def plain_loglik(released, theta, data):
    """Log-likelihood of the released model with plain NumPy loops over the items."""
    design = released.design
    n_items = design.n_free_item_params
    log_odds = np.zeros(design.M.shape[1])
    log_odds[released.parameterization.others[0]] = theta[n_items:]
    joint = np.tile(log_odds - np.log(np.exp(log_odds).sum()), (len(data), 1))
    values = data.to_numpy(dtype=float)
    for j in range(values.shape[1]):
        columns = design.entry_column[j]
        delta = theta[columns[columns >= 0]]
        p = 1 / (1 + np.exp(-design.M[j][:, : len(delta)] @ delta))
        for i in range(len(values)):
            if values[i, j] == 1:
                joint[i] += np.log(p)
            elif values[i, j] == 0:
                joint[i] += np.log(1 - p)
    return np.log(np.exp(joint).sum(axis=1)).sum()


def saturated_llm(spec):
    """``spec`` without constraints and with every LLM item saturated on the logit scale."""
    return Model(
        tuple((name, GDINA(link="logit")) for name, _ in spec.items),
        spec.q_matrix,
        spec.attribute_names,
    )


def test_score_and_information_match_numerical_derivatives(small):
    result, data = small
    released = release_constraints(result, saturated_llm(result.spec))
    observed = data.notna().to_numpy().astype(float)
    problem = build_problem(released.design, data.fillna(0).to_numpy(), observed)
    theta = released.theta
    assert np.isclose(plain_loglik(released, theta, data), result.loglik, rtol=0, atol=1e-7)
    score, information = score_and_information(released.parameterization, problem, theta, "hessian")
    step = 1e-5
    units = step * np.eye(len(theta))
    numerical = [
        (plain_loglik(released, theta + e, data) - plain_loglik(released, theta - e, data))
        / (2 * step)
        for e in units
    ]
    assert np.abs(score).max() > 1  # the released constraints have a score
    assert np.allclose(score, numerical, atol=1e-4)
    # The score of the fitted parameters vanishes at their maximum.
    assert np.abs(released.basis.T @ score).max() < 1e-3
    gradient = jax.jit(
        jax.grad(lambda t: released.parameterization.log_likelihood(t, problem, 0.0))
    )
    curvature = [(gradient(theta + e) - gradient(theta - e)) / (2 * step) for e in units]
    assert np.allclose(information, -np.array(curvature), atol=1e-4)
    opg = score_and_information(released.parameterization, problem, theta, "opg")
    assert np.allclose(opg[0], score, atol=1e-8)
    persons = np.asarray(
        jax.jacfwd(lambda t: released.parameterization.person_log_likelihoods(t, problem, 0.0))(
            jnp.asarray(theta)
        )
    )
    assert np.allclose(opg[1], persons.T @ persons, rtol=1e-8)


@pytest.mark.parametrize("information", ["hessian", "opg"])
@pytest.mark.parametrize("released_item", ["item1", "item3"])
def test_statistic_is_the_textbook_formula(small, released_item, information):
    # s' I^-1 s and I^-1 s in the model with only this constraint released.
    result, data = small
    equal = result.spec.equal_items
    items, fixed = result.spec.items, result.spec.fixed
    if released_item == "item1":
        fixed, release, df = (), "fixed", 1
    else:
        items = tuple((n, GDINA(link="logit") if n == released_item else m) for n, m in items)
        release, df = "item_model", 1
    spec = Model(
        items, result.spec.q_matrix, result.spec.attribute_names, fixed=fixed, equal_items=equal
    )
    released = release_constraints(result, spec)
    observed = data.notna().to_numpy().astype(float)
    problem = build_problem(released.design, data.fillna(0).to_numpy(), observed)
    score, matrix = score_and_information(
        released.parameterization, problem, released.theta, information
    )
    change = np.linalg.solve(matrix, score)
    table = result.lagrange(data, release=release, items=[released_item], information=information)
    assert table.loc[0, "df"] == df == len(score) - result.n_params
    assert np.isclose(table.loc[0, "x2"], score @ change, rtol=1e-4)
    free = released.parameterization.frame(change)
    expected = free[free["item"] == released_item].set_index("param")["estimate"]
    for name, value in table.loc[0, "expected_change"].items():
        assert np.isclose(value, expected[name.removeprefix(f"{released_item}.")], atol=1e-4)


def test_wrong_item_models_are_found():
    models = {f"item{j + 1}": DINO() if j == 7 else DINA() for j in range(14)}
    data = simulate(Model.from_items(models, q_matrix=Q_MATRIX), 2000, seed=0).responses
    table = fit(DINA_SPEC, data, se=None).lagrange(data, release="item_model")
    assert list(table.loc[table["adj_p"] < 0.01, "released"]) == ["item8"]


def test_loose_convergence_matters_little():
    data = simulate(DINA_SPEC, 2000, seed=6).responses
    spec = DINA_SPEC.fix(item="item1", intercept=0.25)
    statistics = [
        fit(spec, data, method=EM(tol=tol), se=None).lagrange(data, release="fixed").loc[0, "x2"]
        for tol in (1e-9, 1e-3)
    ]
    assert np.isclose(*statistics, rtol=1e-2)


@pytest.mark.slow
def test_probabilities_at_the_bound():
    data = simulate(DINA_SPEC, 1500, seed=1).responses
    data["item1"] = 0  # its success probabilities go to the lower bound
    spec = DINA_SPEC.equal_across_items(items=["item2", "item5"], params=["intercept"])
    result = fit(spec, data, method=TIGHT, se=None)
    directions = _fixed_at_bound(result)
    assert directions.shape == (result.n_params, result.n_params - 2)
    assert np.allclose(directions[:2], 0)  # both parameters of item1 are held
    # The other items are tested as if item1 were not there: it says nothing about the classes.
    x2 = result.lagrange(data, release="equal").loc[0, "x2"]
    rest = [f"item{j}" for j in range(2, 15)]
    smaller = Model.from_items(dict.fromkeys(rest, DINA()), q_matrix=Q_MATRIX[1:])
    smaller = smaller.equal_across_items(items=["item2", "item5"], params=["intercept"])
    other = fit(smaller, data[rest], method=TIGHT, se=None)
    assert np.isclose(x2, other.lagrange(data[rest], release="equal").loc[0, "x2"], rtol=1e-3)
    # A test about an item at the bound is not valid.
    data["item7"] = 0
    result = fit(DINA_SPEC, data, method=TIGHT, se=None)
    with pytest.warns(FlexpydcmWarning, match="item7"):
        table = result.lagrange(data, release="item_model").set_index("released")
    assert table["x2"].isna().tolist() == [True] + [False] * 7
    assert np.isnan(table.loc["item7", "adj_p"]) and table.loc["item7", "df"] == 2


def test_statistic_of_an_unidentified_release_is_nan():
    basis = np.eye(3)[:, :2]
    directions = released_directions(basis, [1, 2])
    assert np.allclose(np.abs(directions), np.eye(3)[:, 2:])  # position 1 is already free
    singular = np.ones((3, 3)) + np.diag([1.0, 0, 0])  # rows 2 and 3 are equal
    x2, change = score_statistic(np.array([0.0, 0, 1]), singular, basis, directions)
    assert np.isnan(x2) and np.isnan(change).all()
    negative = np.diag([1.0, -1, 1])
    assert np.isnan(score_statistic(np.ones(3), negative, basis, directions)[0])


def test_errors(small):
    result, data = small
    for arguments, message in [
        ({"release": "nothing"}, "Unknown release"),
        ({"release": "group"}, "multiple-group"),
        ({"release": []}, "one or more"),
        ({"release": ["item3.A1"]}, "Not a fixed or equal"),
        ({"release": [["item1.intercept", "item1.intercept"]]}, "twice"),
        ({"release": ["item1.intercept"], "items": ["item1"]}, "leave it out"),
        ({"release": "fixed", "items": ["item2"]}, "no fixed parameters"),
        ({"release": "fixed", "items": "item1"}, "sequence"),
        ({"release": "fixed", "information": "sandwich"}, "information"),
    ]:
        with pytest.raises(SpecificationError, match=message):
            result.lagrange(data, **arguments)
    for other in (data[:300], 1 - data):
        with pytest.raises(SpecificationError, match="not those the model was fitted to"):
            result.lagrange(other, release="fixed")
    unconstrained = fit(DINA_SPEC, simulate(DINA_SPEC, 300, seed=0).responses, se=None)
    with pytest.raises(SpecificationError, match="no fixed parameters"):
        unconstrained.lagrange(simulate(DINA_SPEC, 300, seed=0).responses, release="fixed")
    monotone = Model.uniform(DINA(monotone=True), q_matrix=Q_MATRIX)
    data = simulate(DINA_SPEC, 300, seed=0).responses
    with pytest.raises(SpecificationError, match="monotone"):
        fit(monotone, data, se=None).lagrange(data, release="item_model")


ITEM_PRIOR = {"item2": BetaPrior(8, 25), "item7": BetaPrior(3, 6)}


def log_prior(result):
    """Log density of ``ITEM_PRIOR`` and Dirichlet(6), up to a constant, in NumPy."""
    total = 5 * np.log(result.class_probs).sum()
    for item, prior in ITEM_PRIOR.items():
        for p in np.unique(np.round(result.item_class_probs[int(item[4:]) - 1], 14)):
            total += (prior.a - 1) * np.log(p) + (prior.b - 1) * np.log(1 - p)
    return total


@pytest.mark.parametrize("information", ["opg", "hessian"])
def test_priors_use_the_log_posterior(information):
    method = EM(tol=1e-9, max_iter=5000, item_prior=ITEM_PRIOR, class_prior=DirichletPrior(6))
    data = simulate(DINA_SPEC, 1000, seed=11).responses
    restricted = fit(DINA_SPEC.fix(item="item1", intercept=0.24), data, method=method, se=None)
    released = release_constraints(restricted, DINA_SPEC)
    problem = build_problem(released.design, data.to_numpy(float), np.ones(data.shape))
    counts = np.zeros((14, 2))
    for item, prior in ITEM_PRIOR.items():
        counts[int(item[4:]) - 1] = prior.a - 1, prior.b - 1
    plain, _ = score_and_information(
        released.parameterization, problem, released.theta, information
    )
    score, matrix = score_and_information(
        released.parameterization,
        problem,
        released.theta,
        information,
        item_pseudo_counts=counts,
        class_pseudo_count=5.0,
    )
    # The gradient of the log posterior vanishes at the mode; that of the likelihood does not.
    assert np.abs(released.basis.T @ score).max() < 1e-3
    assert np.abs(released.basis.T @ plain).max() > 1
    x2 = restricted.lagrange(data, release="fixed", information=information).loc[0, "x2"]
    assert np.isclose(x2, score @ np.linalg.solve(matrix, score), rtol=1e-4)
    # Twice the gain in the log posterior of the released model, up to higher-order terms.
    full = fit(DINA_SPEC, data, method=method, se=None)
    gain = 2 * (full.loglik + log_prior(full) - restricted.loglik - log_prior(restricted))
    assert np.isclose(x2, gain, rtol=0.15)


def test_flat_priors_change_nothing():
    data = simulate(DINA_SPEC, 500, seed=12).responses
    spec = DINA_SPEC.fix(item="item1", intercept=0.24)
    flat = {"item_prior": {"item2": BetaPrior(1, 1)}, "class_prior": DirichletPrior(1)}
    tables = [
        fit(spec, data, method=EM(tol=1e-8, **prior), se=None).lagrange(data, release="fixed")
        for prior in ({}, flat)
    ]
    # Rounding can stop two SQUAREM fits at different iterations, so they agree only to about
    # ``tol``: up to 1e-7 in simulated samples. Beta(1.01, 1.01) already changes x2 by 1e-4 here.
    assert np.isclose(tables[0].loc[0, "x2"], tables[1].loc[0, "x2"], rtol=1e-6, atol=0)


def test_priors_and_fixed_mastery_that_cannot_be_tested():
    data = simulate(DINA_SPEC, 300, seed=0).responses
    result = fit(DINA_SPEC, data, method=EM(item_prior={"item7": BetaPrior(2, 2)}), se=None)
    with pytest.raises(SpecificationError, match=r"items with a prior \(item7\)"):
        result.lagrange(data, release="item_model")
    table = result.lagrange(data, release="item_model", items=["item8"])
    assert np.isfinite(table.loc[0, "x2"])
    spec = DINA_SPEC.fix(item="item1", intercept=0.2)
    result = fit(spec, data, method=EM(fixed_mastery={"A1": 0.4}), se=None)
    with pytest.raises(SpecificationError, match="fixed_mastery"):
        result.lagrange(data, release="fixed")
    with pytest.raises(SpecificationError, match="fixed_mastery"):
        result.wald({"item2.intercept": 1})
