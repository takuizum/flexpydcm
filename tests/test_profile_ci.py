"""Profile-likelihood intervals (``FitResult.profile_ci``).

No R package gives these intervals for diagnostic models. The end points are checked against the
profile likelihood of a NumPy likelihood maximised by SciPy, against a grid of constrained fits with
the public API, and against the intervals from the standard errors in a large sample.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    GDINA,
    VB,
    BetaPrior,
    Independent,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm.errors import ConvergenceWarning, SpecificationError

Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
CRITICAL = stats.chi2.ppf(0.95, 1)
TIGHT = {"tol": 1e-9, "max_iter": 10_000}
BOUND = 1e-4


def interval(table, name):
    row = table.set_index("parameter").loc[name]
    return float(row["lower"]), float(row["upper"])


@pytest.fixture(scope="module")
def data():
    responses = simulate(Model.uniform(DINA(), q_matrix=Q), 300, seed=3).responses.astype(float)
    responses.iloc[:20, 0] = np.nan
    return responses


@pytest.fixture(scope="module", params=[DINA(), GDINA()], ids=["DINA", "G-DINA"])
def fitted(request, data):
    return fit(Model.uniform(request.param, q_matrix=Q), data)


def numpy_loglik(result, X, delta, pi):
    """Marginal log-likelihood of identity-link items, class by class."""
    W = np.isfinite(X)
    likelihood = np.zeros(len(X))
    for c, proportion in enumerate(pi):
        P = np.array([result._design.M[j, c] @ delta[j] for j in range(X.shape[1])])
        terms = np.where(W, np.where(X == 1, P, 1 - P), 1.0)
        likelihood += proportion * terms.prod(axis=1)
    return np.log(likelihood).sum()


def scipy_profile(result, data, name, value):
    """Maximise the NumPy likelihood with one parameter fixed, by SLSQP."""
    X = data.to_numpy(float)
    entries = result._design.free_entries
    names = result.free_parameter_names()[: len(entries)]
    patterns = np.asarray(result._design.patterns)

    def split(theta):
        delta = np.zeros(result._delta.shape)
        delta[entries[:, 0], entries[:, 1]] = theta[:-4]
        return delta, theta[-4:]

    def probabilities(theta):
        return np.einsum("jcp,jp->jc", result._design.M, split(theta)[0]).ravel()

    def held(theta):
        if name in names:
            return theta[names.index(name)] - value
        return split(theta)[1][patterns[:, int(name[-1]) - 1] == 1].sum() - value

    theta = np.concatenate([result._delta[entries[:, 0], entries[:, 1]], result.class_probs])
    out = optimize.minimize(
        lambda theta: -numpy_loglik(result, X, *split(theta)) / len(X),
        theta,
        method="SLSQP",
        bounds=[(None, None)] * len(entries) + [(1e-9, 1)] * 4,
        constraints=[
            {"type": "eq", "fun": held},
            {"type": "eq", "fun": lambda theta: theta[-4:].sum() - 1},
            {"type": "ineq", "fun": lambda theta: probabilities(theta) - BOUND},
            {"type": "ineq", "fun": lambda theta: 1 - BOUND - probabilities(theta)},
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return -out.fun * len(X)


def test_end_points_against_a_numpy_likelihood_maximised_by_scipy(fitted, data):
    names = ["item1.intercept", "item3.A1:A2", "mastery.A1"]
    table = fitted.profile_ci(data, parameters=names)
    assert list(table["parameter"]) == names
    assert not table[["lower_at_bound", "upper_at_bound"]].to_numpy().any()
    for name in names:
        for value in interval(table, name):
            deviance = 2 * (fitted.loglik - scipy_profile(fitted, data, name, value))
            assert deviance == pytest.approx(CRITICAL, abs=2e-3)


def test_end_points_against_a_grid_of_constrained_fits(fitted, data):
    table = fitted.profile_ci(data, parameters=["item2.A2", "mastery.A2"], level=0.9)
    best = fit(fitted.spec, data, method=EM(**TIGHT), se=None)

    def item(value):
        spec = fitted.spec.fix(item="item2", A2=value)
        return fit(spec, data, method=EM(init=best, **TIGHT), se=None)

    def mastery(value):
        method = EM(init=best, fixed_mastery={"A2": value}, **TIGHT)
        return fit(fitted.spec, data, method=method, se=None)

    for name, restricted in (("item2.A2", item), ("mastery.A2", mastery)):
        lower, upper = interval(table, name)
        grid = np.linspace(lower - 0.05, upper + 0.05, 25)
        deviance = np.array([2 * (best.loglik - restricted(float(v)).loglik) for v in grid])
        inside = np.flatnonzero(deviance <= stats.chi2.ppf(0.9, 1))
        assert (np.diff(inside) == 1).all()  # one interval
        for end, a, b in (
            (lower, inside[0] - 1, inside[0]),
            (upper, inside[-1], inside[-1] + 1),
        ):
            assert grid[a] <= end <= grid[b]
            root = np.sqrt(deviance)
            share = (np.sqrt(stats.chi2.ppf(0.9, 1)) - root[a]) / (root[b] - root[a])
            crossing = grid[a] + share * (grid[b] - grid[a])
            assert end == pytest.approx(crossing, abs=1e-3)


def test_approaches_the_wald_interval_in_a_large_sample():
    spec = Model.uniform(ACDM(), q_matrix=Q[:5])
    data = simulate(spec, 20_000, seed=5).responses
    result = fit(spec, data)
    names = ["item1.intercept", "item1.A1", "item3.A2"]
    table = result.profile_ci(data, parameters=names)
    se = np.sqrt(np.diag(result.vcov))[[result.free_parameter_names().index(n) for n in names]]
    half = np.sqrt(CRITICAL) * se
    assert np.allclose((table["estimate"] - table["lower"]) / half, 1, atol=0.06)
    assert np.allclose((table["upper"] - table["estimate"]) / half, 1, atol=0.06)


def test_does_not_depend_on_the_link(data):
    tables = {
        link: fit(Model.uniform(GDINA(link=link), q_matrix=Q), data, se=None).profile_ci(
            data, parameters=["item3.intercept", "mastery.A1"]
        )
        for link in ("identity", "logit")
    }
    probability = np.array(interval(tables["identity"], "item3.intercept"))
    logit = np.array(interval(tables["logit"], "item3.intercept"))
    assert np.allclose(probability, 1 / (1 + np.exp(-logit)), atol=1e-4)
    identity, other = (interval(table, "mastery.A1") for table in tables.values())
    assert np.allclose(identity, other, atol=1e-4)


def test_estimates_at_or_near_the_boundary_stay_in_range():
    """Items that nobody guesses and a rare attribute."""
    rng = np.random.default_rng(0)
    alpha = np.column_stack([rng.random(150) < 0.5, rng.random(150) < 0.02])
    ideal = (alpha[:, None, :] >= Q[None]).all(axis=2)
    P = np.where(ideal, 0.8, 0.15)
    P[:, 0] = np.where(ideal[:, 0], 0.8, 0.0)
    data = pd.DataFrame(
        (rng.random(P.shape) < P).astype(int), columns=[f"item{j + 1}" for j in range(6)]
    )
    result = fit(Model.uniform(DINA(), q_matrix=Q), data, se=None)
    table = result.profile_ci(data)
    rows = table.set_index("parameter")
    assert rows.loc["item1.intercept", "estimate"] < 0.01
    assert rows.loc["item1.intercept", "lower_at_bound"]
    assert rows.loc["item1.intercept", "lower"] == pytest.approx(BOUND, abs=1e-8)
    assert 0.001 < rows.loc["item1.intercept", "upper"] < 0.3
    assert rows.loc["mastery.A2", "lower"] < 0.03
    probabilities = rows[rows.index.str.contains("intercept|mastery")]
    assert (probabilities["lower"] >= 0).all() and (probabilities["upper"] <= 1).all()
    assert (table["lower"] <= table["estimate"] + 1e-9).all()
    assert (table["estimate"] <= table["upper"] + 1e-9).all()
    assert (rows["upper"].abs() <= 1).all() and (rows["lower"].abs() <= 1).all()
    # The end points next to the boundary are roots of the independent profile too.
    upper = rows.loc["item1.intercept", "upper"]
    deviance = 2 * (result.loglik - scipy_profile(result, data, "item1.intercept", upper))
    assert deviance == pytest.approx(CRITICAL, abs=5e-3)
    # At a higher level no mastery proportion down to 0 is rejected. Nor is 1: there item3 and
    # item6 may depend on A1, so the model with the proportion 0 is a special case.
    row = result.profile_ci(data, parameters=["mastery.A2"], level=0.999).iloc[0]
    assert row["lower"] == 0 and row["lower_at_bound"]
    assert row["upper"] == 1 and row["upper_at_bound"]
    method = EM(fixed_mastery={"A2": 1e-3}, init=result, **TIGHT)
    near_zero = fit(result.spec, data, method=method, se=None)
    assert 2 * (result.loglik - near_zero.loglik) < stats.chi2.ppf(0.999, 1)


def test_equal_parameters_are_profiled_together(data):
    spec = Model.uniform(DINA(), q_matrix=Q).equal_across_items(
        items=["item1", "item2", "item4"], params=["intercept"]
    )
    result = fit(spec, data, se=None)
    table = result.profile_ci(data, parameters=["item1.intercept", "item4.intercept"])
    assert table.iloc[0, 1:].tolist() == table.iloc[1, 1:].tolist()
    best = fit(spec, data, method=EM(**TIGHT), se=None)
    for value in interval(table, "item1.intercept"):
        fixed = Model.uniform(DINA(), q_matrix=Q)
        for item in ("item1", "item2", "item4"):
            fixed = fixed.fix(item=item, intercept=value)
        restricted = fit(fixed, data, method=EM(**TIGHT), se=None)
        assert 2 * (best.loglik - restricted.loglik) == pytest.approx(CRITICAL, abs=1e-3)


def test_groups_and_items_freed_across_groups(data):
    """With every item freed the groups separate: the intervals are those of each group alone."""
    group = np.repeat(["a", "b"], 150)
    single = Model.uniform(DINA(), q_matrix=Q)
    spec = single.with_groups(a=Saturated(), b=Saturated())
    spec = spec.free_across_groups(items=spec.item_names)
    result = fit(spec, data, group=group, se=None)
    table = result.profile_ci(data, group=group, parameters=["b.item2.intercept"])
    alone = fit(single, data[150:], se=None).profile_ci(data[150:], parameters=["item2.intercept"])
    columns = ["estimate", "lower", "upper"]
    assert np.allclose(table[columns], alone[columns], atol=1e-4)


def test_default_parameters_and_other_latent_distributions(data):
    spec = Model.uniform(DINA(), q_matrix=Q).with_latent(Independent())
    result = fit(spec, data, se=None)
    table = result.profile_ci(data)
    assert list(table["parameter"]) == result.free_parameter_names()[:12]
    assert (table["lower"] < table["estimate"]).all()
    assert (table["estimate"] < table["upper"]).all()


def test_a_larger_likelihood_elsewhere_gives_nan(data, monkeypatch):
    from flexpydcm import _profile

    result = fit(Model.uniform(DINA(), q_matrix=Q), data, se=None)
    monkeypatch.setattr(_profile, "ABOVE_MAXIMUM_TOLERANCE", -1e6)
    with pytest.warns(ConvergenceWarning, match="local maximum"):
        table = result.profile_ci(data, parameters=["item1.intercept"])
    assert table[["lower", "upper"]].isna().all(axis=None)
    monkeypatch.undo()
    monkeypatch.setattr(_profile, "PROFILE_MAX_ITER", 1)
    quick = replace(result, _method=EM(max_iter=1))
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        table = quick.profile_ci(data, parameters=["item1.intercept"])
    assert table[["lower", "upper"]].isna().all(axis=None)


def test_errors(data):
    spec = Model.uniform(DINA(), q_matrix=Q)
    result = fit(spec, data, se=None)
    for parameters, message in (
        (["item9.intercept"], "Unknown parameter"),
        (["mastery.A9"], "Unknown parameter"),
        ([result.free_parameter_names()[-1]], "latent parameter"),
        (["latent.10"], "latent parameter"),  # as in parameter_table()
        ("item1.intercept", "not a str"),
    ):
        with pytest.raises(SpecificationError, match=message):
            result.profile_ci(data, parameters=parameters)
    with pytest.raises(SpecificationError, match="level"):
        result.profile_ci(data, level=95)
    with pytest.raises(SpecificationError, match="not those the model was fitted to"):
        result.profile_ci(data.iloc[::-1].iloc[1:])
    prior = fit(spec, data, method=EM(item_prior=BetaPrior(2, 2)), se=None)
    with pytest.raises(SpecificationError, match="item_prior"):
        prior.profile_ci(data)
    monotone = fit(Model.uniform(GDINA(monotone=True), q_matrix=Q), data, se=None)
    with pytest.raises(SpecificationError, match="monotone"):
        monotone.profile_ci(data, parameters=["item1.intercept"])
    assert not hasattr(fit(spec, data, method=VB()), "profile_ci")


def test_fits_from_a_parameter_table(data):
    """The names are the index of the table, whose fixed and equal parameters are kept."""
    table = Model.uniform(DINA(), q_matrix=Q).parameter_table()
    table.loc["item1.intercept", ["value", "free"]] = 0.2, False
    table.loc["item4.intercept", "free_id"] = table.loc["item2.intercept", "free_id"]
    spec = Model.uniform(DINA(), q_matrix=Q)
    result = fit(spec, data, table=table, method=EM(**TIGHT), se=None)
    intervals = result.profile_ci(data, parameters=["item1.A1", "item4.intercept"])
    for name, rows in (
        ("item1.A1", ["item1.A1"]),
        ("item4.intercept", ["item2.intercept", "item4.intercept"]),
    ):
        for value in interval(intervals, name):
            fixed = table.copy()
            for row in rows:
                fixed.loc[row, ["value", "free"]] = value, False
            restricted = fit(spec, data, table=fixed, method=EM(**TIGHT), se=None)
            deviance = 2 * (result.loglik - restricted.loglik)
            assert deviance == pytest.approx(CRITICAL, abs=1e-3)
    with pytest.raises(SpecificationError, match="Unknown parameter"):
        result.profile_ci(data, parameters=["item1.intercept"])  # fixed in the table
