"""``FitResult.wald()`` and ``FitResult.free_parameter_names()``.

Linear hypotheses are checked against ``item_model_tests(test="wald")``, which agrees with R
GDINA (``tests/test_item_model_tests.py``), and against the statistic of ``dif()``; nonlinear
ones against the delta method worked out by hand.
"""

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpydcm import (
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    HigherOrder,
    LogLinear,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm._dif import group_wald_test
from flexpydcm._wald import restriction_matrix
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

from .conftest import Q_MATRIX


@pytest.fixture(scope="module", params=["hessian", "opg", "sandwich"])
def gdina(request):
    data = simulate(Model.uniform(ACDM(), q_matrix=Q_MATRIX), 1500, seed=4).responses
    return fit(Model.uniform(GDINA(), q_matrix=Q_MATRIX), data, se=request.param)


def item_columns(result, item):
    return np.flatnonzero((result.free_parameters["item"] == item).to_numpy())


@pytest.mark.parametrize("model", [DINA(), DINO(), ACDM()])
def test_linear_hypothesis_matches_item_model_tests(gdina, model):
    table = gdina.item_model_tests(models=[model])
    for item in ("item7", "item14"):  # two and three attributes
        columns = item_columns(gdina, item)
        n_required = int(np.log2(len(columns)))
        # h(p) = M delta with the identity link, so R h(p) = 0 is linear in delta.
        design = gdina._design
        j = design.item_rows.index((item, None))
        _, classes = design.reduced_patterns(j)
        L = np.zeros((2**n_required, gdina.n_params))
        L[:, columns] = design.M[j][classes][:, : len(columns)]
        ours = gdina.wald(restriction_matrix(model.structure, n_required) @ L).iloc[0]
        expected = table[table["item"] == item].iloc[0]
        assert ours["df"] == expected["df"]
        assert np.isclose(ours["x2"], expected["x2"], rtol=1e-8)
        assert np.isclose(ours["p"], expected["p"], rtol=1e-7)


def test_nonlinear_hypothesis_matches_the_delta_method(gdina):
    names = gdina.free_parameter_names()
    estimate = gdina.free_parameters["estimate"].to_numpy()
    a, b, c = (names.index(name) for name in ("item1.A1", "item2.A2", "item1.intercept"))
    # g = (a / b, c^2 + a) = (1, 0.9)
    value = np.array([estimate[a] / estimate[b] - 1, estimate[c] ** 2 + estimate[a] - 0.9])
    G = np.zeros((2, len(names)))
    G[0, a], G[0, b] = 1 / estimate[b], -estimate[a] / estimate[b] ** 2
    G[1, c], G[1, a] = 2 * estimate[c], 1
    x2 = value @ np.linalg.inv(G @ gdina.vcov @ G.T) @ value
    table = gdina.wald(
        lambda p: jnp.array(
            [p["item1.A1"] / p["item2.A2"], p["item1.intercept"] ** 2 + p["item1.A1"]]
        ),
        rhs=[1, 0.9],
    )
    assert list(table.columns) == ["x2", "df", "p"]
    assert np.isclose(table.loc[0, "x2"], x2, rtol=1e-8)
    assert table.loc[0, "df"] == 2
    assert np.isclose(table.loc[0, "p"], stats.chi2.sf(x2, 2), rtol=1e-7)


def test_forms_of_a_linear_hypothesis_agree(gdina):
    names = gdina.free_parameter_names()
    row = np.zeros(len(names))
    row[[names.index("item1.intercept"), names.index("item2.intercept")]] = 1, -1
    mapping = {"item1.intercept": 1, "item2.intercept": -1}
    # One restriction: the squared z statistic of the difference.
    z2 = (row @ gdina.free_parameters["estimate"] - 0.05) ** 2 / (row @ gdina.vcov @ row)
    for hypothesis in (
        row,
        [row],
        mapping,
        [mapping],
        lambda p: p["item1.intercept"] - p["item2.intercept"],
    ):
        assert np.isclose(gdina.wald(hypothesis, rhs=0.05).loc[0, "x2"], z2, rtol=1e-8)


def test_matches_the_dif_statistic(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 1600, seed=1).responses
    labels = np.repeat(["a", "b"], 800)
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item7"])
    result = fit(grouped, data, group=labels)
    names = result.free_parameter_names()
    assert "item1.intercept" in names and "a.item7.A1:A2" in names and "item7.A1:A2" not in names
    params = [name.removeprefix("a.") for name in names if name.startswith("a.item7.")]
    assert len(params) == 4
    ours = result.wald([{f"a.{param}": 1, f"b.{param}": -1} for param in params]).iloc[0]
    x2, df, p = group_wald_test(result, "item7")
    assert np.isclose(ours["x2"], x2, rtol=1e-8) and ours["df"] == df
    assert np.isclose(ours["p"], p, rtol=1e-7)


def test_names_follow_the_free_parameters(gdina):
    names = gdina.free_parameter_names()
    free = gdina.free_parameters
    assert len(set(names)) == len(names) == gdina.n_params == len(gdina.vcov)
    expected = [
        f"{'latent' if row.block == 'latent' else row.item}.{row.param}"
        for row in free.itertuples()
    ]
    assert names == expected
    assert "item7.A1:A2" in names
    assert sum(name.startswith("latent.log(") for name in names) == 7


def test_names_of_groups_and_structural_models(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 600, seed=3).responses
    grouped = spec.with_groups(a=HigherOrder(slopes="equal"), b=HigherOrder(slopes="equal"))
    result = fit(grouped, data, group=np.repeat(["a", "b"], 300), se=None)
    names = result.free_parameter_names()
    per_group = ["intercept[A1]", "intercept[A2]", "intercept[A3]", "slope"]
    assert names[-8:] == [f"{g}.latent.{param}" for g in "ab" for param in per_group]
    assert len(set(names)) == result.n_params


def test_names_of_a_mixture_are_unique(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_mixture(2, names=["u", "v"])
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 400, seed=3).responses
    result = fit(
        spec.free_across_groups(items=["item1"]), data, method=EM(max_iter=30, tol=1.0), se=None
    )
    names = result.free_parameter_names()
    assert len(set(names)) == len(names) == result.n_params
    assert {"u.item1.A1", "v.item1.A1", "item2.A2"} <= set(names)
    assert all("[u]" in name or "[v]" in name for name in names if name.startswith("latent."))


def test_names_of_sequential_steps():
    steps = [("i1", 1), ("i1", 2), ("i2", 1), ("i3", 1), ("i4", 1), ("i5", 1), ("i6", 1)]
    q = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
        columns=["A1", "A2"],
        index=pd.MultiIndex.from_tuples(steps),
    )
    spec = Model.sequential(GDINA(), q_matrix=q)
    result = fit(spec, simulate(spec, 1500, seed=2).responses)
    names = result.free_parameter_names()
    assert names[:4] == ["i1.step1.intercept", "i1.step1.A1", "i1.step2.intercept", "i1.step2.A2"]
    assert len(set(names)) == result.n_params
    assert result.wald({"i1.step1.intercept": 1, "i1.step2.intercept": -1}).loc[0, "df"] == 1


def test_constrained_parameters(q_matrix):
    spec = (
        Model.uniform(DINA(), q_matrix=q_matrix)
        .fix(item="item1", intercept=0.2)
        .equal_across_items(items=["item2", "item3"], params=["intercept"])
    )
    result = fit(spec, simulate(spec, 1000, seed=3).responses)
    names = result.free_parameter_names()
    assert "item1.intercept" not in names  # fixed
    assert "item2.intercept" in names and "item3.intercept" not in names
    tables = [result.wald({f"{item}.intercept": 1}, rhs=0.2) for item in ("item2", "item3")]
    pd.testing.assert_frame_equal(*tables)
    with pytest.raises(SpecificationError, match="redundant"):
        result.wald({"item2.intercept": 1, "item3.intercept": -1})
    with pytest.raises(SpecificationError, match=r"item1\.intercept"):
        result.wald({"item1.intercept": 1})


def test_estimate_at_the_bound_gives_nan_with_a_warning(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 500, seed=1).responses
    data["item1"] = 0  # its success probabilities go to the lower bound
    with pytest.warns(FlexpydcmWarning):
        result = fit(spec, data)
    with pytest.warns(FlexpydcmWarning, match=r"boundary.*item1\.intercept"):
        table = result.wald({"item1.intercept": 1, "item2.intercept": -1})
    assert np.isnan(table.loc[0, "x2"]) and np.isnan(table.loc[0, "p"])
    assert table.loc[0, "df"] == 1
    # A hypothesis about other items is not affected.
    assert np.isfinite(result.wald({"item2.intercept": 1, "item3.intercept": -1}).loc[0, "x2"])


def test_empty_class_gives_nan_with_a_warning():
    q = np.array([[1, 0], [0, 1]] * 5 + [[1, 1]] * 4)
    spec = Model.uniform(DINA(), q_matrix=q)
    data = simulate(spec, 800, guessing=0.1, slip=0.1, class_probs=[0.5, 0, 0, 0.5], seed=0)
    result = fit(spec, data.responses, method=EM(max_iter=5000, tol=1e-8), se="opg")
    estimates = result.free_parameters["estimate"]
    names = np.array(result.free_parameter_names())
    empty = names[(estimates.abs() > 20).to_numpy()]
    if not len(empty):
        pytest.fail("the simulated data have no class estimated empty")
    with pytest.warns(FlexpydcmWarning, match="latent class with proportion 0"):
        assert np.isnan(result.wald({empty[0]: 1}).loc[0, "x2"])


def test_errors(gdina, q_matrix):
    n = gdina.n_params
    for hypothesis, rhs, message in [
        (np.zeros((1, n + 1)), None, "columns"),
        ([], None, "columns"),
        ("item1.A1", None, "hypothesis must be"),
        ({"nothing": 1}, None, "Unknown free parameter"),
        (lambda p: p["nothing"], None, "Unknown free parameter"),
        (lambda p: jnp.log(p["item1.A1"] - 5), None, "not finite"),
        (np.zeros((1, n)), None, "redundant"),
        (np.ones((2, n)), None, "redundant"),
        ({"item1.A1": 1}, [0, 1], "rhs"),
        ({"item1.A1": 1}, "a", "rhs"),
        ({"item1.A1": 1}, np.nan, "rhs"),
    ]:
        with pytest.raises(SpecificationError, match=message):
            gdina.wald(hypothesis, rhs=rhs)
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_latent(LogLinear(max_order=1))
    without_se = fit(spec, simulate(spec, 300, seed=0).responses, se=None)
    with pytest.raises(SpecificationError, match="se="):
        without_se.wald({"item1.A1": 1})


def test_ambiguous_names_need_a_matrix():
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 0]])
    spec = Model.uniform(
        DINA(),
        q_matrix=pd.DataFrame(
            q, columns=["A1", "A2"], index=["latent", "q2", "q3", "q4", "q5", "q6"]
        ),
    ).with_latent(LogLinear(max_order=1))  # latent.A1 is an item and a latent parameter
    result = fit(spec, simulate(spec, 1500, seed=0).responses)
    with pytest.raises(SpecificationError, match="ambiguous"):
        result.wald({"q2.intercept": 1})
    row = np.eye(result.n_params)[0]
    assert np.isfinite(result.wald(row, rhs=0.2).loc[0, "x2"])
