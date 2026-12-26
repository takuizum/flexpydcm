"""Score tests against likelihood ratio and Wald tests in large samples.

The three tests of a constraint are asymptotically equivalent under small violations, so
``FitResult.lagrange()`` is compared with tests that fit the released model. The formulas are
checked in ``tests/test_lagrange.py``.
"""

import numpy as np
import pandas as pd
import pytest

from flexpydcm import ACDM, DINA, EM, GDINA, LLM, HigherOrder, Model, Saturated, fit, simulate
from flexpydcm.datasets import load_ecpe
from flexpydcm.errors import FlexpydcmWarning

from .conftest import Q_MATRIX

TIGHT = EM(tol=1e-8, max_iter=5000)
DINA_SPEC = Model.uniform(DINA(), q_matrix=Q_MATRIX)


def lr_and_wald(restricted, spec, data, hypothesis, rhs=None, **kwargs):
    """Likelihood ratio and Wald statistics of a restriction, from the released model's fit."""
    full = fit(spec, data, method=TIGHT, **kwargs)
    lr = 2 * (full.loglik - restricted.loglik)
    return full, lr, full.wald(hypothesis, rhs=rhs).loc[0, "x2"]


def change_of(full, restricted, item):
    """Differences of an item's estimates by parameter name (0 where the restricted has none)."""
    after, before = (
        r.parameters[r.parameters["item"] == item].set_index("param")["estimate"]
        for r in (full, restricted)
    )
    return after - before.reindex(after.index).fillna(0)


@pytest.mark.slow
def test_fixed_parameters_agree_with_lr_and_wald():
    guessing = np.full(14, 0.2)
    guessing[2] = 0.22
    data = simulate(DINA_SPEC, 20000, guessing=guessing, seed=1).responses
    restricted_spec = DINA_SPEC.fix(item="item1", intercept=0.2).fix(item="item3", intercept=0.2)
    restricted = fit(restricted_spec, data, method=TIGHT, se=None)
    table = restricted.lagrange(data, release="fixed", p_adjust="none").set_index("released")
    assert list(table.index) == ["item1.intercept", "item3.intercept"]
    assert list(table.columns) == ["x2", "df", "p", "adj_p", "expected_change"]
    assert (table["df"] == 1).all() and table.loc["item3.intercept", "p"] < 0.05
    for item, other in (("item1", "item3"), ("item3", "item1")):
        name = f"{item}.intercept"
        full, lr, wald = lr_and_wald(
            restricted, DINA_SPEC.fix(item=other, intercept=0.2), data, {name: 1}, rhs=0.2
        )
        assert np.allclose(table.loc[name, "x2"], [lr, wald], rtol=0.03)
        change = table.loc[name, "expected_change"][name]
        assert np.isclose(change, change_of(full, restricted, item)["intercept"], rtol=0.05)
    # Both together: one test with two degrees of freedom.
    joint = restricted.lagrange(data, release=[list(table.index)]).iloc[0]
    _, lr, wald = lr_and_wald(
        restricted, DINA_SPEC, data, [{name: 1} for name in table.index], rhs=0.2
    )
    assert joint["df"] == 2
    assert np.allclose(joint["x2"], [lr, wald], rtol=0.03)


@pytest.mark.slow
def test_equal_parameters_agree_with_lr_and_wald():
    items = ["item1", "item2", "item3", "item7"]
    names = [f"{item}.intercept" for item in items]
    guessing = np.full(14, 0.2)
    guessing[2] = 0.22
    data = simulate(DINA_SPEC, 20000, guessing=guessing, seed=2).responses
    spec = DINA_SPEC.equal_across_items(items=items, params=["intercept"])
    restricted = fit(spec, data, method=TIGHT, se=None)
    joint = restricted.lagrange(data, release=[names]).iloc[0]
    hypothesis = [{names[0]: 1, name: -1} for name in names[1:]]
    full, lr, wald = lr_and_wald(restricted, DINA_SPEC, data, hypothesis)
    assert joint["df"] == 3  # four values instead of one
    assert np.allclose(joint["x2"], [lr, wald], rtol=0.03)
    for item, name in zip(items, names, strict=True):
        expected = change_of(full, restricted, item)["intercept"]
        assert np.isclose(joint["expected_change"][name], expected, atol=5e-4)
    # One item released from the constraint.
    table = restricted.lagrange(data, release="equal", items=["item3"]).iloc[0]
    spec = DINA_SPEC.equal_across_items(items=[items[k] for k in (0, 1, 3)], params=["intercept"])
    _, lr, wald = lr_and_wald(restricted, spec, data, {names[0]: 1, names[2]: -1})
    assert table["df"] == 1
    assert np.allclose(table["x2"], [lr, wald], rtol=0.03)


@pytest.mark.slow
def test_items_shared_across_groups_agree_with_lr_and_wald():
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    guessing = np.full(14, 0.2)
    guessing[6] = 0.22
    data = pd.concat(
        [
            simulate(DINA_SPEC, 10000, seed=3).responses,
            simulate(DINA_SPEC, 10000, guessing=guessing, seed=4).responses,
        ],
        ignore_index=True,
    )
    labels = np.repeat(["a", "b"], 10000)
    grouped = spec.with_groups(a=Saturated(), b=Saturated())
    restricted = fit(grouped, data, group=labels, method=TIGHT, se=None)
    table = restricted.lagrange(data, group=labels, release="group", items=["item1", "item7"])
    for test, item in (("lr", "item1"), ("lr", "item7"), ("wald", "item7")):
        dif = restricted.dif(data, group=labels, items=[item], test=test).iloc[0]
        row = table[table["released"] == item].iloc[0]
        assert row["df"] == dif["df"]
        assert np.isclose(row["x2"], dif["x2"], rtol=0.05)
    changes = table.loc[1, "expected_change"]
    assert set(changes) == {
        f"{g}.item7.{param}" for g in "ab" for param in ("intercept", "A1", "A2", "A1:A2")
    }


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model", "generating", "slip"), [(ACDM(), LLM(), 0.15), (DINA(), DINA(), 0.2)]
)
def test_item_models_agree_with_lr_and_wald(model, generating, slip):
    data = simulate(
        Model.uniform(generating, q_matrix=Q_MATRIX), 20000, slip=slip, seed=3
    ).responses
    restricted = fit(Model.uniform(model, q_matrix=Q_MATRIX), data, method=TIGHT, se=None)
    table = restricted.lagrange(data, release="item_model").set_index("released")
    assert list(table.index) == [f"item{j}" for j in range(7, 15)]
    for item in ("item7", "item14"):
        models = {
            f"item{j + 1}": GDINA(link=model.link) if f"item{j + 1}" == item else model
            for j in range(14)
        }
        extra = [
            {name: 1}
            for name in table.loc[item, "expected_change"]
            if name not in restricted.free_parameter_names()
        ]
        full, lr, wald = lr_and_wald(
            restricted, Model.from_items(models, q_matrix=Q_MATRIX), data, extra
        )
        assert table.loc[item, "df"] == full.n_params - restricted.n_params == len(extra)
        assert np.allclose(table.loc[item, "x2"], [lr, wald], rtol=0.06)
        changes = table.loc[item, "expected_change"]
        for param, value in change_of(full, restricted, item).items():
            assert np.isclose(changes[f"{item}.{param}"], value, atol=0.01)


@pytest.mark.slow
def test_steps_of_a_sequential_model_agree_with_lr():
    steps = [("i1", 1), ("i1", 2), *((f"i{j}", 1) for j in range(2, 9))]
    q = pd.DataFrame(
        [[1, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 1]],
        columns=["A1", "A2"],
        index=pd.MultiIndex.from_tuples(steps),
    )
    spec = Model.sequential(ACDM(), q_matrix=q)
    data = simulate(Model.sequential(LLM(), q_matrix=q), 20000, slip=0.15, seed=1).responses
    restricted = fit(spec, data, method=TIGHT, se=None)
    table = restricted.lagrange(data, release="item_model").set_index("released")
    assert list(table.index) == ["i1.step1", "i1.step2", "i8.step1"]
    items = tuple((n, GDINA() if j == 1 else m) for j, (n, m) in enumerate(spec.items))
    full = Model(items, spec.q_matrix, spec.attribute_names, steps=spec.steps)
    _, lr, wald = lr_and_wald(restricted, full, data, {"i1.step2.A1:A2": 1})
    assert table.loc["i1.step2", "df"] == 1
    assert np.allclose(table.loc["i1.step2", "x2"], [lr, wald], rtol=0.1, atol=0.05)


@pytest.mark.slow
def test_hierarchy_and_structural_model_agree_with_lr():
    spec = (
        Model.uniform(ACDM(), q_matrix=Q_MATRIX)
        .with_hierarchy([("A1", "A2")])
        .with_latent(HigherOrder(slopes="equal"))
        .fix(item="item5", intercept=0.2)
    )
    free = Model.uniform(ACDM(), q_matrix=Q_MATRIX).with_hierarchy([("A1", "A2")])
    data = simulate(free, 10000, seed=8).responses
    restricted = fit(spec, data, method=TIGHT, se=None)
    row = restricted.lagrange(data, release="fixed").iloc[0]
    released = Model(
        spec.items,
        spec.q_matrix,
        spec.attribute_names,
        latent=spec.latent,
        prerequisites=spec.prerequisites,
    )
    lr = 2 * (fit(released, data, method=TIGHT, se=None).loglik - restricted.loglik)
    assert np.isclose(row["x2"], lr, rtol=0.05, atol=0.02)


@pytest.mark.slow
def test_clearly_wrong_constraints_need_the_outer_product():
    # The DINA model does not fit these items of the ECPE data. The observed information at the
    # restricted estimates is too small (E7) or indefinite (E12); the default is close to the
    # likelihood ratio test.
    ecpe = load_ecpe()
    spec = Model.uniform(DINA(), q_matrix=ecpe.q_matrix)
    method = EM(tol=1e-6, max_iter=3000)
    restricted = fit(spec, ecpe.responses, method=method, se=None)
    arguments = {"release": "item_model", "items": ["E7", "E12"]}
    table = restricted.lagrange(ecpe.responses, **arguments).set_index("released")
    models = {name: GDINA() if name == "E7" else DINA() for name in spec.item_names}
    full = fit(
        Model.from_items(models, q_matrix=ecpe.q_matrix), ecpe.responses, method=method, se=None
    )
    lr = 2 * (full.loglik - restricted.loglik)
    assert np.isclose(table.loc["E7", "x2"], lr, rtol=0.05)
    assert np.isfinite(table.loc["E12", "x2"])
    with pytest.warns(FlexpydcmWarning, match=r"E12.*information='opg'"):
        observed = restricted.lagrange(ecpe.responses, information="hessian", **arguments)
    assert observed.loc[0, "x2"] > 3 * lr
