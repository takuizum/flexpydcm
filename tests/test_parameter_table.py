"""Parameter table: ``Model.parameter_table()``, ``FitResult.parameter_table()``, ``fit(table=)``.

A table is another way to write ``Model.fix``, ``Model.equal_across_items``, ``EM(item_prior=)``
and ``EM(init=)``, which have their own checks (against R for the fixed parameters), so the fits
are compared with those.
"""

import io
import warnings

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    GDINA,
    LLM,
    RRUM,
    VB,
    BetaPrior,
    HigherOrder,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

Q = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]],
    index=[f"q{j + 1}" for j in range(7)],
    columns=["A1", "A2"],
)
TIGHT = {"tol": 1e-9, "max_iter": 20000}


@pytest.fixture(scope="module")
def data():
    return simulate(Model.uniform(DINA(), q_matrix=Q), 600, slip=0.15, seed=3).responses


@pytest.fixture(scope="module")
def spec():
    return Model.uniform(GDINA(), q_matrix=Q)


@pytest.fixture(scope="module")
def estimated(spec, data):
    return fit(spec, data, method=EM(**TIGHT), se=None)


def assert_same_fit(a, b, atol=1e-10):
    assert a.n_params == b.n_params
    assert a.loglik == pytest.approx(b.loglik, abs=1e-8)
    assert np.allclose(a.item_class_probs, b.item_class_probs, atol=atol)
    assert np.allclose(a.class_probs, b.class_probs, atol=atol)


def test_columns_and_names(spec, estimated):
    table = spec.parameter_table()
    assert list(table.columns) == [
        "item", "param", "value", "free", "lower", "upper", "prior", "free_id",
    ]  # fmt: skip
    items = table[table["item"] != "__latent__"]
    assert list(items.index) == estimated.free_parameter_names()[: len(items)]
    assert list(items["param"]) == list(estimated.parameters["param"])
    assert list(table.index[-4:]) == ["latent.00", "latent.01", "latent.10", "latent.11"]
    assert table["free"].all()
    assert table["free_id"].is_unique
    assert table.loc["latent.00", "value"] == 0.25


def test_bounds_are_the_extremes_of_valid_probabilities(spec):
    """Identity link: an interaction is p11 - p10 - p01 + p00, in [-2, 2]."""
    table = spec.parameter_table()
    assert table.loc["q3.intercept", ["lower", "upper"]].tolist() == [0, 1]
    assert table.loc["q3.A1", ["lower", "upper"]].tolist() == [-1, 1]
    assert table.loc["q3.A1:A2", ["lower", "upper"]].tolist() == [-2, 2]
    # Additive items have fewer parameters than probabilities (a linear program).
    additive = Model.uniform(ACDM(), q_matrix=Q).parameter_table()
    assert additive.loc["q3.intercept", ["lower", "upper"]].tolist() == [0, 1]
    assert additive.loc["q3.A2", ["lower", "upper"]].tolist() == [-1, 1]
    logit = Model.uniform(LLM(), q_matrix=Q).parameter_table()
    assert logit.loc["q3.A1", ["lower", "upper"]].tolist() == [-np.inf, np.inf]
    log = Model.uniform(RRUM(), q_matrix=Q).parameter_table()
    assert log.loc["q3.intercept", ["lower", "upper"]].tolist() == [-np.inf, 0]


def test_unedited_table_gives_the_default_fit(spec, data):
    method = EM(track=True)
    plain = fit(spec, data, method=method, se=None)
    tabled = fit(spec, data, table=spec.parameter_table(), method=method, se=None)
    assert tabled.n_iter == plain.n_iter
    assert_same_fit(tabled, plain)


def test_fixed_rows_are_model_fix(spec, data):
    fixed_spec = spec.fix(item="q3", **{"intercept": 0.5, "A1:A2": 0.0}).fix(item="q1", A1=0.7)
    table = spec.parameter_table()
    table.loc[["q3.intercept", "q3.A1:A2", "q1.A1"], "value"] = [0.5, 0.0, 0.7]
    table.loc[["q3.intercept", "q3.A1:A2", "q1.A1"], "free"] = False
    expected, result = fit(fixed_spec, data), fit(spec, data, table=table)
    assert result.n_iter == expected.n_iter
    assert_same_fit(result, expected)
    assert np.allclose(result.vcov, expected.vcov)
    assert set(result.spec.fixed) == set(fixed_spec.fixed)
    # The table of the constrained model says the same, and the table overrides the model.
    own = fixed_spec.parameter_table()
    assert own.index[~own["free"]].tolist() == ["q1.A1", "q3.intercept", "q3.A1:A2"]
    assert (own.loc[~own["free"], "free_id"] == -1).all()
    assert_same_fit(fit(fixed_spec, data, table=own), expected)
    own["free"] = True
    assert_same_fit(fit(fixed_spec, data, table=own, se=None), fit(spec, data, se=None), 1e-3)


def test_shared_free_id_is_equal_across_items(data):
    spec = Model.uniform(DINA(), q_matrix=Q)
    items = list(Q.index)
    equal = spec.equal_across_items(items=items, params=["intercept"])
    equal = equal.equal_across_items(items=["q3", "q6"], params=["A1:A2"])
    table = spec.parameter_table()
    table.loc[table["param"] == "intercept", "free_id"] = 0
    table.loc["q6.A1:A2", "free_id"] = table.loc["q3.A1:A2", "free_id"]
    expected, result = fit(equal, data, se=None), fit(spec, data, table=table, se=None)
    assert result.n_iter == expected.n_iter
    assert_same_fit(result, expected)
    own = equal.parameter_table()
    assert own.loc[own["param"] == "intercept", "free_id"].nunique() == 1
    assert_same_fit(fit(spec, data, table=own, se=None), expected)


def test_prior_column_is_the_item_prior(spec, data):
    prior = BetaPrior(3.0, 2.0)
    table = spec.parameter_table()
    table["prior"] = [prior if item == "q3" else None for item in table["item"]]
    method = EM(item_prior={"q3": prior})
    expected, result = fit(spec, data, method=method), fit(spec, data, table=table)
    assert_same_fit(result, expected)
    assert np.allclose(result.vcov, expected.vcov)
    assert result.parameter_table().loc["q3.A1", "prior"] == prior
    assert result.parameter_table().loc["q1.A1", "prior"] is None


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda s: s, id="saturated"),
        pytest.param(lambda s: s.with_latent(HigherOrder(slopes="equal")), id="higher-order"),
        pytest.param(lambda s: s.with_hierarchy([("A1", "A2")]), id="hierarchy"),
        pytest.param(lambda s: s.fix(item="q1", intercept=0.2), id="fixed"),
    ],
)
def test_converged_values_stop_at_once(spec, data, build):
    model = build(spec)
    first = fit(model, data, method=EM(**TIGHT), se=None)
    again = fit(model, data, table=first.parameter_table(), method=EM(tol=1e-7), se=None)
    assert again.n_iter <= 2
    assert_same_fit(again, first, atol=1e-6)


@pytest.mark.slow
def test_groups_steps_and_mixtures_round_trip(spec, data):
    """The rows of the groups, steps and components start the fit where it ended."""
    labels = np.repeat(["x", "y"], len(data) // 2)
    grouped = spec.with_groups(x=Saturated(), y=Saturated()).free_across_groups(items=["q2"])
    first = fit(grouped, data, group=labels, method=EM(**TIGHT), se=None)
    table = first.parameter_table()
    assert {"x.q2.A2", "y.q2.A2", "q1.A1", "x.latent.00", "y.latent.11"} <= set(table.index)
    again = fit(grouped, data, group=labels, table=table, method=EM(tol=1e-7), se=None)
    assert again.n_iter <= 2
    assert_same_fit(again, first, atol=1e-6)

    q_steps = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]],
        index=pd.MultiIndex.from_tuples(
            [("a", 1), ("a", 2), ("b", 1), ("c", 1), ("d", 1), ("e", 1)], names=["item", "step"]
        ),
        columns=["A1", "A2"],
    )
    sequential = Model.sequential(DINA(), q_matrix=q_steps)
    responses = simulate(sequential, 500, slip=0.1, seed=1).responses
    first = fit(sequential, responses, method=EM(**TIGHT), se=None)
    table = first.parameter_table()
    assert "a.step2.A2" in table.index
    again = fit(sequential, responses, table=table, method=EM(tol=1e-7), se=None)
    assert again.n_iter <= 2
    table.loc["a.step2.A2", "free"] = False
    with pytest.raises(SpecificationError, match="not available for sequential"):
        fit(sequential, responses, table=table)

    mixture = Model.uniform(DINA(), q_matrix=Q).with_mixture(2)
    table = mixture.parameter_table()
    assert table["value"].iloc[-8:].sum() == pytest.approx(1)
    a = fit(mixture, data, table=table, method=EM(max_iter=30, tol=1e-4), se=None)
    b = fit(mixture, data, method=EM(max_iter=30, tol=1e-4), se=None)
    assert a.n_iter == b.n_iter
    assert a.loglik == pytest.approx(b.loglik, abs=1e-8)


def test_item_bank_fixes_the_common_items(spec, estimated):
    """Values of another fit, copied by name: the new form keeps the bank's items."""
    bank = estimated.parameter_table()
    q_new = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1]],
        index=["q1", "q2", "q3", "n1", "n2"],
        columns=["A1", "A2"],
    )
    new = Model.uniform(GDINA(), q_matrix=q_new)
    responses = simulate(new, 500, slip=0.2, seed=8).responses
    table = new.parameter_table()
    common = table.index[table["item"].isin(bank["item"]) & (table["item"] != "__latent__")]
    table.loc[common, "value"] = bank.loc[common, "value"]
    table.loc[common, "free"] = False
    result = fit(new, responses, table=table)
    kept = result.parameter_table()
    assert np.allclose(kept.loc[common, "value"], bank.loc[common, "value"], atol=1e-12)
    assert result.n_params == 4 + 3
    # Every item fixed: only the attribute distribution is estimated.
    table = kept.copy()
    table.loc[table["item"] != "__latent__", "free"] = False
    table.loc[table["item"] != "__latent__", "prior"] = BetaPrior(2, 2)  # ignored: all fixed
    scored = fit(new, responses, table=table)
    assert scored.n_params == 3
    assert scored.vcov.shape == (3, 3)
    assert scored.loglik >= result.loglik - 1e-6


def test_csv_and_row_order(spec, data, estimated):
    """Rows are matched by their columns, also after a file and in another order."""
    table = estimated.parameter_table()
    text = table.sample(frac=1, random_state=0).to_csv(index=False)
    read = pd.read_csv(io.StringIO(text))
    again = fit(spec, data, table=read, method=EM(tol=1e-7), se=None)
    assert again.n_iter <= 2
    assert_same_fit(again, estimated, atol=1e-6)


def test_conflicts_name_the_rows(spec, data, estimated):
    def error(edit, match, **settings):
        table = spec.parameter_table()
        edited = edit(table)
        with pytest.raises(SpecificationError, match=match):
            fit(spec, data, table=table if edited is None else edited, **settings)

    def put(rows, column, value):
        def edit(table):
            table[column] = table[column].astype(object)
            for row in rows:
                table.at[row, column] = value

        return edit

    prior = BetaPrior(2, 2)
    error(lambda t: t.to_dict(), "must be the DataFrame")
    error(lambda t: t.drop(columns="free_id"), "lacks the columns free_id")
    error(lambda t: t.drop(index="q3.A1"), r"missing rows q3\.A1")
    error(put(["q3.A1"], "param", "A9"), r"unknown rows q3\.A9; missing rows q3\.A1")
    error(lambda t: pd.concat([t, t.iloc[:1]]), "repeated rows")
    error(put(["q1.A1"], "value", np.nan), r"values of q1\.A1 .* finite")
    error(put(["q1.A1"], "value", "x"), r"'value'.*numbers, got 'x' at q1\.A1")
    error(put(["q1.A1"], "free", "False"), r"'free'.*got 'False' at q1\.A1")
    error(put(["q1.A1"], "free_id", 1.5), r"'free_id'.*got 1\.5 at q1\.A1")
    error(put(["q1.A1"], "upper", 0.5), r"'upper'.*changed at q1\.A1")
    error(put(["q1.A1"], "value", 0.95), "q1 .* outside")
    error(put(["q1.A1", "q1.intercept"], "free_id", 0), "same parameter of different items")
    error(put(["q1.A1", "q2.A2"], "free_id", 1), "same parameter of different items")
    error(put(["q1.A1", "latent.00"], "free_id", 1), "latent distribution cannot be made equal")
    error(put(["latent.00"], "free", False), r"latent\.00 cannot be fixed.*fixed_mastery")
    error(put(["latent.00"], "value", 0.0), "must be positive; check latent.00")
    error(put(["latent.00"], "prior", prior), r"class_prior")
    error(put(["q1.A1"], "prior", "beta"), "must hold a BetaPrior")
    error(put(["q1.A1"], "prior", prior), "item 'q1' have different priors")

    def fix_outside(table):
        table.loc["q1.A1", ["value", "free"]] = [1.5, False]

    error(fix_outside, r"q1\.A1 .* outside \[lower, upper\]")
    # The same setting in the table and in the EM.
    both = put(["q1.intercept", "q1.A1"], "prior", prior)
    error(both, "not both", method=EM(item_prior=prior))
    error(lambda t: None, "not both", method=EM(init=estimated))
    error(lambda t: None, "needs EM", method=VB())


def test_a_fixed_row_with_the_id_of_free_rows_warns(data):
    spec = Model.uniform(DINA(), q_matrix=Q).equal_across_items(
        items=["q1", "q2", "q4"], params=["intercept"]
    )
    table = spec.parameter_table()
    table.loc["q1.intercept", "free"] = False
    with pytest.warns(FlexpydcmWarning, match=r"q1\.intercept .* q2\.intercept, q4\.intercept"):
        result = fit(spec, data, table=table, se=None)
    assert result.spec.equal_items == ((("q2", "q4"), ("intercept",)),)
    table.loc["q1.intercept", "free_id"] = -1
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexpydcmWarning)
        fit(spec, data, table=table, se=None)


def test_unsupported_models(spec):
    with pytest.raises(SpecificationError, match="longitudinal"):
        spec.longitudinal(times=2).parameter_table()
    with pytest.raises(SpecificationError, match="covariates"):
        spec.with_latent(HigherOrder(slopes="equal")).with_covariates(["x"]).parameter_table()


def test_refits_of_a_table_fit(spec, data):
    """The tests that fit reduced models start afresh, with the constraints of the table."""
    table = spec.parameter_table()
    table.loc["q1.A1", "value"] = 0.5
    result = fit(spec, data, table=table, se="opg")
    tests = result.item_model_tests(data, items=["q3"], test="lr")
    assert np.isfinite(tests["x2"]).all()
