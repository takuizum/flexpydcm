"""``propagate_bank_uncertainty()``: the sampling error of a bank in the forms linked to it.

There is no reference implementation. The derivative of the estimates with respect to the fixed
values is compared with new fits at moved values, and the covariance with that of one fit of both
forms. Coverage rates are simulated by ``benchmarks/simulate_bank_uncertainty.py``.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    BetaPrior,
    HigherOrder,
    Model,
    Saturated,
    fit,
    fix_common_items,
    propagate_bank_uncertainty,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

EXACT = EM(tol=1e-10, max_iter=20000)
COMMON = [f"c{j}" for j in range(1, 7)]
Q_ROWS = [[1, 0], [0, 1], [1, 1]] * 2
PROPORTIONS = {"a": [0.4, 0.2, 0.2, 0.2], "b": [0.15, 0.2, 0.25, 0.4], "c": [0.1, 0.1, 0.3, 0.5]}


def q_matrix(names):
    return pd.DataFrame(Q_ROWS * (len(names) // 6), index=names, columns=["A1", "A2"])


def new_items(form):
    return [f"{form}{j}" for j in range(1, 7)]


def spec_of(names, latent=None, model=None):
    spec = Model.uniform(model or GDINA(), q_matrix=q_matrix(names))
    return spec if latent is None else replace(spec, latent=latent)


def sample(names, form, n_persons, seed):
    return simulate(
        spec_of(names),
        n_persons,
        guessing=np.full(len(names), 0.2),
        class_probs=PROPORTIONS[form],
        seed=seed,
    ).responses


ITEMS_A = [*COMMON, *new_items("a")]
ITEMS_B = [*COMMON, *new_items("b")]
ITEMS_C = [*new_items("b"), *new_items("c")]


@pytest.fixture(scope="module")
def linked():
    """A bank of 500 persons, a form of 3000 persons linked to it, and the correction."""
    a, b = sample(ITEMS_A, "a", 500, 1), sample(ITEMS_B, "b", 3000, 2)
    bank = fit(spec_of(ITEMS_A), a, method=EXACT)
    result = fit(fix_common_items(spec_of(ITEMS_B), bank), b, method=EXACT)
    return a, b, bank, result, propagate_bank_uncertainty(result, bank, b)


def block(linked_result, rows, columns):
    items = linked_result.bank["item"]
    keep = [np.flatnonzero(items.isin(names)) for names in (rows, columns)]
    return linked_result.bank_vcov[np.ix_(*keep)]


def moved(table, item, param, step):
    table = table.copy()
    table.loc[(table["item"] == item) & (table["param"] == param), "value"] += step
    return table


def values(result, names):
    parameters = result.parameters
    return parameters.loc[parameters["item"].isin(names), "estimate"].to_numpy()


def derivative(estimates, step=1e-4):
    return (estimates(step) - estimates(-step)) / (2 * step)


def test_derivative_is_that_of_new_fits(linked):
    """Cov(new, common) V_bank^-1 is the change of the new estimates with a fixed value."""
    _, b, bank, result, corrected = linked
    new = new_items("b")
    D = np.linalg.solve(block(corrected, COMMON, COMMON), block(corrected, COMMON, new)).T
    names = corrected.bank.loc[corrected.bank["item"].isin(COMMON), ["item", "param"]]
    table = bank.parameter_table()
    for item, param in [("c1", "intercept"), ("c3", "A1:A2"), ("c5", "A2")]:
        k = np.flatnonzero((names["item"] == item) & (names["param"] == param)).item()

        def refit(step, item=item, param=param):
            spec = fix_common_items(spec_of(ITEMS_B), moved(table, item, param, step))
            return values(fit(spec, b, method=EXACT, se=None), new)

        assert np.allclose(D[:, k], derivative(refit), atol=1e-4)
    V = block(corrected, new, new) - D @ block(corrected, COMMON, COMMON) @ D.T
    n = len(V)
    assert np.allclose(V, result.vcov[:n, :n], atol=1e-10)


def test_tables(linked):
    _, _, bank, result, corrected = linked
    table = corrected.parameters
    assert np.allclose(table["estimate"], result.free_parameters["estimate"])
    assert (table["se"] >= table["se_fixed"] - 1e-12).all()
    assert table["se"].max() > 0
    assert np.allclose(table["se"], np.sqrt(np.diag(corrected.fit.vcov)))
    new = corrected.fit.parameters.query("item not in @COMMON")
    assert np.allclose(new["se"], table.query("block == 'item'")["se"])
    assert corrected.fit.loglik == result.loglik
    # The bank has the items of both forms, and the old ones keep their covariance.
    assert set(corrected.bank["item"]) == {*ITEMS_A, *ITEMS_B}
    before = bank.parameters.set_index(["item", "param"])["se"]
    after = corrected.bank.set_index(["item", "param"])["se"]
    assert np.allclose(after[before.index], before)
    assert np.linalg.eigvalsh(corrected.bank_vcov).min() > -1e-12
    assert "Linked fit" in repr(corrected)
    # Wald tests of the corrected fit use the corrected covariance.
    test = {"b1.A1": 1}
    ratio = result.wald(test)["x2"].item() / corrected.fit.wald(test)["x2"].item()
    k = result.free_parameter_names().index("b1.A1")
    assert ratio == pytest.approx(corrected.fit.vcov[k, k] / result.vcov[k, k])


def test_against_one_fit_of_both_forms(linked):
    r"""Weighting the common items by both samples gives the covariance of the joint estimate.

    With S the information of the new data about the common items after profiling out the other
    parameters, the joint fit replaces V_bank in V + D V_bank D' by (V_bank^-1 + S)^-1.
    """
    a, b, _, result, corrected = linked
    q = q_matrix([*COMMON, *new_items("a"), *new_items("b")])
    spec = Model.uniform(GDINA(), q_matrix=q).with_groups(a=Saturated(), b=Saturated())
    data, group = pd.concat([a, b], ignore_index=True), np.repeat(["a", "b"], [len(a), len(b)])
    together = fit(spec, data, group=group, method=EXACT)
    alone = fit(spec_of(ITEMS_B), b, method=EXACT)  # V_alone[common] = S^-1
    index = [k for k, n in enumerate(alone.free_parameter_names()) if n.split(".")[0] in COMMON]
    S = np.linalg.inv(alone.vcov[np.ix_(index, index)])
    new = new_items("b")
    V_bank = block(corrected, COMMON, COMMON)
    D = np.linalg.solve(V_bank, block(corrected, COMMON, new)).T
    n = len(D)
    V = result.vcov[:n, :n] + D @ np.linalg.inv(np.linalg.inv(V_bank) + S) @ D.T
    joint = [k for k, x in enumerate(together.free_parameter_names()) if x.split(".")[0] in new]
    se = np.sqrt(np.diag(together.vcov)[joint])
    assert np.allclose(np.sqrt(np.diag(V)) / se, 1, atol=0.05)
    # The joint fit also learns about the common items from the new form: it is more precise.
    corrected_se = np.sqrt(np.diag(block(corrected, new, new)))
    assert (corrected_se / se).max() > 1.15
    assert (corrected_se / se).min() > 0.95


def test_chain_of_three_forms(linked):
    """The error of the first bank reaches the third form through the second."""
    _, b, bank, _, second = linked
    c = sample(ITEMS_C, "c", 1000, 3)
    third = fit(fix_common_items(spec_of(ITEMS_C), second), c, method=EXACT)
    corrected = propagate_bank_uncertainty(third, second, c)
    assert set(corrected.bank["item"]) == {*ITEMS_A, *ITEMS_B, *ITEMS_C}
    new = new_items("c")
    # Persons of b and c do not depend on the bank: Cov(c, common) = (dc / dcommon) V_bank.
    D = np.linalg.solve(block(corrected, COMMON, COMMON), block(corrected, COMMON, new)).T
    names = corrected.bank.loc[corrected.bank["item"].isin(COMMON), ["item", "param"]]
    k = np.flatnonzero((names["item"] == "c1") & (names["param"] == "A1")).item()

    def refit(step):
        table = moved(bank.parameter_table(), "c1", "A1", step)
        middle = fit(fix_common_items(spec_of(ITEMS_B), table), b, method=EXACT, se=None)
        last = fit(fix_common_items(spec_of(ITEMS_C), middle), c, method=EXACT, se=None)
        return values(last, new)

    assert np.allclose(D[:, k], derivative(refit, 1e-3), atol=2e-4)
    with_table = fit(fix_common_items(spec_of(ITEMS_C), second.bank), c, method=EXACT, se=None)
    assert with_table.loglik == pytest.approx(third.loglik, abs=1e-8)


@pytest.mark.slow
def test_other_fits(linked):
    """Priors, a higher-order distribution, groups, other names and weights."""
    _, b, bank, _, _ = linked
    renamed = {name: name.upper() for name in COMMON}
    data = b.rename(columns=renamed)
    group = np.repeat(["x", "y"], [1400, 1600])
    prior = EM(tol=1e-10, max_iter=20000, item_prior={n: BetaPrior(2, 2) for n in new_items("b")})
    spec = spec_of(data.columns)
    pairs = {new: old for old, new in renamed.items()}
    new = new_items("b")
    for latent, method, options in [
        (HigherOrder(slopes="equal"), prior, {}),
        (Saturated(), EXACT, {"group": group}),
    ]:
        form = replace(spec, latent=latent)
        if options:
            form = form.with_groups(x=latent, y=latent)

        def refit(step, form=form, method=method, options=options, se=None):
            table = moved(bank.parameter_table(), "c3", "intercept", step)
            fixed = fix_common_items(form, table, items=pairs)
            return fit(fixed, data, method=method, se=se, **options)

        result = refit(0.0, se="hessian")
        corrected = propagate_bank_uncertainty(result, bank, data, items=pairs, **options)
        V_bank, cross = block(corrected, COMMON, COMMON), block(corrected, COMMON, new)
        D = np.linalg.solve(V_bank, cross).T
        names = corrected.bank.loc[corrected.bank["item"].isin(COMMON), ["item", "param"]]
        k = np.flatnonzero((names["item"] == "c3") & (names["param"] == "intercept")).item()
        expected = derivative(lambda step, f=refit: values(f(step), new))
        assert np.allclose(D[:, k], expected, atol=1e-4)
        assert (corrected.parameters["se"] >= corrected.parameters["se_fixed"] - 1e-12).all()


@pytest.mark.slow
def test_weights_are_repeated_rows(linked):
    _, b, bank, _, _ = linked
    weights = np.tile([1.0, 2.0], 1500)
    repeated = b.loc[np.repeat(np.arange(3000), weights.astype(int))]
    spec = fix_common_items(spec_of(ITEMS_B), bank)
    with pytest.warns(FlexpydcmWarning, match="sandwich"):
        weighted = fit(spec, b, weights=weights, method=EXACT)
    twice = fit(spec, repeated, method=EXACT)
    results = [
        propagate_bank_uncertainty(x, bank, d) for x, d in ((weighted, b), (twice, repeated))
    ]
    assert np.allclose(results[0].bank_vcov, results[1].bank_vcov, atol=1e-7)


def test_errors_and_warnings(linked):
    _, b, bank, result, corrected = linked
    spec = spec_of(ITEMS_B)
    with pytest.raises(SpecificationError, match="LinkedFitResult"):
        propagate_bank_uncertainty(result, bank.parameter_table(), b)
    with pytest.raises(SpecificationError, match="FitResult of the new form"):
        propagate_bank_uncertainty(corrected, bank, b)
    with pytest.raises(SpecificationError, match="needs the covariance"):
        propagate_bank_uncertainty(fit(fix_common_items(spec, bank), b, se=None), bank, b)
    with pytest.raises(SpecificationError, match="data"):
        propagate_bank_uncertainty(result, bank, b.iloc[::-1] * 0 + 1)
    with pytest.raises(SpecificationError, match="data"):
        propagate_bank_uncertainty(result, bank, b.iloc[:100])
    with pytest.raises(SpecificationError, match="no common items"):
        propagate_bank_uncertainty(fit(spec, b), bank, b)
    with pytest.raises(SpecificationError, match="not fixed at the value"):
        propagate_bank_uncertainty(fit(spec, b), bank, b, items=COMMON)
    other = fit(fix_common_items(spec, moved(bank.parameter_table(), "c1", "A1", 0.01)), b)
    with pytest.raises(SpecificationError, match="not fixed at the value"):
        propagate_bank_uncertainty(other, bank, b)
    mixture = fit(spec_of(ITEMS_B, model=DINA()).with_mixture(2), b, method=EM(max_iter=3))
    with pytest.raises(SpecificationError, match="mixture"):
        propagate_bank_uncertainty(result, mixture, b)
    with pytest.warns(FlexpydcmWarning, match="fixed in the bank"):
        propagate_bank_uncertainty(result, result, b)
