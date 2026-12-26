"""``compare_fits()``, checked against R GDINA 2.13.2 ``anova()`` and R CDM 8.3.14
``IRT.compareModels()`` on the ECPE data.

The reference file is written by ``benchmarks/compare_model_comparison.py --write-reference``.
"""

import functools
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import (
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    VB,
    Model,
    compare_fits,
    fit,
    lr_test,
    simulate,
)
from flexpydcm.datasets import load_ecpe
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

REFERENCE = json.loads((Path(__file__).parent / "reference" / "compare_fits.json").read_text())
ITEM_MODELS = {"DINA": DINA(), "DINO": DINO(), "ACDM": ACDM(), "GDINA": GDINA()}
CRITERIA = ["aic", "bic", "caic", "sabic"]
TEST = ["x2", "df", "p"]


@pytest.fixture(scope="module")
def ecpe_fit():
    """Fit of one model to the ECPE data, made on first use."""
    ecpe = load_ecpe()

    @functools.cache
    def make(name):
        spec = Model.uniform(ITEM_MODELS[name], q_matrix=ecpe.q_matrix)
        return fit(spec, ecpe.responses, method=EM(tol=1e-6), se=None)

    return make


@pytest.fixture
def simulated(q_matrix):
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 600, seed=5).responses
    fits = {
        name: fit(Model.uniform(ITEM_MODELS[name], q_matrix=q_matrix), data, se=None)
        for name in ("DINA", "DINO", "GDINA")
    }
    return data, fits


@pytest.mark.parametrize("name", ITEM_MODELS)
def test_criteria_match_gdina_and_cdm(ecpe_fit, name):
    result = ecpe_fit(name)
    table = compare_fits(result, result, names=[name, "again"])
    assert list(table.columns) == ["n_params", "loglik", "deviance", *CRITERIA, *TEST]
    ours = table.loc[name]
    gdina = REFERENCE["gdina"]["criteria"][name]
    assert ours["n_params"] == gdina["n_params"]
    for column in ["loglik", "deviance", *CRITERIA]:
        assert np.isclose(ours[column], gdina[column], rtol=0, atol=0.01), column
    # The penalties do not depend on where EM stopped.
    for column in CRITERIA:
        penalty = gdina[column] - gdina["deviance"]
        assert np.isclose(ours[column] - ours["deviance"], penalty, rtol=1e-9), column
    cdm = next(r for r in REFERENCE["cdm"]["criteria"] if r["Model"] == name)
    assert ours["n_params"] == cdm["Npars"]
    columns = {"loglik": "loglike", "deviance": "Deviance", "aic": "AIC", "bic": "BIC",
               "caic": "CAIC"}  # fmt: skip
    for column, theirs in columns.items():
        # CDM stops 0.04 above the minimum of the ACDM deviance.
        assert np.isclose(ours[column], cdm[theirs], rtol=0, atol=0.05), column


def test_likelihood_ratio_tests_match_gdina(ecpe_fit):
    # anova() tests every model against the largest one and rounds to two decimals.
    for r in REFERENCE["gdina"]["anova_lr"]:
        if r["model"] == "GDINA":
            continue
        ours = compare_fits(ecpe_fit(r["model"]), ecpe_fit("GDINA")).loc["model2"]
        assert ours["df"] == r["df"]
        assert np.isclose(ours["x2"], r["chisq"], rtol=0, atol=0.02)
        assert np.isclose(ours["p"], r["pvalue"], rtol=0, atol=0.006)


def test_likelihood_ratio_tests_match_cdm(ecpe_fit):
    assert len(REFERENCE["cdm"]["lr"]) == 5  # all pairs but DINA and DINO
    for r in REFERENCE["cdm"]["lr"]:
        ours = compare_fits(ecpe_fit(r["Model1"]), ecpe_fit(r["Model2"])).loc["model2"]
        assert ours["df"] == r["df"]
        assert np.isclose(ours["x2"], r["Chi2"], rtol=0, atol=0.05)
        assert np.isclose(ours["p"], r["p"], rtol=0, atol=0.003)


def test_only_adjacent_pairs_with_more_parameters_are_tested(ecpe_fit):
    names = list(ITEM_MODELS)
    table = compare_fits(*map(ecpe_fit, names), names=names)
    # DINA and DINO have the same number of parameters.
    assert table.loc[["DINA", "DINO"], TEST].isna().all(axis=None)
    for restricted, full in itertools.pairwise(names[1:]):
        expected = lr_test(ecpe_fit(restricted), ecpe_fit(full)).loc["full", TEST]
        assert np.array_equal(table.loc[full, TEST], expected)


def test_a_smaller_model_after_a_larger_one_is_not_tested(simulated):
    _, fits = simulated
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = compare_fits(fits["GDINA"], fits["DINA"])
    assert list(table.index) == ["model1", "model2"]
    assert table[TEST].isna().all(axis=None)
    assert table["aic"].tolist() == [fits["GDINA"].aic, fits["DINA"].aic]
    assert table["bic"].tolist() == [fits["GDINA"].bic, fits["DINA"].bic]


def test_a_fixed_mastery_proportion_is_not_a_free_parameter(simulated):
    data, fits = simulated
    free = fits["DINA"]
    attribute = free.attributes["attribute"].iloc[0]
    fixed, other = (
        fit(free.spec, data, method=EM(fixed_mastery={attribute: p}, init=free), se=None)
        for p in (0.4, 0.45)
    )
    table = compare_fits(fixed, other, free, names=["0.4", "0.45", "free"])
    n_free = free.n_params
    assert table["n_params"].tolist() == [n_free - 1, n_free - 1, n_free]
    assert table.loc["0.45", TEST].isna().all()  # the same number of parameters: not nested
    assert table.loc["free", "df"] == 1
    assert table.loc["free", "x2"] == pytest.approx(2 * (free.loglik - other.loglik))
    assert table.loc["free", "x2"] > 0
    penalty = np.log(data.shape[0]) + 1
    assert table.loc["0.4", "caic"] == pytest.approx(fixed.deviance + penalty * (n_free - 1))


def test_a_lower_likelihood_of_the_larger_model_warns(q_matrix):
    # DINO with one G-DINA item has more parameters than DINA but does not contain it.
    data = simulate(
        Model.uniform(DINA(), q_matrix=q_matrix), 600, guessing=0.1, slip=0.1, seed=5
    ).responses
    dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), data, se=None)
    items = {name: DINO() for name in dina.spec.item_names}
    items[dina.spec.item_names[-1]] = GDINA()
    mixed = fit(Model.from_items(items, q_matrix=q_matrix), data, se=None)
    assert mixed.n_params > dina.n_params
    with pytest.warns(FlexpydcmWarning, match="log-likelihood decreases.*dina -> mixed"):
        compare_fits(dina, mixed, names=["dina", "mixed"])


def test_errors(simulated, q_matrix):
    data, fits = simulated
    dina, gdina = fits["DINA"], fits["GDINA"]
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    with pytest.raises(SpecificationError, match="at least two"):
        compare_fits(dina)
    with pytest.raises(SpecificationError, match="FitResult"):
        compare_fits(dina, fit(spec, data, method=VB()))
    with pytest.raises(SpecificationError, match="persons"):
        compare_fits(fit(spec, data[:300], se=None), gdina)
    # Checked for every pair, also when no test is made.
    with pytest.raises(SpecificationError, match="persons"):
        compare_fits(dina, fit(spec, data[:300], se=None))
    fewer = Model.uniform(DINA(), q_matrix=q_matrix[:-1])
    with pytest.raises(SpecificationError, match="same items"):
        compare_fits(fit(fewer, data.iloc[:, :-1], se=None), gdina)
    with pytest.raises(SpecificationError, match="labels"):
        compare_fits(dina, gdina, names=["DINA"])
    with pytest.raises(SpecificationError, match="distinct"):
        compare_fits(dina, gdina, names=["DINA", "DINA"])
    with pytest.raises(SpecificationError, match="single str"):
        compare_fits(dina, gdina, names="ab")
