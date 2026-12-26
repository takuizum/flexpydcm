"""TLI and CFI of ``m2()``, against R mirt 1.48 and flexpyirt.

R GDINA and CDM do not report them. The reference file is written by
``benchmarks/compare_relative_fit.py --write-reference``: the M2 of the independence model from
mirt and flexpyirt, and TLI and CFI from mirt's formulas at R GDINA's M2 of the diagnostic models.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import DINA, DINO, LLM, RRUM, Model, fit, simulate
from flexpydcm._data import prepare_responses
from flexpydcm._design import compile_design
from flexpydcm._m2 import _pairs, independence_m2, m2_statistic, margin_covariance, relative_fit
from flexpydcm._params import FreeParameterization
from flexpydcm._problem import build_problem
from flexpydcm.errors import FlexpydcmWarning

DIRECTORY = Path(__file__).parent / "reference"
M2_REFERENCE = json.loads((DIRECTORY / "m2.json").read_text())
REFERENCE = json.loads((DIRECTORY / "relative_fit.json").read_text())
ITEM_MODELS = {"dina": DINA(), "dino": DINO(), "llm": LLM(), "rrum": RRUM()}


def masked(key):
    responses = np.array(M2_REFERENCE[key], dtype=float)
    observed = np.isfinite(responses)
    return np.where(observed, responses, 0.0), observed.astype(float)


@pytest.mark.parametrize(("source", "rtol"), [("mirt", 1e-7), ("flexpyirt", 1e-12)])
def test_independence_m2_matches(source, rtol):
    m2, df = independence_m2(*masked("responses"))
    assert df == REFERENCE[source]["null_df"]
    assert np.isclose(m2, REFERENCE[source]["null_m2"], rtol=rtol)


@pytest.mark.parametrize("key", ["responses", "responses_missing"])
def test_independence_m2_is_the_general_quadratic_form(key):
    # Margins p_j and p_j p_k, their Jacobian with respect to p and the covariance of one class.
    responses, observed = masked(key)
    n_persons, n_items = responses.shape
    first, second = _pairs(n_items)
    joint = np.array(
        [
            responses[(observed[:, j] * observed[:, k]) == 1][:, [j, k]].prod(axis=1).mean()
            for j, k in zip(first, second, strict=True)
        ]
    )
    p = np.array([responses[observed[:, j] == 1, j].mean() for j in range(n_items)])
    jacobian = np.zeros((n_items + first.size, n_items))
    jacobian[:n_items] = np.eye(n_items)
    rows = n_items + np.arange(first.size)
    jacobian[rows, first] = p[second]
    jacobian[rows, second] = p[first]
    complement = np.linalg.svd(jacobian)[0][:, n_items:]
    residual = complement.T @ np.concatenate([np.zeros(n_items), joint - p[first] * p[second]])
    middle = complement.T @ margin_covariance(p[:, None], np.ones(1)) @ complement
    expected = n_persons * residual @ np.linalg.solve(middle, residual)
    m2, df = independence_m2(responses, observed)
    assert df == complement.shape[1]
    assert np.isclose(m2, expected, rtol=1e-10)


@pytest.mark.parametrize("name", ITEM_MODELS)
def test_tli_and_cfi_at_the_estimates_of_gdina(name):
    case = M2_REFERENCE[name]
    spec = Model.uniform(ITEM_MODELS[name], q_matrix=M2_REFERENCE["q_matrix"])
    design = compile_design(spec)
    responses = np.array(M2_REFERENCE["responses"], dtype=float)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.array(case["item_class_probs"]), np.array(case["class_probs"])
    )
    ours = m2_statistic(parameterization, theta, problem, level=0.9)
    r = REFERENCE["mirt"]["indices"][name]
    assert np.isclose(ours.tli, r["tli"], rtol=1e-7)
    assert np.isclose(ours.cfi, r["cfi"], rtol=1e-7)


def test_indices_of_flexpyirt():
    # The indices flexpyirt reports for its own 2PL fit of the same responses.
    theirs = REFERENCE["flexpyirt"]["two_pl"]
    baseline = independence_m2(*masked("responses"))
    tli, cfi = relative_fit(theirs["m2"], int(theirs["df"]), *baseline)
    assert np.isclose(tli, theirs["tli"], rtol=1e-10)
    assert np.isclose(cfi, theirs["cfi"], rtol=1e-10)


def test_relative_fit_limits():
    tli, cfi = relative_fit(80.0, 90, 1000.0, 100)
    assert tli > 1.0
    assert cfi == 1.0
    assert np.isnan(relative_fit(500.0, 90, 400.0, 100)).all()  # baseline fits better
    assert np.isnan(relative_fit(80.0, 90, 95.0, 100)).all()  # baseline fits as a true model


def test_a_wrong_model_has_lower_indices(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 3000, guessing=0.1, slip=0.1, seed=9).responses
    good = fit(spec, data, se=None).m2(data).iloc[0]
    bad = fit(Model.uniform(DINO(), q_matrix=q_matrix), data, se=None).m2(data).iloc[0]
    assert good["tli"] > 0.99
    assert good["cfi"] > 0.99
    assert bad["tli"] < 0.99
    assert bad["cfi"] < 0.99


def test_independent_items_warn(q_matrix):
    # Independent responses: M2 of the independence model is 59 with 91 degrees of freedom.
    data = (np.random.default_rng(5).random((800, len(q_matrix))) < 0.5).astype(float)
    assert np.less(*independence_m2(data, np.ones_like(data)))
    result = fit(Model.uniform(DINA(), q_matrix=q_matrix), data, se=None)
    with pytest.warns(FlexpydcmWarning, match="TLI and CFI are NaN"):
        table = result.m2(data)
    assert table[["tli", "cfi"]].isna().all(axis=None)
    assert np.isfinite(table["m2"].iloc[0])


def test_an_item_without_variance_has_no_baseline():
    responses = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m2, df = independence_m2(responses, np.ones_like(responses))
    assert np.isnan(m2)
    assert df == 3
