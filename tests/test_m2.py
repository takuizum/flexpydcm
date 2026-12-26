"""M2, RMSEA2 and SRMSR, checked against R GDINA 2.13.2 ``modelfit()``.

The reference file is written by ``benchmarks/compare_m2.py --write-reference``.
"""

import itertools
import json
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, LLM, RRUM, VB, Model, _core, fit, simulate
from flexpydcm._data import prepare_responses
from flexpydcm._design import compile_design
from flexpydcm._m2 import _pairs, m2_statistic, margin_covariance
from flexpydcm._params import FreeParameterization
from flexpydcm._problem import build_problem
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

REFERENCE = json.loads((Path(__file__).parent / "reference" / "m2.json").read_text())
ITEM_MODELS = {
    "dina": DINA(),
    "dino": DINO(),
    "llm": LLM(),
    "rrum": RRUM(),
    "dina_missing": DINA(),
    "gdina": GDINA(),
    "acdm": ACDM(),
}


def reference_case(name):
    case = REFERENCE[name]
    responses = np.array(REFERENCE[case["data"]], dtype=float)
    spec = Model.uniform(ITEM_MODELS[name], q_matrix=REFERENCE["q_matrix"])
    return spec, responses, case


def at_reference_estimates(name):
    spec, responses, case = reference_case(name)
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.array(case["item_class_probs"]), np.array(case["class_probs"])
    )
    return m2_statistic(parameterization, theta, problem, level=0.9), case["statistics"]


@pytest.mark.parametrize("name", ["dina", "dino", "llm", "rrum", "dina_missing"])
def test_matches_gdina_at_its_estimates(name):
    ours, r = at_reference_estimates(name)
    assert ours.df == r["df"]
    for ours_value, key in [
        (ours.m2, "m2"),
        (ours.rmsea, "rmsea"),
        (ours.rmsea_lower, "rmsea_5"),
        (ours.rmsea_upper, "rmsea_95"),
        (ours.srmsr, "srmsr"),
    ]:
        assert np.isclose(ours_value, r[key], rtol=1e-6, atol=1e-10), key
    assert np.isclose(ours.p, r["p"], rtol=0, atol=1e-8)


@pytest.mark.parametrize(("name", "deficiency"), [("gdina", 1), ("acdm", 4)])
def test_rank_deficient_margins(name, deficiency):
    # The margins do not identify these models locally; the degrees of freedom count the rank
    # of the Jacobian, while GDINA counts the parameters. SRMSR does not depend on it.
    ours, r = at_reference_estimates(name)
    assert ours.df == r["df"] + deficiency
    assert np.isfinite(ours.m2)
    assert np.isclose(ours.srmsr, r["srmsr"], rtol=1e-6)


def test_end_to_end_matches_gdina():
    spec, responses, case = reference_case("dina")
    result = fit(spec, responses, method=EM(tol=1e-9), se=None)
    assert np.isclose(result.loglik, case["loglik"], rtol=1e-8)
    table = result.m2(responses)
    assert list(table.columns) == [
        "m2",
        "df",
        "p",
        "rmsea",
        "rmsea_5",
        "rmsea_95",
        "srmsr",
        "tli",
        "cfi",
    ]
    for key in case["statistics"]:
        assert np.isclose(table[key].iloc[0], case["statistics"][key], rtol=1e-4, atol=1e-6), key


def brute_force_margins(P, class_probs):
    """Probabilities of all response patterns, then the covariance of the margins."""
    n_items = P.shape[0]
    patterns = np.array(list(itertools.product([0, 1], repeat=n_items)), dtype=float)
    likelihood = np.prod(
        np.where(patterns[:, :, None] == 1, P[None], 1 - P[None]), axis=1
    )  # (patterns, L)
    probability = likelihood @ class_probs
    first, second = _pairs(n_items)
    indicators = np.hstack([patterns, patterns[:, first] * patterns[:, second]])
    mean = probability @ indicators
    covariance = (indicators * probability[:, None]).T @ indicators - np.outer(mean, mean)
    return mean, covariance


def test_margins_and_their_covariance_against_brute_force():
    rng = np.random.default_rng(0)
    P = rng.uniform(0.05, 0.95, size=(5, 4))
    class_probs = rng.dirichlet(np.ones(4))
    mean, covariance = brute_force_margins(P, class_probs)
    first, second = _core.model_margins(jnp.asarray(P), jnp.asarray(class_probs))
    pairs = _pairs(5)
    assert np.allclose(np.concatenate([first, np.asarray(second)[pairs]]), mean, atol=1e-14)
    assert np.allclose(margin_covariance(P, class_probs), covariance, atol=1e-14)


def test_m2_does_not_depend_on_the_link(q_matrix):
    data = simulate(Model.uniform(GDINA(), q_matrix=q_matrix[:12]), 1000, seed=4).responses
    data = data.iloc[:, :12]
    tables = [
        fit(
            Model.uniform(GDINA(link=link), q_matrix=q_matrix[:12]),
            data,
            method=EM(tol=1e-10),
            se=None,
        ).m2(data)
        for link in ("identity", "logit", "log")
    ]
    for table in tables[1:]:
        assert np.allclose(table.to_numpy(), tables[0].to_numpy(), rtol=1e-4)


def test_misspecified_model_is_rejected(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 3000, guessing=0.1, slip=0.1, seed=9).responses
    good = fit(spec, data, se=None).m2(data)
    bad = fit(Model.uniform(DINO(), q_matrix=q_matrix), data, se=None).m2(data)
    assert good["p"].iloc[0] > 0.01
    assert bad["p"].iloc[0] < 1e-6
    assert bad["rmsea"].iloc[0] > good["rmsea"].iloc[0]


def test_no_degrees_of_freedom_warns():
    q_matrix = np.array([[1, 0], [0, 1], [1, 1]])
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 500, seed=1).responses
    result = fit(spec, data, se=None)
    with pytest.warns(FlexpydcmWarning, match="degrees of freedom"):
        table = result.m2(data)
    assert table[["m2", "p", "rmsea", "tli", "cfi"]].isna().all(axis=None)
    assert table["df"].iloc[0] <= 0
    assert np.isfinite(table["srmsr"].iloc[0])


def test_ci_columns_and_errors(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 500, seed=2).responses
    result = fit(spec, data, se=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = result.m2(data, ci=0.95)
    assert {"rmsea_2.5", "rmsea_97.5"} <= set(table.columns)
    assert table["rmsea_2.5"].iloc[0] <= table["rmsea"].iloc[0] <= table["rmsea_97.5"].iloc[0]
    for ci in (0.0, 1.0, 1.5):
        with pytest.raises(SpecificationError, match="ci"):
            result.m2(data, ci=ci)
    assert not hasattr(fit(spec, data, method=VB()), "m2")
