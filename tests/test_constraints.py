"""Fixed and equal item parameters.

Fixed parameters are checked against R CDM 8.3.14 (a whole fixed item, ``delta.fixed``) and
GDINA 2.13.2 (interactions fixed at 0, user-defined design matrices). For equal parameters
across items CDM's ``delta.designmatrix`` does not reach the maximum likelihood, so those fits
are checked by the gradient of the marginal log-likelihood at the estimate and by duplicated
items. The reference file is written by ``benchmarks/compare_constraints.py
--write-reference``.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, GDINA, VB, Model, Saturated, fit, simulate
from flexpydcm._problem import build_problem, is_complete
from flexpydcm.datasets import load_ecpe
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_constraints import CASES, COMPARED, differences, our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "constraints.json").read_text())


@pytest.mark.parametrize("name", COMPARED)
def test_fixed_parameters_match_r(name):
    r = REFERENCE["cases"][name]
    result = our_fit(name)
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r)
    assert abs(diff["loglik"]) < 1e-6
    assert diff["item_class_probs"] < 1e-6
    assert diff["class_probs"] < 1e-6


def gradient_at_estimate(result):
    """Gradient of the marginal log-likelihood in the free parameters at the estimate."""
    data = load_ecpe().responses.to_numpy(dtype=float)
    problem = build_problem(result._design, data, np.ones_like(data))
    theta = jnp.asarray(result.free_parameters["estimate"].to_numpy())
    parameterization = result._parameterization
    return np.asarray(
        jax.grad(parameterization.log_likelihood)(
            theta, problem, result._method.probability_bound, complete=is_complete(problem)
        )
    )


@pytest.mark.parametrize("name", sorted(set(CASES) - set(COMPARED)))
def test_equal_parameters_reach_a_maximum(name):
    r = REFERENCE["cases"][name]
    result = our_fit(name)
    assert result.converged
    assert result.n_params == r["npar"]  # CDM counts the same free parameters
    assert result.loglik > r["loglik"]  # and stops below flexpydcm's maximum
    item_part = result.free_parameters["block"].to_numpy() == "item"
    assert np.abs(gradient_at_estimate(result)[item_part]).max() < 1e-3


def test_equal_guessing_table():
    result = our_fit("dina_equal_guessing")
    table = result.parameters
    intercepts = table[table["param"] == "intercept"]
    assert len(intercepts) == 28
    assert np.ptp(intercepts["estimate"]) == 0 and np.ptp(intercepts["se"]) == 0
    assert result.n_params == 63 - 27
    free = result.free_parameters
    assert (free["param"] == "intercept").sum() == 1


@pytest.fixture(scope="module")
def duplicated():
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 800, guessing=0.2, slip=0.15, seed=4).responses
    data["item7"] = data["item6"]  # an exact copy of item 6
    return spec, data


def test_duplicated_items_reproduce_the_free_fit(duplicated):
    spec, data = duplicated
    free = fit(spec, data, se=None)
    tied = fit(
        spec.equal_across_items(items=["item6", "item7"], params=["intercept", "A1:A2"]), data
    )
    assert tied.n_params == free.n_params - 2
    assert tied.loglik == pytest.approx(free.loglik, abs=1e-8)
    assert np.allclose(tied.item_class_probs, free.item_class_probs, atol=1e-6)


def test_fixing_at_the_estimates_reproduces_the_fit(duplicated):
    spec, data = duplicated
    data = data.drop(columns="item7")  # the copy puts item 6 on the probability bound
    spec = Model.uniform(DINA(), q_matrix=spec.q_matrix[:6])
    method = EM(tol=1e-10, max_iter=5000)
    free = fit(spec, data, method=method)
    rows = free.parameters[free.parameters["item"] == "item3"]
    fixed = fit(
        spec.fix(item="item3", **dict(zip(rows["param"], rows["estimate"], strict=True))),
        data,
        method=method,
    )
    assert fixed.n_params == free.n_params - 2
    assert fixed.loglik == pytest.approx(free.loglik, abs=1e-8)
    table = fixed.parameters.set_index(["item", "param"])
    assert table.loc["item3", "se"].isna().all()
    assert np.allclose(table.loc["item3", "estimate"], rows["estimate"])
    assert table.drop(index="item3", level="item")["se"].notna().all()


def test_errors(duplicated):
    spec, data = duplicated
    with pytest.raises(SpecificationError, match="no parameter 'A2'"):
        fit(spec.fix(item="item1", A2=0.1), data)
    with pytest.raises(SpecificationError, match="unknown item"):
        spec.fix(item="nope", intercept=0.1)
    with pytest.raises(SpecificationError, match="finite"):
        spec.fix(item="item1", intercept=np.nan)
    with pytest.raises(SpecificationError, match="at least two items"):
        spec.equal_across_items(items=["item1"], params=["intercept"])
    with pytest.raises(SpecificationError, match="not a str"):
        spec.equal_across_items(items=None, params="intercept")
    both = spec.fix(item="item1", intercept=0.1).equal_across_items(
        items=["item1", "item2"], params=["intercept"]
    )
    with pytest.raises(SpecificationError, match="both fixed and equal"):
        fit(both, data)
    with pytest.raises(SpecificationError, match="outside"):
        fit(spec.fix(item="item1", intercept=0.9, A1=0.5), data)
    with pytest.raises(SpecificationError, match="VB"):
        fit(spec.fix(item="item1", intercept=0.1), data, method=VB())
    grouped = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item1"])
    with pytest.raises(SpecificationError, match="freed across groups"):
        grouped.fix(item="item1", intercept=0.1)
    gdina = Model.uniform(GDINA(), q_matrix=spec.q_matrix).fix(item="item1", intercept=0.2)
    result = fit(gdina, data, se="opg")
    with pytest.raises(SpecificationError, match="fixed or equal"):
        result.item_model_tests()
    with pytest.raises(SpecificationError, match="fixed or equal"):
        result.validate_q_matrix(data)


def test_unconstrained_design_is_unchanged(duplicated):
    spec, data = duplicated
    result = fit(spec, data)
    assert result.n_params == len(result.parameters) + 3
    assert isinstance(result.free_parameters, pd.DataFrame)
    assert (result.free_parameters["block"] == "item").sum() == len(result.parameters)


def test_all_items_fixed(duplicated):
    """Fixed item calibration: only the class proportions are estimated (#31)."""
    spec, data = duplicated
    data = data.drop(columns="item7")
    spec = Model.uniform(DINA(), q_matrix=spec.q_matrix[:6])
    method = EM(tol=1e-10, max_iter=5000)
    free = fit(spec, data, method=method)
    fixed_spec = spec
    for item, rows in free.parameters.groupby("item", sort=False):
        fixed_spec = fixed_spec.fix(
            item=item, **dict(zip(rows["param"], rows["estimate"], strict=True))
        )
    for se in ("hessian", None):
        fixed = fit(fixed_spec, data, method=method, se=se)
        assert fixed.n_params == 3  # the saturated distribution of 2 attributes only
        assert fixed.parameters["se"].isna().all()
        assert np.allclose(fixed.parameters["estimate"], free.parameters["estimate"])
        assert fixed.loglik == pytest.approx(free.loglik, abs=1e-8)
        assert np.allclose(fixed.class_probs, free.class_probs, atol=1e-6)
        assert (fixed.free_parameters["block"] == "latent").all()
    # The latent standard errors are those of the free fit with the items known.
    assert np.isfinite(np.diag(fit(fixed_spec, data, method=method).vcov)).all()
