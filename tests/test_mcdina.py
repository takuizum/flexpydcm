"""MC-DINA model for multiple-choice responses (``Model.mc_dina``).

Fits are checked against R CDM 8.3-14 ``mcdina`` (saturated attribute distribution) on its
``data.cdm01`` and on simulated data, which the reference file includes; it is written by
``benchmarks/compare_mcdina.py --write-reference``. With items that have no uncoded option CDM
stops at a far lower maximum, so that case checks the groups and CDM's likelihood instead.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, VB, Model, fit, simulate
from flexpydcm.errors import SpecificationError
from flexpydcm.model import _option_groups

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_mcdina import EXACT_CASES, build_cases, differences, our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "mcdina.json").read_text())
CASES = build_cases(REFERENCE["data"])


@pytest.mark.parametrize("name", EXACT_CASES)
def test_matches_cdm(name):
    r = REFERENCE["results"][name]
    result = our_fit(name, CASES[name])
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, CASES[name])
    assert abs(diff["loglik"]) < 1e-6
    assert diff["same_groups"] == 1
    assert diff["n_groups"] == 0
    assert diff["option_probs"] < 1e-5
    assert diff["class_probs"] < 1e-5
    assert diff["mastery"] < 1e-5


def test_items_without_an_uncoded_option():
    """Same groups and likelihood as CDM, whose EM stops at a far lower maximum."""
    name = "simulated_no_uncoded"
    r = REFERENCE["results"][name]
    result = our_fit(name, CASES[name])
    assert result.converged
    assert result.n_params == r["npar"]
    assert "none" in set(result.parameters["group"])
    diff = differences(name, r, CASES[name])
    assert diff["same_groups"] == 1
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["loglik"] > 1000


def test_groups():
    # CDM's data.cdm01, items 2 and 3, over the key's attributes (A1, A2)
    groups = _option_groups(np.array([[0, 0], [1, 0], [1, 0], [1, 1]]), (1, 2, 3, 4))
    assert groups.labels == ("1", "2,3", "4")
    assert groups.assignment == (0, 0, 1, 2)  # patterns 00, 01, 10, 11
    groups = _option_groups(np.array([[0, 0], [0, 0], [1, 1], [1, 0]]), (1, 2, 3, 4))
    assert groups.labels == ("1,2", "3", "4")
    assert groups.assignment == (0, 0, 2, 1)
    # without an uncoded option, a pattern below every coded option is coded to none
    groups = _option_groups(np.array([[1, 0], [0, 1], [1, 1]]), (1, 2, 3))
    assert groups.labels == ("none", "1", "2", "3")
    assert groups.assignment == (0, 2, 1, 3)


Q_BINARY = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])


def binary_mc_q() -> pd.DataFrame:
    """Every item as options 0 (uncoded) and 1 (the key, coded with the item's q-vector)."""
    rows = [np.zeros(2, dtype=int), *Q_BINARY]
    keys = [(f"item{j + 1}", h) for j in range(len(Q_BINARY)) for h in (0, 1)]
    values = [rows[0] if h == 0 else Q_BINARY[j] for j in range(len(Q_BINARY)) for h in (0, 1)]
    return pd.DataFrame(
        values,
        index=pd.MultiIndex.from_tuples(keys, names=["item", "option"]),
        columns=["A1", "A2"],
    )


@pytest.fixture(scope="module")
def binary():
    spec = Model.uniform(DINA(), q_matrix=Q_BINARY)
    responses = simulate(spec, 500, seed=3).responses
    dina = fit(spec, responses, method=EM(tol=1e-10))
    mc = fit(Model.mc_dina(q_matrix=binary_mc_q()), responses, method=EM(tol=1e-10))
    return responses, dina, mc


def test_two_options_are_dina(binary):
    _, dina, mc = binary
    assert mc.loglik == pytest.approx(dina.loglik, abs=1e-8)
    assert mc.n_params == dina.n_params
    params = mc.parameters.set_index(["item", "group", "option"])
    guessing = dina.parameters[dina.parameters["param"] == "intercept"].set_index("item")
    for item in guessing.index:
        row = params.loc[(item, "0", 1)]
        assert row["estimate"] == pytest.approx(guessing.loc[item, "estimate"], abs=1e-7)
        assert row["se"] == pytest.approx(guessing.loc[item, "se"], rel=1e-5)
        # the two options of a group have the same standard error
        assert params.loc[(item, "0", 0), "se"] == pytest.approx(row["se"], rel=1e-10)


def test_tables(binary):
    _, _, mc = binary
    parameters = mc.parameters
    assert list(parameters.columns) == ["item", "group", "option", "estimate", "se"]
    assert np.allclose(parameters.groupby(["item", "group"])["estimate"].sum(), 1)
    probs = mc.category_probs
    assert probs.index.names == ["item", "category"]
    assert probs.loc["item1"].index.tolist() == [0, 1]
    assert np.allclose(probs.groupby(level="item").sum().to_numpy(), 1)


def test_option_codes(binary):
    """Options keep their response codes; responses outside them are rejected."""
    responses, _, mc = binary
    q = binary_mc_q().rename(index={0: 7, 1: 9}, level="option")
    recoded = fit(Model.mc_dina(q_matrix=q), responses.replace({0: 7, 1: 9}), method=EM(tol=1e-10))
    assert recoded.loglik == pytest.approx(mc.loglik, abs=1e-10)
    assert recoded.parameters["option"].isin([7, 9]).all()
    with pytest.raises(SpecificationError, match="not so for item1"):
        fit(Model.mc_dina(q_matrix=q), responses.replace({0: 7, 1: 8}))


def test_errors(binary):
    responses, _, mc = binary
    spec = mc.spec
    q = binary_mc_q()
    with pytest.raises(SpecificationError, match="indexed by"):
        Model.mc_dina(q_matrix=q.reset_index(drop=True))
    not_nested = q.copy()
    not_nested.loc[("item1", 0)] = [0, 1]  # item1's key requires A1 only
    with pytest.raises(SpecificationError, match="the key"):
        Model.mc_dina(q_matrix=not_nested)
    with pytest.raises(SpecificationError, match="at least two options"):
        Model.mc_dina(q_matrix=q.drop(("item1", 0)))
    with pytest.raises(SpecificationError, match="MC-DINA"):
        fit(spec, responses, method=VB())
    with pytest.raises(SpecificationError, match="MC-DINA"):
        simulate(spec, 10)
    with pytest.raises(SpecificationError, match="MC-DINA"):
        spec.fix(item="item1", **{"0": 0.2})
    for call in (mc.item_fit, mc.m2, mc.person_fit, mc.validate_q_matrix):
        with pytest.raises(SpecificationError, match="MC-DINA"):
            call(responses)
