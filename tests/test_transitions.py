"""Restricted transitions of longitudinal DCMs (issue #99).

``benchmarks/compare_transitions.py`` fits the models without forgetting at two time points
with R CDM (TDCM's skill space without forgotten patterns), and the independent and
homogeneous transitions at three time points with a likelihood written out in R and maximised
by ``optim``; ``tests/reference/transitions.json`` holds the results.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, VB, Model, fit, simulate
from flexpydcm._design import attribute_patterns
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_transitions import (
    CDM_CASES,
    OPTIM_CASES,
    cdm_differences,
    cdm_model,
    fit_case,
    load_data,
    optim_differences,
    optim_model,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "transitions.json").read_text())
DATA = load_data(REFERENCE["data"])


@pytest.mark.parametrize("name", list(CDM_CASES))
def test_no_forgetting_matches_cdm(name):
    result = fit_case(cdm_model(CDM_CASES[name]), DATA["two"])
    for start, tolerance in (("from_flexpydcm", 1e-9), ("default", 1e-4)):
        r = REFERENCE["results"][name][start]
        diff = cdm_differences(result, r)
        assert diff["loglik"] < tolerance
        assert diff["class_probs"] < 100 * tolerance
        # EM stops early along flat directions of the item parameters (both programs).
        assert diff["items"] < 1e-4
        assert result.n_params == r["n_params"]
    assert (result.transition_probs[0][~_allowed(CDM_CASES[name])] == 0).all()


def _allowed(no_forgetting):
    patterns = attribute_patterns(2)
    forget = np.array([name not in no_forgetting for name in ("A1", "A2")])
    lost = (patterns[:, None] == 1) & (patterns[None] == 0)
    return ~(lost & ~forget).any(axis=2)


@pytest.mark.parametrize("name", list(OPTIM_CASES))
def test_matches_the_likelihood_maximised_in_r(name):
    spec = optim_model(OPTIM_CASES[name])
    result = fit_case(spec, DATA["three"])
    for start in ("from_flexpydcm", "default"):
        r = REFERENCE["results"][name][start]
        assert r["convergence"] == 0
        diff = optim_differences(spec, result, r)
        assert diff["loglik"] < 1e-6
        assert diff["n_params"] == 0
        assert max(diff["items"], diff["initial"], diff["transition"]) < 1e-6
        assert diff["se_items"] < 1e-6
        if "attribute_probs" in diff:
            assert diff["attribute_probs"] < 1e-6
            assert diff["se_attribute_probs"] < 1e-6
    assert np.allclose(result.transition_probs.sum(axis=2), 1)
    if spec.homogeneous:
        assert np.allclose(result.transition_probs[0], result.transition_probs[1])


def _three_times(n_attributes=2, n_persons=600):
    q = np.vstack([np.eye(n_attributes, dtype=int)] * 4)
    spec = Model.uniform(DINA(), q_matrix=q)
    data = simulate(spec.longitudinal(times=3), n_persons, guessing=0.15, slip=0.15, seed=4)
    return spec, data.responses


def test_one_attribute_independent_is_unrestricted():
    spec, data = _three_times(n_attributes=1)
    method = EM(tol=1e-10)
    free = fit(spec.longitudinal(times=3), data, method=method, se=None)
    independent = fit(
        spec.longitudinal(times=3, transitions="independent"), data, method=method, se=None
    )
    assert independent.loglik == pytest.approx(free.loglik, abs=1e-6)
    assert independent.n_params == free.n_params
    assert np.allclose(independent.transition_probs, free.transition_probs, atol=1e-5)


def test_two_time_points_homogeneous_is_unrestricted():
    spec, data = _three_times()
    data = data.iloc[:, : 2 * len(spec.items)]
    method = EM(tol=1e-10)
    free = fit(spec.longitudinal(times=2), data, method=method, se=None)
    same = fit(spec.longitudinal(times=2, homogeneous=True), data, method=method, se=None)
    assert same.loglik == pytest.approx(free.loglik, abs=1e-8)
    assert same.n_params == free.n_params


def test_attribute_transition_table():
    spec, data = _three_times()
    model = spec.longitudinal(times=3, transitions="independent", no_forgetting=["A2"])
    result = fit(model, data, method=EM(tol=1e-8))
    table = result.attribute_transition_params
    assert list(table.columns) == ["from_time", "to_time", "attribute", "param", "estimate", "se"]
    assert len(table) == 2 * 2 * 2
    forget_a2 = table[(table["param"] == "forget") & (table["attribute"] == "A2")]
    assert (forget_a2["estimate"] == 0).all() and forget_a2["se"].isna().all()
    rest = table.drop(forget_a2.index)
    assert np.isfinite(rest["se"]).all()
    # The marginal attribute transitions of independent transitions are the attribute's own.
    marginal = result.attribute_transitions
    learn = marginal[(marginal["from"] == 0) & (marginal["to"] == 1)]["probability"].to_numpy()
    own = table[table["param"] == "learn"]["estimate"].to_numpy()
    assert learn == pytest.approx(own, abs=1e-10)
    assert (
        fit(
            spec.longitudinal(times=2), data.iloc[:, : 2 * len(spec.items)], se=None
        ).attribute_transition_params
        is None
    )


def test_homogeneous_table_and_parameter_count():
    spec, data = _three_times()
    model = spec.longitudinal(times=3, transitions="independent", homogeneous=True)
    result = fit(model, data, method=EM(tol=1e-8))
    table = result.attribute_transition_params
    assert set(table["from_time"]) == {"*"}
    J = len(spec.items)
    assert result.n_params == 2 * J + 3 + 2 * 2


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"no_forgetting": ["B"]}, "unknown attributes"),
        ({"transitions": "markov"}, "Unknown transitions"),
        ({"homogeneous": "yes"}, "homogeneous must be"),
    ],
)
def test_invalid_options(options, match):
    spec = Model.uniform(DINA(), q_matrix=np.eye(2, dtype=int))
    with pytest.raises(SpecificationError, match=match):
        spec.longitudinal(times=3, **options)


def test_vb_and_measurement_model():
    spec, data = _three_times(n_persons=100)
    model = spec.longitudinal(times=3, no_forgetting=True)
    with pytest.raises(SpecificationError, match="VB does not support restricted"):
        fit(model, data, method=VB())
    inner = model.measurement_model()
    assert inner.no_forgetting == () and not inner.times
    assert isinstance(data, pd.DataFrame)
