"""Longitudinal DCMs against R CDM ``gdina`` as R TDCM ``tdcm()`` calls it (two time points).

Split from ``tests/test_longitudinal.py`` so that these fits run on their own xdist worker. The
reference file is written by ``benchmarks/compare_longitudinal.py --write-reference``. CDM
reaches the maximum only without measurement invariance; see the benchmark for the other cases.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_longitudinal import (
    EXACT_CASES,
    INVARIANT_CASES,
    LOCAL_MAXIMUM_CASES,
    differences,
    max_gradient,
    our_fit,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "longitudinal.json").read_text())


@pytest.mark.parametrize("name", EXACT_CASES)
def test_matches_cdm(name):
    """CDM stops a little early (its convergence criteria), hence the tolerances."""
    r = REFERENCE["cases"][name]
    result = our_fit(name, REFERENCE["data"])
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, REFERENCE["data"])
    assert abs(diff["loglik"]) < 1e-5
    assert diff["item_probs"] < 1e-4
    assert diff["class_probs"] < 1e-5
    assert diff["mastery"] < 1e-4


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "tdcm01_noninvariant" else name
        for name in LOCAL_MAXIMUM_CASES
    ],
)
def test_cdm_local_maximum(name):
    """Same likelihood as CDM, whose estimates are an EM fixed point below our maximum."""
    r = REFERENCE["cases"][name]
    result = our_fit(name, REFERENCE["data"])
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, REFERENCE["data"])
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["r_fixed_point"] < 1e-8
    assert diff["loglik"] > 0.1


@pytest.mark.parametrize("name", INVARIANT_CASES)
def test_invariant_maximum(name):
    """With invariance our maximum is above CDM's fit and the gradient vanishes there."""
    r = REFERENCE["cases"][name]
    result = our_fit(name, REFERENCE["data"])
    assert result.converged
    assert result.n_params == r["npar"]
    assert result.loglik > r["loglik"]
    assert max_gradient(name, REFERENCE["data"]) < 1e-3
