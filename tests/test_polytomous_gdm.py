"""Polytomous attributes: the GDM against R CDM ``gdm`` (``irtmodel = "2PL"``, ``skillspace =
"full"``; von Davier, 2008).

Split from ``tests/test_polytomous.py`` so that these fits run on their own xdist worker. CDM's
EM stops at lower local maxima of the GDM, so these cases check the likelihood at CDM's
estimates, the gradient at flexpydcm's, and CDM with the slopes fixed at flexpydcm's estimates.
The reference file is written by ``benchmarks/compare_polytomous.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import pytest

from flexpydcm import EM, fit

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous import (
    GDM_CASES,
    build_cases,
    case_data,
    differences,
    our_fit,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "polytomous.json").read_text())
CASES = build_cases(REFERENCE["data"])


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "gdm_3attr" else name
        for name in GDM_CASES
    ],
)
def test_gdm_against_cdm(name):
    """CDM stops at a lower maximum; with flexpydcm's slopes fixed it reaches flexpydcm's."""
    r = REFERENCE["results"][name]
    result = our_fit(name, CASES[name])
    assert result.n_params == r["npar"]
    diff = differences(name, r, CASES[name])
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["loglik"] > 0.1
    assert diff["gradient"] < 1e-3
    assert diff["anchor"] < 1e-4


def test_misspecified_gdm():
    """The same likelihood as CDM at its estimates, and EM started there does not go down.

    (A GDM item on one polytomous attribute once took the closed-form M-step of a two-group
    item, which is not the maximum for levels, and EM went down from CDM's estimates.)
    CDM with flexpydcm's slopes fixed reaches flexpydcm's maximum.
    """
    name = "gdm_misspecified"
    diff = differences(name, REFERENCE["results"][name], CASES[name])
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["stationary"] > -1e-6
    assert diff["anchor"] < 1e-4


def test_multi_start_passes_cdm():
    """From the default start EM stops 11 below CDM; 20 starts reach a maximum 6.4 above."""
    name = "gdm_misspecified"
    spec, responses = case_data(CASES[name])
    method = EM(tol=1e-8, max_iter=20000, probability_bound=1e-10, n_starts=20, seed=1)
    result = fit(spec, responses, method=method, se=None)
    assert result.converged
    assert result.loglik > REFERENCE["results"][name]["loglik"] + 6
    starts = result.starts
    assert len(starts) == 20
    assert starts["selected"].sum() == 1
    assert result.loglik == pytest.approx(starts["loglik"].max())
    assert starts["loglik"].notna().sum() == method.n_refine
