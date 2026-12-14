"""Classification accuracy of sequential models, checked against R GDINA 2.13.2 ``CA()``.

The reference file is written by ``benchmarks/compare_sequential_classification.py
--write-reference``. GDINA's consistency (``gamma``) is another estimator than flexpydcm's,
so only its formula applied to flexpydcm's posterior is compared.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_sequential_classification import (
    CASES,
    at_estimates,
    gdina_statistics,
    own_statistics,
)

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "sequential_classification.json").read_text()
)["cases"]


@pytest.mark.parametrize("name", list(CASES))
def test_matches_gdina_at_its_estimates(name):
    theirs = gdina_statistics(REFERENCE[name])
    ours = at_estimates(name, REFERENCE[name])
    for key in ("tau", "tau_k", "tau_l", "ccm", "gamma", "gamma_k"):
        assert np.allclose(ours[key], theirs[key], atol=1e-8, equal_nan=True), key
    # Two classifications agree less often than two draws from the posterior of a person
    # whose class is uncertain; the estimators differ.
    assert 0.05 < theirs["gamma"] - ours["consistency"] < 0.08


@pytest.mark.parametrize("name", ["gdina", "gdina_missing"])
def test_own_fit_matches_gdina(name):
    theirs = gdina_statistics(REFERENCE[name])
    ours = own_statistics(name)
    for key in ("tau", "tau_k", "tau_l", "ccm"):
        assert np.allclose(ours[key], theirs[key], atol=1e-6, equal_nan=True), key
