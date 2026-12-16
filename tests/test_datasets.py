"""Bundled data sets, and fits to them checked against R GDINA and CDM.

The reference file is written by ``benchmarks/compare_datasets.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from flexpydcm.datasets import load_ecpe, load_fraction_subtraction

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_datasets import (
    CASES,
    ON_BOUND,
    UNBOUNDED,
    WLS_LINKS,
    case_name,
    differences,
    our_fit,
    wls_loglik,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "datasets.json").read_text())


@pytest.mark.parametrize(
    ("loader", "shape", "n_attributes"),
    [(load_ecpe, (2922, 28), 3), (load_fraction_subtraction, (536, 20), 8)],
)
def test_datasets(loader, shape, n_attributes):
    dataset = loader()
    assert dataset.responses.shape == shape
    assert dataset.q_matrix.shape == (shape[1], n_attributes)
    assert list(dataset.q_matrix.index) == list(dataset.responses.columns)
    assert set(np.unique(dataset.responses)) == {0, 1}
    assert set(np.unique(dataset.q_matrix)) == {0, 1}
    assert (dataset.q_matrix.sum(axis=1) > 0).all()


@pytest.mark.parametrize(("data", "model"), CASES)
def test_fit_matches_r(data, model):
    r = REFERENCE["cases"][case_name(data, model)]
    result = our_fit(data, model)
    assert result.converged
    assert result.n_params == r["gdina_npar"]
    diff = differences(data, model, r)
    assert diff["loglik_gdina"] < 1e-5
    # CDM agrees as closely for DINA and DINO on ECPE. It is higher where an estimate sits on
    # the probability bound, which CDM does not have, and lower for the additive models, which
    # it does not fit by maximum likelihood (the two tests below).
    if (data, model) in ON_BOUND:
        assert -0.05 < diff["loglik_cdm"] < 0
    elif model in ("ACDM", "LLM", "RRUM"):
        assert 0 < diff["loglik_cdm"] < 0.05
    else:
        assert abs(diff["loglik_cdm"]) < 1e-5
    assert diff["item_class_probs"] < 1e-4
    assert diff["class_probs"] < 1e-4
    assert diff["mastery"] < 1e-4


@pytest.mark.parametrize(("data", "model"), ON_BOUND)
def test_cdm_loglik_without_probability_bound(data, model):
    # CDM's higher log-likelihood is the one flexpydcm reaches once the bound is negligible.
    r = REFERENCE["cases"][case_name(data, model)]
    result = our_fit(data, model, UNBOUNDED)
    assert result.converged
    assert abs(result.loglik - r["cdm_loglik"]) < 1e-7
    assert result.loglik > our_fit(data, model).loglik


@pytest.mark.parametrize("model", WLS_LINKS)
def test_cdm_loglik_is_the_wls_fixed_point(model):
    # CDM's lower log-likelihood is the fixed point of EM with its weighted least squares
    # M-step; the maximum likelihood estimate (flexpydcm, GDINA) is higher.
    r = REFERENCE["cases"][case_name("ecpe", model)]
    assert abs(wls_loglik("ecpe", model) - r["cdm_loglik"]) < 1e-5
    assert our_fit("ecpe", model).loglik > r["cdm_loglik"] + 1e-3
