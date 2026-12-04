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
from compare_datasets import CASES, case_name, differences, our_fit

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
    # CDM agrees as closely for DINA and DINO on ECPE; for the other cases it stops up to
    # 0.022 away (below for ACDM, LLM and RRUM, above for G-DINA and the fraction DINA).
    tight = data == "ecpe" and model in ("DINA", "DINO")
    assert abs(diff["loglik_cdm"]) < (1e-5 if tight else 0.05)
    assert diff["item_class_probs"] < 1e-4
    assert diff["class_probs"] < 1e-4
    assert diff["mastery"] < 1e-4
