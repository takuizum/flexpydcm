"""``FitResult.bootstrap()`` against R GDINA's ``bootSE()``.

The reference file is written by ``benchmarks/compare_bootstrap.py --write-reference``. The two
draw different replicates, so the standard errors agree up to Monte Carlo error only.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from flexpydcm import ACDM, DINA, GDINA, Model, fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "bootstrap.json").read_text())
MODELS = {"dina": DINA(), "gdina": GDINA(), "acdm": ACDM()}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(REFERENCE["cases"]))
def test_standard_errors_match_gdina(name):
    case = REFERENCE["cases"][name]
    item_model, method = name.split("_")
    data = np.array(REFERENCE["responses"])
    result = fit(Model.uniform(MODELS[item_model], q_matrix=np.array(REFERENCE["q_matrix"])), data)
    n_replicates = REFERENCE["n_replicates"]
    boot = result.bootstrap(data, n_replicates=n_replicates, method=method, key=jax.random.key(0))
    assert boot.n_converged == n_replicates
    ours = np.concatenate([boot.parameters["boot_se"], boot.classes["boot_se"]])
    ratio = ours / np.array(case["delta_se"] + case["class_se"])
    # Each error has a relative standard deviation of about 1 / sqrt(2 B), their ratio of
    # 1 / sqrt(B) = 0.045.
    assert ratio.mean() == pytest.approx(1, abs=0.03)
    assert np.abs(ratio - 1).max() < 4 / np.sqrt(n_replicates)
