"""Structural models of the attributes: the higher-order model and the warnings of structural
parameters that are not identified or diverge.

Split from ``tests/test_latent.py`` so that these fits run on their own xdist worker.
"""

import warnings

import numpy as np
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    HigherOrder,
    Independent,
    LogLinear,
    Model,
    fit,
    simulate,
)
from flexpydcm.datasets import load_ecpe, load_fraction_subtraction
from flexpydcm.errors import IdentificationWarning

from .test_latent import higher_order_probs

TIGHT = EM(tol=1e-8)


@pytest.mark.slow
def test_higher_order_recovery_and_nesting(q_matrix):
    base = Model.uniform(DINA(), q_matrix=q_matrix)
    truth = higher_order_probs([-0.5, 0.0, 0.5], [1.5, 1.5, 1.5])
    sim = simulate(base, 6000, guessing=0.1, slip=0.1, class_probs=truth, seed=4)
    equal = fit(base.with_latent(HigherOrder(slopes="equal")), sim.responses, method=TIGHT)
    assert equal.converged
    assert equal.latent["param"].tolist() == [
        "intercept[A1]", "intercept[A2]", "intercept[A3]", "slope",
    ]  # fmt: skip
    assert np.isfinite(equal.latent["se"]).all()
    z = (equal.latent["estimate"] - [-0.5, 0.0, 0.5, 1.5]) / equal.latent["se"]
    assert (z.abs() < 4).all()
    assert np.abs(equal.class_probs - truth).max() < 0.03

    fixed = fit(base.with_latent(HigherOrder(slopes="fixed")), sim.responses, se=None)
    free = fit(base.with_latent(HigherOrder(slopes="free")), sim.responses, se=None)
    independent = fit(base.with_latent(Independent()), sim.responses, se=None)
    saturated = fit(base, sim.responses, se=None)
    assert fixed.loglik <= equal.loglik + 1e-4
    assert independent.loglik <= equal.loglik + 1e-4  # slope 0 is independence
    assert equal.loglik <= free.loglik + 1e-3 <= saturated.loglik + 2e-3
    n_item = len(saturated.parameters)
    assert [r.n_params - n_item for r in (fixed, equal, free)] == [3, 4, 6]
    assert "HigherOrder" in repr(equal)


@pytest.mark.slow
def test_unidentified_and_diverging_structural_parameters_warn():
    """Issue #82: fraction subtraction with DINA items, eight attributes, 536 persons."""
    frac = load_fraction_subtraction()
    spec = Model.uniform(DINA(), q_matrix=frac.q_matrix)
    with pytest.warns(IdentificationWarning, match="18 of 76 free parameters") as record:
        result = fit(spec.with_latent(LogLinear(max_order=2)), frac.responses)
    assert result.latent["se"].isna().sum() == 18
    assert "convert_whole" in str(record[0].message)
    with pytest.warns(IdentificationWarning, match="beyond ±20") as record:
        result = fit(spec.with_latent(HigherOrder(slopes="free")), frac.responses)
    assert "intercept[subtract_numerators], slope[subtract_numerators]" in str(record[0].message)
    assert (result.latent["estimate"].abs() > 20).sum() == 2


def test_identified_structural_model_does_not_warn():
    ecpe = load_ecpe()
    spec = Model.uniform(GDINA(), q_matrix=ecpe.q_matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for latent in (LogLinear(max_order=2), HigherOrder(slopes="free")):
            fit(spec.with_latent(latent), ecpe.responses)
