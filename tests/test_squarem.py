"""SQUAREM acceleration of EM (``EM(squarem=True)``, #92).

There is no reference implementation in R (GDINA and CDM have no SQUAREM), so SQUAREM is checked
against plain EM run to a tight tolerance: both must reach the same maximum of the likelihood,
with SQUAREM in far fewer iterations, and the log-likelihood must never decrease.
"""

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, GDINA, LLM, Model, fit, simulate
from flexpydcm.datasets import load_ecpe
from flexpydcm.errors import SpecificationError
from flexpydcm.latent import LogLinear, Saturated

from .conftest import numpy_loglik


@pytest.mark.slow
def test_ecpe_gdina_reaches_the_maximum_in_fewer_iterations():
    """ECPE G-DINA: 1181 plain EM iterations at the default tol (#92), about 140 with SQUAREM.

    SQUAREM stops at the maximum of plain EM run to ``tol=1e-9``, closer than plain EM at the
    default tolerance, which stops early on its slow, linear convergence.
    """
    data = load_ecpe()
    spec = Model.uniform(GDINA(), q_matrix=data.q_matrix)
    plain = fit(spec, data.responses, se=None)
    tight = fit(spec, data.responses, method=EM(tol=1e-9, max_iter=20000), se=None)
    fast = fit(spec, data.responses, method=EM(squarem=True), se=None)
    assert fast.converged
    assert fast.n_iter < plain.n_iter / 4
    assert fast.loglik == pytest.approx(tight.loglik, abs=1e-4)
    assert fast.loglik >= plain.loglik
    assert np.isclose(fast.loglik, numpy_loglik(fast, data.responses))
    assert np.abs(fast.class_probs - tight.class_probs).max() < 1e-3
    assert np.abs(fast.item_class_probs - tight.item_class_probs).max() < 5e-3


def test_loglik_never_decreases(q_matrix):
    """The safeguard keeps every SQUAREM iterate at least as likely as the one before."""
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 800, guessing=0.2, slip=0.15, seed=11).responses
    result = fit(spec, data, method=EM(squarem=True, track=True, max_iter=300), se=None)
    loglik = result.history.trace["loglik"].to_numpy()
    assert np.all(np.diff(loglik) >= -1e-8)
    assert result.converged


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda q: Model.uniform(DINA(), q_matrix=q).equal_across_items(
                items=None, params=["intercept"]
            ),
            id="equal-guessing",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda q: Model.uniform(LLM(), q_matrix=q).fix(item="item1", intercept=-1.5),
            id="additive-fixed",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda q: Model.uniform(DINA(), q_matrix=q).with_latent(LogLinear(max_order=2)),
            id="log-linear",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda q: Model.uniform(GDINA(), q_matrix=q).with_hierarchy([("A1", "A2")]),
            id="hierarchy",
        ),
    ],
)
def test_same_maximum_as_plain_em(q_matrix, build):
    """Constraints, additive items, a log-linear structural model and a hierarchy: same maximum.

    The extrapolation is affine, so fixed and equal parameters keep their constraints, and the
    classes that a hierarchy forbids stay at a proportion of 0.
    """
    spec = build(q_matrix)
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 1000, seed=5).responses
    tight = fit(spec, data, method=EM(tol=1e-9, max_iter=20000), se=None)
    fast = fit(spec, data, method=EM(squarem=True, tol=1e-7), se=None)
    assert fast.converged
    assert fast.n_iter < tight.n_iter
    assert fast.loglik == pytest.approx(tight.loglik, abs=1e-5)
    assert np.isclose(fast.loglik, numpy_loglik(fast, data))
    assert np.allclose(fast.class_probs[~fast._design.class_mask], 0)
    estimates = pd.merge(
        tight.parameters, fast.parameters, on=["item", "param"], suffixes=("_em", "_sq")
    )
    assert np.abs(estimates["estimate_em"] - estimates["estimate_sq"]).max() < 5e-3


@pytest.mark.slow
def test_multiple_groups(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    first = simulate(spec, 700, seed=4).responses
    second = simulate(spec, 600, guessing=0.25, slip=0.1, seed=5).responses
    data = pd.concat([first, second], ignore_index=True)
    labels = np.repeat(["x", "y"], [700, 600])
    grouped = spec.with_groups(x=Saturated(), y=Saturated()).free_across_groups(items=["item2"])
    tight = fit(grouped, data, group=labels, method=EM(tol=1e-9, max_iter=20000), se=None)
    fast = fit(grouped, data, group=labels, method=EM(squarem=True, tol=1e-7), se=None)
    assert fast.loglik == pytest.approx(tight.loglik, abs=1e-5)
    assert np.allclose(fast.class_probs.sum(axis=1), 1)
    assert np.abs(fast.class_probs - tight.class_probs).max() < 1e-3


def test_unsupported_models_are_rejected(q_matrix):
    method = EM(squarem=True)
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 50, seed=1).responses
    with pytest.raises(SpecificationError, match="monotone items"):
        fit(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), data, method=method)
    with pytest.raises(SpecificationError, match="longitudinal models"):
        fit(Model.uniform(DINA(), q_matrix=q_matrix).longitudinal(times=2), data, method=method)
    with pytest.raises(SpecificationError, match="squarem must be a bool"):
        EM(squarem=1)  # type: ignore[arg-type]
