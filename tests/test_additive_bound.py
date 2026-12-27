"""Additive items whose estimates are at the probability bound of the EM (issue #210).

The expected log-likelihood of an item is concave in its parameters and the bounds are linear on
the link scale, so the Karush-Kuhn-Tucker (KKT) conditions identify the maximum of the M-step. At
a fixed point of EM they are the conditions of a constrained stationary point of the likelihood.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import nnls

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    FAM,
    GDM,
    LLM,
    RRUM,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning

Q_MATRIX = np.array([[1, 0], [0, 1], [1, 1]] * 4)
Q_LEVELS = np.array([[1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1], [1, 2], [2, 2]] * 2)
CASES = {
    "ACDM": (ACDM(), Q_MATRIX, {}),
    "LLM": (LLM(), Q_MATRIX, {}),
    "RRUM": (RRUM(), Q_MATRIX, {}),
    "FAM": (FAM(), Q_LEVELS, {"attribute_levels": 3}),
    "GDM": (GDM(), Q_LEVELS, {"attribute_levels": 3}),
}
REFERENCE = json.loads((Path(__file__).parent / "reference" / "additive_bound.json").read_text())


def dina_data(q_matrix, n, seed, guessing=0.01, slip=0.05, **levels):
    truth = Model.uniform(DINA(), q_matrix=q_matrix, **levels)
    return simulate(truth, n, guessing=guessing, slip=slip, seed=seed).responses


def kkt_residual(result, data, bound=1e-4, weights=None):
    """Largest gradient per person not balanced by outward multipliers, and the count at a bound."""
    design, P, x = result._design, result.item_class_probs, data.to_numpy()
    likelihood = np.exp(x @ np.log(P) + (1 - x) @ np.log1p(-P)) * np.asarray(result.class_probs)
    posterior = likelihood / likelihood.sum(axis=1, keepdims=True)
    if weights is not None:
        posterior = posterior * weights[:, None]
    counts, correct = posterior.sum(axis=0), x.T @ posterior
    largest, n_at_bound = 0.0, 0
    permitted = design.class_mask.astype(bool)
    for j in np.flatnonzero(~design.closed_form):
        p = P[j]
        slope = [np.ones_like(p), p * (1 - p), p][int(design.link_id[j])]
        rows = design.M[j][:, design.mask[j].astype(bool)]
        gradient = rows.T @ ((correct[j] - counts * p) / (p * (1 - p)) * slope)
        low = permitted & (p <= bound * (1 + 1e-6))
        high = permitted & (p >= 1 - bound * (1 + 1e-6))
        outward = np.vstack([-rows[low], rows[high]])
        residual = nnls(outward.T, gradient)[1] if len(outward) else np.linalg.norm(gradient)
        largest = max(largest, residual / len(x))
        n_at_bound += len(outward)
    return largest, n_at_bound


@pytest.mark.parametrize("name", CASES)
def test_estimates_at_the_bound_are_a_constrained_maximum(name):
    item_model, q_matrix, levels = CASES[name]
    data = dina_data(q_matrix, 300, 0, **levels)
    spec = Model.uniform(item_model, q_matrix=q_matrix, **levels)
    result = fit(spec, data, method=EM(tol=1e-8, max_iter=20000, track=True), se=None)
    residual, n_at_bound = kkt_residual(result, data)
    assert result.converged
    assert n_at_bound > 0
    assert residual < 1e-6
    assert np.diff(result.history.trace["loglik"]).min() > -1e-8


@pytest.mark.slow
@pytest.mark.parametrize("item_model", [ACDM(), LLM(), RRUM()], ids=lambda m: type(m).__name__)
def test_squarem_and_weights_at_the_bound(item_model):
    data = dina_data(Q_MATRIX, 300, 0)
    spec = Model.uniform(item_model, q_matrix=Q_MATRIX)
    plain = fit(spec, data, method=EM(tol=1e-9, max_iter=20000), se=None)
    squarem = fit(spec, data, method=EM(tol=1e-9, max_iter=20000, squarem=True), se=None)
    assert np.isclose(squarem.loglik, plain.loglik, rtol=0, atol=1e-6)
    weights = np.tile([1.0, 2.0], 150)
    weighted = fit(spec, data, weights=weights, method=EM(tol=1e-8, max_iter=20000), se=None)
    residual, n_at_bound = kkt_residual(weighted, data, weights=weights)
    assert n_at_bound > 0
    assert residual < 1e-6


def test_hierarchy_restricts_only_permitted_classes():
    data = dina_data(Q_MATRIX, 600, 1)
    spec = Model.uniform(ACDM(), q_matrix=Q_MATRIX).with_hierarchy([("A1", "A2")])
    result = fit(spec, data, method=EM(tol=1e-8, max_iter=20000), se=None)
    residual, n_at_bound = kkt_residual(result, data)
    assert n_at_bound > 0
    assert residual < 1e-6


@pytest.mark.parametrize("item_model", [ACDM(), LLM(), RRUM()], ids=lambda m: type(m).__name__)
def test_bound_does_not_change_interior_estimates(item_model):
    data = dina_data(Q_MATRIX, 1000, 2, guessing=0.2, slip=0.15)
    spec = Model.uniform(item_model, q_matrix=Q_MATRIX)
    results = [
        fit(spec, data, method=EM(tol=1e-10, max_iter=20000, probability_bound=b), se=None)
        for b in (1e-4, 1e-8)
    ]
    assert kkt_residual(results[0], data)[1] == 0
    np.testing.assert_allclose(
        results[0].item_class_probs, results[1].item_class_probs, rtol=0, atol=1e-8
    )


def test_dif_at_the_bound():
    """The larger model fits at least as well, and the Wald test reports the bound."""
    data = dina_data(Q_MATRIX, 2000, 0)
    group = np.repeat(["a", "b"], 1000)
    spec = Model.uniform(ACDM(), q_matrix=Q_MATRIX).with_groups(a=Saturated(), b=Saturated())
    result = fit(spec, data, group=group, se="opg")
    lr = result.dif(data, group=group, items=["item3"], test="lr")
    assert lr["x2"].item() >= 0  # -22.07 before the fix
    with pytest.warns(FlexpydcmWarning, match="at the bound"):
        wald = result.dif(data, group=group, items=["item3"])
    assert np.isnan(wald["x2"].item())


@pytest.mark.parametrize("name", ["ACDM", "LLM", "RRUM"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loglik_is_not_below_gdina(name, seed):
    data = dina_data(Q_MATRIX, 300, seed)
    result = fit(
        Model.uniform(CASES[name][0], q_matrix=Q_MATRIX),
        data,
        method=EM(tol=1e-9, max_iter=20000),
        se=None,
    )
    difference = result.loglik - REFERENCE[f"{name}_{seed}"]["loglik"]
    # GDINA stops up to 0.014 below the maximum for the LLM and the RRUM.
    assert -1e-5 < difference < (1e-5 if name == "ACDM" else 0.02)
