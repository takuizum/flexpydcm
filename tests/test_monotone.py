"""Monotone item models (``monotone=True``).

Fits are checked against R GDINA 2.13.2 ``mono.constraint = TRUE``; the reference file is
written by ``benchmarks/compare_monotone.py --write-reference`` (see its docstring for GDINA's
small order violations and for local maxima). The isotonic regression of
the M-step is checked against a general constrained optimizer.
"""

import json
import sys
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from flexpydcm import ACDM, DINA, DINO, EM, FAM, GDINA, GDM, LLM, VB, Model, fit, simulate
from flexpydcm._core import isotonic_regression
from flexpydcm._design import _lower_sets, compile_design
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_monotone import CASES, case, differences, our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "monotone.json").read_text())


@pytest.mark.parametrize("name", CASES)
def test_matches_gdina(name):
    r = REFERENCE["cases"][name]
    result = our_fit(name)
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r)
    assert diff["item_class_probs"] < 1e-6
    assert diff["class_probs"] < 1e-6
    if diff["violation"] < 1e-8:
        assert abs(diff["loglik"]) < 1e-6
    else:
        # GDINA keeps the order only up to its optimizer's tolerance (it stops at maxitr with
        # masters 5e-7 below non-masters); the small violation buys it a little likelihood.
        assert name == "reversed_dina" and r["n_iter"] == 5000
        assert -1e-3 < diff["loglik"] < 0


@pytest.mark.parametrize("name", CASES)
def test_fits_are_monotone(name):
    """Every success probability is at least that of every class with fewer attributes."""
    result = our_fit(name)
    spec = case(name)[0]
    patterns = result._design.patterns
    probs = result.item_class_probs
    for j, (_, item_model) in enumerate(spec.items):
        if item_model.monotone:
            required = spec.q_matrix[j] == 1
            relevant = (patterns[:, None, required] <= patterns[None, :, required]).all(axis=2)
            gap = probs[j][:, None] - probs[j][None, :]  # p_c - p_d, must be <= 0 if c <= d
            assert (gap[relevant] < 1e-10).all()


@pytest.mark.parametrize("n_required", [1, 2, 3])
def test_isotonic_regression_against_slsqp(n_required):
    rng = np.random.default_rng(n_required)
    lower = _lower_sets(n_required)
    n_groups = 2**n_required
    groups = np.arange(n_groups)
    order = [(g, h) for g in groups for h in groups if g != h and (g & ~h) == 0]
    for _ in range(5):
        values = rng.random(n_groups)
        weights = rng.integers(1, 50, n_groups).astype(float)
        ours = np.asarray(
            isotonic_regression(
                jnp.asarray(values),
                jnp.asarray(weights),
                jnp.asarray(lower.astype(float)),
                jnp.asarray((~lower).astype(float)),
            )
        )
        best = minimize(
            lambda y, v=values, w=weights: np.sum(w * (y - v) ** 2),
            values,
            constraints=[
                {"type": "ineq", "fun": lambda y, g=g, h=h: y[h] - y[g]} for g, h in order
            ],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 1000},
        ).x
        assert np.allclose(ours, best, atol=1e-6)
        assert all(ours[h] >= ours[g] - 1e-12 for g, h in order)


def test_lower_sets():
    for n_required, count in ((1, 3), (2, 6), (3, 20), (4, 168)):  # Dedekind numbers
        sets = _lower_sets(n_required)
        assert len(sets) == count == len({tuple(s) for s in sets})
        groups = np.arange(2**n_required)
        for s in sets:  # closed downward
            for h in groups[s]:
                assert s[groups[(groups & ~h) == 0]].all()


def test_monotone_data_are_unchanged():
    """Where the unconstrained fit is already monotone the constraint changes nothing."""
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1]])
    truth = Model.uniform(DINA(), q_matrix=q_matrix)
    responses = simulate(truth, 500, guessing=0.15, slip=0.1, seed=3).responses
    method = EM(tol=1e-10, max_iter=20000)
    free = fit(Model.uniform(DINA(), q_matrix=q_matrix), responses, method=method, se=None)
    assert (free.item_class_probs[:, -1] > free.item_class_probs[:, 0]).all()
    mono = fit(
        Model.uniform(DINA(monotone=True), q_matrix=q_matrix), responses, method=method, se=None
    )
    assert mono.loglik == pytest.approx(free.loglik, abs=1e-8)


def test_dino_and_mixed_design():
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 1]])
    spec = Model.from_items(
        {
            "a": DINA(monotone=True),
            "b": GDINA(),
            "c": DINO(monotone=True),
            "d": GDINA(monotone=True),
        },
        q_matrix=q_matrix,
    )
    design = compile_design(spec)
    assert design.monotone.tolist() == [True, False, True, True]
    assert design.lower_sets.shape == (4, 6, 4)
    assert design.lower_sets[1].sum() == 0  # not monotone: no sets
    assert design.lower_sets[0, :3, :2].sum() == 3  # {}, {0}, {0, 1}


def test_errors():
    with pytest.raises(SpecificationError, match="not available for ACDM"):
        ACDM(monotone=True)
    for polytomous in (GDM, partial(FAM, link="logit")):  # Gibbs sampling: binary attributes only
        with pytest.raises(SpecificationError, match="not available for"):
            polytomous(monotone=True)
    with pytest.raises(SpecificationError, match=r"EM does not support LLM\(monotone=True\)"):
        fit(Model.uniform(LLM(monotone=True), q_matrix=np.eye(3, dtype=int)), np.zeros((9, 3)))
    with pytest.raises(SpecificationError, match="True or False"):
        GDINA(monotone=1)
    q_matrix = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    with pytest.raises(SpecificationError, match="at most 4"):
        compile_design(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix))
    spec = Model.uniform(DINA(monotone=True), q_matrix=q_matrix[1:, :1].repeat(3, axis=0))
    with pytest.raises(SpecificationError, match="fixed or equal"):
        compile_design(spec.fix(item="item1", intercept=0.2))
    data = np.random.default_rng(0).integers(0, 2, (50, 3))
    with pytest.raises(SpecificationError, match="VB"):
        fit(spec, data, method=VB())
