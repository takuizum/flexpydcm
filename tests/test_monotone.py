"""Monotone item models (``monotone=True``).

Fits are checked against R GDINA 2.13.2 ``mono.constraint = TRUE``; the reference file is
written by ``benchmarks/compare_monotone.py --write-reference`` (see its docstring for GDINA's
small order violations and for local maxima). The isotonic regression of
the M-step is checked against a general constrained optimizer.
"""

import json
import sys
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from flexpydcm import (
    ACDM,
    DINA,
    DINO,
    EM,
    FAM,
    GDINA,
    GDM,
    LLM,
    SPCDM,
    VB,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm._core import isotonic_regression
from flexpydcm._design import _lower_sets, compile_design
from flexpydcm._longitudinal import fit_longitudinal, fit_longitudinal_vb
from flexpydcm._multilevel import fit_multilevel
from flexpydcm._padjust import adjust_p
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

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


NO_EM = r"EM does not support LLM\(monotone=True\)"


def test_no_fit_drops_the_constraint_of_a_monotone_llm():
    """Every kind of EM raises, also behind ``fit()``; only ``fit_gibbs()`` keeps the constraint."""
    q_matrix = np.array([[1, 0], [0, 1], [1, 1]] * 2)
    spec = Model.uniform(LLM(monotone=True), q_matrix=q_matrix)
    data = np.random.default_rng(0).integers(0, 2, (40, 6))
    wide = np.concatenate([data, data], axis=1)
    halves, clusters = np.repeat(["a", "b"], 20), np.repeat(np.arange(10), 4)
    grouped = spec.with_groups(a=Saturated(), b=Saturated())
    longitudinal, multilevel = spec.longitudinal(times=2), spec.with_clusters(2)
    mixed = Model.from_items(
        {f"i{j}": LLM(monotone=True) if j == 5 else GDINA(monotone=True) for j in range(6)},
        q_matrix=q_matrix,
    )
    common = {"item_names": None, "progress": False}
    fits = [
        lambda: fit(spec, data),
        lambda: fit(mixed, data),
        lambda: fit(spec, data, table=spec.parameter_table()),
        lambda: fit(grouped, data, group=halves),
        lambda: fit(longitudinal, wide),
        lambda: fit(multilevel, data, cluster=clusters),
        lambda: fit_longitudinal(longitudinal, wide, method=EM(), se=None, **common),
        lambda: fit_multilevel(multilevel, data, cluster=clusters, method=EM(), se=None, **common),
    ]
    for run in fits:
        with pytest.raises(SpecificationError, match=NO_EM):
            run()
    for model, responses in ((spec, data), (longitudinal, wide)):
        with pytest.raises(SpecificationError, match="VB does not support monotone=True"):
            fit(model, responses, method=VB())
    with pytest.raises(SpecificationError, match="VB supports"):
        fit_longitudinal_vb(longitudinal, wide, method=VB(), **common)


def test_item_model_tests_reject_monotone_reduced_models():
    """The Wald test would ignore the constraint; no statistic is chi-square where it is active."""
    q_matrix = np.array([[1, 0], [0, 1], [1, 1]] * 2)
    data = simulate(Model.uniform(GDINA(), q_matrix=q_matrix), 200, seed=1).responses
    result = fit(Model.uniform(GDINA(), q_matrix=q_matrix), data, se="opg")
    for test in ("wald", "lr"):
        for model in (DINA, DINO, LLM):
            message = rf"does not support {model.__name__}\(monotone=True\)"
            with pytest.raises(SpecificationError, match=message):
                result.item_model_tests(data, test=test, models=[model(), model(monotone=True)])
        with pytest.raises(SpecificationError, match="must be reduced item models"):
            result.item_model_tests(data, test=test, models=[GDINA(monotone=True)])
    with pytest.raises(SpecificationError, match="must be reduced item models"):
        result.item_model_tests(models=["DINA"])


def test_item_model_tests_warn_about_items_fitted_with_the_constraint():
    """One warning names the monotone items among the tested ones; the statistics stay."""
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 1]] * 2)
    truth = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(truth, 300, seed=1).responses
    spec = Model.from_items(
        {f"item{j}": GDINA(monotone=j in (1, 3, 7)) for j in range(1, 9)}, q_matrix=q_matrix
    )
    result = fit(spec, data, se="opg")
    for test in ("wald", "lr"):
        message = "too large for item3, item7: .*without monotone"
        with pytest.warns(FlexpydcmWarning, match=message) as w:
            table = result.item_model_tests(data, test=test, models=[DINA()])
        assert len(w) == 1
        assert w[0].filename == __file__
        assert table["x2"].notna().all()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            others = result.item_model_tests(
                data, test=test, models=[DINA()], items=["item4", "item8"]
            )
        expected = table.loc[table["item"].isin(["item4", "item8"]), "x2"]
        assert np.allclose(others["x2"], expected, rtol=1e-10)


def test_item_model_tests_of_a_reversed_monotone_item():
    """DINA without the constraint fits better: NaN, left out of the adjustment."""
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 1]] * 2)
    rng = np.random.default_rng(3)
    mastery = rng.random((800, 2)) < 0.5
    probs = np.where((mastery[:, None] >= q_matrix[None]).all(axis=2), 0.85, 0.2)
    probs[:, 2] = np.where(mastery.all(axis=1), 0.3, 0.6)
    data = (rng.random(probs.shape) < probs).astype(int)
    spec = Model.from_items(
        {f"item{j}": GDINA(monotone=j in (3, 4)) for j in range(1, 9)}, q_matrix=q_matrix
    )
    result = fit(spec, data, se=None)
    message = (
        r"the reduced model reverses the order and fits better: item3 \(DINA\)\. Fit the model"
    )
    with pytest.warns(FlexpydcmWarning, match=message) as w:
        table = result.item_model_tests(
            data, test="lr", models=[DINA()], items=["item3", "item4", "item7"]
        )
    assert len(w) == 1
    reversed_item, others = table.iloc[0], table.iloc[1:]
    assert reversed_item["item"] == "item3"
    assert reversed_item[["x2", "p", "adj_p"]].isna().all()
    assert reversed_item["df"] == 2
    assert others["x2"].notna().all()
    assert np.allclose(others["adj_p"], adjust_p(others["p"].to_numpy(), "holm"))
    changed = Model.from_items(dict(spec.items) | {"item3": DINA()}, q_matrix=q_matrix)
    assert fit(changed, data, se=None).loglik > result.loglik + 1


def test_negative_statistic_of_an_ordered_reduced_model_is_kept():
    """A weakly identified model stops early at the default ``tol``: not a reversed order."""
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
    rng = np.random.default_rng([3, 59, 9])
    mastery = rng.random((1000, 2)) < 0.5
    probs = np.where((mastery[:, None] >= q_matrix[None]).all(axis=2), 0.7, 0.3)
    data = (rng.random(probs.shape) < probs).astype(int)
    spec = Model.from_items(
        {f"item{j}": GDINA(monotone=j == 3) for j in range(1, 6)}, q_matrix=q_matrix
    )
    with pytest.warns(FlexpydcmWarning, match=r"DINO models\. Fit the model"):
        table = fit(spec, data, se=None).item_model_tests(data, test="lr", models=[DINA()])
    assert -0.01 < table.loc[0, "x2"] < -1e-4
    assert table.loc[0, "p"] == 1


def test_reversed_order_is_found_for_every_pair():
    """The order derived from the lower sets is that of the patterns."""
    q_matrix = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    spec = Model.from_items(
        {"a": GDINA(monotone=True), "b": DINA(), "c": DINA(), "d": DINA()}, q_matrix=q_matrix
    )
    data = simulate(spec, 200, seed=1).responses
    result = fit(spec, data, method=EM(max_iter=2), se=None)
    patterns = result._design.patterns
    n_classes = len(patterns)
    flat = np.full_like(result.item_class_probs, 0.5)
    assert not result._reverses_order(0, replace(result, item_class_probs=flat))
    for c in range(n_classes):
        for d in range(n_classes):
            probs = flat.copy()
            # Every pattern gets a value in order, except that c is raised just above d.
            probs[0] = 0.1 + 0.1 * patterns.sum(axis=1)
            probs[0, c] = max(probs[0, c], probs[0, d] + 0.01)
            expected = any(
                (patterns[x] <= patterns[y]).all() and probs[0, x] > probs[0, y]
                for x in range(n_classes)
                for y in range(n_classes)
            )
            changed = replace(result, item_class_probs=probs)
            assert result._reverses_order(0, changed) == expected


def test_item_model_tests_name_the_steps_with_the_constraint():
    steps = [("i1", 1), ("i2", 1), ("i3", 1), ("i3", 2), ("i4", 1), ("i5", 1), ("i6", 1)]
    q_matrix = pd.DataFrame(
        [[1, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 0], [0, 1]],
        index=pd.MultiIndex.from_tuples(steps),
        columns=["A1", "A2"],
    )
    items = {f"i{j}": GDINA(monotone=j == 3) for j in range(1, 7)}
    spec = Model.sequential(items, q_matrix=q_matrix)
    result = fit(spec, simulate(spec, 400, seed=2).responses, se="opg")
    with pytest.warns(FlexpydcmWarning, match=r"too large for i3 \(step 2\): "):
        result.item_model_tests(models=[LLM()])


def test_item_model_tests_reject_a_monotone_gdina_for_spcdm_items():
    q_matrix = np.array([[2, 0], [0, 2], [1, 1], [1, 0], [0, 1], [1, 2]])
    spec = Model.uniform(SPCDM(), q_matrix=q_matrix, attribute_levels=3)
    data = simulate(spec, 400, seed=1).responses
    result = fit(spec, data, method=EM(max_iter=20), se=None)
    for test in ("wald", "lr"):
        with pytest.raises(SpecificationError, match=r"does not support GDINA\(monotone=True\)"):
            result.item_model_tests(data, test=test, models=[GDINA(monotone=True)])
