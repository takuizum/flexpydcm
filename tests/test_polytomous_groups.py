"""Multiple groups and monotone items with polytomous attributes (issue #188).

The fits are checked against R GDINA ``GDINA`` (``group =`` and ``mono.constraint = TRUE``);
the reference file is written by ``benchmarks/compare_polytomous_groups.py --write-reference``.
R has no sp-CDM: its monotone case is GDINA's G-DINA on the dummy attributes
:math:`1\\{\\alpha_k \\ge m\\}`.
"""

import itertools
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from flexpydcm import (
    DINA,
    EM,
    FAM,
    GDINA,
    SPCDM,
    VB,
    FitResult,
    HigherOrder,
    Model,
    Saturated,
    dif_effect_sizes,
    fit,
    fix_common_items,
    lr_test,
    score_distribution,
    screen_common_items,
    simulate,
)
from flexpydcm._core import isotonic_regression
from flexpydcm._design import _lower_sets, attribute_patterns, compile_design
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous_groups import (
    GROUP_CASES,
    MONOTONE_CASES,
    case_data,
    differences,
    our_fit,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "polytomous_groups.json").read_text())
SLOW = ("groups_mixed", "monotone_groups")
METHOD = EM(tol=1e-10, max_iter=50000, probability_bound=1e-10)


def cases(names):
    return [pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in names]


@pytest.mark.parametrize("name", cases(GROUP_CASES + MONOTONE_CASES))
def test_matches_gdina(name):
    case, r = REFERENCE["data"][name], REFERENCE["results"][name]
    result = our_fit(case)
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(case, r)
    assert diff["violation"] < 1e-8  # GDINA keeps the order only up to its tolerance
    assert abs(diff["loglik"]) < 1e-6
    assert diff["items"] < 1e-6
    assert diff["classes"] < 1e-6


# Multiple groups


@pytest.fixture(scope="module")
def grouped():
    case = REFERENCE["data"]["groups_dina"]
    responses, labels = case_data(case)
    return our_fit(case), responses, labels


def test_group_tables(grouped):
    result, responses, labels = grouped
    attributes = result.attributes
    assert list(attributes.columns) == ["group", "attribute", "level", "proportion"]
    classes = result.classes
    for group, a, level, proportion in attributes.itertuples(index=False):
        k = result.spec.attribute_names.index(a)
        rows = classes[(classes["group"] == group) & (classes["pattern"].str[k] == str(level))]
        assert proportion == pytest.approx(rows["proportion"].sum())
    assert len(attributes) == 2 * 6
    summary = result.summary()
    assert "level proportions of A1 (g1): 0=" in summary
    assert "level proportions of A2 (g2): 0=" in summary
    eap = result.score(responses, group=labels)
    assert eap.columns.names == ["attribute", "level"]
    # At the maximum the mean posterior of a group is its proportion.
    for group in ("g1", "g2"):
        expected = attributes.loc[attributes["group"] == group, "proportion"]
        assert np.allclose(eap[labels == group].mean(), expected, atol=1e-6)
    restored = FitResult.from_json(result.to_json())
    assert restored.attributes.equals(attributes)


def test_every_item_freed_is_one_fit_per_group(grouped):
    shared, responses, labels = grouped
    spec = shared.spec.free_across_groups(items=shared.spec.item_names)
    free = fit(spec, responses, group=labels, method=METHOD, se=None)
    single = Model.uniform(DINA(), q_matrix=spec.q_matrix, attribute_levels=3)
    alone = [
        fit(single, responses[labels == g], method=METHOD, se=None) for g in ("g1", "g2")
    ]  # fmt: skip
    assert free.loglik == pytest.approx(sum(r.loglik for r in alone), abs=1e-6)
    assert free.n_params == sum(r.n_params for r in alone)
    assert np.allclose(free.class_probs, [r.class_probs for r in alone], atol=1e-5)
    # Effect sizes sum the differences over the classes, here of the attribute levels.
    effects = dif_effect_sizes(free).set_index("item")["signed_difference"]
    rows = [free._design.item_rows.index((item, "g2")) for item in spec.item_names]
    reference = [free._design.item_rows.index((item, "g1")) for item in spec.item_names]
    difference = free.item_class_probs[rows] - free.item_class_probs[reference]
    assert np.allclose(effects[list(spec.item_names)], difference @ free.class_probs[1])
    test = lr_test(shared, free)
    assert test["df"].iloc[-1] == 12 * 2
    assert test["p"].iloc[-1] > 0.001  # the data have shared items


def test_groups_with_the_higher_order_model_and_a_hierarchy():
    """Same tables as the likelihood written out by group, class and item."""
    q = np.vstack([np.eye(3, dtype=int), 2 * np.eye(3, dtype=int)] * 3)
    dist = HigherOrder(slopes="equal")
    spec = (
        Model.uniform(DINA(), q_matrix=q, attribute_levels=3)
        .with_hierarchy([("A1", "A2")])
        .with_groups(a=dist, b=dist)
    )
    single = Model.uniform(DINA(), q_matrix=q, attribute_levels=3).with_hierarchy([("A1", "A2")])
    responses = np.vstack([simulate(single, 800, seed=s).responses for s in (31, 32)])
    labels = np.repeat(["a", "b"], 800)
    result = fit(spec, responses, group=labels)
    assert result.converged
    assert np.isfinite(result.parameters["se"]).all()
    patterns = attribute_patterns((3, 3, 3))
    permitted = (patterns[:, 1] == 0) | (patterns[:, 0] >= 1)
    assert (result.class_probs[:, ~permitted] == 0).all()
    probs = result.item_probabilities.set_index(["item", "pattern"])["probability"]
    total = 0.0
    for g, group in enumerate(("a", "b")):
        x = responses[labels == group]
        likelihood = np.zeros(len(x))
        for c, pattern in enumerate(patterns):
            joint = np.full(len(x), result.class_probs[g, c])
            for j, row in enumerate(q):
                k = int(np.flatnonzero(row)[0])
                p = probs[(f"item{j + 1}", str(int(pattern[k] >= row[k])))]
                joint *= np.where(x[:, j] == 1, p, 1 - p)
            likelihood += joint
        total += np.log(likelihood).sum()
    assert result.loglik == pytest.approx(total, abs=1e-6)


# Monotone items


@pytest.mark.parametrize(
    ("radix", "count"),
    [((3,), 4), ((2, 2, 2), 20), ((3, 3), 20), ((2, 3), 10), ((3, 3, 2), 175), ((5, 5), 252)],
)
def test_lower_sets_of_levels(radix, count):
    """All sets closed downwards under the order of the levels, by brute force when small."""
    patterns = attribute_patterns(radix)
    below = (patterns[:, None] <= patterns[None]).all(axis=2)
    sets = _lower_sets(radix)
    assert len(sets) == count == len({tuple(s) for s in sets})
    for s in sets:
        assert not (below[:, s] & ~s[:, None]).any()
    if len(patterns) <= 9:
        brute = [
            s
            for s in map(np.array, itertools.product([False, True], repeat=len(patterns)))
            if not (below[:, s] & ~s[:, None]).any()
        ]
        assert {tuple(s) for s in brute} == {tuple(s) for s in sets}


def test_too_many_lower_sets():
    assert _lower_sets((3, 3, 3)) is None
    q = np.array([[1, 1, 1], [1, 0, 0]])
    spec = Model.uniform(SPCDM(monotone=True), q_matrix=q, attribute_levels=3)
    with pytest.raises(SpecificationError, match="'item1' has 3 x 3 x 3 reduced patterns"):
        compile_design(spec)
    # The pG-DINA has two indicators per attribute, whatever the levels.
    compile_design(Model.uniform(GDINA(monotone=True), q_matrix=2 * q, attribute_levels=3))
    with pytest.raises(SpecificationError, match="not available for FAM"):
        FAM(monotone=True)


def test_isotonic_regression_on_levels_against_slsqp():
    rng = np.random.default_rng(3)
    patterns = attribute_patterns((3, 3))
    lower = _lower_sets((3, 3))
    order = [
        (g, h) for g, h in itertools.permutations(range(9), 2) if (patterns[g] <= patterns[h]).all()
    ]
    for _ in range(5):
        values, weights = rng.random(9), rng.integers(1, 50, 9).astype(float)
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


@pytest.mark.parametrize("name", ["monotone", "monotone_spcdm"])
def test_active_constraint_holds_exactly(name):
    case = REFERENCE["data"][name]
    result, free = our_fit(case), our_fit(case, monotone=False)
    assert result.loglik < free.loglik - 1  # the constraint is active
    assert result.n_params == free.n_params

    def largest_violation(fitted):
        gaps = []
        for _, rows in fitted.item_probabilities.groupby("item"):
            labels = np.array([list(map(int, label)) for label in rows["pattern"]])
            p = rows["probability"].to_numpy()
            below = (labels[:, None] <= labels[None]).all(axis=2)
            gaps.append((p[:, None] - p[None])[below].max())
        return max(gaps)

    assert largest_violation(result) < 1e-10
    assert largest_violation(free) > 0.01


def test_a_monotone_solution_is_unchanged():
    q = np.vstack([np.eye(2, dtype=int), 2 * np.eye(2, dtype=int)] * 3)
    data = simulate(Model.uniform(DINA(), q_matrix=q, attribute_levels=3), 1500, seed=33).responses
    free = fit(Model.uniform(GDINA(), q_matrix=q, attribute_levels=3), data, method=METHOD, se=None)
    probs = free.item_probabilities["probability"].to_numpy().reshape(-1, 2)
    assert (probs[:, 0] < probs[:, 1]).all()
    spec = Model.uniform(GDINA(monotone=True), q_matrix=q, attribute_levels=3)
    assert fit(spec, data, method=METHOD, se=None).loglik == pytest.approx(free.loglik, abs=1e-8)


def test_monotone_with_groups_and_a_hierarchy():
    case = REFERENCE["data"]["monotone_groups"]
    responses, labels = case_data(case)
    spec = Model.uniform(
        SPCDM(monotone=True), q_matrix=np.asarray(case["q"]), attribute_levels=3
    ).with_hierarchy([("A1", "A2")])
    result = fit(spec.with_groups(g1=Saturated(), g2=Saturated()), responses, group=labels, se=None)
    assert result.converged
    patterns = result._design.patterns[result._design.class_mask]
    below = (patterns[:, None] <= patterns[None]).all(axis=2)
    probs = result.item_class_probs[:, result._design.class_mask]
    assert ((probs[:, :, None] - probs[:, None, :])[:, below] < 1e-10).all()


def test_json_weights_and_score_distribution():
    """Two groups with monotone items through the features that take any fit."""
    case = REFERENCE["data"]["monotone_groups"]
    responses, labels = case_data(case)
    spec = Model.uniform(
        SPCDM(monotone=True), q_matrix=np.asarray(case["q"]), attribute_levels=3
    ).with_groups(g1=Saturated(), g2=Saturated())
    counts = np.random.default_rng(6).integers(0, 3, len(responses))
    rows = np.repeat(np.arange(len(responses)), counts)
    method = EM(tol=1e-9, max_iter=50000)
    weighted = fit(spec, responses, group=labels, weights=counts, method=method, se=None)
    repeated = fit(spec, responses.iloc[rows], group=labels[rows], method=method, se=None)
    assert weighted.loglik == pytest.approx(repeated.loglik, abs=1e-5)

    restored = FitResult.from_json(weighted.to_json())
    assert all(item_model.monotone for _, item_model in restored.spec.items)
    assert restored.attributes.equals(weighted.attributes)
    assert restored.item_probabilities.equals(weighted.item_probabilities)

    for g, group in enumerate(("g1", "g2")):
        table = score_distribution(weighted, group=group)
        assert table["probability"].sum() == pytest.approx(1)
        mean = (table["score"] * table["probability"]).sum()
        assert mean == pytest.approx((weighted.item_class_probs @ weighted.class_probs[g]).sum())


def test_vb_and_linking_are_refused(grouped):
    result, responses, labels = grouped
    with pytest.raises(SpecificationError, match="VB does not support polytomous attributes"):
        fit(result.spec, responses, group=labels, method=VB())
    with pytest.raises(SpecificationError, match="not available for polytomous attributes"):
        screen_common_items(result, result, source_group="g1", target_group="g2")
    with pytest.raises(SpecificationError, match="no fixed or equal parameters"):
        fix_common_items(result.spec, result, items=["item1"])
