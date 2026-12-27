"""Attribute hierarchies among polytomous attributes (issue #185).

A prerequisite relates levels: ``("A1>=2", "A2")`` permits level 1 of A2 only from level 2 of
A1. The pG-DINA with a hierarchy is checked against R GDINA, which fits the same model as a
G-DINA model on the dummy attributes :math:`1\\{\\alpha_k \\ge m\\}` with ``att.str``
(``tests/reference/polytomous_hierarchy.json``, written by
``benchmarks/compare_polytomous_hierarchy.py --write-reference``). R has no sp-CDM, so it is
checked against flexpydcm's G-DINA on the dummy attributes, a likelihood that enumerates the
permitted classes, and simulated data.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    FAM,
    GDINA,
    GDM,
    SPCDM,
    VB,
    BayesNet,
    FitResult,
    HigherOrder,
    Model,
    fit,
    fix_common_items,
    score_distribution,
    screen_common_items,
    simulate,
)
from flexpydcm._design import compile_design
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous_hierarchy import differences, our_fit

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "polytomous_hierarchy.json").read_text()
)
Q = np.array(
    [[1, 0]] * 3
    + [[2, 0]] * 3
    + [[0, 1]] * 3
    + [[0, 2]] * 3
    + [[1, 1], [2, 1], [1, 2], [2, 2], [2, 2], [1, 1]]
)
PAIRS = [("A1>=2", "A2")]
PERMITTED = ["00", "10", "20", "21", "22"]
METHOD = EM(tol=1e-10, max_iter=100000, probability_bound=1e-10)


def model(item_model, pairs=PAIRS):
    return Model.uniform(item_model, q_matrix=Q, attribute_levels=3).with_hierarchy(pairs)


def permitted_patterns(spec):
    design = compile_design(spec)
    return ["".join(str(int(x)) for x in row) for row in design.patterns[design.class_mask]]


@pytest.fixture(scope="module")
def data():
    return simulate(model(SPCDM()), n_persons=3000, guessing=0.15, slip=0.15, seed=21)


@pytest.mark.parametrize("name", list(REFERENCE["data"]))
def test_pgdina_matches_gdina_on_dummy_attributes(name):
    case = REFERENCE["data"][name]
    result = our_fit(case)
    assert result.converged
    assert result.n_params == REFERENCE["results"][name]["npar"]
    diff = differences(result, case, REFERENCE["results"][name])
    assert abs(diff["loglik"]) < 1e-6
    assert diff["items"] < 1e-6
    assert diff["classes"] < 1e-6


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        (PAIRS, PERMITTED),
        ([("A1", "A2")], ["00", "10", "11", "12", "20", "21", "22"]),
        ([("A1>=1", "A2>=1")], ["00", "10", "11", "12", "20", "21", "22"]),
        # the level of A2 never exceeds the level of A1
        ([("A1", "A2"), ("A1>=2", "A2>=2")], ["00", "10", "11", "20", "21", "22"]),
        ([("A1>=2", "A2>=2")], ["00", "01", "10", "11", "20", "21", "22"]),
    ],
)
def test_permitted_patterns(pairs, expected):
    assert permitted_patterns(model(GDINA(), pairs)) == expected


def test_binary_attributes_keep_their_hierarchy():
    """With two levels the definition is the binary one, on its own and beside other levels."""
    q = (Q > 0).astype(int)
    binary = Model.uniform(GDINA(), q_matrix=q)
    data = simulate(binary.with_hierarchy([("A1", "A2")]), 1000, seed=22).responses
    expected = fit(binary.with_hierarchy([("A1", "A2")]), data, method=METHOD)
    for item_model, levels, pairs in [
        (GDINA(), 2, [("A1", "A2")]),
        (GDINA(), 2, [("A1>=1", "A2>=1")]),
        (SPCDM(), 2, [("A1", "A2")]),
    ]:
        spec = Model.uniform(item_model, q_matrix=q, attribute_levels=levels)
        result = fit(spec.with_hierarchy(pairs), data, method=METHOD)
        assert result.loglik == pytest.approx(expected.loglik, abs=1e-8)
        assert result.n_params == expected.n_params
        assert list(result.parameters["param"]) == list(expected.parameters["param"])
        assert np.allclose(result.parameters["estimate"], expected.parameters["estimate"])
    mixed = Model.uniform(GDINA(), q_matrix=[[1, 0], [2, 0], [0, 1]], attribute_levels=(3, 2))
    assert permitted_patterns(mixed.with_hierarchy(PAIRS)) == ["00", "10", "20", "21"]


def test_spcdm_is_the_gdina_on_dummy_attributes(data):
    dummies = ["A1", "A2", "B1", "B2"]
    q = pd.DataFrame(
        [[int(a > 0), int(a > 0), int(b > 0), int(b > 0)] for a, b in Q],
        index=[f"item{j + 1}" for j in range(len(Q))],
        columns=dummies,
    )
    dummy_spec = Model.uniform(GDINA(), q_matrix=q).with_hierarchy(
        [("A1", "A2"), ("B1", "B2"), ("A2", "B1")]
    )
    dummy = fit(dummy_spec, data.responses, method=METHOD, se=None)
    result = fit(model(SPCDM()), data.responses, method=METHOD)
    # 5 permitted patterns; an item with both attributes keeps one parameter for each of them.
    assert result.n_params == dummy.n_params == 12 * 3 + 6 * 5 + 4
    assert result.loglik == pytest.approx(dummy.loglik, abs=1e-6)
    assert np.isfinite(result.parameters["se"]).all()
    proportions = dummy.classes.set_index("pattern")["proportion"]
    levels = ["".join("1" * int(x) + "0" * (2 - int(x)) for x in p) for p in PERMITTED]
    ours = result.classes.set_index("pattern")["proportion"]
    assert np.allclose(ours[PERMITTED], proportions[levels], atol=1e-5)
    assert (ours.drop(PERMITTED) == 0).all()
    # Patterns of forbidden classes have no probability.
    probs = result.item_probabilities.query("item == 'item18'").set_index("pattern")["probability"]
    assert list(probs.index[probs.notna()]) == PERMITTED


@pytest.mark.parametrize(
    "item_model", [GDINA(), DINA(), SPCDM(), FAM(), GDM()], ids=lambda m: type(m).__name__
)
def test_loglik_enumerates_the_permitted_classes(data, item_model):
    """The likelihood written as a sum over the permitted classes, from the reported tables."""
    result = fit(model(item_model), data.responses, se=None)
    probs = result.item_probabilities.set_index(["item", "pattern"])["probability"]
    proportions = result.classes.set_index("pattern")["proportion"]
    x = data.responses.to_numpy()
    likelihood = np.zeros(len(x))
    for a, b in itertools.product(range(3), repeat=2):
        if b >= 1 and a < 2:
            continue
        joint = np.full(len(x), proportions[f"{a}{b}"])
        for j, (item, q) in enumerate(zip(data.responses.columns, Q, strict=True)):
            levels = [level for level, required in zip((a, b), q, strict=True) if required]
            if not item_model.uses_levels:
                levels = [
                    int(level >= required) for level, required in zip((a, b), q, strict=True)
                    if required
                ]  # fmt: skip
            p = probs[(item, "".join(map(str, levels)))]
            joint *= np.where(x[:, j] == 1, p, 1 - p)
        likelihood += joint
    assert result.loglik == pytest.approx(np.log(likelihood).sum(), abs=1e-6)


def test_scores_stay_on_permitted_patterns(data):
    result = fit(model(GDINA()), data.responses, se=None)
    for scores in (
        data.attributes,
        result.score(data.responses, method="MAP"),
        result.score(data.responses, method="MLE"),
    ):
        levels = scores.to_numpy()
        assert (levels[levels[:, 1] >= 1, 0] == 2).all()


def test_higher_order_model_is_renormalised():
    """The higher-order proportions are those without a hierarchy over the permitted classes."""
    q = np.vstack([np.eye(3, dtype=int)] * 4 + [2 * np.eye(3, dtype=int)] * 4)
    base = Model.uniform(DINA(), q_matrix=q, attribute_levels=3).with_latent(
        HigherOrder(slopes="equal")
    )
    spec = base.with_hierarchy([("A1>=2", "A2")])
    sample = simulate(spec, 2000, seed=23).responses
    result = fit(spec, sample, se=None)
    estimates = result.latent["estimate"].to_numpy()
    steps, slope = estimates[:-1].reshape(3, 2), estimates[-1]
    nodes = np.linspace(-6, 6, HigherOrder().n_points)
    weights = np.exp(-0.5 * nodes**2)
    levels = np.arange(3)
    expected = []
    for pattern in itertools.product(range(3), repeat=3):
        total = 0.0
        for node, weight in zip(nodes, weights, strict=True):
            for k, level in enumerate(pattern):
                eta = np.exp(
                    levels * slope * node + np.concatenate([[0.0], np.cumsum(steps[k])])
                )  # fmt: skip
                weight = weight * eta[level] / eta.sum()
            total += weight
        expected.append(total if pattern[1] == 0 or pattern[0] == 2 else 0.0)
    assert np.allclose(result.class_probs, np.array(expected) / np.sum(expected), atol=1e-8)


@pytest.mark.slow
def test_recovery():
    spec = model(SPCDM())
    truth = np.zeros(9)
    truth[[0, 3, 6, 7, 8]] = [0.25, 0.2, 0.15, 0.2, 0.2]
    sample = simulate(spec, 20000, class_probs=truth, guessing=0.15, slip=0.1, seed=24)
    result = fit(spec, sample.responses)
    assert np.abs(result.class_probs - truth).max() < 0.02
    permitted = truth > 0
    gap = sample.item_class_probs[:, permitted] - result.item_class_probs[:, permitted]
    assert np.abs(gap).max() < 0.05


@pytest.mark.parametrize(
    ("pairs", "match"),
    [
        ([("A1", "A9>=1")], "Unknown attribute in the hierarchy: A9>=1"),
        ([("A1>=3", "A2")], "level from 1 to 2"),
        ([("A1>=0", "A2")], "level from 1 to 2"),
        ([("A1>=x", "A2")], "level from 1 to 2"),
        ([("A1>=1", "A1>=2")], "own prerequisite"),
    ],
)
def test_invalid_prerequisites(pairs, match):
    with pytest.raises(SpecificationError, match=match):
        model(GDINA(), pairs)


def test_a_level_without_a_permitted_pattern_is_refused(data):
    spec = model(GDINA(), [("A1>=2", "A2"), ("A2", "A1")])
    with pytest.raises(SpecificationError, match="no pattern with level 1 of 'A1'"):
        fit(spec, data.responses)


def test_bayes_net_reads_level_names():
    q = np.vstack([np.eye(2, dtype=int)] * 4)
    spec = Model.uniform(DINA(), q_matrix=q).with_latent(BayesNet(edges=[("A1", "A2")]))
    plain = compile_design(spec.with_hierarchy([("A1", "A2")]))
    named = compile_design(spec.with_hierarchy([("A1>=1", "A2>=1")]))
    assert named.latent_param_names == plain.latent_param_names
    assert np.array_equal(named.latent_design, plain.latent_design)


def test_json_weights_and_score_distribution(data):
    responses = data.responses.iloc[:600]
    spec = model(SPCDM())
    counts = np.random.default_rng(5).integers(0, 4, len(responses))
    weighted = fit(spec, responses, method=METHOD, weights=counts, se=None)
    repeated = fit(spec, responses.loc[responses.index.repeat(counts)], method=METHOD, se=None)
    assert weighted.loglik == pytest.approx(repeated.loglik, abs=1e-6)
    assert (weighted.class_probs[~weighted._design.class_mask] == 0).all()

    restored = FitResult.from_json(weighted.to_json())
    assert restored.spec.prerequisites == spec.prerequisites
    assert restored.is_weighted
    pd.testing.assert_frame_equal(restored.classes, weighted.classes)
    pd.testing.assert_frame_equal(restored.item_probabilities, weighted.item_probabilities)

    by_class = score_distribution(weighted, by_class=True)
    assert list(by_class["pattern"].unique()) == PERMITTED
    table = score_distribution(weighted)
    assert table["probability"].sum() == pytest.approx(1)
    mean = (table["score"] * table["probability"]).sum()
    assert mean == pytest.approx((weighted.item_class_probs @ weighted.class_probs).sum())


def test_vb_and_linking_are_refused(data):
    spec = model(GDINA())
    with pytest.raises(SpecificationError, match="VB does not support polytomous attributes"):
        fit(spec, data.responses, method=VB())
    result = fit(spec, data.responses, se=None)
    with pytest.raises(SpecificationError, match="not available for polytomous attributes"):
        screen_common_items(result, result)
    with pytest.raises(SpecificationError, match="no fixed or equal parameters"):
        fix_common_items(spec, result)
