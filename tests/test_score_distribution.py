"""The distribution of the total score, against enumeration and simulated scores.

There is no reference implementation of the whole function: the recursion is compared with the sum
over all response patterns, and the mixture over the classes with the frequencies of simulated
scores.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpydcm import (
    DINA,
    EM,
    FAM,
    GDINA,
    VB,
    Model,
    Saturated,
    fit,
    score_distribution,
    simulate,
)
from flexpydcm.errors import SpecificationError

Q = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]],
    index=[f"q{j}" for j in range(1, 7)],
    columns=["A1", "A2"],
)
QUICK = EM(tol=1e-3)


def enumerate_scores(category_probs, class_probs):
    """Sum of the probabilities of all response patterns, per total score and class."""
    tops = [len(P) for P in category_probs]
    out = np.zeros((sum(tops) - len(tops) + 1, len(class_probs)))
    for pattern in itertools.product(*(range(n) for n in tops)):
        out[sum(pattern)] += np.prod(
            [P[h] for P, h in zip(category_probs, pattern, strict=True)], axis=0
        )
    return out, out @ class_probs


@pytest.fixture(scope="module")
def data():
    spec = Model.uniform(GDINA(), q_matrix=Q)
    return simulate(spec, 800, class_probs=[0.4, 0.1, 0.2, 0.3], seed=1).responses


@pytest.fixture(scope="module")
def result(data):
    return fit(Model.uniform(GDINA(), q_matrix=Q), data, method=QUICK, se=None)


@pytest.mark.parametrize("items", [None, ["q3", "q1", "q6"]])
def test_equals_enumeration(result, items):
    names = list(Q.index) if items is None else items
    P = [result.category_probs.loc[name].to_numpy() for name in names]
    by_class, mixed = enumerate_scores(P, result.class_probs)
    table = score_distribution(result, items=items)
    assert table["score"].tolist() == list(range(len(names) + 1))
    assert np.allclose(table["probability"], mixed, rtol=1e-12, atol=0)
    classes = score_distribution(result, items=items, by_class=True)
    wide = classes.pivot(index="score", columns="pattern", values="probability")
    assert list(wide.columns) == ["00", "01", "10", "11"]
    order = [result.classes["pattern"].tolist().index(p) for p in wide.columns]
    assert np.allclose(wide, by_class[:, order], rtol=1e-12, atol=0)


def test_sequential_items_equal_enumeration():
    index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1), ("c", 1), ("c", 2), ("c", 3)])
    q = pd.DataFrame(Q.to_numpy(), index=index, columns=Q.columns)
    spec = Model.sequential(GDINA(), q_matrix=q)
    responses = simulate(spec, 600, seed=2).responses
    result = fit(spec, responses, method=QUICK, se=None)
    P = [result.category_probs.loc[name].to_numpy() for name in ("a", "b", "c")]
    _, mixed = enumerate_scores(P, result.class_probs)
    table = score_distribution(result)
    assert table["score"].max() == 6
    assert np.allclose(table["probability"], mixed, rtol=1e-12, atol=0)


def test_groups_use_their_own_items_and_proportions(data):
    group = np.repeat(["a", "b"], 400)
    spec = Model.uniform(DINA(), q_matrix=Q).with_groups(a=Saturated(), b=Saturated())
    result = fit(spec.free_across_groups(items=["q2"]), data, group=group, method=QUICK, se=None)
    rows = result._design.item_rows
    for g, name in enumerate(result.groups):
        success = [result.item_class_probs[rows.index((q, None))] for q in Q.index if q != "q2"]
        success.insert(1, result.item_class_probs[rows.index(("q2", name))])
        P = [np.vstack([1 - p, p]) for p in success]
        by_class, mixed = enumerate_scores(P, result.class_probs[g])
        assert np.allclose(score_distribution(result, group=name)["probability"], mixed)
        by_pattern = score_distribution(result, group=name, by_class=True)["probability"]
        assert np.allclose(by_pattern, by_class.T.ravel())
    with pytest.raises(SpecificationError, match="groups a, b"):
        score_distribution(result)


def test_other_models(data):
    """Hierarchies leave out the forbidden classes; VB and polytomous attributes work."""
    spec = Model.uniform(DINA(), q_matrix=Q)
    hierarchy = fit(spec.with_hierarchy([("A1", "A2")]), data, method=QUICK, se=None)
    table = score_distribution(hierarchy, by_class=True)
    assert set(table["pattern"]) == {"00", "10", "11"}
    levels = Model.uniform(FAM(), q_matrix=Q, attribute_levels=[3, 2])
    for result in (
        hierarchy,
        fit(spec, data, method=VB()),
        fit(levels, data, method=EM(max_iter=20), se=None),
    ):
        table = score_distribution(result)
        assert table["probability"].sum() == pytest.approx(1)
        expected = (result.item_class_probs @ result.class_probs).sum()
        assert table["score"] @ table["probability"] == pytest.approx(expected)


def test_frequencies_of_simulated_scores():
    """The scores of new persons follow the distribution of the model that generated them."""
    spec = Model.uniform(GDINA(), q_matrix=pd.concat([Q, Q.add_prefix("r", axis=0)]))
    truth = [0.4, 0.1, 0.2, 0.3]
    big = simulate(spec, 40_000, class_probs=truth, seed=3).responses
    result = fit(spec, big[:20_000], se=None)
    probability = score_distribution(result)["probability"].to_numpy()
    fresh = big[20_000:].sum(axis=1).astype(int)
    counts = np.bincount(fresh, minlength=13)
    # The estimates have an error too, so the statistic is up to twice a chi-square variable.
    x2 = ((counts - 20_000 * probability) ** 2 / (20_000 * probability)).sum() / 2
    assert stats.chi2.sf(x2, 12) > 0.001
    assert np.abs(counts / 20_000 - probability).max() < 0.01


def test_missing_answers_are_not_scored_as_wrong(data):
    """The distribution is that of complete answers."""
    spec = Model.uniform(GDINA(), q_matrix=Q)
    missing = data.mask(np.random.default_rng(4).random(data.shape) < 0.3)
    full, partial = (
        score_distribution(fit(spec, x, method=QUICK, se=None)) for x in (data, missing)
    )
    mean = [x["score"] @ x["probability"] for x in (full, partial)]
    assert mean[0] == pytest.approx(data.sum(axis=1).mean(), abs=1e-3)
    assert mean[1] == pytest.approx(mean[0], abs=0.15)


def test_errors(result, data):
    for options, message in (
        ({"items": ["q1", "q9"]}, "Unknown items in items: q9"),
        ({"items": ["q1", "q1"]}, "each once"),
        ({"items": []}, "at least one"),
        ({"items": "q1"}, "got a str"),
        ({"group": "a"}, "no groups"),
    ):
        with pytest.raises(SpecificationError, match=message):
            score_distribution(result, **options)
    with pytest.raises(SpecificationError, match="needs a FitResult"):
        score_distribution(data)
    mixture = fit(result.spec.with_mixture(2), data, method=QUICK, se=None)
    with pytest.raises(SpecificationError, match="mixture"):
        score_distribution(mixture)
