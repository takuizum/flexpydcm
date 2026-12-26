"""``dif_effect_sizes()``: checked against values calculated by hand, not against R."""

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    Model,
    Saturated,
    dif_effect_sizes,
    dif_screen,
    fit,
    simulate,
)
from flexpydcm._dif import difference_summary
from flexpydcm.errors import SpecificationError

SIZES = ["signed_difference", "unsigned_difference", "maximum_difference"]
Q_MATRIX = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
METHOD = EM(tol=1e-5)


def grouped_data(spec, names, n_persons=300):
    """Responses of groups that differ in the attributes and in the guessing of item 1."""
    frames = []
    for g in range(len(names)):
        guessing = np.full(len(spec.items), 0.2)
        guessing[0] += 0.15 * g
        weights = np.array([4 - g, 2, 2, 2 + g], dtype=float)
        frames.append(
            simulate(spec, n_persons, guessing=guessing, slip=0.15,
                     class_probs=weights / weights.sum(), seed=g).responses
        )  # fmt: skip
    return pd.concat(frames, ignore_index=True), np.repeat(names, n_persons)


@pytest.fixture(scope="module")
def three_groups():
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    data, group = grouped_data(spec, ["a", "b", "c"])
    spec = spec.with_groups(a=Saturated(), b=Saturated(), c=Saturated())
    spec = spec.free_across_groups(items=["item1", "item3"])
    return data, group, fit(spec, data, group=group, method=METHOD, se=None)


def test_summary_by_hand():
    # 0.1(-0.2) + 0.2(-0.1) + 0.3(0.1) + 0.4(0.05) = 0.01; absolute: 0.09.
    sizes = difference_summary(
        np.array([-0.2, -0.1, 0.1, 0.05, 0.9]), np.array([0.1, 0.2, 0.3, 0.4, 0.0])
    )
    # The last class has no persons, so its difference is not the largest one.
    assert np.allclose(list(sizes.values()), [0.01, 0.09, -0.2])


def test_formula_from_the_parameters(three_groups):
    """DINA by hand: D is the difference in guessing, plus that of the effect for masters."""
    _, _, result = three_groups
    table = dif_effect_sizes(result)
    assert list(table.columns) == ["group", "level", "item", *SIZES]
    assert list(table["group"]) == ["b"] * 7 + ["c"] * 7
    params = result.parameters.set_index(["item", "group", "param"])["estimate"].sort_index(
        level=[0, 1], sort_remaining=False
    )
    classes = result.classes.set_index(["group", "pattern"])["proportion"]
    for focal in ("b", "c"):
        rows = table[table["group"] == focal].set_index("item")
        pi = {pattern: classes[focal, pattern] for pattern in ("00", "10", "01", "11")}
        test = dict.fromkeys(pi, 0.0)
        for item, mastering in (("item1", ("10", "11")), ("item3", ("11",))):
            guessing, effect = (
                params.loc[item, focal].iloc[k] - params.loc[item, "a"].iloc[k] for k in (0, 1)
            )
            d = {c: guessing + effect * (c in mastering) for c in pi}
            assert np.allclose(
                rows.loc[item, SIZES].to_numpy(dtype=float),
                [
                    sum(pi[c] * d[c] for c in pi),
                    sum(pi[c] * abs(d[c]) for c in pi),
                    max(d.values(), key=abs),
                ],
            )
            test = {c: test[c] + d[c] for c in pi}
        assert (rows.loc[["item2", "item4", "item5", "item6"], SIZES] == 0.0).all(axis=None)
        assert np.allclose(
            rows.loc["test", SIZES].to_numpy(dtype=float),
            [
                sum(pi[c] * test[c] for c in pi),
                sum(pi[c] * abs(test[c]) for c in pi),
                max(test.values(), key=abs),
            ],
        )
    assert list(table.loc[table["level"] == "test", "item"]) == ["test", "test"]


def test_options(three_groups):
    _, _, result = three_groups
    table = dif_effect_sizes(result)
    one = dif_effect_sizes(result, focal="c", items=["item3"])
    assert list(one["item"]) == ["item3", "test"]
    expected = table[(table["group"] == "c") & (table["item"] == "item3")][SIZES].to_numpy()
    assert np.allclose(one[SIZES], np.repeat(expected, 2, axis=0))
    difference = result.item_class_probs[result._design.item_source == 0]
    reference = dif_effect_sizes(result, focal="b", items=["item1"], weights="reference")
    assert np.isclose(
        reference["signed_difference"][0],
        result.class_probs[0] @ (difference[1] - difference[0]),
    )


def test_sequential_items_use_the_expected_score():
    index = pd.MultiIndex.from_tuples(
        [("item1", 1), ("item1", 2), *((f"item{j}", 1) for j in range(2, 7))],
        names=["item", "step"],
    )
    q = pd.DataFrame(
        [[1, 0], [0, 1], [0, 1], [1, 1], [1, 0], [0, 1], [1, 0]], index, columns=["A1", "A2"]
    )
    spec = Model.sequential(GDINA(), q_matrix=q)
    data, group = grouped_data(spec, ["a", "b"], 500)
    spec = spec.with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item1"])
    result = fit(spec, data, group=group, method=METHOD, se=None)
    table = dif_effect_sizes(result)
    assert list(table["item"]) == [*(f"item{j}" for j in range(1, 7)), "test"]
    design = result._design
    score = []
    for g in range(2):
        first, second = (
            result.item_class_probs[
                (design.item_source == 0) & (design.item_group == g) & (design.item_step == h)
            ][0]
            for h in (1, 2)
        )
        # E = 1 P(X = 1) + 2 P(X = 2)
        score.append(first * (1 - second) + 2 * first * second)
    d = score[1] - score[0]
    pi = result.class_probs[1]
    assert np.allclose(
        table.loc[0, SIZES].to_numpy(dtype=float), [pi @ d, pi @ abs(d), d[abs(d).argmax()]]
    )


def test_screen_result(three_groups):
    data, group, _ = three_groups
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX).with_groups(
        a=Saturated(), b=Saturated(), c=Saturated()
    )
    screen = dif_screen(
        spec, data, group=group, items=["item1"], test="lr", method=METHOD, se=None
    )  # fmt: skip
    assert screen.flagged_items == ["item1"]
    pd.testing.assert_frame_equal(dif_effect_sizes(screen), dif_effect_sizes(screen.fit))


def test_errors(three_groups):
    data, _, result = three_groups
    for options, message in (
        ({"focal": "a"}, "other than the reference 'a'"),
        ({"focal": ["b", "x"]}, "got x"),
        ({"focal": []}, "got none"),
        ({"items": ["nope"]}, "Unknown items: nope"),
        ({"items": "item1"}, "given as a list"),
        ({"items": []}, "No item"),
        ({"weights": "pooled"}, "weights="),
    ):
        with pytest.raises(SpecificationError, match=message):
            dif_effect_sizes(result, **options)
    single = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    with pytest.raises(SpecificationError, match="multiple-group"):
        dif_effect_sizes(fit(single, data, method=EM(tol=1e-2), se=None))
    with pytest.raises(SpecificationError, match="VBFitResult"):
        dif_effect_sizes(fit(single, data, method=VB(tol=1e-2)))
