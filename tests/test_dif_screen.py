"""Anchors of ``dif()`` and DIF screening.

The tests with given anchors, and the anchors of ``"add_sequential"``, are compared with R GDINA
(``benchmarks/compare_dif_screen.py``). The rounds of the schemes are checked against
:meth:`FitResult.dif`, against fits made one by one, and by simulation
(``benchmarks/simulate_dif_screen.py``).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import DINA, EM, VB, Model, Saturated, dif_screen, fit
from flexpydcm._padjust import adjust_p
from flexpydcm.errors import ConvergenceWarning, FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from simulate_dif_screen import Q_MATRIX, one_replication, simulate_groups

REFERENCE = json.loads((Path(__file__).parent / "reference" / "dif_screen.json").read_text())
STATISTICS = ["x2", "df", "p", "adj_p"]


@pytest.fixture(scope="module")
def contaminated():
    """Two groups; items 1-4 have DIF. ``dif()`` also flags items 6 and 7."""
    spec, data, group = simulate_groups(1)
    return spec, data, group, fit(spec, data, group=group)


@pytest.mark.parametrize("test", ["wald", "lr"])
def test_first_round_is_dif(contaminated, test):
    spec, data, group, result = contaminated
    expected = result.dif(data, group=group, test=test, p_adjust="BH")
    screen = dif_screen(spec, data, group=group, test=test)
    assert screen.n_rounds == 1 and screen.converged
    assert np.allclose(screen.table[STATISTICS], expected[STATISTICS], rtol=1e-9)
    assert screen.flagged_items == list(expected.loc[expected["adj_p"] < 0.05, "item"])
    if test == "lr":
        rounds = dif_screen(spec, data, group=group, test=test, scheme="drop_sequential").history
        first = rounds[rounds["round"] == 1]
        assert np.allclose(first[STATISTICS], expected[STATISTICS], rtol=1e-9)


def test_schemes_follow_the_definition(contaminated):
    spec, data, group, _ = contaminated
    truth = ["item1", "item2", "item3", "item4"]
    drop = dif_screen(spec, data, group=group, test="lr", se=None)
    assert set(truth) < set(drop.flagged_items)  # the contaminated anchors flag others too

    add = dif_screen(spec, data, group=group, test="lr", scheme="add_sequential", se=None)
    assert add.flagged_items == truth
    assert add.anchor_items == [f"item{j}" for j in range(5, 11)]
    assert add.fit.spec.free_items == tuple(truth)
    assert "Flagged: item1, item2, item3, item4" in repr(add)
    first, second = (add.history[add.history["round"] == r].set_index("item") for r in (1, 2))
    assert first["retested"].all()
    assert list(second.index[second["retested"]]) == truth
    carried = [name for name in second.index if name not in truth]
    assert (second.loc[carried, "x2"] == first.loc[carried, "x2"]).all()
    # Every row of the table against the final anchors, from fits made one by one.
    for row in add.table.itertuples():
        others = [name for name in truth if name != row.item]
        freed, shared = (
            fit(spec.free_across_groups(items=items), data, group=group, se=None).loglik
            for items in ([*others, row.item], others)
        )
        assert np.isclose(row.x2, 2 * (freed - shared), atol=1e-8)
    assert np.allclose(add.table["adj_p"], adjust_p(add.table["p"].to_numpy(), "BH"))

    sequential = dif_screen(spec, data, group=group, test="lr", scheme="drop_sequential", se=None)
    assert set(sequential.flagged_items) >= set(drop.flagged_items)  # flags are never removed
    last = sequential.history[sequential.history["round"] == sequential.n_rounds]
    assert set(last.loc[~last["retested"], "item"]) == set(sequential.flagged_items)


def test_anchors_of_dif(contaminated):
    spec, data, group, result = contaminated
    anchors = [f"item{j}" for j in range(5, 11)]
    table = result.dif(data, group=group, anchors=anchors, test="lr")
    assert list(table["item"]) == ["item1", "item2", "item3", "item4"]
    screen = dif_screen(spec, data, group=group, anchors=anchors, scheme="add_sequential",
                        test="lr", se=None)  # fmt: skip
    first = screen.history[screen.history["round"] == 1]
    assert np.allclose(table["x2"], first["x2"], rtol=1e-9)
    assert set(anchors) <= set(screen.anchor_items)
    # All items but the tested one as anchors is the default; the Wald test needs one fit.
    others = [name for name in spec.item_names if name != "item1"]
    one = result.dif(data, group=group, items=["item1"], anchors=others)
    assert np.allclose(
        one[STATISTICS], result.dif(data, group=group, items=["item1"])[STATISTICS], rtol=1e-9
    )
    # An anchor can be tested, with the other anchors.
    tested = result.dif(data, group=group, items=["item5"], anchors=anchors, test="lr")
    assert tested["p"][0] > 0.05


@pytest.mark.parametrize("case", ["no_anchors", "anchors"])
def test_anchors_match_gdina(contaminated, case):
    spec, data, group, result = contaminated
    names = list(spec.item_names)
    anchors = names[4:] if case == "anchors" else []
    table = result.dif(data, group=group, items=names, anchors=anchors, test="lr")
    reference = REFERENCE[case]
    assert np.allclose(table["x2"], reference["x2"], atol=1e-2)
    assert np.array_equal(table["df"], reference["df"])
    assert np.allclose(table["p"], reference["p"], atol=2e-3)


def test_purified_anchors_match_gdina(contaminated):
    """GDINA's forward anchor item search ends with the same anchors on these data."""
    spec, data, group, _ = contaminated
    screen = dif_screen(spec, data, group=group, scheme="add_sequential", test="lr",
                        p_adjust="none", se=None)  # fmt: skip
    assert screen.anchor_items == [f"item{j}" for j in REFERENCE["search_anchors"]]
    assert np.allclose(screen.table["x2"], REFERENCE["search"]["x2"], atol=1e-2)


def test_no_anchors_is_a_fit_per_group(contaminated):
    spec, data, group, result = contaminated
    table = result.dif(data, group=group, items=["item1"], anchors=[], test="lr")
    single = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    separate = sum(fit(single, data[group == g], se=None).loglik for g in spec.group_names)
    shared = fit(
        spec.free_across_groups(items=[n for n in spec.item_names if n != "item1"]),
        data, group=group, se=None,
    )  # fmt: skip
    assert np.isclose(table["x2"][0], 2 * (separate - shared.loglik), atol=1e-4)


def test_items_already_free_stay_free(contaminated):
    spec, data, group, _ = contaminated
    screen = dif_screen(
        spec.free_across_groups(items=["item1"]), data, group=group,
        items=["item2", "item5"], test="lr", se=None,
    )  # fmt: skip
    assert list(screen.table["item"]) == ["item2", "item5"]
    assert set(screen.fit.spec.free_items) == {"item1", *screen.flagged_items}
    assert "item1" not in screen.anchor_items


def test_starting_values_are_not_passed_to_the_refits(contaminated):
    """``EM(init=)`` belongs to the given model; the refits free other items."""
    spec, data, group, result = contaminated
    method = EM(init=result)
    started = fit(spec, data, group=group, method=method, se=None)
    options = {"group": group, "items": ["item1"], "anchors": ["item9", "item10"], "test": "lr"}
    table = started.dif(data, **options)
    assert np.allclose(table["x2"], result.dif(data, **options)["x2"], atol=1e-3)
    screens = [
        dif_screen(spec, data, group=group, items=["item1"], test="lr", method=m, se=None)
        for m in (method, None)
    ]
    assert np.allclose(screens[0].table["x2"], screens[1].table["x2"], rtol=1e-9)


def test_max_iter_warns(contaminated):
    spec, data, group, _ = contaminated
    with pytest.warns(ConvergenceWarning, match="did not repeat its flags"):
        screen = dif_screen(
            spec, data, group=group, scheme="add_sequential", test="lr", max_iter=1, se=None
        )
    assert not screen.converged and screen.n_rounds == 1


def test_invalid_wald_is_not_flagged(contaminated):
    spec, data, group, _ = contaminated
    data = data.copy()
    data.loc[group == "reference", "item5"] = 0.0  # at the lower bound in one group
    with pytest.warns(FlexpydcmWarning, match="item5"):
        screen = dif_screen(spec, data, group=group, items=["item5"])
    assert np.isnan(screen.table["x2"][0]) and screen.flagged_items == []


@pytest.mark.slow
def test_purification_restores_the_type_i_error():
    rejected = np.array([one_replication(seed) for seed in range(20)])[:, :, :, 4:].mean(
        axis=(0, 3)
    )
    drop, drop_sequential, add_sequential = rejected  # columns: flags, test in the final model
    assert drop[0] > 0.25
    assert drop_sequential[1] < 0.12
    assert (add_sequential < 0.12).all()


def test_errors(contaminated):
    spec, data, group, result = contaminated
    single = Model.uniform(DINA(), q_matrix=Q_MATRIX)

    def screen(model=spec, **options):
        return dif_screen(model, data, group=group, **options)

    for options, message in (
        ({"model": single}, "multiple-group"),
        ({"scheme": "all_others"}, "scheme="),
        ({"test": "score"}, "test="),
        ({"p_adjust": "fdr"}, "p_adjust="),
        ({"alpha": 1.0}, "alpha"),
        ({"max_iter": 0}, "max_iter"),
        ({"method": VB()}, "only available for EM"),
        ({"items": ["nope"]}, "Unknown items"),
        ({"items": ["item1"], "anchors": ["item1"]}, "both tested and anchors"),
        ({"items": []}, "No item"),
        ({"model": spec.fix(item="item1", intercept=0.2)}, "fixed or equal"),
    ):
        with pytest.raises(SpecificationError, match=message):
            screen(**options)
    with pytest.raises(SpecificationError, match="Unknown items"):
        result.dif(data, group=group, anchors=["nope"])
    with pytest.raises(SpecificationError, match="given as a list"):
        result.dif(data, group=group, anchors="item1")
    freed = fit(
        spec.free_across_groups(items=["item2"]), data, group=group, se=None,
        method=EM(tol=1e-3),
    )  # fmt: skip
    with pytest.raises(SpecificationError, match="already freed across groups cannot be anchors"):
        freed.dif(data, group=group, anchors=["item2"])
    assert spec.latent == Saturated()
