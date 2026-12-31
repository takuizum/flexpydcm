"""Figures: what is drawn equals the tables of the results.

The mesa plot is also checked against the points of R GDINA 2.13.2 ``plot(Qval(...))``
(``benchmarks/compare_mesa_plot.py``).
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.patches import Ellipse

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
    plotting,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, MissingDependencyError, SpecificationError

REFERENCE = json.loads((Path(__file__).parent / "reference" / "q_validation.json").read_text())
MESA = json.loads((Path(__file__).parent / "reference" / "q_mesa_plot.json").read_text())
RESPONSES = np.array(REFERENCE["responses"], dtype=float)
Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
ITEMS = [f"item{j + 1}" for j in range(len(Q))]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def spec_of(item_model=None):
    return Model.uniform(item_model or GDINA(), q_matrix=Q)


@pytest.fixture(scope="module")
def data():
    return simulate(spec_of(), 500, seed=1).responses


@pytest.fixture(scope="module")
def em(data):
    return fit(spec_of(), data, method=EM(track=True))


@pytest.fixture(scope="module")
def vb(data):
    return fit(spec_of(DINA()), data, method=VB(track=True))


@pytest.fixture(scope="module")
def multigroup(data):
    other = simulate(spec_of(), 500, slip=0.35, seed=2).responses
    both = pd.concat([data, other], ignore_index=True)
    group = np.repeat(["a", "b"], 500)
    spec = spec_of().with_groups(a=Saturated(), b=Saturated()).free_across_groups(items=["item3"])
    return spec, both, group, fit(spec, both, group=group)


@pytest.fixture(scope="module")
def longitudinal():
    spec = spec_of(DINA()).longitudinal(times=["pre", "post"])
    responses = simulate(spec, 500, seed=3).responses
    return spec, responses, fit(spec, responses)


def legend_texts(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def tick_texts(axis):
    return [text.get_text() for text in axis.get_ticklabels()]


def bar_heights(ax):
    return [[patch.get_height() for patch in c.patches] for c in ax.containers]


def test_import_does_not_load_matplotlib():
    code = (
        "import sys, flexpydcm, flexpydcm.plotting; "
        "assert not [m for m in sys.modules if m.startswith('matplotlib')]"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_matplotlib(monkeypatch, em):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(MissingDependencyError, match=r"flexpydcm\[plot\]"):
        plotting.plot_classes(em)


def test_draws_into_given_axes(em):
    _, ax = plt.subplots()
    assert plotting.plot_classes(em, ax=ax) is ax


def test_item_probabilities(em, vb):
    ax = plotting.plot_item_probabilities(em, "item3")
    table = em.item_probabilities.query("item == 'item3'")
    assert np.allclose(ax.lines[0].get_ydata(), table["probability"])
    assert tick_texts(ax.xaxis) == list(table["pattern"])
    assert ax.get_title() == "item3"
    assert not ax.containers[0].has_yerr

    ax = plotting.plot_item_probabilities(vb, "item3")
    table = vb.item_probabilities.query("item == 'item3'")
    (container,) = ax.containers
    assert container.has_yerr
    ends = np.array([segment[:, 1] for segment in container.lines[2][0].get_segments()])
    assert np.allclose(ends[:, 0], table["probability"] - table["sd"])
    assert np.allclose(ends[:, 1], table["probability"] + table["sd"])


def test_item_probabilities_errors(em, longitudinal):
    with pytest.raises(SpecificationError, match="Unknown item"):
        plotting.plot_item_probabilities(em, "nope")
    with pytest.raises(SpecificationError, match="item_probabilities"):
        plotting.plot_item_probabilities(longitudinal[2], "item1")


def test_sequential_steps_are_series():
    q = pd.DataFrame(
        [[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1]],
        columns=["A1", "A2"],
        index=pd.MultiIndex.from_tuples(
            [("i1", 1), ("i1", 2), ("i2", 1), ("i2", 2), ("i3", 1), ("i4", 1)],
            names=["item", "step"],
        ),
    )
    spec = Model.sequential(GDINA(), q_matrix=q)
    responses = simulate(spec, 300, seed=4).responses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        result = fit(spec, responses, se=None)
    ax = plotting.plot_item_probabilities(result, "i1")
    assert legend_texts(ax) == ["step 1", "step 2"]
    table = result.item_probabilities.query("item == 'i1'")
    drawn = np.concatenate([line.get_ydata() for line in ax.lines])
    assert np.allclose(drawn, table["probability"])


def test_classes_and_attributes(em, vb, multigroup, longitudinal):
    ax = plotting.plot_classes(em)
    assert np.allclose(bar_heights(ax)[0], em.classes["proportion"])
    assert tick_texts(ax.xaxis) == list(em.classes["pattern"])
    assert ax.get_legend() is None
    assert ax.get_ylabel() == "proportion"

    ax = plotting.plot_classes(vb)
    (bars,) = [c for c in ax.containers if isinstance(c, BarContainer)]
    ends = np.array([segment[:, 1] for segment in bars.errorbar.lines[2][0].get_segments()])
    assert np.allclose(ends[:, 1] - ends[:, 0], 2 * vb.classes["sd"])

    result = multigroup[3]
    for function, table, value in (
        (plotting.plot_classes, result.classes, "proportion"),
        (plotting.plot_attributes, result.attributes, "prevalence"),
    ):
        ax = function(result)
        assert legend_texts(ax) == ["a", "b"]
        for heights, group in zip(bar_heights(ax), ["a", "b"], strict=True):
            assert np.allclose(heights, table[table["group"] == group][value])

    result = longitudinal[2]
    ax = plotting.plot_attributes(result)
    assert legend_texts(ax) == ["pre", "post"]
    for heights, time in zip(bar_heights(ax), ["pre", "post"], strict=True):
        rows = result.attributes[result.attributes["time"] == time]
        assert np.allclose(heights, rows["prevalence"])


def test_polytomous_attribute_levels():
    spec = Model.uniform(GDINA(), q_matrix=np.array([[1], [2], [1], [2]]), attribute_levels=3)
    responses = simulate(spec, 300, seed=5).responses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        result = fit(spec, responses, se=None)
    ax = plotting.plot_attributes(result)
    assert legend_texts(ax) == ["level 0", "level 1", "level 2"]
    drawn = np.ravel(bar_heights(ax))
    assert np.allclose(drawn, result.attributes["proportion"])
    ax = plotting.plot_profile(result, responses, persons=responses.index[2])
    scores = result.score(responses).iloc[2]
    assert np.allclose(ax.lines[1].get_ydata(), [scores[("A1", 1)]])


def test_profile(data, em, longitudinal):
    scores = em.score(data)
    ax = plotting.plot_profile(em, data)
    assert np.allclose(ax.lines[0].get_ydata(), scores.iloc[0])
    assert tick_texts(ax.xaxis) == ["A1", "A2"]
    ax = plotting.plot_profile(em, data, persons=[data.index[3], data.index[7]])
    assert legend_texts(ax) == [str(data.index[3]), str(data.index[7])]
    assert np.allclose(ax.lines[1].get_ydata(), scores.iloc[7])

    _, responses, result = longitudinal
    ax = plotting.plot_profile(result, responses, persons=responses.index[5])
    row = result.score(responses).iloc[5]
    assert np.allclose(ax.lines[0].get_ydata(), row["pre"])
    assert np.allclose(ax.lines[1].get_ydata(), row["post"])
    assert legend_texts(ax)[1].endswith("time post")

    with pytest.raises(SpecificationError, match="Unknown persons"):
        plotting.plot_profile(em, data, persons=10_000)
    with pytest.raises(SpecificationError, match="scores"):
        plotting.plot_profile(em)


@pytest.mark.parametrize("statistic", ["log_odds_ratio", "correlation"])
def test_item_pair_fit(data, em, statistic):
    ax = plotting.plot_item_pair_fit(em, data, statistic=statistic)
    z = ax.images[0].get_array()
    for row in em.item_pair_fit(data).itertuples():
        j, k = ITEMS.index(row.item_1), ITEMS.index(row.item_2)
        assert z[j, k] == z[k, j] == getattr(row, f"z_{statistic}")
    assert np.all(z.mask[np.diag_indices(len(ITEMS))])
    assert tick_texts(ax.xaxis) == tick_texts(ax.yaxis) == ITEMS
    low, high = ax.images[0].get_clim()
    assert low == -high


def test_dif_probabilities_and_differences(multigroup):
    _, both, group, result = multigroup
    table = result.item_probabilities.query("item == 'item3'")
    by_group = {g: rows["probability"].to_numpy() for g, rows in table.groupby("group")}

    ax = plotting.plot_dif(result, "item3")
    assert legend_texts(ax) == ["a", "b"]
    assert np.allclose(ax.lines[0].get_ydata(), by_group["a"])
    assert np.allclose(ax.lines[1].get_ydata(), by_group["b"])

    ax = plotting.plot_dif(result, "item3", kind="difference")
    assert np.allclose(bar_heights(ax)[0], by_group["b"] - by_group["a"])
    ax = plotting.plot_dif(result, "item3", kind="difference", reference="b")
    assert np.allclose(bar_heights(ax)[0], by_group["a"] - by_group["b"])

    shared = spec_of().with_groups(a=Saturated(), b=Saturated())
    base = fit(shared, both, group=group)
    dif = base.dif(both, group=group, items=["item3"], test="lr")
    ax = plotting.plot_dif(result, "item3", dif=dif)
    assert f"x2 = {dif['x2'][0]:.2f}" in ax.get_title()
    with pytest.raises(SpecificationError, match="free across groups"):
        plotting.plot_dif(base, "item3")
    with pytest.raises(SpecificationError, match="free across groups"):
        plotting.plot_dif(result, "item1")
    with pytest.raises(SpecificationError, match="reference group"):
        plotting.plot_dif(result, "item3", kind="difference", reference="c")


def drawn_effects(ax):
    """Signed (bars) and unsigned (markers) differences, focal groups x items."""
    markers = [line.get_ydata() for line in ax.lines if line.get_marker() == "D"]
    return np.array(bar_heights(ax)), np.array(markers)


def effects_of(table, column, level="item"):
    rows = table[table["level"] == level]
    return np.array([g[column].to_numpy() for _, g in rows.groupby("group", sort=False)])


def test_dif_effects_equal_the_table(data):
    group = np.repeat(["a", "b", "c"], [200, 150, 150])
    spec = spec_of().with_groups(a=Saturated(), b=Saturated(), c=Saturated())
    result = fit(spec.free_across_groups(items=["item3", "item5"]), data, group=group, se=None)

    # Default: the items free across groups, one series per focal group.
    ax = plotting.plot_dif_effects(result)
    table = dif_effect_sizes(result, items=["item3", "item5"])
    signed, unsigned = drawn_effects(ax)
    assert np.array_equal(signed, effects_of(table, "signed_difference"))
    assert np.array_equal(unsigned, effects_of(table, "unsigned_difference"))
    assert tick_texts(ax.xaxis) == ["item3", "item5"]
    assert legend_texts(ax) == ["b: signed", "c: signed", "b: unsigned", "c: unsigned"]
    assert "focal - a" in ax.get_ylabel()

    # Options are those of the table.
    ax = plotting.plot_dif_effects(result, ["item5", "item1"], focal="c", weights="reference")
    table = dif_effect_sizes(result, items=["item5", "item1"], focal="c", weights="reference")
    signed, unsigned = drawn_effects(ax)
    assert np.array_equal(signed, effects_of(table, "signed_difference"))
    assert np.array_equal(unsigned, effects_of(table, "unsigned_difference"))
    assert tick_texts(ax.xaxis) == ["item5", "item1"]

    given = plt.figure().add_subplot()
    ax = plotting.plot_dif_effects(result, level="test", ax=given)
    assert ax is given
    signed, unsigned = drawn_effects(ax)
    table = dif_effect_sizes(result)
    assert np.array_equal(signed, effects_of(table, "signed_difference", "test"))
    assert np.array_equal(unsigned, effects_of(table, "unsigned_difference", "test"))

    with pytest.raises(SpecificationError, match="Unknown level"):
        plotting.plot_dif_effects(result, level="all")
    with pytest.raises(SpecificationError, match="Unknown items"):
        plotting.plot_dif_effects(result, ["nope"])


def test_dif_effects_of_a_screening_and_of_shared_items(multigroup):
    _, both, group, _ = multigroup
    spec = spec_of().with_groups(a=Saturated(), b=Saturated())
    shared = fit(spec, both, group=group, se=None)
    with pytest.raises(SpecificationError, match="shared across groups"):
        plotting.plot_dif_effects(shared)
    assert not np.any(drawn_effects(plotting.plot_dif_effects(shared, ["item3"])))

    screen = dif_screen(spec, both, group=group, items=["item3"], test="lr", alpha=0.9999)
    assert screen.flagged_items == ["item3"]
    ax = plotting.plot_dif_effects(screen)
    assert tick_texts(ax.xaxis) == ["item3"]
    expected = dif_effect_sizes(screen, items=["item3"])
    assert np.array_equal(drawn_effects(ax)[0], effects_of(expected, "signed_difference"))


@pytest.fixture(scope="module")
def validation():
    spec = Model.uniform(GDINA(), q_matrix=np.array(REFERENCE["wrong_q"]))
    return fit(spec, RESPONSES, method=EM(tol=1e-9), se=None).validate_q_matrix(RESPONSES)


@pytest.mark.parametrize("kind", ["best", "all"])
def test_mesa_plot_matches_gdina(validation, kind):
    for j, theirs in enumerate(MESA[kind]):
        ax = plotting.plot_q_validation(validation, f"item{j + 1}", kind=kind)
        pattern, pvaf = tick_texts(ax.xaxis), ax.lines[0].get_ydata()
        # The values are those of the table; theirs differ by the two EMs' convergence.
        assert np.allclose(pvaf, theirs["pvaf"], rtol=1e-3, atol=1e-6)
        # Candidates whose PVAF agree to that precision may swap places.
        if np.all(np.diff(theirs["pvaf"]) > 1e-3 * np.array(theirs["pvaf"][1:])):
            assert pattern == theirs["pattern"]
        fitted = ax.collections[0]
        assert isinstance(fitted, PathCollection)
        original = "".join(map(str, REFERENCE["wrong_q"][j]))
        if original in pattern:
            assert fitted.get_label() == "fitted q-vector"
            assert fitted.get_offsets()[0][0] == pattern.index(original)
        plt.close("all")


def test_mesa_plot_marks(validation):
    ax = plotting.plot_q_validation(validation, "item1")
    labels = tick_texts(ax.xaxis)
    marks = {c.get_label(): labels[int(c.get_offsets()[0][0])] for c in ax.collections}
    assert marks == {"fitted q-vector": "110", "suggested q-vector": "100"}
    assert "cutoff 0.95" in legend_texts(ax)
    table = validation.pvaf.query("item == 'item1'").set_index("pattern")["pvaf"]
    assert np.allclose(ax.lines[0].get_ydata()[1:], table.loc[labels[1:]])
    ax = plotting.plot_q_validation(validation, "item1", kind="all", n_q_vectors=3)
    assert np.allclose(ax.lines[0].get_ydata(), np.sort(table)[-3:])
    with pytest.raises(SpecificationError, match="step"):
        plotting.plot_q_validation(validation, "item1", step=1)


def test_transitions(longitudinal, em):
    _, _, result = longitudinal
    ax = plotting.plot_transitions(result)
    matrix = ax.images[0].get_array()
    expected = result.transitions["probability"].to_numpy().reshape(4, 4)
    assert np.allclose(matrix, expected)
    assert tick_texts(ax.xaxis) == list(result.transitions["from"][::4])
    assert ax.get_ylabel() == "state at pre"
    assert ax.texts[1].get_text() == f"{expected[0, 1]:.2f}"

    ax = plotting.plot_transitions(result, attribute="A2")
    table = result.attribute_transitions.query("attribute == 'A2'")
    assert np.allclose(ax.images[0].get_array(), table["probability"].to_numpy().reshape(2, 2))
    assert ax.get_title() == "A2"

    with pytest.raises(SpecificationError, match="from time"):
        plotting.plot_transitions(result, from_time="post")
    with pytest.raises(SpecificationError, match="transitions"):
        plotting.plot_transitions(em)


@pytest.mark.parametrize(("name", "objective"), [("em", "loglik"), ("vb", "elbo")])
def test_history(request, name, objective):
    result = request.getfixturevalue(name)
    for source in (result, result.history):
        ax = plotting.plot_history(source)
        assert np.allclose(ax.lines[0].get_ydata(), result.history.trace[objective])
        assert ax.get_ylabel() == objective


def test_history_needs_tracking(data):
    with pytest.raises(SpecificationError, match="track=True"):
        plotting.plot_history(fit(spec_of(), data, se=None))


def test_parameter_ellipses(em):
    ax = plotting.plot_parameter_ellipses(em, items=["item3"], radii=(2.0,))
    free = em.free_parameters
    rows = free[(free["item"] == "item3") & free["param"].isin(["intercept", "A1"])]
    index = list(rows.index)
    center = rows["estimate"].to_numpy()
    (ellipse,) = [p for p in ax.patches if isinstance(p, Ellipse)]
    assert np.allclose(ellipse.center, center)
    # Points on the drawn ellipse are at Mahalanobis distance r under the block of vcov.
    theta = np.radians(ellipse.angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = np.linspace(0, 2 * np.pi, 9)
    local = np.stack([ellipse.width / 2 * np.cos(t), ellipse.height / 2 * np.sin(t)])
    offsets = rotation @ local
    precision = np.linalg.inv(em.vcov[np.ix_(index, index)])
    assert np.allclose(np.einsum("it,ij,jt->t", offsets, precision, offsets), 4.0)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("intercept", "A1")
    assert legend_texts(ax) == ["r = 2 (86%)"]


def test_parameter_ellipses_items_and_groups(em, multigroup):
    ax = plotting.plot_parameter_ellipses(em)
    # Items requiring A1.
    assert [t.get_text() for t in ax.texts] == ["item1", "item3", "item4", "item6"]
    ax = plotting.plot_parameter_ellipses(multigroup[3], items="item3", labels=False)
    assert legend_texts(ax)[:2] == ["a", "b"]
    parameters = multigroup[3].parameters.query("item == 'item3' and param in ['intercept', 'A1']")
    drawn = np.concatenate([c.get_offsets() for c in ax.collections])
    assert np.allclose(drawn.ravel(), parameters["estimate"])


def test_parameter_ellipses_errors(data, em, vb):
    with pytest.raises(SpecificationError, match="covariance"):
        plotting.plot_parameter_ellipses(vb)
    with pytest.raises(SpecificationError, match="covariance"):
        plotting.plot_parameter_ellipses(fit(spec_of(), data, se=None))
    with pytest.raises(SpecificationError, match="item2"):
        plotting.plot_parameter_ellipses(em, items=["item2"])
    with pytest.raises(SpecificationError, match="radii"):
        plotting.plot_parameter_ellipses(em, radii=())
    with pytest.raises(SpecificationError, match="different"):
        plotting.plot_parameter_ellipses(em, x="A1", y="A1")
