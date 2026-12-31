"""Equating of total scores.

The reference file is written by ``benchmarks/compare_equating.py --write-reference`` (R equate
2.0.9). Local equating has no reference implementation: it is compared with exact rational
arithmetic and checked by the properties that define it and by the conclusions of a simulation
study.
"""

import json
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    VB,
    Model,
    Saturated,
    equate_observed_scores,
    fit,
    score_distribution,
    simulate,
)
from flexpydcm._equating import equipercentile, lord_wingersky, percentile_rank
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_equating import POPULATIONS, equate_populations, fit_forms
from simulate_local_equating import CONDITIONS, replication, summary

CASES = json.loads((Path(__file__).parent / "reference" / "equating.json").read_text())["cases"]


@pytest.fixture(scope="module")
def fits():
    return fit_forms()


@pytest.mark.parametrize("case", list(CASES))
def test_matches_r_equate(case):
    r = CASES[case]
    ours = equipercentile(np.array(r["new"]), np.array(r["old"]))
    assert np.allclose(ours, r["equated"], rtol=0, atol=1e-7)


def test_populations(fits):
    """The distributions that are equated mix the classes of both populations."""
    results = equate_populations(fits)
    by_class = [
        score_distribution(fits[form], by_class=True)
        .pivot(index="score", columns="pattern", values="probability")
        .to_numpy()
        for form in ("new", "old")
    ]
    for name, w in (("new", 1.0), ("old", 0.0), ("synthetic", 0.3)):
        result = results[name]
        assert result.synthetic_weight == w
        pi = w * fits["new"].class_probs + (1 - w) * fits["old"].class_probs
        order = np.argsort(fits["new"].classes["pattern"])
        for table, P in zip(
            (result.new_distribution, result.old_distribution), by_class, strict=True
        ):
            assert np.allclose(table["probability"], P @ pi[order], rtol=1e-12)
        assert np.allclose(result.table["equated"], CASES[name]["equated"], atol=1e-4)
    assert set(POPULATIONS) == set(results)
    assert "weight of new 0.3): 12 items to 15 items" in repr(results["synthetic"])


def exact_equipercentile(f, g):
    """The definition in rational arithmetic, for distributions without zeros."""
    out = []
    for x in range(len(f)):
        p = sum(f[:x], Fraction(0)) + f[x] / 2
        y, below = 0, Fraction(0)
        while below + g[y] < p:
            below += g[y]
            y += 1
        out.append(float((p - below) / g[y] + y - Fraction(1, 2)))
    return np.array(out)


def test_tails_against_rational_arithmetic():
    """In one class the upper tail is far below the rounding of 1."""

    def distribution(success):
        out = [Fraction(1)]
        for p in success:
            q = Fraction(p)
            lower, upper = [*(v * (1 - q) for v in out), Fraction(0)], [Fraction(0), *out]
            out = [a + q * b for a, b in zip(lower, upper, strict=True)]
        return out

    new = [0.01 + 0.002 * j for j in range(30)]
    old = [0.02 + 0.001 * j for j in range(25)]
    f, g = (lord_wingersky([np.array([[1 - p], [p]]) for p in s])[:, 0] for s in (new, old))
    exact = [distribution(s) for s in (new, old)]
    assert f[-1] < 1e-30
    assert np.allclose(f, [float(v) for v in exact[0]], rtol=1e-12, atol=0)
    assert np.allclose(equipercentile(f, g), exact_equipercentile(*exact), rtol=0, atol=1e-9)


def test_flat_percentile_ranks_use_the_midpoint():
    """Where no old score has probability, every score between has the same percentile rank."""
    # P(0) = 0.5 is reached by the old form from 0.5 to 2.5.
    assert equipercentile(np.array([1.0]), np.array([0.5, 0.0, 0.0, 0.5])) == pytest.approx([1.5])


@pytest.mark.parametrize("method", ["equipercentile", "local"])
def test_a_form_equates_to_itself(fits, method):
    result = equate_observed_scores(fits["new"], fits["new"], method=method)
    assert np.allclose(result.table["equated"], result.table["score"], atol=1e-9)


def test_local_equating_within_the_classes(fits):
    """One equipercentile transformation per class, which one for everybody does not replace."""
    result = equate_observed_scores(fits["new"], fits["old"], method="local")
    assert result.synthetic_weight is None
    everybody = equate_observed_scores(fits["new"], fits["old"]).table["equated"].to_numpy()
    distance = {"local": [], "one": []}
    for pattern, table in result.table.groupby("pattern"):
        f, g = (
            d.loc[d["pattern"] == pattern, "probability"].to_numpy()
            for d in (result.new_distribution, result.old_distribution)
        )
        equated = table["equated"].to_numpy()
        assert np.allclose(equated, equipercentile(f, g))
        assert (np.diff(equated) > 0).all()
        # Same percentile rank on the old form, interpolated between its limits y - 0.5, y + 0.5.
        limits = np.arange(len(g) + 1) - 0.5
        ranks = np.interp(equated, limits, np.concatenate([[0], np.cumsum(g)]))
        assert np.allclose(ranks, percentile_rank(f), atol=1e-12)
        mean = g @ np.arange(len(g))
        distance["local"].append(abs(f @ equated - mean))
        distance["one"].append(abs(f @ everybody - mean))
    assert max(distance["local"]) < 0.05
    assert max(distance["one"]) > 2 * max(distance["local"])


def test_equity_within_the_classes():
    """Equity (van der Linden, 2002, Eq. 6): e(X) is distributed as Y, for continuous scores."""
    rng = np.random.default_rng(1)
    new, old = (rng.uniform(0.1, 0.9, n) for n in (12, 15))
    f, g = (lord_wingersky([np.array([[1 - p], [p]]) for p in s])[:, 0] for s in (new, old))
    # Scores spread evenly over [x - 0.5, x + 0.5): x is any point there, not only an integer.
    points = rng.choice(len(f), 200_000, p=f) + rng.uniform(-0.5, 0.5, 200_000)
    limits_new, limits_old = np.arange(len(f) + 1) - 0.5, np.arange(len(g) + 1) - 0.5
    F, G = (np.concatenate([[0], np.cumsum(p)]) for p in (f, g))
    equated = np.interp(np.interp(points, limits_new, F), G, limits_old)
    counts = np.bincount(np.floor(equated + 0.5).astype(int), minlength=len(g))
    assert np.allclose(counts / len(points), g, atol=5e-3)
    # The kernel is this function at the integer scores.
    at_scores = np.interp(np.interp(np.arange(len(f)), limits_new, F), G, limits_old)
    assert np.allclose(equipercentile(f, g), at_scores, atol=1e-8)


def test_one_fit_of_both_forms_and_other_models():
    """Forms with common items in one two-group fit; VB; attributes that differ."""
    q = pd.DataFrame([[1, 0], [0, 1], [1, 1]] * 4, columns=["A1", "A2"])
    q.index = [f"q{j}" for j in range(12)]
    forms = {"a": list(q.index[:8]), "b": list(q.index[4:])}
    spec = Model.uniform(DINA(), q_matrix=q)
    parts = [
        simulate(Model.uniform(DINA(), q_matrix=q.loc[items]), 500, seed=s).responses
        for s, items in enumerate(forms.values())
    ]
    data = pd.concat(parts, ignore_index=True)[list(q.index)]
    both = fit(
        spec.with_groups(a=Saturated(), b=Saturated()),
        data,
        group=np.repeat(["a", "b"], 500),
        se=None,
    )
    options = {"new_items": forms["b"], "old_items": forms["a"]}
    groups = {"new_group": "b", "old_group": "a"}
    result = equate_observed_scores(
        both, both, **options, **groups, population="synthetic", synthetic_weight=0.5
    )
    f = score_distribution(both, items=forms["b"], group="b")["probability"]
    g = score_distribution(both, items=forms["b"], group="a")["probability"]
    assert np.allclose(result.new_distribution["probability"], (f + g) / 2)
    assert result.new_items == tuple(forms["b"])
    with pytest.raises(SpecificationError, match="with new_group"):
        equate_observed_scores(both, both, **options)

    vb = fit(Model.uniform(DINA(), q_matrix=q.loc[forms["a"]]), parts[0], method=VB())
    table = equate_observed_scores(vb, vb, method="local").table
    assert np.allclose(table["equated"], table["score"], atol=1e-9)
    swapped = Model.uniform(DINA(), q_matrix=q.loc[forms["a"]].rename(columns={"A1": "B1"}))
    with pytest.raises(SpecificationError, match="same attributes"):
        equate_observed_scores(vb, fit(swapped, parts[0], se=None))
    ordered = Model.uniform(DINA(), q_matrix=q.loc[forms["a"]]).with_hierarchy([("A1", "A2")])
    with pytest.raises(SpecificationError, match="same attribute hierarchy"):
        equate_observed_scores(vb, fit(ordered, parts[0], se=None))


def equate_q_matrices(new, old, hierarchy=(), levels=None, **options):
    """Local equating of two forms with the given Q-matrices; returns the warnings."""
    results = []
    for seed, rows in enumerate((new, old)):
        q = pd.DataFrame(rows, columns=["A1", "A2", "A3"][: len(rows[0])])
        spec = Model.uniform(DINA(), q_matrix=q, attribute_levels=levels)
        spec = spec.with_hierarchy(hierarchy) if hierarchy else spec
        data = simulate(spec, 300, seed=seed).responses
        results.append(fit(spec, data, method=EM(max_iter=20), se=None))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        equate_observed_scores(*results, **{"method": "local", **options})
    return [w for w in caught if issubclass(w.category, FlexpydcmWarning)]


SINGLE = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
PAIRS = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.parametrize(
    ("new", "old", "hierarchy"),
    [
        (PAIRS, PAIRS[::-1], ()),  # the same items in another order, though not sufficient
        (SINGLE + PAIRS, SINGLE * 3, ()),  # both sufficient
        # A1 -> A2 -> A3: rows with and without the prerequisites are the same
        (SINGLE, [[1, 0, 0], [1, 1, 0], [1, 1, 1]], [("A1", "A2"), ("A2", "A3")]),
        (SINGLE * 2, [[1, 0, 0], [1, 1, 0], [1, 1, 1]], [("A1", "A2"), ("A2", "A3")]),
    ],
)
def test_no_warning_for_equal_or_sufficient_q_matrices(new, old, hierarchy):
    assert not equate_q_matrices(new, old, hierarchy)


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_warning_for_an_insufficient_q_matrix():
    """The Q-matrices differ and one lacks a row of the reachability matrix."""
    lacking = [*SINGLE[:2], *PAIRS]
    (warning,) = equate_q_matrices(SINGLE + PAIRS, lacking)
    assert "in the old form for A3." in str(warning.message)
    assert "new form" not in str(warning.message)
    assert warning.filename == __file__
    (both,) = equate_q_matrices(lacking, PAIRS)
    assert "the new form for A3 and in the old form for A1, A2, A3." in str(both.message)
    # Only the selected items count, and only for local equating.
    selected = equate_q_matrices(SINGLE + PAIRS, SINGLE + PAIRS, new_items=["0", "3", "4", "5"])
    assert "the new form for A2, A3." in str(selected[0].message)
    assert not equate_q_matrices(SINGLE + PAIRS, lacking, method="equipercentile")
    # A1 -> A2: an item for A3 and A1 is not the row of A3, which has no prerequisite.
    (ordered,) = equate_q_matrices(SINGLE, [*SINGLE[:2], [1, 0, 1]], [("A1", "A2")])
    assert "the old form for A3." in str(ordered.message)
    # One row per level of a polytomous attribute
    levels = [[1, 0], [2, 0], [0, 1]]
    assert not equate_q_matrices(levels, [*levels, [1, 1]], levels=[3, 2])
    (level,) = equate_q_matrices(levels, [[1, 0], [0, 1], [2, 1]], levels=[3, 2])
    assert "the old form for A1>=2." in str(level.message)


def test_errors(fits):
    new, old = fits["new"], fits["old"]
    for options, message in (
        ({"method": "linear"}, "Unknown method"),
        ({"population": "both"}, "Unknown population"),
        ({"population": "synthetic"}, "synthetic_weight is needed"),
        ({"synthetic_weight": 0.5}, "only used there"),
        ({"population": "synthetic", "synthetic_weight": 1.5}, r"in \[0, 1\]"),
        ({"method": "local", "population": "old"}, "only used with method='equipercentile'"),
        ({"new_items": ["old1"]}, "Unknown items in new_items: old1"),
        ({"old_group": "a"}, "old_group is given"),
    ):
        with pytest.raises(SpecificationError, match=message):
            equate_observed_scores(new, old, **options)


@pytest.mark.slow
def test_conclusions_of_xin_and_zhang():
    """Bias given the pattern under the conditions of Xin and Zhang (2015), not their numbers.

    ``benchmarks/simulate_local_equating.py`` says what had to be chosen, such as the Q-matrix.
    """
    bias = {
        name: pd.DataFrame([summary(replication(*CONDITIONS[name], seed=s)) for s in range(5)])
        for name in (
            "equivalent groups, N=10000",
            "new low, old medium, N=10000",
            "new high, old low, N=10000",
            "equivalent groups, N=10000, 10% errors",
        )
    }
    clean, *unequal, errors = bias.values()
    for result in (clean, *unequal):
        assert result["local"].mean() < 0.75 * result["equipercentile"].mean()
        assert result["local"].mean() < 0.1
    assert errors["local"].mean() > 2 * clean["local"].mean()
