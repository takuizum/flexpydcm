"""``link_abilities()`` with polytomous attributes (adjacent-category logits).

The reference file is written by ``benchmarks/compare_polytomous_ability_linking.py
--write-reference`` (R plink 1.5-1: Haebara and Stocking-Lord constants of generalised partial
credit items, rounded to 6 decimals, without standard errors). The minimum distance method and the
standard errors are compared with a direct minimisation, exact transformations and numerical
derivatives; the coverage is simulated by ``benchmarks/simulate_polytomous_ability_linking.py``.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from flexpydcm import EM, chain_ability_links, fit, link_abilities, simulate
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous_ability_linking import (
    ATTRIBUTES,
    LEVELS,
    SLOPES,
    STEPS,
    class_probs,
    fit_forms,
    form,
)

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "polytomous_ability_linking.json").read_text()
)
METHODS = ("minimum_distance", "haebara", "stocking_lord")
OF_STEP = np.repeat(np.arange(4), [top - 1 for top in LEVELS])
"""Attribute of every intercept."""
T = len(OF_STEP)
N = T + 4


@pytest.fixture(scope="module")
def forms():
    return fit_forms()


def with_latent(result, params):
    return replace(result, _latent_params=np.asarray(params, dtype=float))


def transformed(result, A, B):
    """The parameters of the population whose ability is N(B, A^2) on the scale of ``result``."""
    d, a = np.split(result._latent_params, [T])
    return with_latent(result, np.concatenate([d + B * a[OF_STEP], A * a]))


@pytest.mark.parametrize(
    ("chosen", "method"), [(c, m) for c, methods in REFERENCE.items() for m in methods]
)
def test_matches_plink(forms, chosen, method):
    link = link_abilities(*forms, attributes=ATTRIBUTES[chosen], method=method)
    expected = REFERENCE[chosen][method]
    assert pytest.approx(expected["A"], abs=2e-6) == link.A
    assert pytest.approx(expected["B"], abs=2e-6) == link.B


def test_minimum_distance_over_all_parameters(forms):
    """Profiling out the common parameters gives the minimum over them and (A, B)."""
    source, target = forms
    link = link_abilities(source, target)
    precision = [np.linalg.inv(f.vcov[-N:, -N:]) for f in forms]

    def distance(z):
        d, a, A, B = z[:T], z[T:N], z[N], z[N + 1]
        r = [
            source._latent_params - np.concatenate([d + B * a[OF_STEP], A * a]),
            target._latent_params - np.concatenate([d, a]),
        ]
        return sum(x @ P @ x for x, P in zip(r, precision, strict=True))

    start = np.concatenate([target._latent_params, [1.0, 0.0]])
    found = minimize(distance, start, method="BFGS", options={"gtol": 1e-7})
    assert link.x2 == pytest.approx(found.fun, abs=1e-6)
    assert np.allclose([link.A, link.B], found.x[N:], atol=1e-5)
    assert link.df == N - 2


@pytest.mark.parametrize("method", METHODS)
def test_exact_transformations(forms, method):
    target = forms[1]
    source = transformed(target, 1.3, -0.7)
    link = link_abilities(source, target, method=method)
    assert np.allclose([link.A, link.B], [1.3, -0.7], atol=1e-7)
    table = link.attributes
    assert np.allclose(table["difference"], 0, atol=1e-6)
    assert table["attribute"].tolist() == [f"A{k + 1}" for k in OF_STEP] + ["A1", "A2", "A3", "A4"]
    assert table["level"].iloc[:T].tolist() == [1, 2, 1, 1, 2, 3, 1, 2]
    assert table["level"].iloc[T:].isna().all()
    # The attributes are found by name, whatever their order; binary ones alone have no level.
    some = link_abilities(source, target, attributes=["A3", "A1"], method=method)
    assert np.allclose([some.A, some.B], [1.3, -0.7], atol=1e-7)
    assert some.attributes["level"].iloc[:5].tolist() == [1, 2, 3, 1, 2]
    alone = link_abilities(source, target, attributes=["A2"], method="minimum_distance")
    assert "level" not in alone.attributes
    middle = transformed(target, 0.8, 0.4)
    chain = chain_ability_links([source, middle, target], method=method)
    assert np.allclose(chain.table[["A", "B"]], [[1.3, -0.7], [0.8, 0.4], [1, 0]], atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_standard_errors_are_the_delta_method(forms, method):
    link = link_abilities(*forms, method=method)
    step, total = 1e-5, np.zeros((2, 2))
    for which, result in enumerate(forms):
        columns = []
        for k in range(N):
            ends = []
            for sign in (1, -1):
                params = result._latent_params.copy()
                params[k] += sign * step
                moved = [*forms]
                moved[which] = with_latent(result, params)
                x = link_abilities(*moved, method=method)
                ends.append([x.A, x.B])
            columns.append((np.array(ends[0]) - ends[1]) / (2 * step))
        D = np.array(columns).T
        total += D @ result.vcov[-N:, -N:] @ D.T
    assert np.allclose(link.vcov, total, rtol=1e-4)


@pytest.mark.parametrize("slopes", ["equal", "fixed"])
def test_constrained_slopes(slopes):
    slope = {"equal": 1.4, "fixed": 1.0}[slopes]
    levels, steps = LEVELS[:3], STEPS[:3]
    fits = []
    for seed, (name, mean) in enumerate([("s", 0.5), ("t", 0.0)]):
        spec = form(levels, name, slopes=slopes)
        proportions = class_probs(levels, steps, np.full(3, slope), mean, 1.0)
        data = simulate(spec, 2000, class_probs=proportions, seed=seed).responses
        fits.append(fit(spec, data, method=EM(tol=1e-8)))
    for method in METHODS:
        link = link_abilities(*fits, method=method)
        assert abs(link.B - 0.5) < 3 * link.B_se
        assert abs(link.A - 1.0) <= 3 * link.A_se
        assert link.df == 5
        assert (link.A_se == 0) == (slopes == "fixed")


def test_different_levels_are_rejected(forms):
    spec = form((3, 3, 4), "u")
    data = simulate(
        spec, 500, class_probs=class_probs((3, 3, 4), [[0, 0]] * 2 + [[0] * 3], SLOPES[:3], 0, 1)
    )
    other = fit(spec, data.responses, method=EM(max_iter=200), se="opg")
    with pytest.raises(SpecificationError, match="different numbers of levels of A2"):
        link_abilities(forms[0], other)
