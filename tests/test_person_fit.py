"""Person fit: appropriateness tests checked against R CDM 8.3.14, and l_z by brute force.

The reference file is written by ``benchmarks/compare_person_fit.py --write-reference``.
R GDINA and CDM do not compute l_z, so it is checked only against the formula.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, VB, Model, Saturated, fit, simulate
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_person_fit import CASES, case, differences

REFERENCE = json.loads((Path(__file__).parent / "reference" / "person_fit.json").read_text())


@pytest.mark.parametrize("name", CASES)
def test_appropriateness_matches_cdm(name):
    diff = differences(name, REFERENCE["cases"][name])
    assert diff["loglik"] < 1e-9  # the same person log-likelihood function
    assert diff["gap"] > -1e-10  # our maximum is never below CDM's
    assert diff["higher"] < 0.1  # CDM stops at a lower stationary point for a few persons
    # Elsewhere they agree up to CDM's finite differences (h = 1e-6, null at h / 2).
    assert diff["rho"] < 1e-5
    assert diff["x2"] < 2e-4
    assert diff["p"] < 2e-5


def numpy_person_loglik(rho, x, w, probs, class_probs, target):
    """log L_i(rho) for one person, without JAX."""
    mixed = (1 - rho) * np.clip(probs, 1e-10, 1 - 1e-10) + rho * target
    right, wrong = (w * x).astype(bool), (w * (1 - x)).astype(bool)
    with np.errstate(divide="ignore"):
        per_class = np.log(mixed[right]).sum(axis=0) + np.log1p(-mixed[wrong]).sum(axis=0)
        return float(np.log(np.exp(per_class) @ class_probs))  # -inf where impossible


@pytest.fixture(scope="module")
def dina_fit():
    q_matrix = np.tile([[1, 0], [0, 1], [1, 1]], (7, 1))  # 21 items
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 400, guessing=0.15, slip=0.1, seed=11).responses.astype(float)
    data.iloc[::7, 2] = np.nan
    return fit(spec, data, se=None), data


@pytest.mark.slow
def test_maximum_against_dense_grid(dina_fit):
    result, data = dina_fit
    table = result.person_fit(data)
    grid = np.linspace(0, 1, 20001)
    values = data.to_numpy()
    w = (~np.isnan(values)).astype(float)
    x = np.nan_to_num(values)
    for kind, target in (("high", 1.0), ("low", 0.0)):
        for i in range(0, 400, 13):
            curve = np.array(
                [
                    numpy_person_loglik(r, x[i], w[i], result.item_class_probs,
                                        result.class_probs, target)
                    for r in grid
                ]
            )  # fmt: skip
            best = curve.max()
            null = curve[0]
            assert abs(table[f"rho_{kind}"].iloc[i] - grid[curve.argmax()]) < 1e-3
            assert table[f"x2_{kind}"].iloc[i] == pytest.approx(2 * (best - null), abs=1e-6)


def test_lz_brute_force(dina_fit):
    result, data = dina_fit
    table = result.person_fit(data, method="MLE")
    patterns = result._design.patterns
    profiles = result.score(data, method="MLE").to_numpy()
    for i in range(0, 400, 17):
        c = int(np.flatnonzero((patterns == profiles[i]).all(axis=1))[0])
        p = np.clip(result.item_class_probs[:, c], 1e-10, 1 - 1e-10)
        answered = ~np.isnan(data.iloc[i].to_numpy())
        x, p = data.iloc[i].to_numpy()[answered], p[answered]
        l0 = sum(np.log(pj) if xj == 1 else np.log(1 - pj) for xj, pj in zip(x, p, strict=True))
        mean = sum(pj * np.log(pj) + (1 - pj) * np.log(1 - pj) for pj in p)
        var = sum(pj * (1 - pj) * np.log(pj / (1 - pj)) ** 2 for pj in p)
        assert table["lz"].iloc[i] == pytest.approx((l0 - mean) / np.sqrt(var), abs=1e-10)


def test_flags_aberrant_persons(dina_fit):
    result, data = dina_fit
    data = data.copy()
    nonmasters = np.flatnonzero(result.score(data, method="MAP").sum(axis=1).to_numpy() == 0)
    masters = np.flatnonzero(result.score(data, method="MAP").sum(axis=1).to_numpy() == 2)
    cheaters, careless = nonmasters[:10], masters[:10]
    data.iloc[cheaters] = 1.0  # non-masters who answer everything correctly
    # Masters who miss every other item: about half of each item type, which no class
    # explains but a master answering at random does.
    data.iloc[careless, ::2] = 0.0
    table = result.person_fit(data)
    assert (table["p_high"].iloc[cheaters] < 0.01).all()
    assert (table["p_low"].iloc[careless] < 0.05).all()
    assert table["p_low"].iloc[careless].median() < 0.01
    assert (table["rho_high"].iloc[cheaters] > 0.5).all()
    assert table["p_lz"].iloc[careless].median() < 0.05
    assert list(table.columns) == [
        "lz", "p_lz",
        "rho_high", "se_rho_high", "x2_high", "p_high",
        "rho_low", "se_rho_low", "x2_low", "p_low",
    ]  # fmt: skip
    assert table.index.equals(data.index)


def test_vb_and_errors(dina_fit):
    result, data = dina_fit
    vb = fit(result.spec, data, method=VB())
    table = vb.person_fit(data)
    assert np.isfinite(table["x2_high"]).all() and np.isfinite(table["lz"]).all()
    with pytest.raises(SpecificationError, match="method"):
        result.person_fit(data, method="EAP")
    grouped = result.spec.with_groups(a=Saturated(), b=Saturated())
    two = fit(grouped, data, group=np.repeat(["a", "b"], 200), se=None)
    with pytest.raises(SpecificationError, match="multiple-group"):
        two.person_fit(data)


def test_case_data():
    result, responses = case("ecpe_gdina_missing")
    assert isinstance(responses, pd.DataFrame)
    assert 0.04 < responses.isna().mean().mean() < 0.06
    assert result.converged
