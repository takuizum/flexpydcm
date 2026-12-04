"""Item fit statistics, checked against R GDINA 2.13.2 ``itemfit()``.

The reference file is written by ``benchmarks/compare_item_fit.py --write-reference``. GDINA
simulates 4e6 persons to approximate the model-implied values, which flexpydcm computes
exactly; the tolerances on those values are several simulation standard errors.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import DINA, DINO, VB, Model, fit, simulate
from flexpydcm._itemfit import item_fit_tables
from flexpydcm._padjust import adjust_p
from flexpydcm.errors import SpecificationError

REFERENCE = json.loads((Path(__file__).parent / "reference" / "item_fit.json").read_text())


@pytest.mark.parametrize("model", ["DINA", "GDINA"])
def test_matches_gdina_at_its_estimates(model):
    r = REFERENCE[model]
    responses = np.array(REFERENCE["responses"], dtype=float)
    ours = item_fit_tables(
        np.array(r["item_class_probs"]),
        np.array(r["class_probs"]),
        responses,
        np.ones_like(responses),
        p_adjust="holm",
    )
    exact = [
        (ours.items["proportion"], r["p"]["observed.p"]),
        (ours.pairs["correlation"], r["r"]["observed.r"]),
        (ours.pairs["log_odds_ratio"], r["logOR"]["observed.logOR"]),
    ]
    for mine, theirs in exact:
        assert np.allclose(mine, theirs, rtol=0, atol=1e-10)
    simulated = [
        (ours.items["expected_proportion"], r["p"]["expected.p"], 2e-3),
        (ours.pairs["expected_correlation"], r["r"]["expected.r"], 3e-3),
        (ours.pairs["expected_log_odds_ratio"], r["logOR"]["expected.logOR"], 1.5e-2),
        (np.abs(ours.items["z_proportion"]), r["p"]["zstat"], 0.15),
        (np.abs(ours.pairs["z_correlation"]), r["r"]["zstat"], 0.15),
        (np.abs(ours.pairs["z_log_odds_ratio"]), r["logOR"]["zstat"], 0.15),
        (ours.items["max_z_correlation"], np.array(r["max"])[:, 2], 0.15),
        (ours.items["max_z_log_odds_ratio"], np.array(r["max"])[:, 5], 0.15),
    ]
    for mine, theirs, tolerance in simulated:
        assert np.allclose(mine, theirs, rtol=0, atol=tolerance)
    # With the same z the p-values and their adjustment follow R exactly.
    adjusted = adjust_p(np.array(r["r"]["unadj.pvalue"]), "holm")
    assert np.allclose(adjusted, r["r"]["test.adj.pvalue"], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("method", ["holm", "BH"])
def test_p_adjust_matches_r(method):
    adjusted = adjust_p(np.array(REFERENCE["p_values"]), method)
    assert np.allclose(adjusted, REFERENCE["p_adjust"][method], rtol=1e-12, atol=0)


def brute_force_expectations(P, class_probs, j, k):
    """Model-implied correlation and log odds ratio of a pair from all response patterns."""
    cells = {}
    for a, b in itertools.product([0, 1], repeat=2):
        pj = P[j] if a else 1 - P[j]
        pk = P[k] if b else 1 - P[k]
        cells[a, b] = float((pj * pk) @ class_probs)
    p_j = cells[1, 0] + cells[1, 1]
    p_k = cells[0, 1] + cells[1, 1]
    correlation = (cells[1, 1] - p_j * p_k) / np.sqrt(p_j * (1 - p_j) * p_k * (1 - p_k))
    log_odds_ratio = np.log(cells[1, 1] * cells[0, 0] / (cells[1, 0] * cells[0, 1]))
    return correlation, log_odds_ratio


def test_expectations_against_brute_force():
    rng = np.random.default_rng(1)
    P = rng.uniform(0.1, 0.9, size=(4, 4))
    class_probs = rng.dirichlet(np.ones(4))
    responses = rng.integers(0, 2, size=(50, 4)).astype(float)
    tables = item_fit_tables(P, class_probs, responses, np.ones_like(responses), p_adjust="none")
    for index, (j, k) in enumerate(zip(tables.first_item, tables.second_item, strict=True)):
        correlation, log_odds_ratio = brute_force_expectations(P, class_probs, j, k)
        assert np.isclose(tables.pairs["expected_correlation"][index], correlation)
        assert np.isclose(tables.pairs["expected_log_odds_ratio"][index], log_odds_ratio)


def test_tables_with_missing_responses(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 1500, seed=3).responses
    data = data.mask(np.random.default_rng(2).random(data.shape) < 0.2)
    result = fit(spec, data, se=None)
    items = result.item_fit(data)
    pairs = result.item_pair_fit(data, p_adjust="BH")
    assert list(items["item"]) == list(spec.item_names)
    assert items.notna().all(axis=None)
    observed = data.notna().to_numpy().astype(int)
    together = observed.T @ observed
    first = [spec.item_names.index(name) for name in pairs["item_1"]]
    second = [spec.item_names.index(name) for name in pairs["item_2"]]
    assert np.array_equal(pairs["n"], together[first, second])
    assert len(pairs) == 14 * 13 // 2
    assert np.allclose(items["proportion"], data.mean(), atol=1e-12)


def test_local_dependence_is_detected(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 2000, guessing=0.15, slip=0.1, seed=5).responses
    data["item14"] = data["item13"]  # a copied item violates local independence
    result = fit(spec, data, se=None)
    pairs = result.item_pair_fit(data)
    worst = pairs.loc[pairs["z_correlation"].abs().idxmax()]
    assert {worst["item_1"], worst["item_2"]} == {"item13", "item14"}
    assert worst["adj_p_correlation"] < 1e-6
    # The duplicated pair has empty cells, so its log odds ratio is not defined.
    assert np.isnan(worst["log_odds_ratio"])


def test_well_specified_model_fits(q_matrix):
    spec = Model.uniform(DINO(), q_matrix=q_matrix)
    data = simulate(spec, 3000, seed=6).responses
    items = fit(spec, data, se=None).item_fit(data)
    assert (items["adj_p_max_z_correlation"] > 0.01).all()
    assert (items["p_proportion"] > 0.01).all()


def test_errors(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 300, seed=1).responses
    result = fit(spec, data, se=None)
    with pytest.raises(SpecificationError, match="p_adjust"):
        result.item_fit(data, p_adjust="bonferroni")
    with pytest.raises(SpecificationError, match="p_adjust"):
        adjust_p(np.array([0.1]), "fdr")
    assert not hasattr(fit(spec, data, method=VB()), "item_fit")
