"""Polytomous attributes: pG-DINA (G-DINA family) and the GDM.

Fits are checked against R GDINA ``GDINA`` (pG-DINA, Chen & de la Torre, 2013) and CDM ``gdm``
(``irtmodel = "2PL"``, ``skillspace = "full"``; von Davier, 2008) on simulated data, which the
reference file includes; it is written by ``benchmarks/compare_polytomous.py
--write-reference``. CDM's EM stops at lower local maxima of the GDM, so those cases check the
likelihood at CDM's estimates, the gradient at flexpydcm's, and CDM with the slopes fixed at
flexpydcm's estimates.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, GDINA, GDM, LLM, VB, Model, fit, simulate
from flexpydcm.errors import SpecificationError
from flexpydcm.latent import LogLinear

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_polytomous import (
    EXACT_CASES,
    GDM_CASES,
    build_cases,
    case_data,
    differences,
    our_fit,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "polytomous.json").read_text())
CASES = build_cases(REFERENCE["data"])
Q = np.array([[1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1], [1, 2], [2, 2], [2, 1], [1, 2]])


@pytest.mark.parametrize("name", EXACT_CASES)
def test_pgdina_matches_gdina(name):
    r = REFERENCE["results"][name]
    result = our_fit(name, CASES[name])
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, CASES[name])
    assert abs(diff["loglik"]) < 1e-6
    assert diff["item_params"] < 1e-6
    assert diff["class_probs"] < 1e-6
    assert diff["levels"] < 1e-6


@pytest.mark.parametrize("name", GDM_CASES)
def test_gdm_against_cdm(name):
    """CDM stops at a lower maximum; with flexpydcm's slopes fixed it reaches flexpydcm's."""
    r = REFERENCE["results"][name]
    result = our_fit(name, CASES[name])
    assert result.n_params == r["npar"]
    diff = differences(name, r, CASES[name])
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["loglik"] > 0.1
    assert diff["gradient"] < 1e-3
    assert diff["anchor"] < 1e-4


def test_misspecified_gdm():
    """The same likelihood as CDM at its estimates, and EM started there does not go down.

    (A GDM item on one polytomous attribute once took the closed-form M-step of a two-group
    item, which is not the maximum for levels, and EM went down from CDM's estimates.)
    CDM with flexpydcm's slopes fixed reaches flexpydcm's maximum.
    """
    name = "gdm_misspecified"
    diff = differences(name, REFERENCE["results"][name], CASES[name])
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["stationary"] > -1e-6
    assert diff["anchor"] < 1e-4


def test_multi_start_passes_cdm():
    """From the default start EM stops 11 below CDM; 20 starts reach a maximum 6.4 above."""
    name = "gdm_misspecified"
    spec, responses = case_data(CASES[name])
    method = EM(tol=1e-8, max_iter=20000, probability_bound=1e-10, n_starts=20, seed=1)
    result = fit(spec, responses, method=method, se=None)
    assert result.converged
    assert result.loglik > REFERENCE["results"][name]["loglik"] + 6
    starts = result.starts
    assert len(starts) == 20
    assert starts["selected"].sum() == 1
    assert result.loglik == pytest.approx(starts["loglik"].max())
    assert starts["loglik"].notna().sum() == method.n_refine


@pytest.fixture(scope="module")
def simulated():
    spec = Model.uniform(GDINA(), q_matrix=Q, attribute_levels=3)
    return spec, simulate(spec, n_persons=1000, guessing=0.15, slip=0.15, seed=3)


def test_classes_and_tables(simulated):
    spec, data = simulated
    assert spec.levels == (3, 3)
    assert spec.n_classes == 9
    result = fit(spec, data.responses)
    assert list(result.classes["pattern"]) == ["00", "01", "02", "10", "11", "12", "20", "21", "22"]
    attributes = result.attributes
    assert list(attributes.columns) == ["attribute", "level", "proportion"]
    assert np.allclose(attributes.groupby("attribute")["proportion"].sum(), 1)
    assert "A1>=2" in set(result.parameters["param"])
    eap = result.score(data.responses)
    assert eap.columns.names == ["attribute", "level"]
    assert np.allclose(eap.T.groupby(level="attribute").sum(), 1)
    levels = result.score(data.responses, method="MAP")
    assert set(np.unique(levels.to_numpy())) <= {0, 1, 2}
    assert (levels.to_numpy() == data.attributes.to_numpy()).mean() > 0.6
    assert "level proportions of A1" in result.summary()


def test_binary_levels_are_the_binary_model():
    q = (Q > 0).astype(int)
    spec = Model.uniform(GDINA(), q_matrix=q)
    data = simulate(spec, n_persons=500, guessing=0.2, slip=0.2, seed=4).responses
    two = Model.uniform(GDINA(), q_matrix=q, attribute_levels=2)
    assert two.attribute_levels == ()
    assert not two.has_polytomous_attributes
    # A third level that no item requires cannot be told apart from the second.
    method = EM(tol=1e-10, max_iter=5000)
    three = fit(Model.uniform(GDINA(), q_matrix=q, attribute_levels=3), data, method=method)
    assert three.loglik == pytest.approx(fit(spec, data, method=method).loglik, abs=1e-6)


def test_gdm_on_binary_attributes_is_the_llm():
    q = (Q > 0).astype(int)
    spec = Model.uniform(LLM(), q_matrix=q)
    data = simulate(spec, n_persons=800, guessing=0.2, slip=0.2, seed=5).responses
    method = EM(tol=1e-10, max_iter=5000)
    llm = fit(spec, data, method=method)
    gdm = fit(Model.uniform(GDM(), q_matrix=q), data, method=method)
    assert gdm.loglik == pytest.approx(llm.loglik, abs=1e-6)
    assert np.allclose(gdm.parameters["estimate"], llm.parameters["estimate"], atol=1e-4)


def test_gdm_uses_levels(simulated):
    """A GDM item's effects multiply the levels; parameters keep the attribute names."""
    spec = Model.uniform(GDM(), q_matrix=(Q > 0).astype(int), attribute_levels=3)
    data = simulate(spec, n_persons=1500, guessing=0.15, slip=0.15, seed=6)
    result = fit(spec, data.responses)
    assert result.converged
    assert set(result.parameters["param"]) == {"intercept", "A1", "A2"}
    probs = result.item_probabilities
    first = probs[probs["item"] == "item1"]
    assert list(first["pattern"]) == ["0", "1", "2"]
    logits = np.log(first["probability"] / (1 - first["probability"])).to_numpy()
    assert logits[2] - logits[1] == pytest.approx(logits[1] - logits[0])


def test_mixed_item_models(simulated):
    spec = Model.from_items(
        {f"item{j + 1}": DINA() if j % 2 else GDM() for j in range(len(Q))},
        q_matrix=Q,
        attribute_levels=(3, 3),
    )
    result = fit(spec, simulated[1].responses)
    assert result.converged
    # classes, DINA items, GDM items with one and with two attributes
    assert result.n_params == 8 + 5 * 2 + 2 * 2 + 3 * 3


@pytest.mark.parametrize(
    ("q", "levels", "match"),
    [
        (Q, None, "must be binary for binary attributes"),
        (Q, 2, "must be binary for binary attributes"),
        (Q, (3, 1), "integer >= 2"),
        (np.array([[3, 0], [0, 1]]), 3, "exceeds the highest level of A1"),
        (np.array([[1.5, 0], [0, 1]]), 3, "required levels"),
    ],
)
def test_invalid_levels(q, levels, match):
    with pytest.raises(SpecificationError, match=match):
        Model.uniform(GDINA(), q_matrix=q, attribute_levels=levels)


def test_unsupported_features(simulated):
    spec, data = simulated
    with pytest.raises(SpecificationError, match="Polytomous attributes"):
        spec.with_hierarchy([("A1", "A2")])
    with pytest.raises(SpecificationError, match="Polytomous attributes"):
        spec.with_latent(LogLinear(max_order=1))
    with pytest.raises(SpecificationError, match="monotone"):
        Model.uniform(GDINA(monotone=True), q_matrix=Q, attribute_levels=3)
    with pytest.raises(SpecificationError, match="VB does not support polytomous"):
        fit(spec, data.responses, method=VB())
    result = fit(spec, data.responses)
    for method in (result.m2, result.item_fit, result.classification_accuracy, result.person_fit):
        with pytest.raises(SpecificationError, match="polytomous attributes"):
            method(data.responses)
    with pytest.raises(SpecificationError, match="polytomous attributes"):
        result.item_model_tests()
    with pytest.raises(SpecificationError, match="polytomous attributes"):
        result.validate_q_matrix(data.responses)


def test_response_data_frame_columns(simulated):
    spec, data = simulated
    responses = pd.DataFrame(data.responses.to_numpy(), columns=list(spec.item_names))
    assert fit(spec, responses).loglik == pytest.approx(fit(spec, data.responses).loglik)
