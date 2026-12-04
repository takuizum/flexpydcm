"""Classification accuracy and consistency, checked against R CDM 8.3.14 and GDINA 2.13.2.

The reference file is written by ``benchmarks/compare_classification.py --write-reference``.
CDM shrinks the class proportions by 1e-7, hence the tolerance against CDM.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import DINA, VB, ClassificationAccuracy, Model, fit, simulate
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_classification import our_statistics

REFERENCE = json.loads((Path(__file__).parent / "reference" / "classification.json").read_text())
CASES = {"dina": "responses", "gdina": "responses", "dina_missing": "responses_missing"}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("method", ["MAP", "MLE"])
def test_matches_cdm(name, method):
    cdm = REFERENCE[name]["cdm"]
    responses = np.array(REFERENCE[CASES[name]], dtype=float)
    accuracy, consistency, attr_accuracy, attr_consistency, _, _ = our_statistics(
        np.array(cdm["item_class_probs"]), np.array(cdm["class_probs"]), responses, method
    )
    rows = [f"{method}_patt"] + [f"{method}_V{k + 1}" for k in range(3)]
    index = [cdm["statistic"].index(row) for row in rows]
    assert np.allclose(np.r_[accuracy, attr_accuracy], np.array(cdm["pa"])[index], atol=2e-6)
    assert np.allclose(np.r_[consistency, attr_consistency], np.array(cdm["pc"])[index], atol=2e-6)


@pytest.mark.parametrize("name", CASES)
def test_matches_gdina(name):
    gdina = REFERENCE[name]["gdina"]
    responses = np.array(REFERENCE[CASES[name]], dtype=float)
    accuracy, _, attr_accuracy, _, class_accuracy, _ = our_statistics(
        np.array(gdina["item_class_probs"]), np.array(gdina["class_probs"]), responses, "MAP"
    )
    assert np.isclose(accuracy, gdina["tau"], atol=1e-8)
    assert np.allclose(attr_accuracy, gdina["tau_k"], atol=1e-8)
    assert np.allclose(class_accuracy, gdina["tau_l"], atol=1e-8)


def test_estimates_follow_simulated_truth(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    sim = simulate(spec, 20000, guessing=0.2, slip=0.15, seed=4)
    result = fit(spec, sim.responses, se=None)
    accuracy = result.classification_accuracy(sim.responses)
    assert isinstance(accuracy, ClassificationAccuracy)
    estimated = result.score(sim.responses, method="MAP").to_numpy()
    truth = sim.attributes.to_numpy()
    assert np.isclose(
        accuracy.patterns["accuracy"].iloc[0], (estimated == truth).all(axis=1).mean(), atol=0.01
    )
    assert np.allclose(
        accuracy.attributes["accuracy"], (estimated == truth).mean(axis=0), atol=0.01
    )
    # Consistency: agreement of two independent classifications of the same persons.
    patterns = result._design.patterns
    classes = (truth[:, None, :] == patterns[None]).all(axis=2).argmax(axis=1)
    rng = np.random.default_rng(5)
    again = rng.random((len(truth), spec.n_items)) < sim.item_class_probs[:, classes].T
    second = result.score(again.astype(float), method="MAP").to_numpy()
    assert np.isclose(
        accuracy.patterns["consistency"].iloc[0],
        (estimated == second).all(axis=1).mean(),
        atol=0.01,
    )
    confusion = accuracy.confusion.to_numpy()
    assert np.allclose(confusion.sum(axis=1), 1)
    assert np.allclose(np.diag(confusion), accuracy.classes["accuracy"])


def test_perfect_items_classify_perfectly(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 2000, guessing=0.001, slip=0.001, seed=2).responses
    result = fit(spec, data, se=None)
    accuracy = result.classification_accuracy(data, method="MLE")
    assert accuracy.patterns[["accuracy", "consistency"]].min(axis=None) > 0.99
    assert accuracy.attributes[["accuracy", "consistency"]].min(axis=None) > 0.99


def test_hierarchy_missing_data_and_vb(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_hierarchy([("A1", "A2")])
    data = simulate(spec, 1500, seed=3).responses
    data = data.mask(np.random.default_rng(0).random(data.shape) < 0.1)
    result = fit(spec, data, se=None)
    accuracy = result.classification_accuracy(data)
    excluded = ~result._design.class_mask
    assert accuracy.classes.loc[excluded, "accuracy"].isna().all()
    assert accuracy.classes.loc[~excluded, "accuracy"].notna().all()
    assert 0 < accuracy.patterns["consistency"].iloc[0] <= 1
    assert "accuracy" in repr(accuracy)
    vb = fit(spec, data, method=VB())
    vb_accuracy = vb.classification_accuracy(data)
    assert (
        abs(vb_accuracy.patterns["accuracy"].iloc[0] - accuracy.patterns["accuracy"].iloc[0]) < 0.02
    )


def test_unknown_method(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 200, seed=1).responses
    with pytest.raises(SpecificationError, match="method"):
        fit(spec, data, se=None).classification_accuracy(data, method="EAP")
