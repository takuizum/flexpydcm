"""Sequential models for polytomous responses (``Model.sequential``).

Fits are checked against R GDINA 2.13.2 ``sequential = TRUE`` on its ``sim21seqDINA`` data,
which the reference file includes; it is written by ``benchmarks/compare_sequential.py
--write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from flexpydcm import DINA, EM, GDINA, VB, Model, fit, simulate
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_sequential import CASES, differences, our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "sequential.json").read_text())
DATA = REFERENCE["data"]


@pytest.mark.parametrize("name", list(CASES))
def test_matches_gdina(name):
    r = REFERENCE["cases"][name]
    result = our_fit(name, DATA)
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, DATA)
    assert abs(diff["loglik"]) < 1e-6
    assert diff["category_probs"] < 1e-5
    assert diff["class_probs"] < 1e-5
    assert diff["mastery"] < 1e-5
    if CASES[name][2]:
        assert diff["se"] < 1e-3


Q_MATRIX = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [0, 1], [1, 0], [1, 1], [0, 1], [1, 0]],
    index=pd.MultiIndex.from_tuples(
        [("a", 1), ("a", 2), ("b", 1), ("c", 1), ("c", 2), ("c", 3), ("d", 1), ("e", 1)],
        names=["item", "step"],
    ),
    columns=["A1", "A2"],
)


@pytest.fixture(scope="module")
def small():
    spec = Model.sequential(GDINA(), q_matrix=Q_MATRIX)
    data = simulate(spec, 600, guessing=0.2, slip=0.15, seed=5)
    responses = data.responses.copy()
    responses.iloc[::9, 2] = np.nan
    return spec, data, responses, fit(spec, responses, se=None)


def test_simulated_responses(small):
    spec, data, _, _ = small
    assert list(data.responses.columns) == ["a", "b", "c", "d", "e"]
    assert spec.max_scores == (2, 1, 3, 1, 1)
    for item, highest in zip(spec.response_items, spec.max_scores, strict=True):
        assert set(np.unique(data.responses[item])) == set(range(highest + 1))


def test_likelihood_of_the_categories(small):
    """The virtual-item likelihood equals the likelihood of the observed categories."""
    spec, _, responses, result = small
    probs = result.category_probs
    values = responses.to_numpy()
    terms = np.zeros((len(values), spec.n_classes))
    for j, item in enumerate(spec.response_items):
        observed = ~np.isnan(values[:, j])
        rows = probs.loc[item].to_numpy()[values[observed, j].astype(int)]
        terms[observed] += np.log(rows)
    loglik = logsumexp(terms + np.log(result.class_probs), axis=1).sum()
    assert loglik == pytest.approx(result.loglik, abs=1e-8)
    assert np.allclose(probs.groupby(level="item").sum().to_numpy(), 1)


def test_tables(small):
    _, _, _, result = small
    parameters = result.parameters
    assert list(parameters.columns[:3]) == ["item", "step", "param"]
    assert parameters.loc[parameters["item"] == "c", "step"].unique().tolist() == [1, 2, 3]
    assert list(result.item_probabilities.columns[:3]) == ["item", "step", "pattern"]
    assert result.category_probs.index.names == ["item", "category"]
    assert len(result.category_probs) == 3 + 2 + 4 + 2 + 2
    free = result.free_parameters
    assert free.loc[free["block"] == "item", "step"].notna().all()


def test_one_step_items_are_binary_items():
    q_matrix = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    responses = simulate(spec, 400, seed=2).responses
    indexed = pd.DataFrame(
        q_matrix,
        index=pd.MultiIndex.from_tuples([(name, 1) for name in spec.item_names]),
        columns=spec.attribute_names,
    )
    binary = fit(spec, responses, method=EM(tol=1e-10))
    sequential = fit(Model.sequential(DINA(), q_matrix=indexed), responses, method=EM(tol=1e-10))
    assert sequential.loglik == pytest.approx(binary.loglik, abs=1e-10)
    assert np.allclose(sequential.parameters["se"], binary.parameters["se"])


def test_item_models_per_item(small):
    _, _, responses, _ = small
    models = {"a": GDINA(), "b": DINA(), "c": GDINA(), "d": DINA(), "e": DINA()}
    result = fit(Model.sequential(models, q_matrix=Q_MATRIX), responses, se=None)
    steps = result.parameters.groupby(["item", "step"]).size()
    assert steps.loc[("b", 1)] == 2 and steps.loc[("c", 3)] == 4
    with pytest.raises(SpecificationError, match="same names"):
        Model.sequential({"a": GDINA()}, q_matrix=Q_MATRIX)


def test_errors(small):
    spec, _, responses, result = small
    with pytest.raises(SpecificationError, match="indexed by"):
        Model.sequential(GDINA(), q_matrix=Q_MATRIX.reset_index(drop=True))
    bad = Q_MATRIX.rename(index={3: 4}, level="step")
    with pytest.raises(SpecificationError, match="must be 1, 2"):
        Model.sequential(GDINA(), q_matrix=bad)
    out_of_range = responses.copy()
    out_of_range.iloc[0, 1] = 2  # b has one step
    with pytest.raises(SpecificationError, match="not so for b"):
        fit(spec, out_of_range)
    with pytest.raises(SpecificationError, match="VB"):
        fit(spec, responses, method=VB())
    for method in ("fix", "equal_across_items", "free_across_groups"):
        with pytest.raises(SpecificationError, match="sequential"):
            if method == "fix":
                spec.fix(item="a", intercept=0.2)
            elif method == "equal_across_items":
                spec.equal_across_items(items=["a", "b"], params=["intercept"])
            else:
                spec.free_across_groups(items=["a"])
    for call in (
        result.item_fit,
        result.m2,
        result.person_fit,
        result.validate_q_matrix,
        result.item_model_tests,
    ):
        with pytest.raises(SpecificationError, match="sequential"):
            call(responses)
