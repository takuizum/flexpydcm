"""Multiple-group estimation, checked against R CDM 8.3.14 and GDINA 2.13.2.

The reference file is written by ``benchmarks/compare_multigroup.py --write-reference``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    HigherOrder,
    LogLinear,
    Model,
    Saturated,
    fit,
    lr_test,
    simulate,
)
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_multigroup import our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "multigroup.json").read_text())
RESPONSES = np.array(REFERENCE["responses"], dtype=float)
LABELS = np.array(REFERENCE["groups"])


@pytest.mark.parametrize("model", ["DINA", "GDINA"])
@pytest.mark.parametrize("case", ["all", "two", "none", "gdina"])
def test_matches_r(model, case):
    r = REFERENCE[f"{model} {case}"]
    result = our_fit(model, "all" if case == "gdina" else case, RESPONSES, LABELS)
    assert result.converged
    assert np.isclose(result.loglik, r["loglik"], rtol=0, atol=1e-6)
    assert result.n_params == r["n_params"]
    assert np.allclose(result.item_class_probs, r["item_class_probs"], atol=1e-6)
    assert np.allclose(result.class_probs, r["class_probs"], atol=1e-6)


def numpy_group_loglik(result, responses, labels):
    """Marginal log-likelihood recomputed without JAX, with every person's own group."""
    total = 0.0
    for g, group in enumerate(result.groups):
        rows = labels == group
        design_rows = [
            j
            for j, (_, item_group) in enumerate(result._design.item_rows)
            if item_group in (None, group)
        ]
        values = responses[rows][:, result._design.item_source[design_rows]]
        probs = result.item_class_probs[design_rows]
        observed = ~np.isnan(values)
        x = np.where(observed, values, 0)
        loglik = (observed * x) @ np.log(probs) + (observed * (1 - x)) @ np.log1p(-probs)
        total += float(np.log(np.exp(loglik) @ result.class_probs[g]).sum())
    return total


@pytest.mark.parametrize(
    "latent", [Saturated(), LogLinear(max_order=2), HigherOrder(slopes="equal")]
)
def test_loglik_with_missing_data_and_hierarchy(q_matrix, latent):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    first = simulate(spec, 600, seed=1).responses
    second = simulate(spec, 400, guessing=0.1, seed=2).responses
    data = pd.concat([first, second], ignore_index=True)
    data = data.mask(np.random.default_rng(3).random(data.shape) < 0.1)
    labels = np.repeat(["a", "b"], [600, 400])
    grouped = (
        spec.with_hierarchy([("A1", "A2")])
        .with_groups(a=latent, b=latent)
        .free_across_groups(items=["item1", "item13"])
    )
    result = fit(grouped, data, group=labels)
    assert np.isclose(result.loglik, numpy_group_loglik(result, data.to_numpy(), labels))
    excluded = ~result._design.class_mask
    assert np.allclose(result.class_probs[:, excluded], 0)
    assert result.vcov.shape == (result.n_params, result.n_params)
    assert np.isfinite(result.parameters["se"]).all()
    if not isinstance(latent, Saturated):
        assert list(result.latent["group"].unique()) == ["a", "b"]
        # A2 requires A1, so the terms A2 and A1:A2 are equal in every permitted class (#263).
        confounded = result.latent["param"].isin(["A2", "A1:A2"])
        assert confounded.sum() == (4 if isinstance(latent, LogLinear) else 0)
        assert (np.isnan(result.latent["se"]) == confounded).all()


def test_all_items_free_equals_separate_fits(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    first = simulate(spec, 800, seed=4).responses
    second = simulate(spec, 700, guessing=0.25, slip=0.1, seed=5).responses
    data = pd.concat([first, second], ignore_index=True)
    labels = np.repeat(["x", "y"], [800, 700])
    grouped = spec.with_groups(x=Saturated(), y=Saturated()).free_across_groups(
        items=spec.item_names
    )
    method = EM(tol=1e-10, max_iter=20000)
    result = fit(grouped, data, group=labels, method=method, se=None)
    separate = [fit(spec, part, method=method, se=None) for part in (first, second)]
    assert np.isclose(result.loglik, sum(s.loglik for s in separate), atol=1e-6)
    assert result.n_params == sum(s.n_params for s in separate)
    for g, single in enumerate(separate):
        assert np.allclose(result.class_probs[g], single.class_probs, atol=1e-6)
        rows = result.item_probabilities.query("group == @result.groups[@g]")
        assert np.allclose(rows["probability"], single.item_probabilities["probability"], atol=1e-6)


def test_result_tables_and_scores(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 1000, seed=6).responses
    labels = np.where(np.arange(1000) % 3 == 0, "p", "q")
    grouped = spec.with_groups(p=Saturated(), q=Saturated()).free_across_groups(items=["item2"])
    result = fit(grouped, data, group=labels)
    assert result.groups == ("p", "q")
    assert result.class_probs.shape == (2, 8)
    assert list(result.classes.columns) == ["group", "pattern", "proportion"]
    assert list(result.attributes.columns) == ["group", "attribute", "prevalence"]
    assert np.allclose(result.classes.groupby("group")["proportion"].sum(), 1)
    parameters = result.parameters
    assert list(parameters.columns) == ["item", "group", "param", "estimate", "se"]
    assert set(parameters.loc[parameters["item"] == "item2", "group"]) == {"p", "q"}
    assert parameters.loc[parameters["item"] != "item2", "group"].isna().all()
    assert len(parameters) == 2 * 15
    free = result.free_parameters
    assert list(free.columns) == ["block", "item", "group", "param", "estimate"]
    assert set(free.loc[free["block"] == "latent", "group"]) == {"p", "q"}
    assert len(free) == result.n_params == 30 + 2 * 7
    eap = result.score(data, group=labels).to_numpy()
    assert np.allclose(eap, result.posterior @ result._design.patterns)
    # A person's score depends on the group's class proportions.
    other = result.score(data, group=np.where(labels == "p", "q", "p")).to_numpy()
    assert not np.allclose(eap, other)
    # Scoring needs only the estimated parameters, not persons of every group (issue #80).
    only_q = labels == "q"
    some = result.score(data[only_q], group=labels[only_q]).to_numpy()
    assert np.allclose(some, eap[only_q])
    one = result.score(data[:1], group=labels[:1]).to_numpy()
    assert np.allclose(one, eap[:1])
    assert "groups: p, q" in result.summary()
    assert "prevalence (q)" in result.summary()


def test_lr_test_of_invariance(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_groups(a=Saturated(), b=Saturated())
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 1200, seed=7).responses
    labels = np.repeat(["a", "b"], 600)
    shared = fit(spec, data, group=labels, se=None)
    freed = fit(spec.free_across_groups(items=["item7", "item8"]), data, group=labels, se=None)
    table = lr_test(shared, freed)
    assert table.loc["full", "df"] == 4
    assert table.loc["full", "x2"] >= -1e-6


def test_errors(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 200, seed=1).responses
    grouped = spec.with_groups(a=Saturated(), b=Saturated())
    labels = np.repeat(["a", "b"], 100)
    with pytest.raises(SpecificationError, match="no groups"):
        fit(spec, data, group=labels)
    with pytest.raises(SpecificationError, match="group="):
        fit(grouped, data)
    with pytest.raises(SpecificationError, match="shape"):
        fit(grouped, data, group=labels[:150])
    with pytest.raises(SpecificationError, match="Unknown groups: c"):
        fit(grouped, data, group=np.where(labels == "a", "c", "b"))
    with pytest.raises(SpecificationError, match="No persons in group a"):
        fit(grouped, data, group=np.full(200, "b"))
    with pytest.raises(SpecificationError, match="at least two"):
        spec.with_groups(a=Saturated())
    with pytest.raises(SpecificationError, match="same latent"):
        spec.with_groups(a=Saturated(), b=LogLinear(max_order=2))
    with pytest.raises(SpecificationError, match="needs groups"):
        spec.free_across_groups(items=["item1"])
    with pytest.raises(SpecificationError, match="Unknown items"):
        grouped.free_across_groups(items=["nope"])
    with pytest.raises(SpecificationError, match="with_groups"):
        grouped.with_latent(LogLinear())
    with pytest.raises(SpecificationError, match="simulate"):
        simulate(grouped, 10)
    result = fit(grouped, data, group=labels, se="opg")
    for call in (
        lambda: result.m2(data),
        lambda: result.item_fit(data),
        lambda: result.classification_accuracy(data),
    ):
        with pytest.raises(SpecificationError, match="multiple-group"):
            call()
