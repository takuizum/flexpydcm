"""Mixture DCMs (issue #104).

A two-component mixture with the saturated distribution is a DCM with one more attribute, the
component. ``benchmarks/compare_mixture.py`` fits that DCM with R CDM's ``gdina`` (user-defined
item designs for the freed DINA items); ``tests/reference/mixture.json`` holds its results.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    BayesNet,
    HigherOrder,
    Model,
    Tetrachoric,
    _core,
    fit,
    simulate,
)
from flexpydcm._design import compile_design
from flexpydcm._problem import build_problem
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_mixture import (
    differences,
    dina_case,
    gdina_case,
    item_probs,
    to_ours_order,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "mixture.json").read_text())
BUILD = {"gdina_all_free": gdina_case, "dina_partial": dina_case}
METHOD = EM(tol=1e-10, max_iter=20000, n_starts=10, seed=1)


@pytest.fixture(scope="module", params=list(BUILD))
def case(request):
    spec, data, free = BUILD[request.param]()
    return request.param, spec, data, free, fit(spec, data, method=METHOD, se=None)


def test_matches_cdm_on_the_augmented_attribute(case):
    """CDM, started from flexpydcm's estimates, stays at them (the same maximum)."""
    name, _spec, data, _, result = case
    stored = REFERENCE["cases"][list(BUILD).index(name)]
    assert np.array_equal(data.to_numpy(), np.asarray(stored["X"]))
    theirs = to_ours_order(REFERENCE["results"][name]["from_flexpydcm"], stored["K"])
    mine = {
        "loglik": result.loglik,
        "omega": result.mixture_probs["proportion"].tolist(),
        "item_probs": item_probs(result).tolist(),
        "class_probs": np.asarray(result.class_probs).tolist(),
    }
    diff = differences(mine, theirs)
    assert diff["loglik"] < 1e-8
    assert diff["omega"] < 1e-7
    assert diff["classes"] < 1e-7
    # EM stops early along flat directions of the item parameters (both programs).
    assert diff["items"] < 1e-4
    assert result.n_params == theirs["n_params"]


def test_all_items_free_is_one_more_attribute(case):
    name, spec, data, free, result = case
    if name != "gdina_all_free":
        pytest.skip("only G-DINA with every item free is the augmented G-DINA")
    q = np.column_stack([spec.q_matrix, np.ones(len(free), dtype=int)])
    augmented = Model.uniform(GDINA(), q_matrix=q)
    other = fit(augmented, data.set_axis(augmented.item_names, axis=1), method=METHOD, se=None)
    assert result.loglik == pytest.approx(other.loglik, abs=1e-7)
    assert result.n_params == other.n_params


def test_components_are_ordered_and_tables(case):
    _name, spec, data, free, result = case
    omega = result.mixture_probs
    assert omega["component"].tolist() == ["c1", "c2"]
    assert omega["proportion"].is_monotonic_decreasing
    assert omega["proportion"].sum() == pytest.approx(1)
    classes = result.classes
    assert classes.groupby("component")["proportion"].sum().to_numpy() == pytest.approx(
        omega["proportion"].to_numpy()
    )
    table = result.parameters
    freed = [item for item, f in zip(spec.item_names, free, strict=True) if f]
    assert set(table[table["component"].notna()]["item"]) == set(freed)
    membership = result.component_membership(data)
    assert np.allclose(membership.sum(axis=1), 1)
    assert membership.mean().to_numpy() == pytest.approx(omega["proportion"].to_numpy())
    eap = result.score(data)
    assert list(eap.columns) == list(spec.attribute_names)
    assert ((eap >= 0) & (eap <= 1)).all().all()
    assert result.score(data, method="MAP").isin([0, 1]).all().all()


def _two_populations(n=(1200, 800), noise=(0.1, 0.3)):
    q = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 4 + [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    spec = Model.uniform(DINA(), q_matrix=q)
    parts = [
        simulate(spec, size, guessing=g, slip=g, seed=20 + k).responses
        for k, (size, g) in enumerate(zip(n, noise, strict=True))
    ]
    return spec, pd.concat(parts, ignore_index=True)


def test_recovery_and_standard_errors():
    spec, data = _two_populations()
    mix = spec.with_mixture(2).free_across_groups(items=spec.item_names)
    result = fit(mix, data, method=EM(n_starts=5, seed=2))
    omega = result.mixture_probs["proportion"].to_numpy()
    assert omega == pytest.approx([0.6, 0.4], abs=0.08)
    table = result.parameters
    guess = table[table["param"] == "intercept"]
    assert guess[guess["component"] == "c1"]["estimate"].mean() == pytest.approx(0.1, abs=0.03)
    assert guess[guess["component"] == "c2"]["estimate"].mean() == pytest.approx(0.3, abs=0.05)
    assert np.isfinite(table["se"]).all()
    # Most persons are assigned to the component that generated them.
    membership = result.component_membership(data).to_numpy().argmax(axis=1)
    truth = np.repeat([0, 1], [1200, 800])
    assert (membership == truth).mean() > 0.8


def test_higher_order_components_m_step_is_stationary():
    spec, data = _two_populations()
    mix = spec.with_mixture(2).free_across_groups(items=spec.item_names[:6])
    model = mix.with_latent(HigherOrder())
    result = fit(model, data, method=EM(tol=1e-9, n_starts=5, seed=3), se=None)
    assert result.converged
    names = result.latent["param"].tolist()
    assert names[0] == "log(omega[c2]/omega[c1])"
    assert names[1] == "intercept[A1][c1]" and names[-1] == "slope[A3][c2]"
    omega = result.mixture_probs["proportion"].to_numpy()
    assert omega[0] >= omega[1]
    # The structural parameters maximise the expected complete-data log-likelihood.
    design = compile_design(model)
    x = data.to_numpy()
    problem = build_problem(design, x, np.ones_like(x))
    means = jnp.asarray(result._posterior(x, np.ones_like(x), uniform_prior=False).mean(axis=0))
    params = jnp.asarray(result._latent_params)

    def expected(candidate):
        return jnp.sum(means * _core.latent_log_probs(design.latent_kind, candidate, problem))

    assert np.abs(np.asarray(jax.grad(expected)(params))).max() < 1e-4
    probs = np.exp(np.asarray(_core.latent_log_probs(design.latent_kind, params, problem)))
    assert probs.sum() == pytest.approx(1)
    assert np.allclose(probs, np.asarray(result.class_probs))


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda s: s.with_mixture(1), "integer >= 2"),
        (lambda s: s.with_mixture(2, names=["a"]), "2 component names"),
        (lambda s: s.with_mixture(2, names=["a", "a"]), "distinct"),
        (lambda s: s.free_across_groups(items=["item1"]), "groups or mixture"),
        (
            lambda s: s.with_groups(a=s.latent, b=s.latent).with_mixture(2),
            "observed groups",
        ),
        (lambda s: s.with_clusters(2).with_mixture(2), "multilevel"),
        (lambda s: s.with_covariates(["x"]).with_mixture(2), "covariates"),
        (lambda s: s.with_latent(Tetrachoric()).with_mixture(2), "Tetrachoric"),
        (lambda s: s.with_latent(BayesNet()).with_mixture(2), "BayesNet"),
    ],
)
def test_invalid_specifications(build, match):
    spec = Model.uniform(DINA(), q_matrix=np.eye(2, dtype=int).repeat(3, axis=0))
    with pytest.raises(SpecificationError, match=match):
        build(spec)


def test_unsupported_uses():
    spec, data = _two_populations((150, 100))
    mix = spec.with_mixture(2)
    with pytest.raises(SpecificationError, match="VB does not support mixture"):
        fit(mix, data, method=VB())
    with pytest.raises(SpecificationError, match="track=True"):
        fit(mix, data, method=EM(track=True))
    with pytest.raises(SpecificationError, match="simulate"):
        simulate(mix, 10)
    result = fit(mix.free_across_groups(items=["item1"]), data, se=None)
    for call in (result.m2, result.item_fit, result.classification_accuracy):
        with pytest.raises(SpecificationError, match="mixture models"):
            call(data)
    with pytest.raises(SpecificationError, match="mixture model"):
        fit(spec, data, se=None).mixture_probs  # noqa: B018
