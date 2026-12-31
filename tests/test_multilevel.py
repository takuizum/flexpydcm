"""Multilevel DCMs with latent cluster classes (issue #105; Vermunt, 2003)."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    HigherOrder,
    Model,
    MultilevelFitResult,
    _core,
    fit,
    simulate,
)
from flexpydcm._multilevel import _class_design, _cluster_logliks, _Parameterization
from flexpydcm._problem import build_problem
from flexpydcm.errors import SpecificationError

Q = np.array([[1, 0], [0, 1], [1, 1]] * 4)
LOW = np.array([0.55, 0.2, 0.2, 0.05])
HIGH = np.array([0.05, 0.15, 0.15, 0.65])


def _clustered(n_clusters=60, size=25, share_high=0.4, seed=0):
    spec = Model.uniform(DINA(), q_matrix=Q)
    rng = np.random.default_rng(seed)
    high = rng.random(n_clusters) < share_high
    parts = [
        simulate(
            spec, size, guessing=0.15, slip=0.15, class_probs=HIGH if h else LOW, seed=100 + s
        ).responses
        for s, h in enumerate(high)
    ]
    cluster = np.repeat([f"school{s}" for s in range(n_clusters)], size)
    return spec, pd.concat(parts, ignore_index=True), cluster, high


@pytest.fixture(scope="module")
def clustered():
    spec, data, cluster, high = _clustered()
    result = fit(
        spec.with_clusters(2), data, cluster=cluster, method=EM(tol=1e-10, n_starts=5, seed=1)
    )
    return spec, data, cluster, high, result


def _brute_force_loglik(result, data, cluster):
    """Log-likelihood summed over clusters from the reported probabilities, in NumPy."""
    P = result.item_class_probs
    x = data.to_numpy()
    person = x @ np.log(P) + (1 - x) @ np.log1p(-P)  # (N, L)
    with np.errstate(divide="ignore"):
        log_pi = np.log(result.class_probs)  # (W, L)
    within = logsumexp(person[:, None, :] + log_pi[None], axis=2)  # (N, W)
    total = 0.0
    for name in pd.unique(cluster):
        rows = cluster == name
        total += logsumexp(np.log(result.cluster_class_probs) + within[rows].sum(axis=0))
    return total


def test_loglik_equals_brute_force(clustered):
    _, data, cluster, _, result = clustered
    assert isinstance(result, MultilevelFitResult)
    assert result.loglik == pytest.approx(_brute_force_loglik(result, data, cluster), abs=1e-8)


def test_em_reaches_a_stationary_point(clustered):
    spec, data, cluster, _, result = clustered
    model = spec.with_clusters(2)
    design = _class_design(model)
    x = data.to_numpy()
    problem = build_problem(design, x, np.ones_like(x), np.zeros(len(x), dtype=int))
    codes = pd.factorize(pd.Series(cluster))[0]
    parameterization = _Parameterization(design, np.log(result.class_probs))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"].to_numpy()
    theta = parameterization.pack(
        delta, np.log(result.class_probs), np.log(result.cluster_class_probs)
    )

    def loglik(values):
        return _cluster_logliks(
            parameterization, values, problem, jnp.asarray(codes), len(set(cluster)), 0.0, True
        ).sum()

    assert float(loglik(jnp.asarray(theta))) == pytest.approx(result.loglik, abs=1e-8)
    gradient = np.asarray(jax.grad(loglik)(jnp.asarray(theta)))
    assert np.abs(gradient).max() < 1e-5
    assert result.n_params == len(theta) == 24 + 2 * 3 + 1


def test_recovers_the_cluster_classes(clustered):
    _, _, _, high, result = clustered
    omega = result.cluster_classes["proportion"].to_numpy()
    assert omega[0] >= omega[1]
    assert omega == pytest.approx([1 - high.mean(), high.mean()], abs=1e-6)
    membership = result.cluster_membership
    assert list(membership.index[:2]) == ["school0", "school1"]
    assert (membership.to_numpy().argmax(axis=1) == high).all()
    classes = result.classes
    low_class = classes[classes["cluster_class"] == "w1"]["proportion"].to_numpy()
    high_class = classes[classes["cluster_class"] == "w2"]["proportion"].to_numpy()
    assert low_class == pytest.approx(LOW, abs=0.06)
    assert high_class == pytest.approx(HIGH, abs=0.06)
    guess = result.parameters[result.parameters["param"] == "intercept"]["estimate"]
    assert guess.mean() == pytest.approx(0.15, abs=0.02)
    assert np.isfinite(result.parameters["se"]).all()
    assert "group" not in result.parameters
    assert result.vcov.shape == (result.n_params, result.n_params)
    prevalence = result.attributes
    assert len(prevalence) == 4
    assert result.scores.shape == (len(result.posterior), 2)


def test_one_person_per_cluster_is_a_single_level_model():
    """With singleton clusters the class distribution is the mixture sum_w omega_w pi_c|w."""
    spec, data, _, _ = _clustered(n_clusters=40, size=20)
    single = fit(spec, data, method=EM(tol=1e-10), se=None)
    ids = np.arange(len(data))
    multi = fit(spec.with_clusters(2), data, cluster=ids, method=EM(tol=1e-10), se=None)
    assert multi.loglik == pytest.approx(single.loglik, abs=1e-5)
    mixed = multi.cluster_class_probs @ multi.class_probs
    assert mixed == pytest.approx(single.class_probs, abs=1e-3)


def test_higher_order_within_classes_is_stationary():
    spec, data, cluster, _ = _clustered()
    model = spec.with_latent(HigherOrder(slopes="equal")).with_clusters(2)
    result = fit(model, data, cluster=cluster, method=EM(tol=1e-9, n_starts=3, seed=2))
    assert result.converged
    assert list(result.latent["cluster_class"].unique()) == ["w1", "w2"]
    assert np.isfinite(result.latent["se"]).all()
    assert result.loglik == pytest.approx(_brute_force_loglik(result, data, cluster), abs=1e-8)
    design = _class_design(model)
    problem = build_problem(design, data.to_numpy(), np.ones(data.shape), None)
    for w, rows in result.latent.groupby("cluster_class", sort=False):
        params = jnp.asarray(rows["estimate"].to_numpy())
        probs = np.exp(np.asarray(_core.latent_log_probs(design.latent_kind, params, problem)))
        k = list(model.cluster_classes).index(w)
        assert probs == pytest.approx(result.class_probs[k], abs=1e-10)


def test_gdina_items_and_three_classes():
    _spec, data, cluster, _ = _clustered(n_clusters=45, size=20, seed=3)
    model = Model.uniform(GDINA(), q_matrix=Q).with_clusters(3, names=["a", "b", "c"])
    result = fit(model, data, cluster=cluster, method=EM(n_starts=3, seed=4), se=None)
    assert result.cluster_classes["cluster_class"].tolist() == ["a", "b", "c"]
    assert result.cluster_classes["proportion"].is_monotonic_decreasing
    assert result.loglik == pytest.approx(_brute_force_loglik(result, data, cluster), abs=1e-8)
    two = fit(Model.uniform(GDINA(), q_matrix=Q).with_clusters(2), data, cluster=cluster, se=None)
    assert result.loglik >= two.loglik - 1e-6


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda s: s.with_clusters(1), "integer >= 2"),
        (lambda s: s.with_clusters(2, names=["a"]), "2 cluster class names"),
        (lambda s: s.with_clusters(2, names=["a", "a"]), "two distinct"),
        (lambda s: s.with_groups(a=s.latent, b=s.latent).with_clusters(2), "observed groups"),
        (lambda s: s.longitudinal(times=2).with_clusters(2), "longitudinal"),
    ],
)
def test_invalid_specifications(build, match):
    spec = Model.uniform(DINA(), q_matrix=Q)
    with pytest.raises(SpecificationError, match=match):
        build(spec)


def test_cluster_argument_checks():
    spec, data, cluster, _ = _clustered(n_clusters=10, size=10)
    model = spec.with_clusters(2)
    with pytest.raises(SpecificationError, match="cluster="):
        fit(model, data)
    with pytest.raises(SpecificationError, match="entries"):
        fit(model, data, cluster=cluster[:-1])
    with pytest.raises(SpecificationError, match="missing"):
        fit(model, data, cluster=[None, *list(cluster[1:])])
    with pytest.raises(SpecificationError, match="not multilevel"):
        fit(spec, data, cluster=cluster)
    with pytest.raises(SpecificationError, match="VB does not support multilevel"):
        fit(model, data, cluster=cluster, method=VB())
    with pytest.raises(SpecificationError, match="track=True"):
        fit(model, data, cluster=cluster, method=EM(track=True))
    with pytest.raises(SpecificationError, match="fixed or equal"):
        fit(model.fix(item="item1", intercept=0.2), data, cluster=cluster)


def test_patterns_listed_in_class_order(clustered):
    *_, result = clustered
    patterns = result.classes["pattern"].tolist()[:4]
    assert patterns == ["".join(map(str, p)) for p in itertools.product([0, 1], repeat=2)]


def test_matches_glca():
    """R glca's nonparametric multilevel LCA (benchmarks/compare_multilevel.py)."""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
    from compare_multilevel import differences, ours

    reference = json.loads((Path(__file__).parent / "reference" / "multilevel.json").read_text())
    for case in reference["cases"]:
        mine = ours(case)
        for start in ("default", "from_flexpydcm"):
            theirs = reference["results"][case["name"]][start]
            diff = differences(mine, theirs)
            assert diff["loglik"] < 1e-8
            assert diff["bic"] < 1e-7
            assert max(diff["omega"], diff["gamma"], diff["rho"]) < 1e-7
            assert mine["n_params"] == theirs["n_params"]


def test_simulate_refuses_clusters():
    """simulate() has no cluster classes: it would draw every person from one population."""
    spec = Model.uniform(DINA(), q_matrix=Q)
    with pytest.raises(SpecificationError, match="does not support multilevel models"):
        simulate(spec.with_clusters(2), 10)
