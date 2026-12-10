"""Longitudinal (hidden Markov) DCMs (``Model.longitudinal``).

Two time points are checked against R CDM 8.3-14 ``gdina`` called as R TDCM 0.3.0 ``tdcm()``
does (the transition DCM), on simulated data and TDCM's data, which the reference file
includes; it is written by ``benchmarks/compare_longitudinal.py --write-reference``. CDM reaches
the maximum only without measurement invariance; see the benchmark for the other cases. Three
time points, where no deterministic R implementation exists, are checked by the likelihood of
all paths of patterns and by the gradient of the log-likelihood at the estimate.
"""

import itertools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from flexpydcm import DINA, EM, GDINA, VB, Model, _core, fit
from flexpydcm._longitudinal import _Parameterization, build_problem
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_longitudinal import (
    EXACT_CASES,
    INVARIANT_CASES,
    LOCAL_MAXIMUM_CASES,
    differences,
    max_gradient,
    our_fit,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "longitudinal.json").read_text())


@pytest.mark.parametrize("name", EXACT_CASES)
def test_matches_cdm(name):
    """CDM stops a little early (its convergence criteria), hence the tolerances."""
    r = REFERENCE["cases"][name]
    result = our_fit(name, REFERENCE["data"])
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, REFERENCE["data"])
    assert abs(diff["loglik"]) < 1e-5
    assert diff["item_probs"] < 1e-4
    assert diff["class_probs"] < 1e-5
    assert diff["mastery"] < 1e-4


@pytest.mark.parametrize("name", LOCAL_MAXIMUM_CASES)
def test_cdm_local_maximum(name):
    """Same likelihood as CDM, whose estimates are an EM fixed point below our maximum."""
    r = REFERENCE["cases"][name]
    result = our_fit(name, REFERENCE["data"])
    assert result.converged
    assert result.n_params == r["npar"]
    diff = differences(name, r, REFERENCE["data"])
    assert abs(diff["r_loglik"]) < 1e-6
    assert diff["r_fixed_point"] < 1e-8
    assert diff["loglik"] > 0.1


@pytest.mark.parametrize("name", INVARIANT_CASES)
def test_invariant_maximum(name):
    """With invariance our maximum is above CDM's fit and the gradient vanishes there."""
    r = REFERENCE["cases"][name]
    result = our_fit(name, REFERENCE["data"])
    assert result.converged
    assert result.n_params == r["npar"]
    assert result.loglik > r["loglik"]
    assert max_gradient(name, REFERENCE["data"]) < 1e-3


Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
PATTERNS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])  # binary counting order, A1 first


def simulate_paths(n_persons: int, n_times: int, seed: int) -> pd.DataFrame:
    """DINA responses (guessing 0.2, slip 0.15) of persons who learn over time."""
    rng = np.random.default_rng(seed)
    initial = np.array([0.5, 0.2, 0.2, 0.1])
    transition = np.array(
        [[0.6, 0.2, 0.15, 0.05], [0.05, 0.65, 0.0, 0.3], [0.05, 0.0, 0.65, 0.3], [0, 0, 0.1, 0.9]]
    )
    classes = [rng.choice(4, n_persons, p=initial)]
    for _ in range(n_times - 1):
        cumulative = np.cumsum(transition[classes[-1]], axis=1)
        classes.append((rng.random(n_persons)[:, None] > cumulative).sum(axis=1))
    columns = {}
    for t, current in enumerate(classes):
        mastered = PATTERNS[current] @ Q.T == Q.sum(axis=1)
        responses = (rng.random(mastered.shape) < np.where(mastered, 0.85, 0.2)).astype(float)
        for j in range(len(Q)):
            columns[f"item{j + 1}_t{t + 1}"] = responses[:, j]
    return pd.DataFrame(columns)


@pytest.fixture(scope="module")
def three_times():
    data = simulate_paths(800, 3, seed=1)
    data.iloc[::7, 8:16] = np.nan  # some persons miss the second time point
    data.iloc[::11, 3] = np.nan
    spec = Model.uniform(DINA(), q_matrix=Q).longitudinal(times=["pre", "post", "delayed"])
    data.columns = list(spec.response_items)
    return spec, data, fit(spec, data, method=EM(tol=1e-10, max_iter=5000))


def test_likelihood_of_all_paths(three_times):
    """The forward algorithm equals the sum over all paths of attribute patterns."""
    spec, data, result = three_times
    values = data.to_numpy()
    P = result.item_class_probs
    J, T, L = len(spec.items), len(spec.times), len(PATTERNS)
    emission = np.zeros((len(values), T, L))
    for t in range(T):
        x = values[:, t * J : (t + 1) * J]
        observed = ~np.isnan(x)
        x = np.nan_to_num(x)
        emission[:, t] = (observed * x) @ np.log(P) + (observed * (1 - x)) @ np.log1p(-P)
    with np.errstate(divide="ignore"):
        log_initial, log_transition = np.log(result.initial_probs), np.log(result.transition_probs)
    paths = [
        log_initial[a]
        + log_transition[0, a, b]
        + log_transition[1, b, c]
        + emission[:, 0, a]
        + emission[:, 1, b]
        + emission[:, 2, c]
        for a, b, c in itertools.product(range(L), repeat=3)
    ]
    loglik = logsumexp(np.stack(paths, axis=1), axis=1).sum()
    assert loglik == pytest.approx(result.loglik, abs=1e-8)


def test_stationary_point(three_times):
    """The gradient of the log-likelihood vanishes at the estimate."""
    spec, data, result = three_times
    from flexpydcm._data import prepare_responses

    responses, observed, _ = prepare_responses(spec, data)
    design = result._design
    problem = build_problem(spec, design, responses, observed)
    log_initial = np.log(result.initial_probs)
    log_transition = np.log(np.maximum(result.transition_probs, 1e-300))
    parameterization = _Parameterization(
        mask=design.mask,
        initial_reference=int(np.argmax(log_initial)),
        transition_reference=np.argmax(log_transition, axis=2),
    )
    delta = result.parameters["estimate"].to_numpy()
    padded = np.zeros(design.mask.shape)
    padded[design.mask] = delta
    theta = parameterization.pack(padded, log_initial, log_transition)

    def loglik(values: jax.Array) -> jax.Array:
        return _core.hmm_person_logliks(*parameterization.unpack(values), problem, 0.0).sum()

    gradient = np.asarray(jax.grad(loglik)(jnp.asarray(theta)))
    assert np.abs(gradient).max() < 1e-4
    assert loglik(jnp.asarray(theta)) == pytest.approx(result.loglik, abs=1e-8)


def test_two_time_points_are_a_cross_sectional_model():
    """Without invariance, two time points are one G-DINA model over 2K attributes."""
    data = simulate_paths(600, 2, seed=2)
    spec = Model.uniform(GDINA(), q_matrix=Q).longitudinal(times=2, invariant=False)
    longitudinal = fit(spec, data, method=EM(tol=1e-10, max_iter=5000))
    block = np.zeros((2 * len(Q), 4), dtype=int)
    block[: len(Q), :2] = Q
    block[len(Q) :, 2:] = Q
    cross = fit(
        Model.uniform(GDINA(), q_matrix=block, items=spec.response_items),
        data,
        method=EM(tol=1e-10, max_iter=5000),
    )
    assert longitudinal.loglik == pytest.approx(cross.loglik, abs=1e-6)
    assert longitudinal.n_params == cross.n_params
    assert np.allclose(longitudinal.parameters["se"], cross.parameters["se"], rtol=1e-4)


def test_tables(three_times):
    _, data, result = three_times
    assert result.transition_probs.shape == (2, 4, 4)
    assert np.allclose(result.transition_probs.sum(axis=2), 1)
    classes = result.classes
    assert np.allclose(classes.groupby("time", sort=False)["proportion"].sum(), 1)
    transitions = result.transitions
    assert len(transitions) == 2 * 16
    assert transitions["from_time"].unique().tolist() == ["pre", "post"]
    attribute = result.attribute_transitions
    assert np.allclose(
        attribute.groupby(["from_time", "attribute", "from"])["probability"].sum(), 1
    )
    score = result.score(data)
    assert score.shape == (len(data), 6)
    assert score.columns.names == ["time", "attribute"]
    assert list(result.parameters.columns) == ["item", "param", "estimate", "se"]
    assert "hidden Markov" in repr(result)


def test_errors(three_times):
    spec, data, _ = three_times
    base = Model.uniform(DINA(), q_matrix=Q)
    with pytest.raises(SpecificationError, match="no groups"):
        fit(spec, data, group=np.zeros(len(data)))
    with pytest.raises(SpecificationError, match="at least two"):
        base.longitudinal(times=1)
    with pytest.raises(SpecificationError, match="already longitudinal"):
        spec.longitudinal(times=2)
    for call in (
        lambda: spec.with_hierarchy([("A1", "A2")]),
        lambda: spec.fix(item="item1", intercept=0.2),
        lambda: spec.with_groups(a=spec.latent, b=spec.latent),
    ):
        with pytest.raises(SpecificationError, match="longitudinal"):
            call()
    with pytest.raises(SpecificationError, match="single-population"):
        base.with_hierarchy([("A1", "A2")]).longitudinal(times=2)


def test_multi_start(three_times):
    spec, data, single = three_times
    method = EM(tol=1e-8, n_starts=6, seed=1, screen_iter=30, n_refine=2)
    result = fit(spec, data, method=method, se=None)
    starts = result.starts
    assert single.starts is None
    assert list(starts.columns) == [
        "start",
        "screen_loglik",
        "loglik",
        "converged",
        "n_iter",
        "selected",
    ]
    assert len(starts) == 6 and starts["selected"].sum() == 1
    assert starts["loglik"].notna().sum() == 2
    assert result.n_iter == starts["n_iter"].sum()
    # The reported maximum is the best refined start and no lower than the default start's.
    assert result.loglik == pytest.approx(starts["loglik"].max(), abs=1e-9)
    assert result.loglik >= starts["screen_loglik"][0]
    # Start 0 is the default start: 30 iterations of the single-start fit.
    short = fit(spec, data, method=EM(tol=1e-8, max_iter=30), se=None)
    assert starts["screen_loglik"][0] == pytest.approx(short.loglik, abs=1e-9)
    # The random starts differ from the default one, and the seed reproduces the fit.
    assert starts["screen_loglik"].nunique() == 6
    again = fit(spec, data, method=method, se=None)
    pd.testing.assert_frame_equal(starts, again.starts)
    np.testing.assert_array_equal(result.transition_probs, again.transition_probs)
    other = fit(spec, data, method=EM(tol=1e-8, n_starts=6, seed=2, screen_iter=30), se=None)
    assert (other.starts["screen_loglik"][1:] != starts["screen_loglik"][1:]).all()


def test_monotone_items():
    """``monotone=True`` constrains the item M-step of a longitudinal model too."""
    data = simulate_paths(200, 2, seed=2)
    method = EM(tol=1e-10, max_iter=5000)

    def largest_decrease(result):  # classes 00, 01, 10, 11: over every pair alpha <= alpha'
        P = result.item_class_probs
        return (P[:, [0, 0, 1, 2]] - P[:, [1, 2, 3, 3]]).max()

    def spec(item_model, *, invariant):
        return Model.uniform(item_model, q_matrix=Q).longitudinal(times=2, invariant=invariant)

    # The constraint binds on these data: it removes the decreases at a lower likelihood.
    free = fit(spec(GDINA(), invariant=True), data, method=method, se=None)
    monotone = fit(spec(GDINA(monotone=True), invariant=True), data, method=method, se=None)
    assert largest_decrease(free) > 0.05
    assert largest_decrease(monotone) < 1e-12
    assert monotone.loglik < free.loglik - 0.5

    # Without invariance, two time points are a monotone G-DINA model over 2K attributes.
    longitudinal = fit(spec(GDINA(monotone=True), invariant=False), data, method=method, se=None)
    block = np.zeros((2 * len(Q), 4), dtype=int)
    block[: len(Q), :2] = Q
    block[len(Q) :, 2:] = Q
    cross = fit(
        Model.uniform(GDINA(monotone=True), q_matrix=block, items=longitudinal.spec.response_items),
        data,
        method=method,
        se=None,
    )
    assert largest_decrease(longitudinal) < 1e-12
    assert longitudinal.loglik == pytest.approx(cross.loglik, abs=1e-6)
    assert np.allclose(longitudinal.parameters["estimate"], cross.parameters["estimate"], atol=1e-6)

    with pytest.raises(SpecificationError, match="monotone"):
        fit(spec(DINA(monotone=True), invariant=True), data, method=VB())
