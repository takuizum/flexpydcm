"""SQUAREM acceleration of EM (the default of ``EM``, #92).

There is no reference implementation in R (GDINA and CDM have no SQUAREM), so SQUAREM is checked
against plain EM run to a tight tolerance: both must reach the same maximum of the likelihood,
with SQUAREM in far fewer EM steps, and the log-likelihood must never decrease. The sequence of
points is compared with the same algorithm written in NumPy.
"""

import itertools
import warnings

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from flexpydcm import DINA, EM, GDINA, LLM, Model, _core, fit, simulate
from flexpydcm._core import EMPTY_GROUP_COUNT
from flexpydcm.datasets import load_ecpe, load_fraction_subtraction
from flexpydcm.errors import SpecificationError
from flexpydcm.latent import LogLinear, Saturated

from .conftest import numpy_loglik


def test_ecpe_gdina_reaches_the_maximum_in_fewer_steps():
    """ECPE G-DINA: 1181 plain EM steps at the default tol (#92), 169 with SQUAREM.

    With ``tol=1e-8`` SQUAREM is at the maximum of plain EM run to ``tol=1e-9``. At the default
    tolerance both stop a little before it, SQUAREM not farther away than plain EM.
    """
    data = load_ecpe()
    spec = Model.uniform(GDINA(), q_matrix=data.q_matrix)

    def run(**settings):
        return fit(spec, data.responses, method=EM(max_iter=20000, **settings), se=None)

    tight = run(squarem=False, tol=1e-9)
    plain, fast, close = run(squarem=False), run(), run(tol=1e-8)
    assert plain.converged and fast.converged and close.converged
    assert fast.n_iter < plain.n_iter / 5
    assert plain.loglik <= fast.loglik <= tight.loglik + 1e-8
    assert fast.loglik == pytest.approx(tight.loglik, abs=2e-4)
    assert np.isclose(fast.loglik, numpy_loglik(fast, data.responses))
    assert np.abs(fast.class_probs - tight.class_probs).max() < 1e-4
    assert np.abs(fast.item_class_probs - tight.item_class_probs).max() < 1e-3
    assert close.n_iter < plain.n_iter / 5
    assert close.loglik == pytest.approx(tight.loglik, abs=1e-6)
    assert np.abs(close.class_probs - tight.class_probs).max() < 1e-6
    assert np.abs(close.item_class_probs - tight.item_class_probs).max() < 1e-6


def numpy_squarem(X, Q, P, pi, *, tol, bound=1e-4):
    """EM of the saturated G-DINA model with SQUAREM, written from the formulas in NumPy.

    Yields ``(number of EM steps, log-likelihood)`` of every accepted point. ``p`` holds one
    success probability per item and reduced pattern, ``g`` the index of that pattern in every
    class.
    """
    patterns = np.array(list(itertools.product([0, 1], repeat=Q.shape[1])))
    groups, p = [], []
    for q, row in zip(Q, P, strict=True):
        n = int(q.sum())
        g = patterns[:, q == 1] @ 2 ** np.arange(n)[::-1]
        groups.append(len(p) + g)
        p += [row[g == h][0] for h in range(2**n)]
    g, p = np.array(groups), np.array(p)

    def em_step(p, pi):
        P = np.clip(p, bound, 1 - bound)[g]
        joint = X @ np.log(P) + (1 - X) @ np.log(1 - P) + np.log(pi)
        total = logsumexp(joint, axis=1, keepdims=True)
        w = np.exp(joint - total)
        n, R = w.sum(axis=0), X.T @ w
        size = np.bincount(g.ravel(), np.tile(n, len(g)), len(p)) + 2 * EMPTY_GROUP_COUNT
        p_new = (np.bincount(g.ravel(), R.ravel(), len(p)) + EMPTY_GROUP_COUNT) / size
        p_new = np.clip(p_new, bound, 1 - bound)
        return total.sum(), p_new, n / len(X)

    def square(p, pi):
        return (p**2).sum() + (pi**2).sum()

    def change(p, pi, p_new, pi_new):
        return max(np.abs(p_new - p).max(), np.abs(pi_new - pi).max())

    steps, largest = 0, 1.0
    loglik, p1, pi1 = em_step(p, pi)
    while True:
        yield steps, loglik
        steps += 1
        loglik1, p2, pi2 = em_step(p1, pi1)
        yield steps, loglik1
        if change(p, pi, p1, pi1) <= tol:
            return
        steps += 1
        r, v = (p1 - p, pi1 - pi), (p2 - 2 * p1 + p, pi2 - 2 * pi1 + pi)
        a = np.clip(np.sqrt(square(*r) / square(*v)), 1, largest)
        accepted = a <= 1.01
        if change(p1, pi1, p2, pi2) <= tol:
            yield steps, em_step(p2, pi2)[0]
            return
        if accepted:
            p, pi = p2, pi2
        else:
            y = p + 2 * a * r[0] + a**2 * v[0]
            y_pi = np.maximum(pi + 2 * a * r[1] + a**2 * v[1], 0.1 * pi2)
            _, p, pi = em_step(y, y_pi / y_pi.sum())
            steps += 1
        loglik, p1, pi1 = em_step(p, pi)
        if not accepted and loglik < loglik1:
            if a == largest:
                largest = max(largest / 4, 1.0)
            if largest == 1:
                largest = 4.0
            steps += 1
            p, pi = p2, pi2
            loglik, p1, pi1 = em_step(p, pi)
        elif a == largest:
            largest *= 4


@pytest.mark.parametrize(("n", "error", "seed"), [(80, 0.35, 10), (200, 0.35, 6), (300, 0.35, 15)])
def test_sequence_is_that_of_a_numpy_implementation(q_matrix, n, error, seed):
    """Every accepted point has the log-likelihood and the number of steps of the NumPy code.

    The data (weak items) make the safeguard reject some extrapolations: a rejected cycle has
    three steps between its second and its next accepted point, an accepted one has two.
    """
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, n, guessing=error, slip=error, seed=seed).responses
    trace = fit(spec, data, method=EM(track=True, tol=1e-4), se=None).history.trace
    Q = np.asarray(q_matrix)
    patterns = np.array(list(itertools.product([0, 1], repeat=Q.shape[1])))
    share = np.array([patterns[:, q == 1].mean(axis=1) for q in Q])
    expected = list(
        numpy_squarem(
            data.to_numpy(float),
            Q,
            0.2 + 0.6 * share,  # the default start
            np.full(len(patterns), 1 / len(patterns)),
            tol=1e-4,
        )
    )
    assert trace["iter"].tolist() == [steps for steps, _ in expected]
    assert np.allclose(trace["loglik"], [value for _, value in expected], rtol=0, atol=1e-8)
    assert {2, 3} <= set(np.diff(trace["iter"]))


def test_loglik_never_decreases():
    """The safeguard keeps every accepted point at least as likely as the one before.

    Fraction subtraction with DINA (256 classes, many of them nearly empty) has rejected
    extrapolations (three EM steps between two rows of the history).
    """
    data = load_fraction_subtraction()
    spec = Model.uniform(DINA(), q_matrix=data.q_matrix)
    result = fit(spec, data.responses, method=EM(track=True, max_iter=300), se=None)
    trace = result.history.trace
    assert result.converged
    assert np.all(np.diff(trace["loglik"]) >= -1e-8)
    assert set(np.diff(trace["iter"])) == {1, 2, 3}
    assert trace["iter"].iloc[-1] == result.n_iter
    assert trace["loglik"].iloc[-1] == pytest.approx(result.loglik, rel=1e-12)


def test_max_iter_counts_em_steps(q_matrix):
    """A fit stopped after ``t`` EM steps is never at an extrapolated point that was not tested."""
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 300, guessing=0.35, slip=0.3, seed=11).responses
    trace = fit(spec, data, method=EM(track=True), se=None).history.trace
    for t in range(1, 16):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stopped = fit(spec, data, method=EM(max_iter=t), se=None)
        assert stopped.n_iter == t
        assert not stopped.converged
        # At worst it is the second EM step of a cycle whose extrapolation was rejected.
        before = trace.loc[trace["iter"] <= max(t - 2, 0), "loglik"].max()
        assert stopped.loglik >= before


def test_default_accelerates_the_supported_models(q_matrix):
    """``EM()`` is ``EM(squarem=True)`` where that is supported and plain EM elsewhere."""
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 400, guessing=0.25, slip=0.2, seed=2).responses

    def iterations(model, **settings):
        return fit(model, data, method=EM(**settings), se=None).n_iter

    accelerated, plain = iterations(spec, squarem=True), iterations(spec, squarem=False)
    assert accelerated < plain
    assert iterations(spec) == accelerated
    monotone = Model.uniform(GDINA(monotone=True), q_matrix=q_matrix)
    assert iterations(monotone) == iterations(monotone, squarem=False)


def test_projected_proportions():
    """Raised to 0.1 times the reference, normalised; the classes at 0 stay there."""
    reference = jnp.asarray([[0.5, 0.3, 0.2, 0.0]])
    candidate = jnp.asarray([[0.9, -0.2, 0.01, 0.4]])
    projected = np.exp(
        np.asarray(_core._project_proportions(candidate * (reference > 0), reference))
    )[0]
    raised = np.array([0.9, 0.03, 0.02, 0.0])
    assert np.allclose(projected, raised / raised.sum())


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda q: Model.uniform(DINA(), q_matrix=q).equal_across_items(
                items=None, params=["intercept"]
            ),
            id="equal-guessing",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda q: Model.uniform(LLM(), q_matrix=q).fix(item="item1", intercept=-1.5),
            id="additive-fixed",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda q: Model.uniform(DINA(), q_matrix=q).with_latent(LogLinear(max_order=2)),
            id="log-linear",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda q: Model.uniform(GDINA(), q_matrix=q).with_hierarchy([("A1", "A2")]),
            id="hierarchy",
        ),
    ],
)
def test_same_maximum_as_plain_em(q_matrix, build):
    """Constraints, additive items, a log-linear structural model and a hierarchy: same maximum.

    Every accepted point is an M-step output, so fixed and equal parameters keep their
    constraints, and the classes that a hierarchy forbids stay at a proportion of 0.
    """
    spec = build(q_matrix)
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 1000, seed=5).responses
    tight = fit(spec, data, method=EM(squarem=False, tol=1e-9, max_iter=20000), se=None)
    fast = fit(spec, data, method=EM(squarem=True, tol=1e-7), se=None)
    assert fast.converged
    assert fast.n_iter < tight.n_iter
    assert fast.loglik == pytest.approx(tight.loglik, abs=1e-5)
    assert np.isclose(fast.loglik, numpy_loglik(fast, data))
    assert np.allclose(fast.class_probs[~fast._design.class_mask], 0)
    estimates = pd.merge(
        tight.parameters, fast.parameters, on=["item", "param"], suffixes=("_em", "_sq")
    )
    assert np.abs(estimates["estimate_em"] - estimates["estimate_sq"]).max() < 5e-3


@pytest.mark.slow
def test_multiple_groups(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    first = simulate(spec, 700, seed=4).responses
    second = simulate(spec, 600, guessing=0.25, slip=0.1, seed=5).responses
    data = pd.concat([first, second], ignore_index=True)
    labels = np.repeat(["x", "y"], [700, 600])
    grouped = spec.with_groups(x=Saturated(), y=Saturated()).free_across_groups(items=["item2"])
    plain = EM(squarem=False, tol=1e-9, max_iter=20000)
    tight = fit(grouped, data, group=labels, method=plain, se=None)
    fast = fit(grouped, data, group=labels, method=EM(squarem=True, tol=1e-7), se=None)
    assert fast.loglik == pytest.approx(tight.loglik, abs=1e-5)
    assert np.allclose(fast.class_probs.sum(axis=1), 1)
    assert np.abs(fast.class_probs - tight.class_probs).max() < 1e-3


def test_unsupported_models_are_rejected(q_matrix):
    """``squarem=True`` is an error for the models that the default fits by plain EM."""
    method = EM(squarem=True)
    data = simulate(Model.uniform(DINA(), q_matrix=q_matrix), 50, seed=1).responses
    with pytest.raises(SpecificationError, match="monotone items"):
        fit(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), data, method=method)
    with pytest.raises(SpecificationError, match="longitudinal models"):
        fit(Model.uniform(DINA(), q_matrix=q_matrix).longitudinal(times=2), data, method=method)
    with pytest.raises(SpecificationError, match="squarem must be a bool or None"):
        EM(squarem=1)  # type: ignore[arg-type]
