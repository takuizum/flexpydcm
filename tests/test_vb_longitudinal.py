"""Variational Bayes for longitudinal (hidden Markov) DCMs (Yamaguchi & Martinez, 2024).

Checked without R here: every iteration against a direct NumPy implementation (forward and
backward recursions on the probability scale), the bound against the exact log evidence of a
tiny problem (all paths of all persons enumerated), a limit in which the model is a
cross-sectional one, and simulated data.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import betaln, digamma, gammaln

from flexpydcm import ACDM, DINA, EM, GDINA, VB, BetaPrior, DirichletPrior, Model, fit
from flexpydcm._data import prepare_responses
from flexpydcm._design import compile_design
from flexpydcm._longitudinal import time_arrays
from flexpydcm.errors import SpecificationError

Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])


def simulate_paths(n_persons, n_times, seed):
    """DINA responses (guessing 0.2, slip 0.15) of persons who learn over time."""
    rng = np.random.default_rng(seed)
    patterns = compile_design(Model.uniform(DINA(), q_matrix=Q)).patterns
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
        mastered = patterns[current] @ Q.T == Q.sum(axis=1)
        responses = (rng.random(mastered.shape) < np.where(mastered, 0.85, 0.2)).astype(float)
        for j in range(len(Q)):
            columns[f"item{j + 1}_t{t + 1}"] = responses[:, j]
    return pd.DataFrame(columns), np.stack(classes, axis=1), initial, transition


def kl_dirichlet(alpha, alpha0):
    return (
        gammaln(alpha.sum())
        - gammaln(alpha0.sum())
        + np.sum(gammaln(alpha0) - gammaln(alpha))
        + np.sum((alpha - alpha0) * (digamma(alpha) - digamma(alpha.sum())))
    )


def kl_beta(a, b, a0, b0):
    return (
        betaln(a0, b0)
        - betaln(a, b)
        + (a - a0) * digamma(a)
        + (b - b0) * digamma(b)
        - (a - a0 + b - b0) * digamma(a + b)
    )


def reference_update(result, data, *, item_prior=(1.0, 1.0), class_prior=1.0, transition_prior=1.0):
    """One update on the probability scale; returns the new state and the ELBO at the old."""
    spec, design = result.spec, result._design
    X, W = time_arrays(spec, design, *prepare_responses(spec, data)[:2])
    H = design.H
    a, b = result.beta_a, result.beta_b
    delta, omega = result.initial_dirichlet, result.transition_dirichlet
    n_persons, n_times, _ = X.shape
    log_p = np.einsum("jg,jlg->jl", digamma(a) - digamma(a + b), H)
    log_1mp = np.einsum("jg,jlg->jl", digamma(b) - digamma(a + b), H)
    emission = np.exp(
        np.einsum("ntj,jl->ntl", W * X, log_p) + np.einsum("ntj,jl->ntl", W * (1 - X), log_1mp)
    )
    start = np.exp(digamma(delta) - digamma(delta.sum()))
    step = np.exp(digamma(omega) - digamma(omega.sum(axis=2, keepdims=True)))
    forward = np.zeros_like(emission)
    scale = np.zeros((n_persons, n_times))
    for t in range(n_times):
        unscaled = emission[:, t] * (start if t == 0 else forward[:, t - 1] @ step[t - 1])
        scale[:, t] = unscaled.sum(axis=1)
        forward[:, t] = unscaled / scale[:, [t]]
    backward = np.ones_like(emission)
    for t in range(n_times - 2, -1, -1):
        unscaled = (emission[:, t + 1] * backward[:, t + 1]) @ step[t].T
        backward[:, t] = unscaled / unscaled.sum(axis=1, keepdims=True)
    marginal = forward * backward
    marginal /= marginal.sum(axis=2, keepdims=True)
    pairs = np.zeros_like(omega)
    for t in range(n_times - 1):
        joint = (
            forward[:, t, :, None] * step[t] * (emission[:, t + 1] * backward[:, t + 1])[:, None]
        )
        pairs[t] = (joint / joint.sum(axis=(1, 2), keepdims=True)).sum(axis=0)
    groups = H.sum(axis=1) > 0
    elbo = (
        np.log(scale).sum()
        - kl_beta(a, b, *item_prior)[groups].sum()
        - kl_dirichlet(delta, np.full_like(delta, class_prior))
        - sum(
            kl_dirichlet(row, np.full_like(row, transition_prior)) for row in omega.reshape(-1, 4)
        )
    )
    correct = np.einsum("ntj,ntl,jlg->jg", W * X, marginal, H)
    wrong = np.einsum("ntj,ntl,jlg->jg", W * (1 - X), marginal, H)
    return (
        item_prior[0] + correct,
        item_prior[1] + wrong,
        class_prior + marginal[:, 0].sum(axis=0),
        transition_prior + pairs,
        elbo,
        marginal,
    )


@pytest.fixture(scope="module")
def three_times():
    data, classes, initial, transition = simulate_paths(1500, 3, seed=1)
    data.iloc[::7, 8:16] = np.nan  # some persons miss the second time point
    data.iloc[::11, 3] = np.nan
    return data, classes, initial, transition


@pytest.mark.parametrize(("item_model", "invariant"), [(DINA(), True), (GDINA(), False)])
def test_every_iteration_is_the_reference_update(three_times, item_model, invariant):
    data = three_times[0].iloc[:300]
    spec = Model.uniform(item_model, q_matrix=Q).longitudinal(times=3, invariant=invariant)
    priors = {"item_prior": (1.5, 0.8), "class_prior": 0.6, "transition_prior": 2.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [
            fit(
                spec,
                data,
                method=VB(
                    max_iter=k,
                    tol=1e-300,
                    item_prior=BetaPrior(*priors["item_prior"]),
                    class_prior=DirichletPrior(priors["class_prior"]),
                    transition_prior=DirichletPrior(priors["transition_prior"]),
                ),
            )
            for k in (1, 2, 3, 30)
        ]
    for before, after in itertools.pairwise(fits[:3]):
        a, b, delta, omega, elbo, marginal = reference_update(before, data, **priors)
        assert elbo == pytest.approx(before.elbo, abs=1e-8)
        assert np.allclose(marginal, before.posterior, atol=1e-10)
        groups = before._design.H.sum(axis=1) > 0
        assert np.allclose(a[groups], after.beta_a[groups], rtol=1e-10)
        assert np.allclose(b[groups], after.beta_b[groups], rtol=1e-10)
        assert np.allclose(delta, after.initial_dirichlet, rtol=1e-10)
        assert np.allclose(omega, after.transition_dirichlet, rtol=1e-10)
    elbos = [result.elbo for result in fits]
    assert (np.diff(elbos) > -1e-8).all()


def test_elbo_increases_monotonically(three_times):
    data = three_times[0].iloc[:400]
    spec = Model.uniform(GDINA(), q_matrix=Q).longitudinal(times=3)
    elbos = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n_iter in range(1, 40):
            elbos.append(fit(spec, data, method=VB(max_iter=n_iter, tol=1e-300)).elbo)
    assert (np.diff(elbos) > -1e-8).all()
    assert elbos[-1] - elbos[0] > 1


def test_elbo_is_below_the_exact_log_evidence():
    """All 4^5 assignments of 5 persons to paths of 2 classes at 2 time points."""
    x = np.array(
        [
            [1, 1, 0, 1, 1, 1],
            [0, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, 1, 0],
            [1, 0, 1, 0, 0, 1],
        ],
        dtype=float,
    )  # columns: 3 items at t1, then at t2
    spec = Model.uniform(DINA(), q_matrix=np.array([[1], [1], [1]])).longitudinal(times=2)
    result = fit(spec, x, method=VB(tol=1e-12))

    def log_beta(alpha):
        return gammaln(alpha).sum() - gammaln(alpha.sum())

    terms = []
    for assignment in itertools.product(range(4), repeat=len(x)):
        first, second = np.divmod(np.array(assignment), 2)
        term = log_beta(1 + np.bincount(first, minlength=2)) - log_beta(np.ones(2))
        for c in (0, 1):
            moves = np.bincount(second[first == c], minlength=2)
            term += log_beta(1 + moves) - log_beta(np.ones(2))
        classes = np.concatenate([first, second])
        for j in range(3):
            answers = np.concatenate([x[:, j], x[:, 3 + j]])
            for c in (0, 1):
                correct = answers[classes == c].sum()
                wrong = (classes == c).sum() - correct
                term += betaln(1 + correct, 1 + wrong) - betaln(1, 1)
        terms.append(term)
    log_evidence = np.logaddexp.reduce(terms)
    # a bound, and not a loose one for 5 persons (the gap is 3.2 here)
    assert log_evidence - 5 < result.elbo <= log_evidence + 1e-10


@pytest.mark.parametrize("invariant", [True, False])
def test_limit_of_a_cross_sectional_model(invariant):
    """No responses at the second time point and nearly fixed uniform transitions."""
    data = simulate_paths(400, 2, seed=5)[0]
    first = data.iloc[:, : len(Q)]
    data.iloc[:, len(Q) :] = np.nan
    base = Model.uniform(DINA(), q_matrix=Q)
    cross = fit(base, first.to_numpy(), method=VB(tol=1e-10))
    longitudinal = fit(
        base.longitudinal(times=2, invariant=invariant),
        data,
        method=VB(tol=1e-10, transition_prior=DirichletPrior(1e9)),
    )
    assert longitudinal.elbo == pytest.approx(cross.elbo, abs=1e-4)
    assert np.allclose(longitudinal.beta_a[: len(Q)], cross.beta_a, rtol=1e-6)
    assert np.allclose(longitudinal.beta_b[: len(Q)], cross.beta_b, rtol=1e-6)
    assert np.allclose(longitudinal.initial_dirichlet, cross.dirichlet, rtol=1e-6)
    assert np.allclose(longitudinal.posterior[:, 0], cross.posterior, atol=1e-6)


def test_recovery_and_agreement_with_em(three_times):
    data, classes, initial, transition = three_times
    spec = Model.uniform(DINA(), q_matrix=Q).longitudinal(times=3)
    vb = fit(spec, data, method=VB())
    em = fit(spec, data, method=EM(), se=None)
    assert vb.converged
    assert vb.elbo < em.loglik
    assert np.abs(vb.item_class_probs - em.item_class_probs).max() < 0.02
    assert np.abs(vb.initial_probs - em.initial_probs).max() < 0.02
    assert np.abs(vb.initial_probs - initial).max() < 0.06
    assert np.abs(vb.classes["proportion"] - em.classes["proportion"]).max() < 0.02
    # the rows of frequent classes; a row of a rare class stays near its prior
    frequent = vb.transition_dirichlet.sum(axis=2) > 150
    assert np.abs(vb.transition_probs - transition)[frequent].max() < 0.1
    mastery = vb.score(data)
    truth = vb._design.patterns[classes]  # (N, T, K)
    assert ((mastery.to_numpy().reshape(truth.shape) > 0.5) == truth).mean() > 0.85
    assert np.allclose(
        mastery.to_numpy().reshape(truth.shape), vb.posterior @ vb._design.patterns, atol=1e-8
    )


def test_tables(three_times):
    data = three_times[0].iloc[:300]
    spec = Model.uniform(GDINA(), q_matrix=Q).longitudinal(
        times=["pre", "post", "late"], invariant=False
    )
    result = fit(spec, data.set_axis(spec.response_items, axis=1), method=VB())
    assert result.beta_a.shape[0] == 3 * len(Q)
    assert result.transition_dirichlet.shape == (2, 4, 4)
    assert np.allclose(result.transition_probs.sum(axis=2), 1)
    transitions = result.transitions
    assert list(transitions.columns) == [
        "from_time", "to_time", "from", "to", "probability", "sd",
    ]  # fmt: skip
    assert (transitions["sd"] > 0).all()
    items = result.item_probabilities
    assert list(items.columns) == ["item", "pattern", "probability", "sd"]
    assert items["item"].iloc[0] == "item1_pre"
    assert (items["sd"] > 0).all()
    assert np.allclose(result.classes.groupby("time", sort=False)["proportion"].sum(), 1)
    assert np.allclose(
        result.attribute_transitions.groupby(["from_time", "attribute", "from"])[
            "probability"
        ].sum(),
        1,
    )
    assert "ELBO" in repr(result)
    assert "variational Bayes" in repr(result)


def test_errors(three_times):
    data = three_times[0].iloc[:50]
    spec = Model.uniform(ACDM(), q_matrix=Q).longitudinal(times=3)
    with pytest.raises(SpecificationError, match="ACDM"):
        fit(spec, data, method=VB())
    with pytest.raises(SpecificationError, match="transition_prior"):
        VB(transition_prior=1.0)
    with pytest.raises(SpecificationError, match="no groups"):
        fit(
            Model.uniform(DINA(), q_matrix=Q).longitudinal(times=3),
            data,
            group=np.zeros(len(data)),
            method=VB(),
        )
