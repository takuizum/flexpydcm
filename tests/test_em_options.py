"""Posterior modes, starting values and a fixed mastery proportion in EM.

``EM(item_prior=..., class_prior=...)``, ``EM(init=...)`` and ``EM(fixed_mastery=...)``.
No R package estimates the posterior mode of a DCM with these priors, so the fits are checked
against an EM written in NumPy from the M-step formulas (the G-DINA EM of the flexpydcm
textbook, chapter 7): its update must leave the flexpydcm estimates unchanged (a fixed point),
and both must give the same log-likelihood.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    GDINA,
    BetaPrior,
    DirichletPrior,
    Model,
    fit,
    simulate,
)
from flexpydcm.errors import SpecificationError
from flexpydcm.latent import HigherOrder

from .conftest import numpy_loglik


def numpy_em_step(X, Q, P, pi, a=None, b=None, alpha=1.0, fix=None, bound=1e-4):
    """One EM step of the saturated G-DINA model with Beta and Dirichlet pseudo-counts.

    :math:`P_{jl} = (R_{jl} + a_j - 1) / (I_{jl} + a_j + b_j - 2)` per reduced pattern and
    :math:`\\pi_c = (I_c + \\alpha - 1) / (N + C(\\alpha - 1))`, then, with ``fix = (k, p)``,
    the proportions rescaled so that the classes mastering attribute ``k`` sum to ``p``.
    Classes are in binary counting order with the first attribute as the highest bit.
    """
    N, J = X.shape
    K = Q.shape[1]
    patterns = np.array(list(itertools.product([0, 1], repeat=K)))
    a = np.ones(J) if a is None else a
    b = np.ones(J) if b is None else b
    log_joint = X @ np.log(P) + (1 - X) @ np.log(1 - P) + np.log(pi)
    loglik = logsumexp(log_joint, axis=1, keepdims=True)
    w = np.exp(log_joint - loglik)
    n, R = w.sum(axis=0), X.T @ w
    P_new = np.empty_like(P)
    for j in range(J):
        groups = patterns[:, Q[j] == 1] @ 2 ** np.arange(Q[j].sum())[::-1]
        H = 2 ** Q[j].sum()
        n_jl = np.bincount(groups, weights=n, minlength=H)
        R_jl = np.bincount(groups, weights=R[j], minlength=H)
        p = (R_jl + a[j] - 1) / (n_jl + a[j] + b[j] - 2)
        P_new[j] = np.clip(p, bound, 1 - bound)[groups]
    C = len(patterns)
    pi_new = (n + alpha - 1) / (N + C * (alpha - 1))
    if fix is not None:
        k, value = fix
        m = patterns[:, k] == 1
        pi_new = np.where(
            m, pi_new / pi_new[m].sum() * value, pi_new / pi_new[~m].sum() * (1 - value)
        )
    return P_new, pi_new, float(loglik.sum())


@pytest.fixture(scope="module")
def data():
    q = pd.DataFrame(
        np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]]),
        index=[f"i{j + 1}" for j in range(9)],
        columns=["A1", "A2"],
    )
    responses = simulate(Model.uniform(DINA(), q_matrix=q), 150, slip=0.15, seed=7).responses
    return q, responses


TIGHT = {"tol": 1e-10, "max_iter": 50000}


def test_posterior_mode_is_a_fixed_point_of_the_numpy_em(data):
    """Item-specific Beta priors and a Dirichlet prior: the textbook's Bayes constant L = 1."""
    q, responses = data
    X, Q = responses.to_numpy(float), q.to_numpy()
    L, C, H = 1.0, 4, 2 ** Q.sum(axis=1)
    pbar = X.mean(axis=0)
    a, b = 1 + pbar * L / H, 1 + (1 - pbar) * L / H
    prior = {item: BetaPrior(a[j], b[j]) for j, item in enumerate(q.index)}
    method = EM(item_prior=prior, class_prior=DirichletPrior(1 + L / C), **TIGHT)
    result = fit(Model.uniform(GDINA(), q_matrix=q), responses, method=method)
    P, pi = result.item_class_probs, result.class_probs
    P_new, pi_new, loglik = numpy_em_step(X, Q, P, pi, a, b, alpha=1 + L / C)
    assert np.abs(P_new - P).max() < 1e-8
    assert np.abs(pi_new - pi).max() < 1e-8
    assert result.loglik == pytest.approx(loglik, abs=1e-8)
    assert np.isclose(result.loglik, numpy_loglik(result, responses))

    # The mode is not the maximum of the likelihood; its standard errors (from the Hessian of
    # the log posterior) are finite.
    ml = fit(Model.uniform(GDINA(), q_matrix=q), responses, method=EM(**TIGHT), se=None)
    assert result.loglik < ml.loglik
    assert np.isfinite(result.parameters["se"]).all()


def test_flat_priors_give_the_maximum_likelihood(data):
    q, responses = data
    spec = Model.uniform(GDINA(), q_matrix=q)
    ml = fit(spec, responses, method=EM(**TIGHT), se=None)
    flat = fit(
        spec,
        responses,
        method=EM(item_prior=BetaPrior(1, 1), class_prior=DirichletPrior(1), **TIGHT),
        se=None,
    )
    assert flat.loglik == pytest.approx(ml.loglik, abs=1e-8)
    assert np.allclose(flat.item_class_probs, ml.item_class_probs, atol=1e-6)


def test_prior_on_some_items_only(data):
    """Items left out of the mapping keep the maximum-likelihood M-step."""
    q, responses = data
    X, Q = responses.to_numpy(float), q.to_numpy()
    result = fit(
        Model.uniform(DINA(), q_matrix=q),
        responses,
        method=EM(item_prior={"i3": BetaPrior(3.0, 2.0)}, **TIGHT),
        se=None,
    )
    # DINA has two probabilities per item (guessing and non-slip); with Beta(3, 2) each is
    # (expected successes + 2) / (expected persons + 3) at the fixed point.
    posterior = result.posterior
    x = X[:, 2]
    mastered = (result._design.patterns[:, Q[2] == 1] == 1).all(axis=1)
    n1, n0 = posterior[:, mastered].sum(), posterior[:, ~mastered].sum()
    r1, r0 = x @ posterior[:, mastered].sum(axis=1), x @ posterior[:, ~mastered].sum(axis=1)
    p = result.item_class_probs[2]
    assert p[mastered][0] == pytest.approx((r1 + 2) / (n1 + 3), abs=1e-7)
    assert p[~mastered][0] == pytest.approx((r0 + 2) / (n0 + 3), abs=1e-7)


def test_fixed_mastery_matches_the_numpy_em_and_gives_the_profile(data):
    q, responses = data
    X, Q = responses.to_numpy(float), q.to_numpy()
    spec = Model.uniform(GDINA(), q_matrix=q)
    ml = fit(spec, responses, method=EM(**TIGHT), se=None)
    mastery = float(ml.attributes.set_index("attribute").loc["A1", "prevalence"])
    for value in (0.3, mastery):
        method = EM(fixed_mastery={"A1": value}, init=ml, **TIGHT)
        fixed = fit(spec, responses, method=method, se=None)
        assert float(
            fixed.attributes.set_index("attribute").loc["A1", "prevalence"]
        ) == pytest.approx(value, abs=1e-12)
        P_new, pi_new, loglik = numpy_em_step(
            X, Q, fixed.item_class_probs, fixed.class_probs, fix=(0, value)
        )
        assert np.abs(P_new - fixed.item_class_probs).max() < 1e-8
        assert np.abs(pi_new - fixed.class_probs).max() < 1e-8
        assert fixed.loglik == pytest.approx(loglik, abs=1e-8)
        assert fixed.n_params == ml.n_params - 1
    # At the estimated mastery proportion the constraint does not bind.
    assert fixed.loglik == pytest.approx(ml.loglik, abs=1e-6)


def test_init_starts_from_an_earlier_fit(data):
    q, responses = data
    spec = Model.uniform(GDINA(), q_matrix=q)
    first = fit(spec, responses, method=EM(**TIGHT), se=None)
    again = fit(spec, responses, method=EM(init=first, **TIGHT), se=None)
    assert again.n_iter <= 2
    assert np.allclose(again.item_class_probs, first.item_class_probs, atol=1e-8)
    assert again.loglik == pytest.approx(first.loglik, abs=1e-10)
    # Several starts: the earlier fit replaces the default first start.
    multi = fit(spec, responses, method=EM(init=first, n_starts=3, **TIGHT), se=None)
    assert multi.loglik >= first.loglik - 1e-8
    assert multi.starts["n_iter"].iloc[0] <= 2

    with pytest.raises(SpecificationError, match="same items"):
        fit(Model.uniform(DINA(), q_matrix=q), responses, method=EM(init=first))
    with pytest.raises(SpecificationError, match="needs a FitResult"):
        fit(spec, responses, method=EM(init="first"))  # type: ignore[arg-type]


def test_refits_drop_init(data):
    """item_model_tests() fits reduced models, which cannot start from the G-DINA fit."""
    q, responses = data
    spec = Model.uniform(GDINA(), q_matrix=q)
    first = fit(spec, responses, se=None)
    result = fit(spec, responses, method=EM(init=first), se="opg")
    tests = result.item_model_tests(responses, items=["i3"])
    assert np.isfinite(tests["x2"]).all()


def test_invalid_options(data, q_matrix):
    q, responses = data
    with pytest.raises(SpecificationError, match="at least 1"):
        EM(item_prior=BetaPrior(0.5, 2))
    with pytest.raises(SpecificationError, match="at least 1"):
        EM(class_prior=DirichletPrior(0.5))
    with pytest.raises(SpecificationError, match="one attribute"):
        EM(fixed_mastery={"A1": 0.3, "A2": 0.4})
    with pytest.raises(SpecificationError, match=r"in \(0, 1\)"):
        EM(fixed_mastery={"A1": 1.0})
    with pytest.raises(SpecificationError, match="closed-form M-step"):
        fit(Model.uniform(ACDM(), q_matrix=q), responses, method=EM(item_prior=BetaPrior(2, 2)))
    with pytest.raises(SpecificationError, match="unknown items"):
        fit(Model.uniform(DINA(), q_matrix=q), responses, method=EM(item_prior={"x": BetaPrior()}))
    with pytest.raises(SpecificationError, match="pass se=None"):
        fit(Model.uniform(DINA(), q_matrix=q), responses, method=EM(fixed_mastery={"A1": 0.4}))
    with pytest.raises(SpecificationError, match="not an attribute"):
        fit(
            Model.uniform(DINA(), q_matrix=q),
            responses,
            method=EM(fixed_mastery={"B": 0.4}),
            se=None,
        )
    with pytest.raises(SpecificationError, match="saturated distribution"):
        fit(
            Model.uniform(DINA(), q_matrix=q).with_latent(HigherOrder(slopes="equal")),
            responses,
            method=EM(class_prior=DirichletPrior(2)),
        )
    with pytest.raises(SpecificationError, match="longitudinal"):
        fit(
            Model.uniform(DINA(), q_matrix=q).longitudinal(times=2),
            responses,
            method=EM(item_prior=BetaPrior(2, 2)),
        )
