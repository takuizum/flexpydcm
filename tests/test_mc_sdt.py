"""MC-SDT model by stick-breaking variational Bayes (``fit_mc_sdt``).

Checked in several ways:

- the converged fits of both variants equal the author's Julia implementation for the IMPS 2026
  talk (``tests/reference/mc_sdt_julia.json``, written by
  ``benchmarks/compare_mc_sdt_julia.py``);
- every update and the bound equal a direct NumPy implementation written per person and item
  from the model's definition, with and without missing responses and with other priors;
- the mean-field bound never decreases and is stationary at the fixed point (automatic
  differentiation), and the collapsed fixed point solves its update equations;
- the option probabilities are DeCarlo's (2021) softmax model with the same d;
- simulated parameters are recovered, and the collapsed variant overstates d less than the mean
  field one.
"""

import json
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import betaln, digamma, expit, logsumexp

from flexpydcm import VB, BetaPrior, DirichletPrior, NormalPrior, fit_mc_sdt
from flexpydcm._core import mc_sdt_cavi, mc_sdt_elbo, mc_sdt_expected_logs
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.mc_sdt import (
    START_DISCRIMINATION,
    START_VARIANCE,
    _check_options,
    _design,
    _responses,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_mc_sdt_julia import differences

REFERENCE = json.loads((Path(__file__).parent / "reference" / "mc_sdt_julia.json").read_text())
INFERENCES = ["mean_field", "collapsed"]


def simulate_softmax(n_persons, n_options, seed, d_range=(1.5, 3.0)):
    """Draw responses from DeCarlo's (2021) softmax form; returns data, keys, d, lambda."""
    rng = np.random.default_rng(seed)
    ability = rng.beta(2, 2, n_persons)
    columns, keys, d = {}, {}, []
    for j, n in enumerate(n_options):
        key = int(rng.integers(1, n + 1))
        known = rng.random(n_persons) < ability
        d.append(rng.uniform(*d_range))
        utility = np.tile(np.append(0.0, rng.normal(0, 0.5, n - 1)), (n_persons, 1))
        utility[:, 0] += d[-1] * known
        probs = np.exp(utility - logsumexp(utility, axis=1, keepdims=True))
        position = (rng.random((n_persons, 1)) > probs.cumsum(axis=1)).sum(axis=1)
        order = np.array([key] + [h for h in range(1, n + 1) if h != key])
        columns[f"i{j + 1}"] = order[np.minimum(position, n - 1)].astype(float)
        keys[f"i{j + 1}"] = key
    return pd.DataFrame(columns), keys, np.array(d), ability


@pytest.fixture(scope="module")
def small():
    return simulate_softmax(250, [4, 3, 5, 4, 2, 4], seed=1)


# -- the Julia implementation ----------------------------------------------------------------


def test_matches_the_julia_implementation():
    results = differences(REFERENCE)
    # the Julia fits stop on the relative change of the bound, so d is settled to about 1e-4
    assert results["mean_field"]["d"] < 5e-4
    assert results["mean_field"]["b"] < 5e-4
    assert results["mean_field"]["lambda"] < 5e-5
    assert results["mean_field"]["elbo"] < 1e-6
    for name in ("d", "b", "lambda"):
        assert results["collapsed"][name] < 1e-5
    assert results["collapsed"]["elbo"] < 1e-6  # Julia reports the same bound
    assert results["mean_field"]["converged"] and results["collapsed"]["converged"]


# -- every update against NumPy -------------------------------------------------------------


def kernel_inputs(data, keys, method, ability_prior):
    items, ordered = _check_options(data, keys, None)
    design = _design(items, ordered)
    reached, chosen, observed = _responses(data, design)
    kinds = design.kinds
    intercept, discrimination = method.intercept_prior, method.discrimination_prior
    prior_mean = np.select([kinds == 0, kinds == 1], [intercept.mean, discrimination.mean], 0.0)
    prior_sd = np.select([kinds == 0, kinds == 1], [intercept.sd, discrimination.sd], 1.0)
    mean0 = np.where(kinds == 1, START_DISCRIMINATION, 0.0)
    cov0 = np.stack([np.diag(v) for v in np.where(kinds >= 0, START_VARIANCE, prior_sd**2)])
    arrays = dict(
        branch_design=jnp.asarray(design.branch_design),
        offsets=jnp.asarray(design.offsets),
        reached=jnp.asarray(reached),
        chosen=jnp.asarray(chosen),
        observed=jnp.asarray(observed),
    )
    priors = dict(
        prior_mean=jnp.asarray(prior_mean),
        prior_precision=jnp.asarray(1 / prior_sd**2),
        prior_a=ability_prior.a,
        prior_b=ability_prior.b,
    )
    return design, arrays, priors, mean0, cov0


def branch_vectors(n_options):
    """x_t(s) from the definition: u_key = 0, u_h(s) = b_h - d s; parameters (b..., d)."""

    def utility(position, s):
        e = np.zeros(n_options)  # n_options - 1 intercepts and d
        if position > 0:
            e[position - 1] = 1.0
            e[-1] = -s
        return e

    return [[utility(t, s) - utility(t + 1, s) for s in (0, 1)] for t in range(n_options - 1)]


def numpy_step(data, options, means, covs, knowledge, prior, collapsed):
    """One iteration (q(S), q(lambda), q(theta)); returns the new state and the bound at the
    input state, written per person and item."""
    values = data.to_numpy(dtype=float)
    n_persons, n_items = values.shape
    observed = ~np.isnan(values)
    n_obs = observed.sum(axis=1)
    a = prior["a"] + np.where(observed, knowledge, 0).sum(axis=1)
    b = prior["b"] + n_obs - np.where(observed, knowledge, 0).sum(axis=1)

    def logs(j, m, V):
        """ell[i, s]; also the branch moments."""
        codes = options[j]
        xs = branch_vectors(len(codes))
        offsets = [-np.log(len(codes) - 1 - t) for t in range(len(codes) - 1)]
        mu = np.array([[offsets[t] + xs[t][s] @ m for s in (0, 1)] for t in range(len(xs))])
        c = np.sqrt(
            np.maximum(
                mu**2
                + np.array([[xs[t][s] @ V @ xs[t][s] for s in (0, 1)] for t in range(len(xs))]),
                0,
            )
        )
        ell = np.zeros((n_persons, 2))
        for i in range(n_persons):
            if not observed[i, j]:
                continue
            position = codes.index(int(values[i, j]))
            for t in range(min(position + 1, len(codes) - 1)):
                z = 1.0 if t == position else 0.0
                ell[i] += (
                    (z - 0.5) * mu[t] - np.log(2) - (np.logaddexp(c[t] / 2, -c[t] / 2) - np.log(2))
                )
        return ell, xs, offsets, mu, c

    ells = [logs(j, means[j], covs[j]) for j in range(n_items)]
    # bound at the input state
    elbo = 0.0
    log_known, log_unknown = digamma(a) - digamma(a + b), digamma(b) - digamma(a + b)
    for i in range(n_persons):
        for j in range(n_items):
            if not observed[i, j]:
                continue
            p = knowledge[i, j]
            entropy = 0.0 if p in (0.0, 1.0) else -p * np.log(p) - (1 - p) * np.log(1 - p)
            elbo += (
                (1 - p) * (ells[j][0][i, 0] + log_unknown[i])
                + p * (ells[j][0][i, 1] + log_known[i])
                + entropy
            )
        elbo -= (
            betaln(prior["a"], prior["b"])
            - betaln(a[i], b[i])
            + (a[i] - prior["a"]) * digamma(a[i])
            + (b[i] - prior["b"]) * digamma(b[i])
            + (prior["a"] - a[i] + prior["b"] - b[i]) * digamma(a[i] + b[i])
        )
    for j in range(n_items):
        m, V, m0, sd0 = means[j], covs[j], prior["mean"][j], prior["sd"][j]
        elbo -= 0.5 * (
            np.sum((np.diag(V) + (m - m0) ** 2) / sd0**2)
            - len(m)
            + np.sum(np.log(sd0**2))
            - np.linalg.slogdet(V)[1]
        )
    # q(S)
    new_knowledge = np.zeros_like(knowledge)
    for i in range(n_persons):
        for j in range(n_items):
            if not observed[i, j]:
                continue
            if collapsed:
                others = sum(knowledge[i, k] for k in range(n_items) if k != j and observed[i, k])
                rest = n_obs[i] - 1 - others
                prior_logit = np.log(prior["a"] + others) - np.log(prior["b"] + rest)
            else:
                prior_logit = digamma(a[i]) - digamma(b[i])
            new_knowledge[i, j] = expit(prior_logit + ells[j][0][i, 1] - ells[j][0][i, 0])
    # q(theta)
    new_means, new_covs = [], []
    for j in range(n_items):
        _, xs, offsets, _, c = ells[j]
        m0, sd0 = prior["mean"][j], prior["sd"][j]
        precision = np.diag(1 / sd0**2)
        linear = m0 / sd0**2
        codes = options[j]
        for i in range(n_persons):
            if not observed[i, j]:
                continue
            position = codes.index(int(values[i, j]))
            for t in range(min(position + 1, len(codes) - 1)):
                z = 1.0 if t == position else 0.0
                for s in (0, 1):
                    w = new_knowledge[i, j] if s == 1 else 1 - new_knowledge[i, j]
                    omega = np.tanh(c[t, s] / 2) / (2 * c[t, s])
                    x = xs[t][s]
                    precision += w * omega * np.outer(x, x)
                    linear += w * (z - 0.5 - omega * offsets[t]) * x
        new_covs.append(np.linalg.inv(precision))
        new_means.append(new_covs[-1] @ linear)
    return new_means, new_covs, new_knowledge, elbo


@pytest.mark.parametrize("inference", INFERENCES)
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize(("sd", "a", "b"), [(2.0, 1.0, 1.0), (0.8, 2.0, 0.5)])
def test_iteration_matches_numpy(small, inference, missing, sd, a, b):
    data, keys, _, _ = small
    data = data.iloc[:120]
    if missing:
        data = data.mask(np.random.default_rng(0).random(data.shape) < 0.15)
    method = VB(
        intercept_prior=NormalPrior(0.2, sd), discrimination_prior=NormalPrior(1.0, 1.5 * sd)
    )
    design, arrays, priors, mean0, cov0 = kernel_inputs(data, keys, method, BetaPrior(a, b))
    options = [list(codes) for codes in design.options]
    sizes = [len(codes) for codes in options]
    prior = {
        "a": a,
        "b": b,
        "mean": [np.append(np.full(n - 1, 0.2), 1.0) for n in sizes],
        "sd": [np.append(np.full(n - 1, sd), 1.5 * sd) for n in sizes],
    }
    means = [mean0[j, :n] for j, n in enumerate(sizes)]
    covs = [cov0[j, :n, :n] for j, n in enumerate(sizes)]
    knowledge = np.where(data.notna().to_numpy(), 0.5, 0.0)
    for n_iter in (1, 2, 3):
        means, covs, knowledge, elbo_before = numpy_step(
            data, options, means, covs, knowledge, prior, inference == "collapsed"
        )
        out = mc_sdt_cavi(
            **arrays,
            mean_init=jnp.asarray(mean0),
            cov_init=jnp.asarray(cov0),
            knowledge_init=jnp.full(knowledge.shape, 0.5),
            **priors,
            tol=0.0,
            max_iter=n_iter,
            collapsed=inference == "collapsed",
        )
        for j, n in enumerate(sizes):
            np.testing.assert_allclose(np.asarray(out.mean)[j, :n], means[j], rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(
                np.asarray(out.cov)[j, :n, :n], covs[j], rtol=1e-9, atol=1e-12
            )
        np.testing.assert_allclose(np.asarray(out.knowledge), knowledge, rtol=1e-9, atol=1e-12)
        _, _, _, elbo = numpy_step(data, options, means, covs, knowledge, prior, False)
        assert float(out.elbo) == pytest.approx(elbo, rel=1e-11)
        assert np.isfinite(elbo_before)


# -- the bound -------------------------------------------------------------------------------


def test_mean_field_bound_never_decreases(small):
    data, keys, _, _ = small
    _, arrays, priors, mean0, cov0 = kernel_inputs(data, keys, VB(), BetaPrior())
    elbos = [
        float(
            mc_sdt_cavi(
                **arrays,
                mean_init=jnp.asarray(mean0),
                cov_init=jnp.asarray(cov0),
                knowledge_init=jnp.full(data.shape, 0.5),
                **priors,
                tol=0.0,
                max_iter=k,
            ).elbo
        )
        for k in range(1, 40)
    ]
    assert np.all(np.diff(elbos) >= -1e-9 * np.abs(elbos[1:]))
    assert elbos[-1] > elbos[0]


def bound_function(arrays, priors):
    def bound(mean, cov, logit_knowledge, a, b):
        return mc_sdt_elbo(mean, cov, jax.nn.sigmoid(logit_knowledge), a, b, **arrays, **priors)

    return bound


@pytest.mark.parametrize("inference", INFERENCES)
def test_fixed_point(small, inference):
    """Mean field: the gradient of the bound vanishes in every direction. Collapsed: the
    item parameters maximize the bound given q(S) (zero gradient in m and V), and q(S) solves
    its leave-one-out update."""
    data, keys, _, _ = small
    _, arrays, priors, mean0, cov0 = kernel_inputs(data, keys, VB(), BetaPrior())
    out = mc_sdt_cavi(
        **arrays,
        mean_init=jnp.asarray(mean0),
        cov_init=jnp.asarray(cov0),
        knowledge_init=jnp.full(data.shape, 0.5),
        **priors,
        tol=1e-13,
        max_iter=50000,
        collapsed=inference == "collapsed",
    )
    assert bool(out.converged)
    knowledge = jnp.clip(out.knowledge, 1e-300, 1 - 1e-16)
    logit = jnp.log(knowledge) - jnp.log1p(-knowledge)
    bound = bound_function(arrays, priors)
    assert float(bound(out.mean, out.cov, logit, out.ability_a, out.ability_b)) == pytest.approx(
        float(out.elbo), rel=1e-12
    )
    g_mean, g_cov, g_logit, g_a, g_b = jax.grad(bound, argnums=(0, 1, 2, 3, 4))(
        out.mean, out.cov, logit, out.ability_a, out.ability_b
    )
    used = np.asarray(arrays["branch_design"]).any(axis=(1, 2))  # (J, P)
    assert np.abs(np.asarray(g_mean)[used]).max() < 1e-6
    symmetric = np.asarray(g_cov + jnp.swapaxes(g_cov, 1, 2)) / 2
    assert np.abs(symmetric[used[:, :, None] & used[:, None, :]]).max() < 1e-6
    observed = np.asarray(arrays["observed"])
    if inference == "mean_field":
        assert np.abs(np.asarray(g_logit)[observed]).max() < 1e-6
        assert np.abs(np.asarray(g_a)).max() < 1e-6 and np.abs(np.asarray(g_b)).max() < 1e-6
    else:
        # q(lambda) is Beta(a0 + sum phi, b0 + sum (1 - phi)), and q(S) solves its update
        phi = np.asarray(out.knowledge)
        n_obs = observed.sum(axis=1)
        np.testing.assert_allclose(np.asarray(out.ability_a), 1 + phi.sum(axis=1), rtol=1e-12)
        np.testing.assert_allclose(
            np.asarray(out.ability_b), 1 + (n_obs - phi.sum(axis=1)), rtol=1e-12
        )
        ell = np.asarray(
            mc_sdt_expected_logs(
                out.mean, out.cov, arrays["branch_design"], arrays["offsets"],
                arrays["reached"], arrays["chosen"],
            )
        )  # fmt: skip
        others = phi.sum(axis=1, keepdims=True) - phi
        update = expit(
            np.log(1 + others)
            - np.log(1 + (n_obs[:, None] - 1 - others))
            + ell[..., 1]
            - ell[..., 0]
        )
        np.testing.assert_allclose(phi[observed], update[observed], atol=1e-10)


# -- DeCarlo's softmax model ------------------------------------------------------------------


@pytest.mark.parametrize("inference", INFERENCES)
def test_is_decarlos_softmax_model(small, inference):
    """With b_h = log P(h | S=0) / P(key | S=0), the softmax of u_key = d S, u_h = b_h gives the
    option probabilities of those who know the answer, with the estimated d."""
    data, keys, _, _ = small
    result = fit_mc_sdt(data, keys=keys, method=VB(tol=1e-8), inference=inference)
    probs = result.option_probs
    d = result.parameters.query("param == 'discrimination'").set_index("item")["mean"]
    for item in result.items:
        table = probs.loc[item].to_numpy()  # key first
        b = np.log(table[:, 0] / table[0, 0])
        u = b + d[item] * (np.arange(len(b)) == 0)
        np.testing.assert_allclose(np.exp(u - logsumexp(u)), table[:, 1], rtol=1e-10)
        np.testing.assert_allclose(table.sum(axis=0), 1, rtol=1e-12)


# -- recovery --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def recovery():
    data, keys, d, ability = simulate_softmax(1500, [4] * 30, seed=5)
    fits = {
        inference: fit_mc_sdt(
            data, keys=keys, method=VB(tol=1e-8, max_iter=20000), inference=inference
        )
        for inference in INFERENCES
    }
    return d, ability, fits


def test_recovers_the_parameters(recovery):
    """The mean-field factorization of lambda and S overstates d (Julia gives the same); the
    collapsed updates overstate it less. The other parameters and lambda are recovered."""
    d, ability, fits = recovery
    estimates = {}
    for inference, result in fits.items():
        assert result.converged
        estimates[inference] = result.parameters.query("param == 'discrimination'")[
            "mean"
        ].to_numpy()
        assert np.corrcoef(estimates[inference], d)[0, 1] > 0.6
        assert np.corrcoef(result.abilities["mean"], ability)[0, 1] > 0.75
    bias = {name: (value - d).mean() for name, value in estimates.items()}
    assert 0 < bias["collapsed"] < bias["mean_field"]


def test_summary_and_tables(small):
    data, keys, _, _ = small
    result = fit_mc_sdt(data, keys=keys, method=VB(tol=1e-6))
    assert "MC-SDT model, variational Bayes (collapsed" in repr(result)
    parameters = result.parameters
    assert list(parameters.columns) == ["item", "param", "option", "mean", "sd"]
    counts = parameters.groupby("item")["param"].apply(lambda p: (p == "discrimination").sum())
    assert (counts == 1).all()
    assert parameters["option"].isna().sum() == len(result.items)
    assert result.options[0][0] == keys["i1"]  # key first
    abilities = result.abilities
    assert ((abilities["mean"] > 0) & (abilities["mean"] < 1)).all()
    assert (abilities["sd"] > 0).all()
    assert result.knowledge.shape == data.shape
    assert result.option_probs.index.names == ["item", "option"]


def test_options_never_chosen(small):
    data, keys, _, _ = small
    data = data.copy()
    data["i5"] = data["i5"].where(data["i5"] == keys["i5"], np.nan)  # the distractor is unseen
    options = {"i5": [1, 2]}
    result = fit_mc_sdt(data, keys=keys, options=options, method=VB(tol=1e-6))
    assert sorted(result.options[result.items.index("i5")]) == [1, 2]
    with pytest.raises(SpecificationError, match="at least two options"):
        fit_mc_sdt(data, keys=keys, method=VB(tol=1e-6))


def test_missing_responses_are_skipped(small):
    data, keys, _, _ = small
    masked = data.mask(np.random.default_rng(1).random(data.shape) < 0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = fit_mc_sdt(masked, keys=keys, method=VB(tol=1e-6))
    assert np.isfinite(result.elbo)
    assert result.knowledge.isna().to_numpy().sum() == masked.isna().to_numpy().sum()


def test_not_converged_warns(small):
    data, keys, _, _ = small
    with pytest.warns(ConvergenceWarning):
        fit_mc_sdt(data, keys=keys, method=VB(max_iter=2))


def test_specification_errors(small):
    data, keys, _, _ = small
    with pytest.raises(SpecificationError, match="VB only"):
        fit_mc_sdt(data, keys=keys, method="EM")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="track=True"):
        fit_mc_sdt(data, keys=keys, method=VB(track=True))
    with pytest.raises(SpecificationError, match="inference"):
        fit_mc_sdt(data, keys=keys, inference="laplace")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="BetaPrior"):
        fit_mc_sdt(data, keys=keys, ability_prior=DirichletPrior())  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="NormalPrior"):
        fit_mc_sdt(data, keys=keys, method=VB(discrimination_prior=BetaPrior()))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="keys must name exactly"):
        fit_mc_sdt(data, keys={"i1": 1})
    with pytest.raises(SpecificationError, match="keys must map"):
        fit_mc_sdt(data, keys=[1, 2])  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="not one of its options"):
        fit_mc_sdt(data, keys=keys, options={"i1": [7, 8]})
    with pytest.raises(SpecificationError, match="not in the data"):
        fit_mc_sdt(data, keys=keys, options={"x": [1, 2]})
    bad = data.copy()
    bad.iloc[0, 0] = 1.5
    with pytest.raises(SpecificationError, match="integers"):
        fit_mc_sdt(bad, keys=keys)
    bad = data.copy()
    bad.iloc[0, 0] = 9
    with pytest.raises(SpecificationError, match="one of its options"):
        fit_mc_sdt(bad, keys=keys, options={"i1": [1, 2, 3, 4]})
    with pytest.raises(SpecificationError, match="DataFrame"):
        fit_mc_sdt(data.to_numpy(), keys=keys)  # type: ignore[arg-type]
