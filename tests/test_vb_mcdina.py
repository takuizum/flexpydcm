"""Variational Bayes for the MC-DINA model (``Model.mc_dina`` with ``VB``).

flexpydcm runs the Beta coordinate ascent on the sequential form of the option probabilities.
Here it is checked against a direct NumPy implementation with Dirichlet posteriors on the
option probabilities (Yamaguchi, 2020), against the DINA model for items with two options, and
on simulated data.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma, gammaln, logsumexp

from flexpydcm import DINA, EM, VB, BetaPrior, DirichletPrior, Model, fit, simulate
from flexpydcm._design import compile_design

Q_OPTIONS = pd.DataFrame(
    [
        [0, 0, 0], [1, 0, 0], [1, 1, 0],  # item1: nested distractor
        [0, 0, 0], [0, 1, 0],  # item2: two options
        [0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 1],  # item3: two options share a q-vector
        [1, 0, 0], [0, 0, 1], [1, 0, 1],  # item4: no uncoded option
        [0, 0, 0], [0, 0, 0], [1, 0, 0],  # item5: two uncoded options
        [0, 0, 0], [0, 1, 0], [1, 1, 1],  # item6
        [0, 0, 0], [0, 0, 1], [0, 0, 0],  # item7: the key is not the last option
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1],  # item8
    ],
    index=pd.MultiIndex.from_tuples(
        [(f"item{j + 1}", h + 1) for j, n in enumerate([3, 2, 4, 3, 3, 3, 3, 4]) for h in range(n)],
        names=["item", "option"],
    ),
    columns=["A1", "A2", "A3"],
)  # fmt: skip


def item_groups(spec):
    """Group of every class and the option positions coded for every group, per item."""
    design = compile_design(spec)
    groups = []
    for j in range(spec.n_items):
        row = int(np.flatnonzero(design.item_source == j)[0])
        groups.append((design.H[row].argmax(axis=1), design.option_sets[row]))
    return groups


def simulate_options(spec, n_persons, seed):
    """Draw MC-DINA responses: a group picks its coded options with probability 0.75."""
    rng = np.random.default_rng(seed)
    classes = rng.integers(spec.n_classes, size=n_persons)
    responses = np.zeros((n_persons, spec.n_items))
    probs = []
    for j, (group, option_sets) in enumerate(item_groups(spec)):
        codes = np.asarray(spec.options[j])
        table = np.zeros((len(option_sets), len(codes)))
        for g, coded in enumerate(option_sets):
            if 0 < len(coded) < len(codes):
                table[g] = 0.25 / (len(codes) - len(coded))
                table[g, list(coded)] = 0.75 / len(coded)
            else:
                table[g] = 1 / len(codes)
        cumulative = table[group[classes]].cumsum(axis=1)
        position = (rng.random((n_persons, 1)) > cumulative).sum(axis=1)
        responses[:, j] = codes[np.minimum(position, len(codes) - 1)]
        probs.append(table)
    return pd.DataFrame(responses, columns=list(spec.response_items)), classes, probs


def kl_dirichlet(alpha, alpha0):
    return (
        gammaln(alpha.sum())
        - gammaln(alpha0.sum())
        + np.sum(gammaln(alpha0) - gammaln(alpha))
        + np.sum((alpha - alpha0) * (digamma(alpha) - digamma(alpha.sum())))
    )


def dirichlet_update(spec, data, option_dirichlet, class_dirichlet, *, option_prior, class_prior):
    """One coordinate ascent step with Dirichlet posteriors; returns the ELBO at the input."""
    log_joint = np.tile(digamma(class_dirichlet) - digamma(class_dirichlet.sum()), (len(data), 1))
    values = data.to_numpy()
    positions = []
    for j, (group, _) in enumerate(item_groups(spec)):
        alpha = option_dirichlet[j]
        expected_log = digamma(alpha) - digamma(alpha.sum(axis=1, keepdims=True))
        observed = ~np.isnan(values[:, j])
        position = np.searchsorted(spec.options[j], np.where(observed, values[:, j], 0))
        positions.append((observed, position))
        log_joint[observed] += expected_log[group][:, position[observed]].T
    normaliser = logsumexp(log_joint, axis=1, keepdims=True)
    posterior = np.exp(log_joint - normaliser)
    elbo = normaliser.sum() - kl_dirichlet(
        class_dirichlet, np.full_like(class_dirichlet, class_prior)
    )
    new_options = []
    for j, (group, option_sets) in enumerate(item_groups(spec)):
        alpha = option_dirichlet[j]
        elbo -= sum(kl_dirichlet(row, np.full_like(row, option_prior)) for row in alpha)
        observed, position = positions[j]
        counts = np.zeros_like(alpha)
        membership = np.eye(len(option_sets))[group]  # (L, G)
        np.add.at(counts.T, position[observed], posterior[observed] @ membership)
        new_options.append(option_prior + counts)
    return new_options, class_prior + posterior.sum(axis=0), elbo


def option_dirichlets(result):
    """Dirichlet parameters (groups, options) of every item from the Beta posteriors."""
    design = result._design
    tables = []
    for j in range(result.spec.n_items):
        rows = np.flatnonzero(design.item_source == j)
        rows = rows[np.argsort(design.item_step[rows])]
        n_groups = len(design.option_sets[rows[0]])
        a, b = result.beta_a[rows][:, :n_groups], result.beta_b[rows][:, :n_groups]
        assert np.allclose(a[:-1], a[1:] + b[1:], rtol=1e-12)  # the steps form a Dirichlet
        tables.append(np.vstack([b, a[-1:]]).T)
    return tables


@pytest.fixture(scope="module")
def spec():
    return Model.mc_dina(q_matrix=Q_OPTIONS)


@pytest.fixture(scope="module")
def simulated(spec):
    return simulate_options(spec, 3000, seed=11)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize(("option_prior", "class_prior"), [(1.0, 1.0), (0.5, 2.0)])
def test_matches_dirichlet_coordinate_ascent(spec, simulated, missing, option_prior, class_prior):
    data = simulated[0].iloc[:600]
    if missing:
        data = data.mask(np.random.default_rng(0).random(data.shape) < 0.15)
    method = VB(
        tol=1e-13,
        max_iter=20000,
        option_prior=DirichletPrior(option_prior),
        class_prior=DirichletPrior(class_prior),
    )
    result = fit(spec, data, method=method)
    assert result.converged
    options = option_dirichlets(result)
    new_options, new_classes, elbo = dirichlet_update(
        spec, data, options, result.dirichlet, option_prior=option_prior, class_prior=class_prior
    )
    assert elbo == pytest.approx(result.elbo, abs=1e-8)
    assert np.allclose(new_classes, result.dirichlet, rtol=1e-8)
    for new, old in zip(new_options, options, strict=True):
        assert np.allclose(new, old, rtol=1e-8)


def test_every_iteration_is_the_dirichlet_update(spec, simulated):
    """Not only the fixed point: k + 1 iterations are one Dirichlet update of k iterations."""
    data = simulated[0].iloc[:300]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [fit(spec, data, method=VB(max_iter=k, tol=1e-300)) for k in (1, 2, 3)]
    for before, after in itertools.pairwise(fits):
        new_options, new_classes, elbo = dirichlet_update(
            spec,
            data,
            option_dirichlets(before),
            before.dirichlet,
            option_prior=1.0,
            class_prior=1.0,
        )
        assert elbo == pytest.approx(before.elbo, abs=1e-8)
        assert np.allclose(new_classes, after.dirichlet, rtol=1e-10)
        for new, old in zip(new_options, option_dirichlets(after), strict=True):
            assert np.allclose(new, old, rtol=1e-10)


def test_elbo_increases_monotonically(spec, simulated):
    data = simulated[0].iloc[:500]
    elbos = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n_iter in range(1, 40):
            elbos.append(fit(spec, data, method=VB(max_iter=n_iter, tol=1e-300)).elbo)
    assert (np.diff(elbos) > -1e-8).all()
    assert elbos[-1] - elbos[0] > 1


def test_two_options_are_dina():
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
    rows = [np.zeros(2, dtype=int) if h == 0 else q[j] for j in range(len(q)) for h in (0, 1)]
    index = pd.MultiIndex.from_tuples([(f"item{j + 1}", h) for j in range(len(q)) for h in (0, 1)])
    mc_spec = Model.mc_dina(q_matrix=pd.DataFrame(rows, index=index, columns=["A1", "A2"]))
    dina_spec = Model.uniform(DINA(), q_matrix=q)
    responses = simulate(dina_spec, 500, seed=3).responses
    dina = fit(dina_spec, responses, method=VB(tol=1e-12, item_prior=BetaPrior(0.7, 0.7)))
    mc = fit(mc_spec, responses, method=VB(tol=1e-12, option_prior=DirichletPrior(0.7)))
    assert mc.elbo == pytest.approx(dina.elbo, abs=1e-8)
    # the starting values differ, so the two meet at the optimum only
    assert np.allclose(mc.beta_a, dina.beta_a, rtol=1e-7)
    assert np.allclose(mc.beta_b, dina.beta_b, rtol=1e-7)
    assert np.allclose(mc.dirichlet, dina.dirichlet, rtol=1e-7)
    assert np.allclose(mc.posterior, dina.posterior, atol=1e-8)


def test_recovery_and_agreement_with_em(spec, simulated):
    data, classes, probs = simulated
    vb = fit(spec, data, method=VB())
    em = fit(spec, data, method=EM(), se=None)
    assert vb.converged
    assert vb.elbo < em.loglik
    table = vb.parameters
    assert list(table.columns) == ["item", "group", "option", "mean", "sd"]
    assert np.allclose(table.groupby(["item", "group"], sort=False)["mean"].sum(), 1)
    estimates = em.parameters
    keys = ["item", "group", "option"]
    assert (table[keys] == estimates[keys]).all(axis=None)
    assert np.abs(table["mean"] - estimates["estimate"]).max() < 0.03
    truth = np.concatenate([p.ravel() for p in probs])
    assert np.abs(table["mean"] - truth).max() < 0.1
    assert np.abs(vb.class_probs - em.class_probs).max() < 0.03
    pattern = vb.score(data, method="MAP").to_numpy()
    assert (pattern == vb._design.patterns[classes]).mean() > 0.8
    assert "ELBO" in repr(vb)
    category = vb.category_probs
    assert np.allclose(category.groupby(level="item").sum().to_numpy(), 1)


def test_posterior_table_is_the_dirichlet(spec, simulated):
    result = fit(spec, simulated[0].iloc[:400], method=VB())
    table = result.parameters
    alpha = np.concatenate([a.ravel() for a in option_dirichlets(result)])
    total = np.concatenate(
        [np.repeat(a.sum(axis=1), a.shape[1]) for a in option_dirichlets(result)]
    )
    mean = alpha / total
    assert np.allclose(table["mean"], mean, rtol=1e-12)
    assert np.allclose(table["sd"], np.sqrt(mean * (1 - mean) / (total + 1)), rtol=1e-9)
    assert list(result.item_probabilities.columns) == [
        "item",
        "step",
        "pattern",
        "probability",
        "sd",
    ]


def test_option_prior_shifts_the_posterior(spec, simulated):
    data = simulated[0].iloc[:200]
    flat = fit(spec, data, method=VB()).parameters
    informative = fit(spec, data, method=VB(option_prior=DirichletPrior(50))).parameters
    n_options = flat.groupby(["item", "group"])["mean"].transform("size")
    assert (informative["mean"] - 1 / n_options).abs().mean() < (
        flat["mean"] - 1 / n_options
    ).abs().mean()
