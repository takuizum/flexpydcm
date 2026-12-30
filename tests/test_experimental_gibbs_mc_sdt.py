"""Gibbs sampling of the MC-SDT model (``fit_mc_sdt_gibbs``).

There is no reference implementation of the sampler. It is checked against

- the exact posterior of small problems: all knowledge states of all persons are enumerated, the
  abilities integrated out in closed form, and the item parameters integrated by quasi-Monte Carlo
  over their priors;
- the likelihood by enumeration of the knowledge states and quadrature over the ability;
- the joint distribution of the item parameters, the knowledge states and the responses, which one
  draw of each step may not change;
- simulated data: the true parameters are recovered.

Simulation-based calibration is in ``benchmarks/simulate_gibbs_sbc.py --model mc-sdt``.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import betaln, expit, roots_jacobi
from scipy.stats import norm, qmc

from flexpydcm import BetaPrior, DirichletPrior, NormalPrior
from flexpydcm.errors import ConvergenceWarning, PrecisionError, SpecificationError
from flexpydcm.experimental import (
    ExperimentalWarning,
    MCSDTGibbsResult,
    _gibbs_mc_sdt,
    diagnostics,
    fit_mc_sdt_gibbs,
)
from flexpydcm.experimental.gibbs_mc_sdt import _data
from flexpydcm.mc_sdt import _prepare

pytestmark = pytest.mark.filterwarnings(
    "ignore::flexpydcm.experimental.ExperimentalWarning",
)

SMALL = pd.DataFrame(
    {"x": [2, 2, 1, 2], "y": [1, 3, 1, 2], "z": [3, 1, 3, np.nan]}, index=["p", "q", "r", "s"]
)
SMALL_KEYS = {"x": 2, "y": 1, "z": 3}
SMALL_OPTIONS = {"x": [1, 2], "y": [1, 2, 3], "z": [1, 2, 3]}


def choice_probs(theta):
    """P(option | S = s) from the definition; theta (..., b_2, ..., b_H, d) -> (..., 2, H)."""
    b, d = theta[..., :-1], theta[..., -1:]
    n_options = theta.shape[-1]
    states = []
    for s in (0, 1):
        utility = np.concatenate([np.zeros_like(d), b - d * s], axis=-1)
        rest, probs = np.ones(theta.shape[:-1]), []
        for t in range(n_options - 1):
            stop = expit(utility[..., t] - utility[..., t + 1] - np.log(n_options - 1 - t))
            probs.append(rest * stop)
            rest = rest * (1 - stop)
        states.append(np.stack([*probs, rest], axis=-1))
    return np.stack(states, axis=-2)


def exact_posterior(monotone, ability, priors):
    """Posterior means of the item parameters, option probabilities, abilities and states."""
    n_persons, items = len(SMALL), list(SMALL)
    # For every item: the integral of the likelihood, and of it times each quantity, given the
    # states of the persons on this item.
    integrals = []
    for item in items:
        n_options = len(SMALL_OPTIONS[item])
        order = [SMALL_KEYS[item], *(h for h in SMALL_OPTIONS[item] if h != SMALL_KEYS[item])]
        u = qmc.Sobol(n_options, seed=0).random_base2(17)
        (b_mean, b_sd), (d_mean, d_sd) = priors
        low = norm.cdf(-d_mean / d_sd) if monotone else 0.0
        theta = b_mean + b_sd * norm.ppf(u)
        theta[:, -1] = d_mean + d_sd * norm.ppf(low + (1 - low) * u[:, -1])
        probs = choice_probs(theta)
        values = np.column_stack([np.ones(len(u)), theta, probs.reshape(len(u), -1)])
        table = {}
        for states in itertools.product((0, 1), repeat=n_persons):
            likelihood = np.ones(len(u))
            for i, s in enumerate(states):
                if not np.isnan(SMALL[item].iloc[i]):
                    likelihood *= probs[:, s, order.index(int(SMALL[item].iloc[i]))]
            table[states] = likelihood @ values / len(u)
        integrals.append(table)
    observed = SMALL.notna().to_numpy()
    a, b = ability
    total, sums = 0.0, [0.0] * len(items)
    ability_sum, square_sum = np.zeros((2, n_persons))
    state_sum = np.zeros(observed.shape)
    for flat in itertools.product((0, 1), repeat=n_persons * len(items)):
        states = np.array(flat).reshape(n_persons, len(items))
        if (states > observed).any():
            continue
        known, n = states.sum(axis=1), observed.sum(axis=1)
        rows = [integrals[j][tuple(states[:, j])] for j in range(len(items))]
        prior = np.exp((betaln(a + known, b + n - known) - betaln(a, b)).sum())
        weight = prior * np.prod([row[0] for row in rows])
        total += weight
        for j, row in enumerate(rows):
            sums[j] = sums[j] + weight * row[1:] / row[0]
        mean = (a + known) / (a + b + n)
        ability_sum += weight * mean
        square_sum += weight * mean * (a + known + 1) / (a + b + n + 1)
        state_sum += weight * states
    params, options = [], []
    for item, value in zip(items, sums, strict=True):
        n_options = len(SMALL_OPTIONS[item])
        params.append(value[:n_options] / total)
        options.append(value[n_options:] / total)
    mean = ability_sum / total
    sd = np.sqrt(square_sum / total - mean**2)
    return np.concatenate(params), np.concatenate(options), mean, sd, state_sum / total


@pytest.mark.parametrize(
    ("monotone", "ability", "priors", "method"),
    [
        (True, (1, 1), ((0, 2), (0, 2)), "approximate"),
        (False, (2, 1.5), ((0.5, 1), (1, 1.5)), "approximate"),
        (True, (1, 1), ((0, 2), (0, 2)), "exact"),
        (False, (2, 1.5), ((0.5, 1), (1, 1.5)), "exact"),
    ],
)
def test_draws_match_the_exact_posterior(monotone, ability, priors, method):
    params, options, mean, sd, states = exact_posterior(monotone, ability, priors)
    result = fit_mc_sdt_gibbs(
        SMALL,
        keys=SMALL_KEYS,
        options=SMALL_OPTIONS,
        key=jax.random.key(1),
        n_warmup=500,
        n_draws=20_000,
        intercept_prior=NormalPrior(*priors[0]),
        discrimination_prior=NormalPrior(*priors[1]),
        ability_prior=BetaPrior(*ability),
        monotone=monotone,
        store_abilities=True,
        polya_gamma=method,
    )
    assert result.settings["exact_polya_gamma"] == (method == "exact")
    table = result.summary()
    for name, exact in (("item_params", params), ("option_probs", options)):
        part = table.loc[name]
        assert (abs(part["mean"].to_numpy() - exact) < 5 * part["mcse_mean"] + 1e-3).all()
    drawn = result.draws["abilities"]
    error = np.array([diagnostics.mcse_mean(drawn[:, :, i]) for i in range(len(SMALL))])
    assert (abs(drawn.mean(axis=(0, 1)) - mean) < 5 * error + 1e-3).all()
    # The averages of conditional moments are more precise than the averages of the draws.
    np.testing.assert_allclose(result.abilities["mean"], mean, atol=5e-3)
    np.testing.assert_allclose(result.abilities["sd"], sd, atol=5e-3)
    observed = SMALL.notna().to_numpy()
    np.testing.assert_allclose(result.knowledge.to_numpy()[observed], states[observed], atol=1e-2)
    np.testing.assert_array_equal(result.knowledge.isna().to_numpy(), ~observed)
    assert (result.draws["item_params"][:, :, 0, 1].min() > 0) == monotone


def kernel_data(data, keys, options=None, ability=(1, 1)):
    _, design, *arrays = _prepare(data, keys, options)
    return _data(design, *arrays, NormalPrior(0, 2), NormalPrior(0, 2), BetaPrior(*ability)), design


def test_loglik_and_conditional_moments():
    """The sum over the number of known answers against enumeration and quadrature."""
    a, b = 1.7, 0.6
    data, _ = kernel_data(SMALL, SMALL_KEYS, SMALL_OPTIONS, (a, b))
    params = np.array([[0.4, 1.3, 0.0], [-0.5, 0.8, 2.0], [0.3, -1.0, 0.7]])
    probs = [choice_probs(params[0, :2]), choice_probs(params[1]), choice_probs(params[2])]
    # Gauss-Jacobi quadrature is exact here: a Beta density times a polynomial.
    nodes, weights = roots_jacobi(20, b - 1, a - 1)
    ability, density = (1 + nodes) / 2, weights / weights.sum()
    total, moments, known = 0.0, [], np.zeros(SMALL.shape)
    for i in range(len(SMALL)):
        terms = []
        for j, item in enumerate(SMALL):
            value = SMALL[item].iloc[i]
            order = [SMALL_KEYS[item], *(h for h in SMALL_OPTIONS[item] if h != SMALL_KEYS[item])]
            p = np.ones(2) if np.isnan(value) else probs[j][:, order.index(int(value))]
            terms.append(np.stack([(1 - ability) * p[0], ability * p[1]]))
        likelihood = density * np.prod([t.sum(axis=0) for t in terms], axis=0)
        total += np.log(likelihood.sum())
        moments.append([(likelihood * ability**r).sum() / likelihood.sum() for r in (1, 2)])
        for j, t in enumerate(terms):
            known[i, j] = (likelihood * t[1] / t.sum(axis=0)).sum() / likelihood.sum()
    keys = jax.random.split(jax.random.key(0), 40_000)
    drawn = jax.vmap(lambda key: _gibbs_mc_sdt.draw_knowledge(key, jnp.asarray(params), data))(keys)
    np.testing.assert_allclose(drawn.loglik[0], total, rtol=1e-12)
    np.testing.assert_allclose(drawn.ability_moments[0], moments, rtol=1e-10)
    observed = SMALL.notna().to_numpy()
    for values, exact in (
        (np.asarray(drawn.abilities), np.array(moments)[:, 0]),
        (np.asarray(drawn.states)[:, observed], known[observed]),
        (np.asarray(drawn.state_probs)[:, observed], known[observed]),
    ):
        error = values.std(axis=0) / np.sqrt(len(values))
        assert (abs(values.mean(axis=0) - exact) < 5 * error).all()


@pytest.mark.slow
@pytest.mark.parametrize(("monotone", "exact"), [(True, False), (False, False), (True, True)])
def test_one_draw_keeps_the_joint_distribution(monotone, exact):
    """Parameters from the prior, states and responses given them: a draw keeps the moments."""
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, 2, 3, 1], "z": [1, 2, 1, 2]})
    template, design = kernel_data(frame, dict.fromkeys(frame, 1))
    n_persons = 60
    exists = jnp.asarray(design.kinds >= 0)

    def change(key):
        keys = jax.random.split(key, 5)
        theta = jnp.where(exists, 2 * jax.random.normal(keys[0], exists.shape), 0.0)
        if monotone:
            theta = jnp.where(template.is_discrimination, abs(theta), theta)
        states = jax.random.bernoulli(keys[1], 0.6, (n_persons, 3))
        logits = _gibbs_mc_sdt.branch_logits(theta, template)  # (J, T, 2)
        by_person = jnp.where(states[:, :, None], logits[None, ..., 1], logits[None, ..., 0])
        stops = jax.random.uniform(keys[2], by_person.shape) < jax.nn.sigmoid(by_person)
        real = jnp.asarray(design.branch_design != 0).any(axis=(2, 3))
        before = jnp.cumsum(stops & real, axis=2) - (stops & real)
        reached = (real & (before == 0)).astype(float)
        data = template._replace(
            reached=reached,
            chosen=reached * stops,
            observed=jnp.ones((n_persons, 3), dtype=bool),
        )
        new = _gibbs_mc_sdt.draw_parameters(
            keys[3], theta, states, data, monotone=monotone, exact=exact
        )
        new = jnp.where(exists, new, 0.0)
        chosen = data.chosen.mean(axis=0)[:, 0]

        def statistics(theta):
            products = jnp.einsum("jp,jq->jpq", theta, theta).ravel()
            return jnp.concatenate([theta.ravel(), products, (theta * chosen[:, None]).ravel()])

        return statistics(new) - statistics(theta)

    keys = jax.random.split(jax.random.key(0), (20, 2000))
    changes = np.concatenate([jax.jit(jax.vmap(change))(k) for k in keys])
    error = changes.std(axis=0) / np.sqrt(len(changes))
    assert (abs(changes.mean(axis=0)) <= 4 * error + 1e-12).all()


def simulate(n_persons, n_items, seed):
    """Responses to items of 4 options from the model itself; returns data, theta and lambda."""
    rng = np.random.default_rng(seed)
    ability = rng.uniform(size=n_persons)
    theta = np.column_stack([rng.normal(0, 0.7, (n_items, 3)), rng.uniform(1.5, 3, n_items)])
    probs = choice_probs(theta)
    states = (rng.random((n_persons, n_items)) < ability[:, None]).astype(int)
    columns = {
        f"i{j + 1}": 1.0
        + (rng.random((n_persons, 1)) > probs[j, states[:, j]].cumsum(axis=1)).sum(axis=1)
        for j in range(n_items)
    }
    frame = pd.DataFrame(columns).clip(upper=4)
    return frame.mask(rng.random(frame.shape) < 0.05), theta, ability


@pytest.mark.slow
def test_recovery():
    data, theta, ability = simulate(1000, 12, seed=0)
    result = fit_mc_sdt_gibbs(
        data, keys=dict.fromkeys(data, 1), key=jax.random.key(0), n_warmup=1000, n_draws=1000
    )
    table = result.summary()
    assert (table["rhat"] < 1.05).all()
    drawn = table.loc["item_params"]
    z = (drawn["mean"].to_numpy() - theta.ravel()) / drawn["sd"].to_numpy()
    assert abs(z.mean()) < 0.5
    assert 0.7 < np.sqrt((z**2).mean()) < 1.3
    error = (result.abilities["mean"] - ability) / result.abilities["sd"]
    assert 0.9 < np.sqrt((error**2).mean()) < 1.1


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_result_reproducibility_and_inference_data():
    data, _, _ = simulate(80, 4, seed=1)
    data["i5"] = data["i1"].clip(upper=2)
    data = data.astype(object)
    data.loc[3] = np.nan  # a person without responses keeps the prior
    keys = {**dict.fromkeys(data, 1), "i2": 3}
    settings = {"n_chains": 2, "n_warmup": 20, "n_draws": 30}
    result = fit_mc_sdt_gibbs(
        data, keys=keys, key=jax.random.key(0), store_abilities=True, **settings
    )
    again = fit_mc_sdt_gibbs(data, keys=keys, key=jax.random.key(0), **settings)
    np.testing.assert_array_equal(result.draws["item_params"], again.draws["item_params"])
    assert "abilities" not in again.draws
    assert isinstance(result, MCSDTGibbsResult)
    assert "80 persons, 5 items; 2 chains x 30 draws" in repr(result)
    assert result.options[1] == (3, 1, 2, 4)
    assert result.param_names[1] == ("intercept:1", "intercept:2", "intercept:4", "discrimination")
    assert result.param_names[4] == ("intercept:2", "discrimination")
    np.testing.assert_allclose(result.abilities.loc[3], [0.5, np.sqrt(1 / 12)])
    probs = result.draws["option_probs"]
    np.testing.assert_allclose(np.nansum(probs, axis=-1), 1)
    np.testing.assert_allclose(probs[:, :, :4], choice_probs(result.draws["item_params"][:, :, :4]))
    names = result.summary().index
    assert ("item_params", "i2[discrimination]") in names
    assert ("option_probs", "i5[1]:2") in names
    assert len(names) == 4 * (4 + 8) + 2 + 4
    pytest.importorskip("arviz")
    converted = result.to_inference_data()
    posterior = converted["posterior"]
    assert posterior["item_params"].dims == ("chain", "draw", "item", "param")
    assert posterior["option_probs"].dims == ("chain", "draw", "item", "knowledge", "option")
    assert posterior["abilities"].dims == ("chain", "draw", "person")
    np.testing.assert_array_equal(posterior["item_params"], result.draws["item_params"])
    assert converted["constant_data"]["option_codes"].sel(item="i2").values[0] == "3"


def test_errors_and_warnings():
    settings = {"keys": SMALL_KEYS, "key": jax.random.key(0), "n_warmup": 0, "n_draws": 4}
    with pytest.warns(ExperimentalWarning), pytest.warns(ConvergenceWarning, match="MCSDTGibbs"):
        fit_mc_sdt_gibbs(SMALL, **settings)
    with pytest.raises(SpecificationError, match="n_draws"):
        fit_mc_sdt_gibbs(SMALL, **{**settings, "n_draws": 0})
    with pytest.raises(SpecificationError, match="polya_gamma"):
        fit_mc_sdt_gibbs(SMALL, **settings, polya_gamma="fast")
    with pytest.raises(SpecificationError, match="intercept_prior"):
        fit_mc_sdt_gibbs(SMALL, **settings, intercept_prior=BetaPrior(1, 1))
    with pytest.raises(SpecificationError, match="ability_prior"):
        fit_mc_sdt_gibbs(SMALL, **settings, ability_prior=DirichletPrior(1))
    with pytest.raises(SpecificationError, match="missing"):
        fit_mc_sdt_gibbs(SMALL, **{**settings, "keys": {"x": 1}})
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(PrecisionError):
            fit_mc_sdt_gibbs(SMALL, **settings)
    finally:
        jax.config.update("jax_enable_x64", True)
