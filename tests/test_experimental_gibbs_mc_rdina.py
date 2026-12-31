"""Gibbs sampling of the MC-rDINA model (flexpydcm.experimental).

No reference sampler: the draws are checked against the exact posterior of a small problem
(enumeration of the classes, quasi-Monte Carlo over the priors, the option probabilities written
from the definition), against the LLM sampler for items with two options, and against the MC-DINA
model and variational Bayes in a large sample.
"""

import itertools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln, log_expit, logsumexp
from scipy.stats import norm, qmc

from flexpydcm import EM, LLM, VB, HigherOrder, Model, NormalPrior, fit
from flexpydcm._design import compile_design
from flexpydcm._mc_rdina import utility_design
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import GibbsPriors, _gibbs, fit_gibbs, mcse_mean
from flexpydcm.experimental.gibbs import _utility_prior

pytestmark = pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning")


def key_frame(keys):
    """Q-matrix of items given as (q-vector of the key, code of the key, number of options)."""
    rows, index = [], []
    for j, (vector, key, n_options) in enumerate(keys):
        for code in range(1, n_options + 1):
            index.append((f"i{j + 1}", code))
            rows.append(vector if code == key else [0] * len(vector))
    columns = [f"A{k + 1}" for k in range(len(keys[0][0]))]
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=columns)


SMALL_KEYS = [([1, 1], 2, 3), ([1, 0], 1, 3), ([0, 1], 2, 2)]
SMALL_X = np.array([[2, 1, 2], [1, 2, 1], [2, 1, np.nan], [3, 3, 1], [2, 2, 2]])
PRIORS = GibbsPriors(intercept=NormalPrior(0.2, 1.5), effects=NormalPrior(-0.5, 1.0))


def log_option_probs(order, key, b, d):
    """Log probabilities (draws, xi, position) from the definition of the model.

    ``b`` and ``d`` map the codes of the distractors to draws.
    """
    n_options = len(order)
    out = []
    for xi in (0, 1):
        u = {code: 0.0 if code == key else b[code] + d[code] * xi for code in order}
        reached, columns = 0.0, []
        for t in range(n_options - 1):
            psi = u[order[t]] - u[order[t + 1]] - np.log(n_options - 1 - t)
            columns.append(reached + log_expit(psi))
            reached = reached + log_expit(-psi)
        out.append(np.stack([*columns, reached], axis=-1))
    return np.stack(out, axis=1)


def exact_posterior(spec, keys, x, priors, equal):
    """Posterior means of the utilities, the option probabilities and the class proportions."""
    patterns = np.array(list(itertools.product((0, 1), repeat=len(keys[0][0]))))
    z = np.array(list(itertools.product(range(len(patterns)), repeat=len(x))))
    counts = (z[:, :, None] == np.arange(len(patterns))).sum(axis=1)
    log_weights = gammaln(1 + counts).sum(axis=1)
    items = []
    for j, (vector, key, n_options) in enumerate(keys):
        order = spec.options[j]
        distractors = [code for code in order if code != key]
        n_effects = 1 if f"i{j + 1}" in equal else len(distractors)
        u = norm.ppf(qmc.Sobol(len(distractors) + n_effects, seed=j).random_base2(16))
        b = priors.intercept.mean + priors.intercept.sd * u[:, : len(distractors)]
        d = priors.effects.mean + priors.effects.sd * u[:, len(distractors) :]
        effects = np.broadcast_to(d, b.shape)
        log_p = log_option_probs(
            order,
            key,
            dict(zip(distractors, b.T, strict=True)),
            dict(zip(distractors, effects.T, strict=True)),
        )
        xi = (patterns >= np.array(vector)).all(axis=1).astype(int)[z]  # (assignments, persons)
        seen = ~np.isnan(x[:, j])
        position = np.array([order.index(int(v)) for v in x[seen, j]])
        cells = xi[:, seen] * n_options + position
        tables = (cells[:, :, None] == np.arange(2 * n_options)).sum(axis=1)
        unique, where = np.unique(tables, axis=0, return_inverse=True)
        likelihood = np.exp(log_p.reshape(len(log_p), -1) @ unique.T)  # (draws, tables)
        log_weights = log_weights + np.log(likelihood.mean(axis=0))[where.ravel()]
        by_table = likelihood / likelihood.sum(axis=0)
        # by ascending group and stick-breaking position, as in the result
        values = np.concatenate([b, d, np.exp(log_p).reshape(len(log_p), -1)], axis=1)
        items.append((values.T @ by_table)[:, where.ravel()])
    weights = np.exp(log_weights - logsumexp(log_weights))
    n_params = [
        item.shape[0] - 2 * n_options for item, (*_, n_options) in zip(items, keys, strict=True)
    ]
    means = [item @ weights for item in items]
    return {
        "item_params": np.concatenate([m[:p] for m, p in zip(means, n_params, strict=True)]),
        "option_probs": np.concatenate([m[p:] for m, p in zip(means, n_params, strict=True)]),
        "class_probs": weights @ (1 + counts) / (len(patterns) + len(x)),
    }


@pytest.mark.parametrize(
    ("order", "equal", "method"),
    [
        ("key_first", (), "approximate"),
        ("key_first", ("i1",), "approximate"),
        ("presentation", (), "approximate"),
        ("key_first", ("i1",), "exact"),
    ],
)
def test_draws_match_the_exact_posterior(order, equal, method):
    spec = Model.mc_rdina(
        q_matrix=key_frame(SMALL_KEYS),
        order=order,
        distractor_discrimination=dict.fromkeys(equal, "equal"),
    )
    result = fit_gibbs(
        spec,
        SMALL_X,
        key=jax.random.key(3),
        n_chains=8,
        n_warmup=500,
        n_draws=6000,
        priors=PRIORS,
        polya_gamma=method,
    )
    table = result.summary()
    for name, exact in exact_posterior(spec, SMALL_KEYS, SMALL_X, PRIORS, equal).items():
        drawn = table.loc[name]
        assert len(drawn) == len(exact)
        error = 5 * drawn["mcse_mean"]
        assert (abs(drawn["mean"] - exact) < error + 1e-3).all(), name
        assert error.max() < 0.05


def test_two_option_items_are_llm_items_of_one_attribute():
    """P(key) = logit^-1(-b - d alpha): the LLM with intercept -b and main effect -d."""
    keys = [([1, 0], 2, 2), ([0, 1], 2, 2), ([1, 0], 2, 2), ([0, 1], 2, 2)]
    x = np.random.default_rng(4).integers(1, 3, (12, 4)).astype(float)
    x[0, 0] = np.nan
    settings = {"n_chains": 8, "n_warmup": 500, "n_draws": 5000}
    ours = fit_gibbs(
        Model.mc_rdina(q_matrix=key_frame(keys)),
        x,
        key=jax.random.key(0),
        priors=GibbsPriors(effects=NormalPrior(-1.5, 1)),
        **settings,
    )
    llm = fit_gibbs(
        Model.uniform(LLM(), q_matrix=np.array([key[0] for key in keys])),
        x - 1,
        key=jax.random.key(1),
        priors=GibbsPriors(effects=NormalPrior(1.5, 1)),
        **settings,
    )
    a, b = -ours.draws["item_params"], llm.draws["item_params"]
    for j, p in itertools.product(range(4), range(2)):
        error = np.hypot(mcse_mean(a[:, :, j, p]), mcse_mean(b[:, :, j, p]))
        assert abs(a[:, :, j, p].mean() - b[:, :, j, p].mean()) < 4.5 * error


@pytest.mark.slow
@pytest.mark.parametrize(
    ("setting", "block"),
    [
        ("free", _gibbs.UTILITY_ITEMS),
        ("equal", _gibbs.UTILITY_ITEMS),
        ("equal", _gibbs.EXACT_UTILITY_ITEMS),
    ],
    ids=["free", "equal", "equal-exact"],
)
def test_one_draw_keeps_the_joint_distribution(setting, block):
    """Utilities from the prior and responses given them: a draw may not change the moments."""
    keys = [([1, 1], 1, 4), ([1, 0], 1, 3), ([0, 1], 1, 2)]
    spec = Model.mc_rdina(q_matrix=key_frame(keys), distractor_discrimination=setting)
    design = compile_design(spec)
    prior = _utility_prior(utility_design(spec, design), design, PRIORS)
    step = jnp.asarray(design.item_step)

    def change(key):
        keys = jax.random.split(key, 4)
        noise = jax.random.normal(keys[0], prior.mean.shape)
        theta = prior.mean + noise / jnp.sqrt(prior.precision)
        z = jax.random.randint(keys[1], (30,), 0, 4)
        logits = prior.offsets[:, None] + jnp.einsum(
            "jlp,jp->jl", prior.design, theta[prior.row_item]
        )
        stops = jax.random.uniform(keys[2], (30, len(step))) < jax.nn.sigmoid(logits.T[z])
        same = prior.row_item[:, None] == prior.row_item
        before = (same & (step[:, None] < step)).astype(float)  # (earlier branch, branch)
        reached = (stops.astype(float) @ before) == 0
        data = SimpleNamespace(
            correct=(reached & ~stops).astype(float),
            incorrect=(reached & stops).astype(float),
            item_prior=prior,
        )
        new = block.draw(keys[3], {"item_params": theta}, z, data)["item_params"]
        chosen = jax.ops.segment_max(data.incorrect.mean(axis=0), prior.row_item, num_segments=3)

        def statistics(theta):
            products = jnp.einsum("jp,jq->jpq", theta, theta).ravel()
            return jnp.concatenate([theta.ravel(), products, (theta * chosen[:, None]).ravel()])

        return statistics(new) - statistics(theta)

    keys = jax.random.split(jax.random.key(0), (20, 2000))
    changes = np.concatenate([jax.jit(jax.vmap(change))(k) for k in keys])
    error = changes.std(axis=0) / np.sqrt(len(changes))
    assert (abs(changes.mean(axis=0)) <= 4 * error + 1e-12).all()


LARGE_KEYS = [
    ([1, 0], 1, 4), ([0, 1], 2, 4), ([1, 1], 3, 4), ([1, 0], 4, 4),
    ([0, 1], 1, 3), ([1, 1], 2, 3), ([1, 0], 2, 2), ([0, 1], 1, 4),
]  # fmt: skip


def simulate_keys(n_persons, seed):
    """Masters choose the key with probability 0.75; the distractors have unequal shares."""
    rng = np.random.default_rng(seed)
    alpha = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])[
        rng.choice(4, n_persons, p=[0.3, 0.2, 0.2, 0.3])
    ]
    data = {}
    for j, (vector, key, n_options) in enumerate(LARGE_KEYS):
        share = np.arange(1.0, n_options + 1)
        share[key - 1] = 0
        share /= share.sum()
        is_master = (alpha >= np.array(vector)).all(axis=1)
        picks_key = rng.random(n_persons) < np.where(is_master, 0.75, 0.25)
        data[f"i{j + 1}"] = np.where(
            picks_key, key, rng.choice(n_options, n_persons, p=share) + 1.0
        )
    frame = pd.DataFrame(data)
    return frame.mask(rng.random(frame.shape) < 0.05)


@pytest.mark.slow
def test_large_sample_agrees_with_mc_dina_and_vb():
    """Free effects are the MC-DINA model, whose EM estimates need no utilities."""
    data, wide = simulate_keys(3000, seed=1), NormalPrior(0, 10)
    q_matrix = key_frame(LARGE_KEYS)
    spec = Model.mc_rdina(q_matrix=q_matrix)
    result = fit_gibbs(
        spec,
        data,
        key=jax.random.key(0),
        n_warmup=500,
        n_draws=1000,
        priors=GibbsPriors(intercept=wide, effects=wide),
    )
    table = result.summary()
    assert (table["rhat"] < 1.05).all()
    em = fit(Model.mc_dina(q_matrix=q_matrix), data, method=EM(tol=1e-10)).parameters
    # MC-DINA names the group without the key's attributes by the options that code nothing.
    keys = {f"i{j + 1}": str(key) for j, (_, key, _) in enumerate(LARGE_KEYS)}
    names = [
        f"{r.item}[{r.group if r.group == keys[r.item] else 'none'}]:{r.option}"
        for r in em.itertuples()
    ]
    assert len(set(names)) == len(names)
    drawn = table.loc["option_probs"].loc[names]
    assert len(drawn) == len(table.loc["option_probs"])
    assert (abs(drawn["mean"].to_numpy() - em["estimate"]) < 0.4 * drawn["sd"].to_numpy()).all()
    np.testing.assert_allclose(drawn["sd"], em["se"], rtol=0.15)
    vb = fit(spec, data, method=VB(intercept_prior=wide, discrimination_prior=wide, tol=1e-10))
    names = [f"{r.item}[{r.param}:{r.option}]" for r in vb.parameters.itertuples()]
    drawn = table.loc["item_params"].loc[names]
    difference = abs(drawn["mean"].to_numpy() - vb.parameters["mean"])
    assert (difference < 0.4 * drawn["sd"].to_numpy()).all()
    # VB ignores the uncertainty of the classes, so its standard deviations are smaller.
    assert (vb.parameters["sd"].to_numpy() < 1.1 * drawn["sd"].to_numpy()).all()


@pytest.mark.slow
def test_equal_effects_and_order():
    """The equal effects agree with VB; the order matters only through the prior."""
    data = simulate_keys(3000, seed=2)
    q_matrix = key_frame(LARGE_KEYS)
    settings = {"key": jax.random.key(0), "n_chains": 2, "n_warmup": 500, "n_draws": 1000}
    spec = Model.mc_rdina(q_matrix=q_matrix, distractor_discrimination="equal")
    vb = fit(spec, data, method=VB(tol=1e-10))
    drawn = fit_gibbs(spec, data, **settings).summary().loc["item_params"]
    names = [f"{r.item}[{r.param}:{r.option}]" for r in vb.parameters.itertuples()]
    assert list(drawn.index) == names
    assert (
        abs(drawn["mean"].to_numpy() - vb.parameters["mean"]) < 0.4 * drawn["sd"].to_numpy()
    ).all()
    # The prior is on the utilities, whose relation to the probabilities depends on the order.
    wide = GibbsPriors(intercept=NormalPrior(0, 10), effects=NormalPrior(0, 10))
    first, other = (
        fit_gibbs(Model.mc_rdina(q_matrix=q_matrix, order=order), data, priors=wide, **settings)
        .summary()
        .loc["option_probs"]
        for order in ("key_first", "presentation")
    )
    assert (abs(first["mean"] - other["mean"].loc[first.index]) < 0.3 * first["sd"]).all()


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_result_hierarchy_ability_and_inference_data():
    data = simulate_keys(200, seed=3)
    base = Model.mc_rdina(q_matrix=key_frame(LARGE_KEYS), distractor_discrimination={"i1": "equal"})
    settings = {"n_chains": 2, "n_warmup": 50, "n_draws": 50}
    result = fit_gibbs(base, data, key=jax.random.key(0), **settings)
    again = fit_gibbs(base, data, key=jax.random.key(0), **settings)
    np.testing.assert_array_equal(result.draws["option_probs"], again.draws["option_probs"])
    assert result.param_names[0][-1] == "discrimination:2,3,4"
    assert result.option_codes == base.options

    # The option probabilities and the log-likelihood follow from the utilities.
    m, s = 1, 20
    theta = result.draws["item_params"][m, s]
    patterns = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    log_joint = np.tile(np.log(result.draws["class_probs"][m, s]), (len(data), 1))
    for j, (vector, key, n_options) in enumerate(LARGE_KEYS):
        order = base.options[j]
        distractors = [code for code in order if code != key]
        b = dict(zip(distractors, theta[j], strict=False))
        effects = theta[j][len(distractors) :]
        d = {code: effects[0 if j == 0 else h] for h, code in enumerate(distractors)}
        log_p = log_option_probs(order, key, *({c: np.array([v[c]]) for c in v} for v in (b, d)))[0]
        np.testing.assert_allclose(
            result.draws["option_probs"][m, s, j, :, :n_options], np.exp(log_p), rtol=1e-10
        )
        xi = (patterns >= np.array(vector)).all(axis=1).astype(int)
        for i, value in enumerate(data.iloc[:, j]):
            if not np.isnan(value):
                log_joint[i] += log_p[xi, order.index(int(value))]
    np.testing.assert_allclose(result.loglik[m, s], logsumexp(log_joint, axis=1).sum(), rtol=1e-10)

    ordered = fit_gibbs(
        base.with_hierarchy([("A1", "A2")]), data, key=jax.random.key(0), **settings
    )
    assert (ordered.draws["class_probs"][..., 1] == 0).all()
    ability = fit_gibbs(
        base.with_latent(HigherOrder(slopes="equal")), data, key=jax.random.key(0), **settings
    )
    assert "attribute_slopes" in ability.draws
    with pytest.raises(SpecificationError, match="do not support MC-rDINA models"):
        result.label_switching()
    with pytest.raises(SpecificationError, match="relabel=True needs"):
        fit_gibbs(base, data, key=jax.random.key(0), relabel=True)
    pytest.importorskip("arviz")
    posterior = result.to_inference_data()["posterior"]
    assert posterior["item_params"].dims == ("chain", "draw", "item", "param")
    assert posterior["option_probs"].dims == ("chain", "draw", "item", "group", "option")
