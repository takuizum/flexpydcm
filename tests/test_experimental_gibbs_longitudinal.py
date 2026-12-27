"""Gibbs sampling of longitudinal (hidden Markov) models (flexpydcm.experimental).

No reference sampler: the draws are checked against the exact posterior of small problems (every
path of every person enumerated, without the kernel), the paths against their enumerated joint
distribution, and the estimates against EM and VB in a large sample.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import betaln, gammaln, logsumexp

from flexpydcm import DINA, EM, GDINA, LLM, VB, BetaPrior, DirichletPrior, Model, fit, simulate
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import GibbsPriors, _gibbs, fit_gibbs
from tests.test_experimental_gibbs import item_integrals
from tests.test_vb_longitudinal import Q, simulate_paths

pytestmark = pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning")

CLASSES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
SMALL_Q = np.array([[1, 0], [0, 1], [1, 1]])


def item_term(item_model, q, z, right, wrong):
    """Log probability of the responses to an item and the mean success probability per group.

    ``z``, ``right`` and ``wrong`` (paths, responses) are the classes and the scored responses.
    """
    required = CLASSES[:, q == 1]
    if isinstance(item_model, DINA):
        group = required.all(axis=1).astype(int)
    else:
        group = required @ (2 ** np.arange(required.shape[1])[::-1])
    n_groups = group.max() + 1
    cells = itertools.product(range(n_groups), (right, wrong))
    counts = np.stack([((group[z] == g) & scored).sum(axis=1) for g, scored in cells], axis=1)
    if isinstance(item_model, DINA):
        unique, where = np.unique(counts, axis=0, return_inverse=True)
        values = np.array(
            [item_integrals((1 + a, 1 + b, 1 + d, 1 + c)) for a, b, c, d in unique.tolist()]
        )[where.ravel()]
        return values[:, 0], np.stack([values[:, 1], values[:, 2]], axis=1)  # E[g], E[s]
    a, b = 1 + counts[:, ::2], 1 + counts[:, 1::2]
    return betaln(a, b).sum(axis=1), a / (a + b)


def exact_posterior(item_model, x, *, invariant, class_prior, transition_prior):
    """Posterior means over all paths of all persons; ``x`` has shape (N, T, J)."""
    n_persons, n_times, n_items = x.shape
    paths = np.array(list(itertools.product(range(4), repeat=n_persons * n_times)), dtype=np.int8)
    z = paths.reshape(-1, n_persons, n_times)
    n_initial = (z[:, :, :1] == np.arange(4)).sum(axis=1)
    log_weight = gammaln(class_prior + n_initial).sum(axis=1)
    initial = (class_prior + n_initial) / (4 * class_prior + n_persons)
    transitions = []
    for t in range(n_times - 1):
        move = 4 * z[:, :, t] + z[:, :, t + 1]
        moves = np.stack([(move == m).sum(axis=1) for m in range(16)], axis=1).reshape(-1, 4, 4)
        shapes = transition_prior + moves
        total = shapes.sum(axis=2, keepdims=True)
        log_weight = log_weight + gammaln(shapes).sum(axis=(1, 2)) - gammaln(total).sum(axis=(1, 2))
        transitions.append((shapes / total).reshape(len(z), -1))
    items = []
    for times in [slice(None)] if invariant else [slice(t, t + 1) for t in range(n_times)]:
        for j in range(n_items):
            scored = x[:, times, j].ravel()
            at = z[:, :, times].reshape(len(z), -1)
            term, mean = item_term(item_model, SMALL_Q[j], at, scored == 1, scored == 0)
            log_weight = log_weight + term
            items.append(mean)
    weights = np.exp(log_weight - logsumexp(log_weight))
    members = np.stack([weights @ (z == c).reshape(len(z), -1) for c in range(4)], axis=-1)
    return {
        "items": [weights @ mean for mean in items],
        "initial_probs": weights @ initial,
        "transition_probs": weights @ np.concatenate(transitions, axis=1),
        "posterior": members.reshape(n_persons, n_times, 4),
    }


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.parametrize(
    ("item_model", "n_times", "invariant", "class_prior", "transition_prior"),
    [
        (DINA(), 2, True, 1.0, 1.0),
        (GDINA(), 2, False, 2.0, 0.7),
        (DINA(), 4, True, 1.0, 2.0),
    ],
    ids=["dina", "gdina_free_items", "four_times"],
)
def test_draws_match_the_exact_posterior(
    item_model, n_times, invariant, class_prior, transition_prior
):
    x = np.random.default_rng(3).integers(0, 2, (8 // n_times, n_times, 3)).astype(float)
    x[0, 1] = np.nan  # a missed time point
    x[1, 0, 2] = np.nan
    spec = Model.uniform(item_model, q_matrix=SMALL_Q).longitudinal(
        times=n_times, invariant=invariant
    )
    result = fit_gibbs(
        spec,
        x.reshape(len(x), -1),
        key=jax.random.key(4),
        n_chains=8,
        n_warmup=500,
        n_draws=4000,
        priors=GibbsPriors(
            class_probs=DirichletPrior(class_prior), transitions=DirichletPrior(transition_prior)
        ),
    )
    exact = exact_posterior(
        item_model,
        x,
        invariant=invariant,
        class_prior=class_prior,
        transition_prior=transition_prior,
    )
    table = result.summary()
    if isinstance(item_model, DINA):
        table_items = np.array(exact["items"]).T
        checks = {"guessing": table_items[0], "slip": table_items[1]}
    else:
        checks = {"success_probs": np.concatenate(exact["items"])}
    checks |= {name: exact[name] for name in ("initial_probs", "transition_probs")}
    for parameter, values in checks.items():
        drawn = table.loc[parameter]
        assert len(drawn) == len(values)
        assert (abs(drawn["mean"] - values) < 5 * drawn["mcse_mean"]).all(), parameter
    np.testing.assert_allclose(result.posterior, exact["posterior"], atol=0.02)


def test_paths_have_the_joint_conditional_distribution():
    rng = np.random.default_rng(0)
    initial, transition = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3), (2, 3))
    emission = rng.normal(size=(3, 3))
    n = 200_000
    classes, posterior, loglik = _gibbs.draw_paths(
        jax.random.key(0),
        jnp.log(initial),
        jnp.log(transition),
        jnp.broadcast_to(emission, (n, 3, 3)),
    )
    joint = (
        initial[:, None, None]
        * transition[0][:, :, None]
        * transition[1][None]
        * np.exp(emission[0][:, None, None] + emission[1][None, :, None] + emission[2])
    )
    np.testing.assert_allclose(loglik, n * np.log(joint.sum()), rtol=1e-12)
    joint /= joint.sum()
    drawn = np.zeros((3, 3, 3))
    np.add.at(drawn, tuple(np.asarray(classes).T), 1 / n)
    assert (abs(drawn - joint) < 5 * np.sqrt(joint / n)).all()
    marginals = [joint.sum(axis=(1, 2)), joint.sum(axis=(0, 2)), joint.sum(axis=(0, 1))]
    np.testing.assert_allclose(posterior[0], marginals, rtol=1e-12)


@pytest.fixture(scope="module")
def large():
    data = simulate_paths(2000, 3, seed=5)[0]
    data = data.mask(np.random.default_rng(1).random(data.shape) < 0.05)
    spec = Model.uniform(DINA(), q_matrix=Q).longitudinal(times=3)
    result = fit_gibbs(spec, data, key=jax.random.key(0), n_chains=2, n_warmup=200, n_draws=800)
    return spec, data, result


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.IdentificationWarning")
def test_large_sample_agrees_with_em_and_vb(large):
    spec, data, result = large
    table = result.summary()
    ml = fit(spec, data, method=EM(tol=1e-8))
    vb = fit(spec, data, method=VB(tol=1e-8))
    H = np.stack([ml.item_class_probs[:, 0], 1 - ml.item_class_probs[:, 3]])
    H_vb = np.stack([vb.item_class_probs[:, 0], 1 - vb.item_class_probs[:, 3]])
    for k, parameter in enumerate(("guessing", "slip")):
        drawn = table.loc[parameter]
        assert (drawn["rhat"] < 1.05).all()
        assert (abs(drawn["mean"] - H[k]) < 0.35 * drawn["sd"]).all()
        assert (abs(drawn["mean"] - H_vb[k]) < 0.35 * drawn["sd"]).all()
    se = ml.parameters.set_index(["item", "param"])["se"].unstack()["intercept"]
    np.testing.assert_allclose(
        table.loc["guessing"]["sd"], se.loc[list(spec.measurement_model().item_names)], rtol=0.15
    )
    for parameter in ("initial_probs", "transition_probs"):
        drawn = table.loc[parameter]
        error = abs(drawn["mean"].to_numpy() - getattr(vb, parameter).ravel())
        assert (error < 0.6 * drawn["sd"]).all()
        assert error.max() < 0.02
    # VB is an approximation; persons between two classes differ most.
    difference = abs(result.posterior - vb.posterior)
    assert difference.max() < 0.1
    assert difference.mean() < 0.003
    prevalence = table.loc["attribute_probs"]
    assert list(prevalence.index[:3]) == ["A1_t1", "A2_t1", "A1_t2"]
    assert (abs(prevalence["mean"] - ml.attributes["prevalence"].to_numpy()) < 0.01).all()


def test_profiles_and_loglik(large):
    _, data, result = large
    profiles = result.profiles()
    assert profiles.columns.names == ["time", "attribute"]
    np.testing.assert_allclose(profiles["t2"], result.posterior[:, 1] @ result.patterns, rtol=1e-12)
    assert result.profiles(method="MAP").isin([0, 1]).all(axis=None)
    m, s = 1, 500
    draw = {name: values[m, s] for name, values in result.draws.items()}
    ideal = (result.patterns @ Q.T == Q.sum(axis=1)).T
    p = np.where(ideal, 1 - draw["slip"][:, None], draw["guessing"][:, None])
    x = data.to_numpy().reshape(len(data), 3, len(Q))
    forward = np.ones((len(data), 4))
    for t in range(3):
        reached = draw["initial_probs"] if t == 0 else forward @ draw["transition_probs"][t - 1]
        likelihood = np.where(x[:, t, :, None] == 1, p, 1 - p)
        likelihood[np.isnan(x[:, t])] = 1
        forward = reached * likelihood.prod(axis=1)
    np.testing.assert_allclose(result.loglik[m, s], np.log(forward.sum(axis=1)).sum(), rtol=1e-12)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.filterwarnings("ignore::flexpydcm.errors.IdentificationWarning")
@pytest.mark.parametrize("item_model", [LLM(), GDINA(monotone=True)], ids=str)
def test_other_items_agree_with_em(item_model):
    spec = Model.uniform(item_model, q_matrix=Q).longitudinal(times=["pre", "post"])
    data = simulate(spec, 2000, seed=3).responses
    result = fit_gibbs(spec, data, key=jax.random.key(0), n_chains=2, n_warmup=300, n_draws=1500)
    ml = fit(spec, data, se=None)
    drawn = result.summary().loc["success_probs"]
    expected = []
    for j, q in enumerate(Q):
        reduced = CLASSES[:, q == 1]
        for pattern in itertools.product((0, 1), repeat=int(q.sum())):
            expected.append(ml.item_class_probs[j, (reduced == pattern).all(axis=1).argmax()])
    assert (abs(drawn["mean"] - np.array(expected)) < 0.5 * drawn["sd"]).all()


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_stored_classes_checks_and_inference_data(large):
    data = large[1].iloc[:30]
    spec = Model.uniform(DINA(), q_matrix=Q).longitudinal(times=["a", "b", "c"], invariant=False)
    data = data.set_axis(list(spec.response_items), axis=1)
    result = fit_gibbs(
        spec, data, key=jax.random.key(0), n_warmup=10, n_draws=20, store_classes=True
    )
    assert result.classes.shape == (4, 20, 30, 3)
    assert result.draws["guessing"].shape == (4, 20, 24)
    np.testing.assert_allclose(result.draws["transition_probs"].sum(axis=-1), 1, rtol=1e-12)
    table = result.summary()
    assert "a->b: 00->01" in table.loc["transition_probs"].index
    assert "item1_a" in table.loc["guessing"].index
    for check in (
        result.label_switching,
        lambda: result.posterior_predictive_check(data, key=jax.random.key(0)),
    ):
        with pytest.raises(SpecificationError, match="do not support longitudinal models"):
            check()
    pytest.importorskip("arviz")
    posterior = result.to_inference_data()["posterior"]
    assert posterior["transition_probs"].dims == ("chain", "draw", "interval", "class", "to_class")
    assert posterior["attribute_probs"].dims == ("chain", "draw", "time", "attribute")
    assert posterior["classes"].dims == ("chain", "draw", "person", "time")
    assert posterior["guessing"].sizes["item"] == 24


@pytest.mark.parametrize(
    "restriction",
    [{"no_forgetting": ["A1"]}, {"transitions": "independent"}, {"homogeneous": True}],
    ids=lambda restriction: next(iter(restriction)),
)
def test_restricted_transitions_are_rejected(restriction):
    spec = Model.uniform(DINA(), q_matrix=SMALL_Q).longitudinal(times=3, **restriction)
    with pytest.raises(SpecificationError, match="restricted transitions"):
        fit_gibbs(spec, np.zeros((4, 9)), key=jax.random.key(0))


def test_invalid_prior():
    with pytest.raises(SpecificationError, match="transitions must be a DirichletPrior"):
        GibbsPriors(transitions=BetaPrior())
