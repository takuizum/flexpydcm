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


def transition_terms(z, spec, transition_prior, learning=(1, 1), forgetting=(1, 1)):
    """Log prior-integrated probability of the moves of every path, and the parameters' means.

    ``z`` (paths, persons, times). The means are flattened over the distinct matrices, the
    impossible moves left out; learning and forgetting for independent transitions.
    """
    forgettable = np.array([name not in spec.no_forgetting for name in spec.attribute_names])
    before, after = z[:, :, :-1], z[:, :, 1:]
    pairs = [slice(None)] if spec.homogeneous else [slice(t, t + 1) for t in range(z.shape[2] - 1)]
    log_weight, means = np.zeros(len(z)), {}

    def add(name, mean):
        means.setdefault(name, []).append(mean)

    for t in pairs:
        if spec.transition_kind == "independent":
            for name, level in (("learning_probs", 0), ("forgetting_probs", 1)):
                for k in range(2):
                    is_at = CLASSES[before[:, :, t], k] == level
                    moves = CLASSES[after[:, :, t], k] != level
                    n_moved = (is_at & moves).sum(axis=(1, 2))
                    n_stayed = (is_at & ~moves).sum(axis=(1, 2))
                    if level == 1 and not forgettable[k]:
                        log_weight = np.where(n_moved > 0, -np.inf, log_weight)
                        continue
                    a, b = learning if level == 0 else forgetting
                    log_weight = log_weight + betaln(a + n_moved, b + n_stayed) - betaln(a, b)
                    add(name, (a + n_moved) / (a + b + n_moved + n_stayed))
            continue
        for c in range(4):
            reached = [d for d in range(4) if not ((CLASSES[c] > CLASSES[d]) & ~forgettable).any()]
            counts = np.stack(
                [
                    ((before[:, :, t] == c) & (after[:, :, t] == d)).sum(axis=(1, 2))
                    for d in range(4)
                ],
                axis=1,
            )
            lost = np.delete(counts, reached, axis=1).sum(axis=1)
            shapes = transition_prior + counts[:, reached]
            total = shapes.sum(axis=1)
            log_weight = log_weight + gammaln(shapes).sum(axis=1) - gammaln(total)
            log_weight = np.where(lost > 0, -np.inf, log_weight)
            for d in range(len(reached)) if len(reached) > 1 else ():
                add("transition_probs", shapes[:, d] / total)
    return log_weight, {name: np.stack(values, axis=1) for name, values in means.items()}


def exact_posterior(item_model, x, *, spec, class_prior, transition_prior, **attribute_priors):
    """Posterior means over all paths of all persons; ``x`` has shape (N, T, J)."""
    n_persons, n_times, n_items = x.shape
    paths = np.array(list(itertools.product(range(4), repeat=n_persons * n_times)), dtype=np.int8)
    z = paths.reshape(-1, n_persons, n_times)
    n_initial = (z[:, :, :1] == np.arange(4)).sum(axis=1)
    log_weight = gammaln(class_prior + n_initial).sum(axis=1)
    initial = (class_prior + n_initial) / (4 * class_prior + n_persons)
    term, transitions = transition_terms(z, spec, transition_prior, **attribute_priors)
    log_weight = log_weight + term
    items = []
    for times in [slice(None)] if spec.invariant else [slice(t, t + 1) for t in range(n_times)]:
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
        **{name: weights @ mean for name, mean in transitions.items()},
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
        spec=spec,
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


RESTRICTIONS = {
    "no_forgetting": {"no_forgetting": ["A1"]},
    "never_forget": {"no_forgetting": True, "homogeneous": True},
    "homogeneous": {"homogeneous": True},
    "independent": {"transitions": "independent"},
    "all": {"transitions": "independent", "homogeneous": True, "no_forgetting": ["A2"]},
}


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.parametrize("name", RESTRICTIONS)
def test_restricted_draws_match_the_exact_posterior(name):
    x = np.random.default_rng(3).integers(0, 2, (2, 4, 3)).astype(float)
    x[0, 1] = np.nan
    x[1, 0, 2] = np.nan
    spec = Model.uniform(DINA(), q_matrix=SMALL_Q).longitudinal(times=4, **RESTRICTIONS[name])
    result = fit_gibbs(
        spec,
        x.reshape(2, -1),
        key=jax.random.key(4),
        n_chains=8,
        n_warmup=500,
        n_draws=4000,
        priors=GibbsPriors(
            transitions=DirichletPrior(0.7),
            learning=BetaPrior(2, 1),
            forgetting=BetaPrior(1, 3),
        ),
        store_classes=True,
    )
    exact = exact_posterior(
        DINA(),
        x,
        spec=spec,
        class_prior=1.0,
        transition_prior=0.7,
        learning=(2, 1),
        forgetting=(1, 3),
    )
    table = result.summary()
    exact["guessing"], exact["slip"] = np.array(exact.pop("items")).T
    np.testing.assert_allclose(result.posterior, exact.pop("posterior"), atol=0.02)
    assert ("learning_probs" in exact) == (spec.transition_kind == "independent")
    for parameter, values in exact.items():
        drawn = table.loc[parameter]
        assert len(drawn) == len(values), parameter
        assert (abs(drawn["mean"] - values) < 5 * drawn["mcse_mean"]).all(), parameter
    lost = np.zeros((4, 4), dtype=bool)
    for k in range(2):
        if spec.attribute_names[k] in spec.no_forgetting:
            lost |= CLASSES[:, None, k] > CLASSES[None, :, k]
    drawn = result.draws["transition_probs"]
    assert (drawn[..., lost] == 0).all()
    assert (drawn[..., ~lost] > 0).all()
    np.testing.assert_allclose(drawn.sum(axis=-1), 1, rtol=1e-12)
    z = result.classes
    assert not lost[z[..., :-1], z[..., 1:]].any()
    if spec.homogeneous:
        np.testing.assert_array_equal(drawn[:, :, 0], drawn[:, :, 2])


def simulate_restricted(spec, n_persons):
    """Responses under learning 0.4 and 0.3 and forgetting 0.15 and 0.1 (0 if excluded)."""
    learn, forget = np.array([0.4, 0.3]), np.array([0.15, 0.1])
    forget = np.where([name in spec.no_forgetting for name in spec.attribute_names], 0, forget)
    mastery = np.where(CLASSES == 1, 1 - forget, learn)[:, None]
    transition = np.where(CLASSES == 1, mastery, 1 - mastery).prod(axis=-1)
    return simulate(
        spec,
        n_persons,
        guessing=0.2,
        slip=0.15,
        class_probs=np.array([0.4, 0.2, 0.2, 0.2]),
        transition_probs=transition,
        seed=6,
    ).responses


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.filterwarnings("ignore::flexpydcm.errors.IdentificationWarning")
@pytest.mark.parametrize("name", RESTRICTIONS)
def test_restricted_large_sample_agrees_with_em(name):
    spec = Model.uniform(DINA(), q_matrix=Q).longitudinal(times=3, **RESTRICTIONS[name])
    data = simulate_restricted(spec, 3000)
    result = fit_gibbs(spec, data, key=jax.random.key(0), n_chains=2, n_warmup=300, n_draws=1500)
    ml = fit(spec, data, method=EM(tol=1e-8))
    table = result.summary()
    H = [ml.item_class_probs[:, 0], 1 - ml.item_class_probs[:, 3]]
    expected = {"guessing": H[0], "slip": H[1], "initial_probs": ml.initial_probs}
    for parameter, values in expected.items():
        drawn = table.loc[parameter]
        assert (abs(drawn["mean"] - values) < 0.5 * drawn["sd"]).all(), parameter
    # Every matrix entry by its own draws: the summary lists the free ones only.
    draws = result.draws["transition_probs"]
    error, sd = abs(draws.mean(axis=(0, 1)) - ml.transition_probs), draws.std(axis=(0, 1))
    assert (error <= 0.8 * sd).all()
    assert error.max() < 0.03
    if spec.transition_kind == "independent":
        params = ml.attribute_transition_params
        for param, parameter in (("learn", "learning_probs"), ("forget", "forgetting_probs")):
            rows = params[(params["param"] == param) & params["se"].notna()]
            drawn = table.loc[parameter]
            assert len(drawn) == len(rows)
            assert (abs(drawn["mean"] - rows["estimate"].to_numpy()) < 0.5 * drawn["sd"]).all()
            np.testing.assert_allclose(drawn["sd"], rows["se"], rtol=0.2)


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_restrictions_without_effect_give_the_same_draws():
    """With two time points homogeneous transitions are the unrestricted ones."""
    base = Model.uniform(DINA(), q_matrix=Q)
    data = simulate(base.longitudinal(times=2), 50, seed=1).responses
    settings = {"key": jax.random.key(0), "n_warmup": 10, "n_draws": 20}
    free = fit_gibbs(base.longitudinal(times=2), data, **settings)
    same = fit_gibbs(base.longitudinal(times=2, homogeneous=True), data, **settings)
    for name, values in free.draws.items():
        np.testing.assert_array_equal(values, same.draws[name])


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_names_and_inference_data_of_restricted_transitions():
    base = Model.uniform(DINA(), q_matrix=Q)
    data = simulate(base.longitudinal(times=3), 30, seed=1).responses
    settings = {"key": jax.random.key(0), "n_warmup": 10, "n_draws": 20}
    same = base.longitudinal(times=3, homogeneous=True, no_forgetting=True)
    names = fit_gibbs(same, data, **settings).summary().loc["transition_probs"].index
    assert list(names) == [
        "*: 00->00",
        "*: 00->01",
        "*: 00->10",
        "*: 00->11",
        "*: 01->01",
        "*: 01->11",
        "*: 10->10",
        "*: 10->11",
    ]
    spec = base.longitudinal(times=3, transitions="independent", no_forgetting=["A1"])
    result = fit_gibbs(spec, data, **settings)
    table = result.summary()
    assert list(table.loc["learning_probs"].index) == [
        f"{pair}: {name}" for pair in ("t1->t2", "t2->t3") for name in ("A1", "A2")
    ]
    assert list(table.loc["forgetting_probs"].index) == ["t1->t2: A2", "t2->t3: A2"]
    assert (result.draws["forgetting_probs"][..., 0] == 0).all()
    pytest.importorskip("arviz")
    posterior = result.to_inference_data()["posterior"]
    assert posterior["learning_probs"].dims == ("chain", "draw", "interval", "attribute")


def test_invalid_prior():
    with pytest.raises(SpecificationError, match="learning must be a BetaPrior"):
        GibbsPriors(learning=DirichletPrior())
    with pytest.raises(SpecificationError, match="transitions must be a DirichletPrior"):
        GibbsPriors(transitions=BetaPrior())
