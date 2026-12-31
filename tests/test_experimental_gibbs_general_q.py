"""Gibbs sampling of the Q-matrix of the general model (``estimate_general_q_matrix_gibbs``).

The sampler is not compared with another implementation. It is checked against

- the exact posterior of small problems: all classes of all persons and all patterns of active
  effects are summed over, and the coefficients integrated out by quadrature;
- the definitions of the monotone items and of the permitted patterns;
- simulated data: the true Q-matrix is recovered.

Simulation-based calibration is in ``benchmarks/simulate_gibbs_sbc.py --model general-q``.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import betaln, gammaln, ndtr

from flexpydcm import BetaPrior, DirichletPrior, NormalPrior, align_q_matrix
from flexpydcm.errors import ConvergenceWarning, PrecisionError, SpecificationError
from flexpydcm.experimental import (
    ExperimentalWarning,
    GeneralQMatrixGibbsResult,
    _gibbs_general_q,
    diagnostics,
    estimate_general_q_matrix_gibbs,
)
from flexpydcm.experimental.gibbs_general_q import make_data, random_start

pytestmark = pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning")


def kernel_data(y, n_attributes, *, sd=1.0, inclusion=(1, 1), concentration=1.0):
    return make_data(
        np.nan_to_num(y),
        np.nan_to_num(1 - y),
        n_attributes,
        effect_prior=NormalPrior(0, sd),
        inclusion_prior=BetaPrior(*inclusion),
        class_prior=DirichletPrior(concentration),
    )


# The effects of an item with two attributes: attribute 2, attribute 1 and their interaction.
# The classes are 00, 01, 10 and 11.
CONFIGURATIONS = list(itertools.product((0, 1), repeat=3))
EFFECTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=float)


def monotone_nodes(active, sd, n=14):
    """Success probabilities of the classes, and weights of the prior on the monotone region."""

    def density(x):
        return np.exp(-0.5 * (x / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)

    x, w = np.polynomial.legendre.leggauss(n)
    unit, unit_weight = (x + 1) / 2, w / 2
    positive, weight = 8.5 * sd * unit, 8.5 * sd * unit_weight
    n_active = sum(active)
    if n_active == 3:
        # Main effects a, b > 0 and an interaction c > -min(a, b), on both sides of a = b.
        large, share, t = np.meshgrid(positive, unit, positive, indexing="ij")
        small = large * share
        c = t - small
        value = np.einsum("i,j,k->ijk", weight, unit_weight, weight) * large
        value = (value * density(large) * density(small) * density(c)).ravel()
        sides = ((large, small, c), (small, large, c))
        effects = np.concatenate([np.stack([v.ravel() for v in s], axis=1) for s in sides])
        values = np.concatenate([value, value])
    else:  # every active effect is positive
        grid = np.array(list(itertools.product(range(n), repeat=n_active)), dtype=int)
        effects = np.zeros((len(grid), 3))
        effects[:, np.flatnonzero(active)] = positive[grid]
        values = (weight * density(positive))[grid].prod(axis=1)
    x, w = np.polynomial.legendre.leggauss(64)
    intercept, intercept_weight = 7 * sd * x, 7 * sd * w * density(7 * sd * x)
    probs = ndtr(intercept[:, None, None] + effects @ EFFECTS.T)
    return probs.reshape(-1, 4), np.outer(intercept_weight, values).ravel()


def exact_posterior(y, *, sd, inclusion, concentration):
    """Posterior means of the inclusion probability, the patterns and the success probabilities."""
    n_persons, n_items = y.shape
    classes = np.array(list(itertools.product(range(4), repeat=n_persons)))
    integrals = np.zeros((n_items, 8, len(classes), 5))
    columns, which = np.unique(np.nan_to_num(y, nan=-1), axis=1, return_inverse=True)
    which = which.ravel()
    for e, active in enumerate(CONFIGURATIONS):
        probs, weights = monotone_nodes(active, sd)
        for u, responses in enumerate(columns.T):
            found = {}  # the integral depends only on the counts of every class
            values = np.empty((len(classes), 5))
            for a, z in enumerate(classes):
                n_right = tuple(np.bincount(z[responses == 1], minlength=4))
                n_wrong = tuple(np.bincount(z[responses == 0], minlength=4))
                if (n_right, n_wrong) not in found:
                    f = weights.copy()
                    for c in range(4):
                        f = f * probs[:, c] ** n_right[c] * (1 - probs[:, c]) ** n_wrong[c]
                    found[n_right, n_wrong] = np.append(f.sum(), f @ probs)
                values[a] = found[n_right, n_wrong]
            integrals[which == u, e] = values
    counts = np.stack([(classes == c).sum(axis=1) for c in range(4)], axis=1)
    prior = np.exp(gammaln(concentration + counts).sum(axis=1))
    n_effects = np.arange(3 * n_items + 1)
    a, b = inclusion
    beta = np.exp(betaln(a + n_effects, b + 3 * n_items - n_effects))

    def total(integrals):
        """Sum over the permitted patterns, by the number of active effects."""
        sums = {(0, 0, 0, 0, 0): np.ones(len(classes))}
        for item in integrals:
            new = {}
            for (first, second, alone_1, alone_2, s), value in sums.items():
                for e, active in enumerate(CONFIGURATIONS):
                    state = (
                        min(3, first + active[0]),
                        min(3, second + active[1]),
                        min(2, alone_1 + (active == (1, 0, 0))),
                        min(2, alone_2 + (active == (0, 1, 0))),
                        s + sum(active),
                    )
                    new[state] = new.get(state, 0) + value * item[e]
            sums = new
        out = np.zeros(len(n_effects))
        for (*state, s), value in sums.items():
            if state == [3, 3, 2, 2]:
                out[s] += (value * prior).sum() * beta[s]
        return out

    mass = total(integrals[..., 0])
    patterns, success = np.zeros((n_items, 8)), np.zeros((n_items, 4))
    for j in range(n_items):
        for e in range(8):
            only = integrals[..., 0].copy()
            only[j, np.arange(8) != e] = 0
            patterns[j, e] = total(only).sum()
        for c in range(4):
            weighted = integrals[..., 0].copy()
            weighted[j] = integrals[j, :, :, c + 1]
            success[j, c] = total(weighted).sum()
    mean = (mass * (a + n_effects) / (a + b + 3 * n_items)).sum()
    return mean / mass.sum(), patterns / mass.sum(), success / mass.sum()


Y_FIVE = np.array([[1, 1, 0, 1, 1], [0, 1, 0, 0, 1], [1, 0, 1, np.nan, 0]])
Y_SIX = np.array([[1, 1, 0, 0, 1, 0], [0, 0, 1, 1, 1, 1], [1, 0, 0, 1, 0, 1], [0, 1, 1, 0, 1, 1]])


@pytest.mark.parametrize(
    ("y", "sd", "inclusion", "concentration"),
    [
        (Y_FIVE, 1.0, (1, 2), 1.0),
        pytest.param(Y_FIVE, 2.0, (3, 1), 0.5, marks=pytest.mark.slow),
        pytest.param(Y_SIX, 1.0, (1, 2), 1.0, marks=pytest.mark.slow),
    ],
)
def test_draws_match_the_exact_posterior(y, sd, inclusion, concentration):
    expected = exact_posterior(y, sd=sd, inclusion=inclusion, concentration=concentration)
    n_items = y.shape[1]
    data = kernel_data(y, 2, sd=sd, inclusion=inclusion, concentration=concentration)
    rng = np.random.default_rng(0)
    starts = zip(*(random_start(rng, n_items, 2) for _ in range(4)), strict=True)
    out = _gibbs_general_q.run_chains(
        jax.random.key(0),
        data,
        tuple(jnp.asarray(np.stack(values)) for values in starts),
        n_warmup=500,
        n_draws=20_000,
        thin=1,
    )
    active = np.asarray(out.active)
    assert active[..., 0].all()
    assert ((np.asarray(out.coefficients) != 0) == active).all()
    code = active[..., 1:] @ np.array([4, 2, 1])
    success = ndtr(np.asarray(out.coefficients) @ np.asarray(data.design).T)
    drawn = np.concatenate(
        [
            np.asarray(out.inclusion)[..., None],
            (code[..., None] == np.arange(8)).reshape(*code.shape[:2], -1),
            success.reshape(*code.shape[:2], -1),
        ],
        axis=2,
    )
    exact = np.concatenate([[expected[0]], expected[1].ravel(), expected[2].ravel()])
    error = np.array(
        [
            diagnostics.mcse_mean(x) if np.ptp(x) > 0 else 0.0
            for x in np.moveaxis(drawn.astype(float), 2, 0)
        ]
    )
    assert (abs(drawn.mean(axis=(0, 1)) - exact) < 5 * error + 5e-4).all()


def is_monotone(coefficients, active, data):
    """The constraints (4) of the paper from their definition."""
    value = np.asarray(data.design) @ coefficients
    patterns = np.asarray(data.patterns)
    required = np.asarray(_gibbs_general_q.q_rows(active.at[0].set(False), data))
    full = (patterns >= required).all(axis=1)
    others = ~full & (patterns.sum(axis=1) > 0)
    return value.min() >= value[0] - 1e-12 and (
        not others.any() or value[others].max() < value[full].min() - 1e-12
    )


@pytest.mark.parametrize("n_attributes", [2, 3])
def test_lower_bound_is_the_limit_of_the_monotone_items(n_attributes):
    data = kernel_data(np.ones((1, 7)), n_attributes)
    rng = np.random.default_rng(0)
    bound = jax.jit(lambda b, d, p: _gibbs_general_q.lower_bound(b, d, p, data))
    n_coefficients, seen = 2**n_attributes, 0
    while seen < 150:
        active = np.append(True, rng.random(n_coefficients - 1) < 0.6)
        coefficients = jnp.asarray(rng.normal(0.3, 1, n_coefficients) * active)
        active = jnp.asarray(active)
        monotone = is_monotone(coefficients, active, data)
        assert _gibbs_general_q.is_monotone(coefficients, active, data) == monotone
        if not monotone:
            continue
        seen += 1
        p = int(rng.integers(1, n_coefficients))
        limit = float(bound(coefficients, active, p))
        on, off = active.at[p].set(True), active.at[p].set(False)
        assert is_monotone(coefficients.at[p].set(limit + 1e-6), on, data)
        assert not is_monotone(coefficients.at[p].set(limit - 1e-6), on, data)
        assert is_monotone(coefficients.at[p].set(0.0), off, data) == (limit <= 0)


def test_permitted_patterns():
    data = kernel_data(np.ones((1, 7)), 2)
    # Effects of attribute 2, attribute 1 and both, after the intercept.
    first, second, both = [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0]

    def permitted(rows):
        return bool(_gibbs_general_q.is_permitted(jnp.array(rows, dtype=bool), data))

    assert permitted([first, second, both, first, second])
    assert permitted([first, second, first, first, second, second])
    assert not permitted([first, second, first, [1, 0, 0, 1], second])  # only the interaction
    assert not permitted([first, both, both, first, second])
    # The definition: two classes with the same probabilities for all items but the four.
    rng = np.random.default_rng(0)
    design = np.asarray(data.design)
    for _ in range(100):
        rest = np.append(np.ones((2, 1)), rng.random((2, 3)) < 0.5, axis=1).astype(int)
        success = (rng.normal(size=rest.shape) * rest) @ design.T
        differ = all(
            abs(success[:, c] - success[:, d]).max() > 1e-9 for c in range(4) for d in range(c)
        )
        assert permitted([first, first, second, second, *rest.tolist()]) == differ


def test_starting_values():
    rng = np.random.default_rng(0)
    for n_items, n_attributes in ((3, 1), (5, 2), (7, 3), (20, 3), (12, 4)):
        data = kernel_data(np.ones((1, n_items)), n_attributes)
        for _ in range(5):
            coefficients, active, inclusion, log_probs = random_start(rng, n_items, n_attributes)
            assert _gibbs_general_q.is_permitted(jnp.asarray(active), data)
            assert ((coefficients != 0) == active).all()
            for b, d in zip(coefficients, active, strict=True):
                assert is_monotone(b, jnp.asarray(d), data)
            assert 0 < inclusion < 1
            assert np.exp(log_probs).sum() == pytest.approx(1)


def simulate(n_persons, seed):
    """20 items and 3 attributes; the probability increases with the attributes that are met."""
    rng = np.random.default_rng(seed)
    pairs = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    q = np.vstack([np.eye(3, dtype=int)] * 3 + [pairs * 3, [[1, 1, 1]] * 2])
    alpha = rng.random((n_persons, 3)) < 0.5
    y = (rng.random((n_persons, 20)) < 0.2 + 0.6 * (alpha @ q.T) / q.sum(axis=1)).astype(float)
    y[rng.random(y.shape) < 0.03] = np.nan
    return pd.DataFrame(y).add_prefix("i"), q, alpha


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_result_reproducibility_and_inference_data():
    data, *_ = simulate(80, seed=1)
    data.index = [f"p{i}" for i in range(80)]
    data.loc["p3"] = np.nan  # a person without responses
    settings = {"n_attributes": 3, "n_chains": 2, "n_warmup": 5, "n_draws": 10}
    key = jax.random.key(0)
    result = estimate_general_q_matrix_gibbs(data, key=key, attribute_names=list("abc"), **settings)
    again = estimate_general_q_matrix_gibbs(
        data.to_numpy(), key=key, item_names=list(data), **settings
    )
    assert isinstance(result, GeneralQMatrixGibbsResult)
    for name, values in result.draws.items():
        np.testing.assert_array_equal(values, again.draws[name])
    assert "80 persons, 20 items, 3 attributes; 2 chains x 10 draws" in repr(result)
    assert list(result.q_matrix.columns) == list("abc")
    assert list(result.effect_probs.columns) == ["c", "b", "b:c", "a", "a:c", "a:b", "a:b:c"]
    assert list(again.q_matrix.index) == list(data)
    assert list(result.attribute_probs.index) == list(result.person_index) == list(data.index)
    np.testing.assert_allclose(result.draws["class_probs"].sum(axis=2), 1)
    # The Q-matrix, the effects and the coefficients of a draw have the same order.
    patterns = np.array(list(itertools.product((0, 1), repeat=3)))
    params, drawn = result.draws["item_params"], result.draws["q_matrix"]
    active = params[..., 1:] != 0
    np.testing.assert_array_equal((active[..., None] * patterns[1:]).max(axis=3), drawn)
    np.testing.assert_allclose(result.effect_probs, active.mean(axis=(0, 1)))
    np.testing.assert_allclose(result.q_probs, drawn.mean(axis=(0, 1)))
    # Without responses the attribute probabilities follow from the class proportions.
    np.testing.assert_allclose(
        result.attribute_probs.loc["p3"], result.draws["class_probs"].mean(axis=(0, 1)) @ patterns
    )
    # The draws give the stored log-likelihood, whatever the order of the attributes.
    design = (patterns[:, None] >= patterns[None]).all(axis=2)
    x = data.to_numpy()[:, :, None]
    p = ndtr(params[1, 4] @ design.T)
    terms = np.where(np.isnan(x), 1.0, np.where(x == 1, p, 1 - p)).prod(axis=1)
    loglik = np.log(terms @ result.draws["class_probs"][1, 4]).sum()
    assert loglik == pytest.approx(result.loglik[1, 4], rel=1e-10)
    table = result.summary()
    assert len(table) == 3 * 20 + 2 + 8 + 20 * 8
    assert ("item_params", "i0[a:b]") in table.index
    # The rule of the paper, entry by entry.
    size = np.array([[params[..., j, patterns[:, k] == 1].mean(axis=(0, 1)).sum() for k in range(3)]
                     for j in range(20)])  # fmt: skip
    np.testing.assert_array_equal(
        result.threshold_q_matrix(0.3), size > 0.3 * size.max(axis=1, keepdims=True)
    )
    with pytest.raises(SpecificationError, match="cutoff"):
        result.threshold_q_matrix(1.0)
    pytest.importorskip("arviz")
    converted = result.to_inference_data()
    posterior = converted["posterior"]
    assert posterior["item_params"].dims == ("chain", "draw", "item", "effect")
    assert posterior["inclusion_prob"].dims == ("chain", "draw")
    np.testing.assert_array_equal(posterior["q_matrix"], drawn)
    np.testing.assert_array_equal(converted["constant_data"]["q_matrix"], result.q_matrix)


def test_errors_and_warnings():
    y = np.random.default_rng(0).integers(2, size=(20, 7)).astype(float)
    settings = {"n_attributes": 2, "key": jax.random.key(0), "n_warmup": 0, "n_draws": 4}
    with pytest.warns(ExperimentalWarning), pytest.warns(ConvergenceWarning, match="GeneralQ"):
        estimate_general_q_matrix_gibbs(y, **settings)
    for changed, message in (
        ({"n_draws": 0}, "n_draws"),
        ({"n_attributes": 0}, "n_attributes"),
        ({"n_attributes": 4}, "at least 9"),
        ({"effect_prior": NormalPrior(1, 1)}, "mean 0"),
        ({"effect_prior": BetaPrior()}, "effect_prior"),
        ({"inclusion_prior": DirichletPrior()}, "inclusion_prior"),
        ({"class_prior": BetaPrior()}, "class_prior"),
    ):
        with pytest.raises(SpecificationError, match=message):
            estimate_general_q_matrix_gibbs(y, **{**settings, **changed})
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(PrecisionError):
            estimate_general_q_matrix_gibbs(y, **settings)
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.mark.slow
@pytest.mark.filterwarnings("error::flexpydcm.errors.ConvergenceWarning")
def test_recovery():
    data, q, alpha = simulate(1500, seed=0)
    result = estimate_general_q_matrix_gibbs(
        data, n_attributes=3, key=jax.random.key(0), n_warmup=2000, n_draws=5000
    )
    aligned, order = align_q_matrix(result.threshold_q_matrix().to_numpy(), q)
    np.testing.assert_array_equal(aligned, q)
    assert (result.q_matrix.to_numpy()[:, order] == q).mean() > 0.95
    mastered = result.attribute_probs.to_numpy()[:, order]
    assert ((mastered > 0.5) == alpha).mean() > 0.85
    # The success probabilities of the classes in the order of the true attributes.
    params = result.draws["item_params"]
    truth = np.full(20, 0.2), np.full(20, 0.8)
    drawn = ndtr(params[..., 0]), ndtr(params.sum(axis=3))
    for values, true in zip(drawn, truth, strict=True):
        z = (values.mean(axis=(0, 1)) - true) / values.std(axis=(0, 1))
        assert np.sqrt((z**2).mean()) < 1.6
