"""person_fit(likelihood="conditional"): the appropriateness tests within the classified class.

There is no reference implementation. The variant is checked by reduction to the test that
``test_person_fit.py`` checks against R CDM (a model with one class), by an independent
computation with NumPy and SciPy, and by the property its documentation warns about. The default
is compared bit by bit with a frozen copy of the kernel from before the argument was added.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from jax.scipy.special import logsumexp
from scipy import optimize, stats

from flexpydcm import DINA, GDINA, VB, Model, fit, simulate
from flexpydcm._personfit import appropriateness
from flexpydcm.errors import SpecificationError

EPS, N_GRID, N_NEWTON = 1e-10, 101, 60
TARGETS = {"high": 1.0, "low": 0.0}


# --- frozen copy of the kernel of version 415340c; do not change -------------------------------
def frozen_loglik(
    rho: jax.Array,
    x: jax.Array,
    w: jax.Array,
    probs: jax.Array,
    log_class_probs: jax.Array,
    target: float,
) -> jax.Array:
    r""":math:`\log \sum_c \pi_c \prod_j P^{*x_j}_{jc}(1 - P^*_{jc})^{1 - x_j}` of one person."""
    mixed = (1 - rho) * probs + rho * target  # (J, L)
    # Masked logs: at rho = 1 the mixture is exactly 0 or 1, and the unused branch must not
    # put -inf (or a NaN gradient) into the sum.
    right = ((x == 1) & (w > 0))[:, None]
    wrong = ((x == 0) & (w > 0))[:, None]
    per_item = jnp.where(right, jnp.log(jnp.where(right, mixed, 1.0)), 0.0) + jnp.where(
        wrong, jnp.log1p(-jnp.where(wrong, mixed, 0.0)), 0.0
    )
    return logsumexp(log_class_probs + per_item.sum(axis=0))


@partial(jax.jit, static_argnames=("target",))
def frozen_kernel(
    responses: jax.Array,
    observed: jax.Array,
    probs: jax.Array,
    log_class_probs: jax.Array,
    target: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Maximize the person log-likelihood over rho in [0, 1] for every person.

    Returns rho-hat, the log-likelihood there, at rho = 0, and its second derivative there.
    """
    grid = jnp.linspace(0.0, 1.0, N_GRID)

    def one(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        f = partial(frozen_loglik, x=x, w=w, probs=probs, log_class_probs=log_class_probs)
        loglik = partial(f, target=target)
        grad = jax.grad(loglik)
        hess = jax.grad(grad)
        values = jax.vmap(loglik)(grid)
        values = jnp.where(jnp.isnan(values), -jnp.inf, values)
        best = jnp.argmax(values)
        lo = grid[jnp.maximum(best - 1, 0)]
        hi = grid[jnp.minimum(best + 1, N_GRID - 1)]

        # Safeguarded Newton on the derivative inside [lo, hi] (Press et al., rtsafe):
        # the bracket keeps the derivative positive at lo and negative at hi.
        def step(
            _: int, state: tuple[jax.Array, jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            a, b, r = state
            g, h = grad(r), hess(r)
            a = jnp.where(g > 0, r, a)
            b = jnp.where(g > 0, b, r)
            newton = r - g / h
            inside = (h < 0) & (newton > a) & (newton < b)
            return a, b, jnp.where(inside, newton, 0.5 * (a + b))

        _, _, root = jax.lax.fori_loop(0, N_NEWTON, step, (lo, hi, grid[best]))
        candidates = jnp.stack([root, grid[best]])
        cand_values = jax.vmap(loglik)(candidates)
        cand_values = jnp.where(jnp.isnan(cand_values), -jnp.inf, cand_values)
        rho = candidates[jnp.argmax(cand_values)]
        return rho, jnp.max(cand_values), loglik(jnp.asarray(0.0)), hess(rho)

    return jax.vmap(one)(responses, observed)


# -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted():
    q_matrix = np.tile([[1, 0], [0, 1], [1, 1]], (5, 1))
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 200, guessing=0.2, slip=0.15, seed=5).responses.astype(float)
    data.iloc[::7, 2] = np.nan
    data.iloc[3] = np.nan  # no response at all
    data.iloc[4], data.iloc[5] = 1.0, 0.0  # the likelihood is largest at rho = 1
    return fit(spec, data, se=None), data


def arrays(data):
    values = data.to_numpy()
    observed = (~np.isnan(values)).astype(float)
    return np.nan_to_num(values), observed


def classified(result, data, method="MAP"):
    """Class of every person, by enumeration."""
    x, w = arrays(data)
    p = np.clip(result.item_class_probs, EPS, 1 - EPS)
    loglik = (w * x) @ np.log(p) + (w * (1 - x)) @ np.log(1 - p)
    return (loglik + (np.log(result.class_probs) if method == "MAP" else 0)).argmax(axis=1)


def test_default_is_unchanged_to_the_bit(fitted):
    result, data = fitted
    table = result.person_fit(data)
    pd.testing.assert_frame_equal(
        table, result.person_fit(data, likelihood="marginal"), check_exact=True
    )
    x, w = arrays(data)
    probs = np.clip(result.item_class_probs, EPS, 1 - EPS)
    for kind, target in TARGETS.items():
        rho, at_max, at_zero, curvature = (
            np.asarray(v)
            for v in frozen_kernel(
                jnp.asarray(x),
                jnp.asarray(w),
                jnp.asarray(probs),
                jnp.asarray(np.log(result.class_probs)),
                target,
            )
        )
        x2 = np.maximum(2.0 * (at_max - at_zero), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            se = np.where(curvature < 0, 1.0 / np.sqrt(-curvature), np.nan)
        expected = {"rho": rho, "se_rho": se, "x2": x2, "p": 0.5 * stats.chi2.sf(x2, df=1)}
        for name, values in expected.items():
            np.testing.assert_array_equal(table[f"{name}_{kind}"].to_numpy(), values)


@pytest.mark.parametrize("method", ["MAP", "MLE"])
def test_equals_the_marginal_test_of_a_model_with_one_class(fitted, method):
    result, data = fitted
    table = result.person_fit(data, method=method, likelihood="conditional")
    default = result.person_fit(data, method=method)
    pd.testing.assert_frame_equal(table[["lz", "p_lz"]], default[["lz", "p_lz"]], check_exact=True)
    assert list(table.columns) == list(default.columns)
    assert table.index.equals(data.index)
    x, w = arrays(data)
    classes = classified(result, data, method)
    assert len(np.unique(classes)) == 4
    for c in range(4):
        mine = classes == c
        for kind, target in TARGETS.items():
            one = appropriateness(
                result.item_class_probs[:, [c]], np.ones(1), x[mine], w[mine], target=target
            )
            for name, column in (("rho", "rho"), ("se", "se_rho"), ("x2", "x2"), ("p", "p")):
                ours = table.loc[mine, f"{column}_{kind}"]
                # p changes with the square root of x2 near 0: rounding of 1e-15 becomes 3e-8.
                atol = 1e-7 if name == "p" else 1e-9
                np.testing.assert_allclose(ours, one[name], rtol=1e-9, atol=atol)


def test_independent_maximum(fitted):
    """The log-likelihood within a class is concave in rho, so its score has at most one root."""
    result, data = fitted
    table = result.person_fit(data, likelihood="conditional")
    classes = classified(result, data)
    x, w = arrays(data)
    for i, c in enumerate(classes):
        answered = w[i] > 0
        xi = x[i][answered]
        pi = np.clip(result.item_class_probs[answered, c], EPS, 1 - EPS)
        for kind, target in TARGETS.items():

            def loglik(rho, xi=xi, pi=pi, target=target):
                mixed = (1 - rho) * pi + rho * target
                return stats.bernoulli.logpmf(xi, mixed).sum()

            def score(rho, xi=xi, pi=pi, target=target):
                mixed = (1 - rho) * pi + rho * target
                return ((target - pi) * (xi - mixed) / (mixed * (1 - mixed))).sum()

            if not len(xi) or score(0.0) <= 0:
                rho = 0.0
            elif (xi == target).all():
                rho = 1.0
            else:
                rho = optimize.brentq(score, 0.0, 1 - 1e-9, xtol=1e-14)
            x2 = 2 * (loglik(rho) - loglik(0.0))
            assert table[f"rho_{kind}"].iloc[i] == pytest.approx(rho, abs=1e-8)
            assert table[f"x2_{kind}"].iloc[i] == pytest.approx(x2, abs=1e-8)
            assert table[f"p_{kind}"].iloc[i] == pytest.approx(stats.norm.sf(np.sqrt(x2)), abs=1e-6)


def test_fewer_false_alarms_but_less_power_against_strong_aberrance():
    """At the generating values, 48 items: what the documentation of the argument warns about."""
    n_items, n_persons = 48, 800
    rng = np.random.default_rng(1)
    q_matrix = np.tile([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], (8, 1))
    guessing, slip = rng.uniform(0.05, 0.35, (2, n_items))
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    sim = simulate(spec, n_persons, guessing=guessing, slip=slip, seed=1)
    probs, pi = sim.item_class_probs, sim.class_probs
    regular = sim.responses.to_numpy(dtype=float)

    def rejected(x):
        loglik = x @ np.log(probs) + (1 - x) @ np.log1p(-probs)
        classes = (loglik + np.log(pi)).argmax(axis=1)
        w = np.ones_like(x)
        return [
            appropriateness(probs, pi, x, w, target=1.0, classes=c)["p"] < 0.05
            for c in (None, classes)
        ]

    masters = sim.attributes.sum(axis=1).to_numpy() == 3
    marginal, conditional = rejected(regular)
    assert marginal[masters].mean() > 0.25
    assert conditional[masters].mean() < 0.12
    assert conditional.mean() < 0.08
    power = {
        share: [r.mean() for r in rejected(np.where(rng.random(regular.shape) < share, 1, regular))]
        for share in (0.3, 0.5)
    }
    assert power[0.5][0] > power[0.3][0] > 0.75  # the default gains power
    assert power[0.5][1] < power[0.3][1] - 0.1  # the test within the class loses it
    assert power[0.5][1] < 0.5


def test_vb_and_errors(fitted):
    result, data = fitted
    table = fit(result.spec, data, method=VB()).person_fit(data, likelihood="conditional")
    assert np.isfinite(table["x2_high"]).all()
    with pytest.raises(SpecificationError, match="likelihood"):
        result.person_fit(data, likelihood="joint")
    q_matrix = pd.DataFrame(
        [[1], [1], [1], [1], [1]],
        index=pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1), ("c", 1), ("d", 1)]),
        columns=["A1"],
    )
    spec = Model.sequential(DINA(), q_matrix=q_matrix)
    scores = simulate(spec, 200, seed=1).responses
    sequential = fit(spec, scores, se=None)
    with pytest.raises(SpecificationError, match="sequential"):
        sequential.person_fit(scores, likelihood="conditional")
