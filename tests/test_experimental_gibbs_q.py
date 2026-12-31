"""Gibbs sampling of the Q-matrix (``estimate_q_matrix_gibbs``).

The sampler is not compared with another implementation. It is checked against

- the exact posterior of small problems: all permitted Q-matrices and all classes of all persons are
  enumerated, the class proportions integrated out in closed form and guessing and slip by
  quadrature that is exact for polynomials;
- the definition of the permitted sets, by :func:`flexpydcm.check_identifiability`;
- simulated data: the true Q-matrix is recovered.

Simulation-based calibration is in ``benchmarks/simulate_gibbs_sbc.py --model q-matrix``.
"""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

from flexpydcm import (
    DINA,
    DINO,
    GDINA,
    BetaPrior,
    DirichletPrior,
    align_q_matrix,
    check_identifiability,
)
from flexpydcm.errors import ConvergenceWarning, PrecisionError, SpecificationError
from flexpydcm.experimental import (
    ExperimentalWarning,
    QMatrixGibbsResult,
    _gibbs_q,
    diagnostics,
    estimate_q_matrix_gibbs,
)
from flexpydcm.experimental.gibbs_q import (
    _min_items,
    make_data,
    posterior_mode,
    random_q_matrix,
)

pytestmark = pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning")


def is_in_set(q, constraint):
    """The two sets from their definitions."""
    if (q.sum(axis=1) == 0).any():
        return False
    if constraint == "strict":
        return check_identifiability(q).strict
    units = q[q.sum(axis=1) == 1]
    return bool((q.sum(axis=0) >= 3).all() and (units.sum(axis=0) >= 2).all())


@functools.cache
def permitted_set(n_items, n_attributes, constraint):
    if constraint == "two_identities" and n_items == 2 * n_attributes + 1:
        rows = [*np.vstack([np.eye(n_attributes, dtype=int)] * 2), np.ones(n_attributes, dtype=int)]
        found = {tuple(map(tuple, np.array(rows)[list(p)])) for p in _arrangements(n_items)}
        return [np.array(q) for q in sorted(found)]
    candidates = list(itertools.product((0, 1), repeat=n_attributes))[1:]
    every = (np.array(q) for q in itertools.product(candidates, repeat=n_items))
    return [q for q in every if is_in_set(q, constraint)]


def _arrangements(n):
    return itertools.permutations(range(n))


def canonical(q):
    """The columns in descending order, as a hashable key."""
    return tuple(sorted(map(tuple, np.asarray(q).T), reverse=True))


NODES, WEIGHTS = np.polynomial.legendre.leggauss(30)
NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2


@functools.cache
def item_integral(a_g, b_g, a_s, b_s):
    """Integrals of 1, g and s times the Beta kernels over g + s < 1 (polynomials: exact)."""
    g, u = NODES[:, None], NODES[None, :]
    s = (1 - g) * u
    f = g ** (a_g - 1) * (1 - g) ** (b_g - 1) * s ** (a_s - 1) * (1 - s) ** (b_s - 1)
    f = f * (1 - g) * WEIGHTS[:, None] * WEIGHTS[None, :]
    return f.sum(), (f * g).sum(), (f * s).sum()


def exact_posterior(y, n_attributes, *, dino, constraint, guessing, slip, concentration):
    """Posterior means that do not depend on the order of the attributes, and P(Q | y)."""
    n_persons, n_items = y.shape
    patterns = np.array(list(itertools.product((0, 1), repeat=n_attributes)))
    n_classes = len(patterns)
    classes = np.array(list(itertools.product(range(n_classes), repeat=n_persons)))
    counts = np.stack([(classes == c).sum(axis=1) for c in range(n_classes)], axis=1)
    log_prior = gammaln(concentration + counts).sum(axis=1)
    extreme = (concentration + counts[:, [0, -1]]) / (n_classes * concentration + n_persons)
    n_mastered = patterns.sum(axis=1)[classes].sum(axis=1)

    @functools.cache
    def per_row(j, row):
        """Integrals of item j with this row for every assignment of the classes, (A, 3)."""
        required = np.array(row)
        met = patterns @ required
        eta = (met > 0 if dino else met == required.sum())[classes]
        x, seen = np.nan_to_num(y[:, j]), ~np.isnan(y[:, j])
        parts = (
            guessing[0] + (~eta & seen) @ x,
            guessing[1] + (~eta & seen) @ (1 - x),
            slip[0] + (eta & seen) @ (1 - x),
            slip[1] + (eta & seen) @ x,
        )
        return np.array([item_integral(*map(float, p)) for p in zip(*parts, strict=True)])

    total, sums, forms = 0.0, 0.0, {}
    for q in permitted_set(n_items, n_attributes, constraint):
        integrals = np.stack([per_row(j, tuple(map(int, row))) for j, row in enumerate(q)], axis=1)
        weight = np.exp(log_prior) * integrals[:, :, 0].prod(axis=1)
        means = integrals[:, :, 1:] / integrals[:, :, :1]
        mass = weight.sum()
        total += mass
        sums = sums + np.concatenate(
            [
                weight @ means[:, :, 0],
                weight @ means[:, :, 1],
                mass * q.sum(axis=1),
                weight @ extreme,
                [weight @ n_mastered],
            ]
        )
        forms[canonical(q)] = forms.get(canonical(q), 0.0) + mass
    return sums / total, {form: mass / total for form, mass in forms.items()}


Y_TWO = np.array([[1, 1, 0, 1, 1], [0, 1, 0, 0, 1], [1, 0, 1, np.nan, 0], [1, 1, 1, 1, 0]])
# Few errors, and priors that expect few: the data say much about the Q-matrix.
Y_CLEAR = np.array(
    [[1, 0, 1, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 1, 0, 1, 1], [1, 1, 1, 1, 1], [0] * 5]
)
Y_THREE = np.array([[1, 1, 0, 1, 1, 0, 1], [0, 1, 0, 0, 1, 0, 0], [1, 0, 1, 1, 0, 1, 0]])


@pytest.mark.parametrize(
    ("y", "n_attributes", "model", "constraint", "guessing", "slip", "concentration"),
    [
        (Y_TWO, 2, DINA(), "strict", (1, 1), (1, 1), 1.0),
        (Y_CLEAR, 2, DINA(), "strict", (1, 9), (1, 9), 1.0),
        pytest.param(Y_TWO, 2, DINO(), "strict", (1, 3), (2, 4), 0.5, marks=pytest.mark.slow),
        pytest.param(
            Y_TWO, 2, DINA(), "two_identities", (1, 2), (1, 1), 1.0, marks=pytest.mark.slow
        ),
        pytest.param(
            Y_THREE, 3, DINA(), "two_identities", (1, 2), (1, 2), 1.0, marks=pytest.mark.slow
        ),
    ],
)
def test_draws_match_the_exact_posterior(
    y, n_attributes, model, constraint, guessing, slip, concentration
):
    exact, forms = exact_posterior(
        y,
        n_attributes,
        dino=isinstance(model, DINO),
        constraint=constraint,
        guessing=guessing,
        slip=slip,
        concentration=concentration,
    )
    result = estimate_q_matrix_gibbs(
        y,
        n_attributes=n_attributes,
        key=jax.random.key(0),
        item_model=model,
        constraint=constraint,
        n_warmup=500,
        n_draws=10_000,
        guessing_prior=BetaPrior(*guessing),
        slip_prior=BetaPrior(*slip),
        class_prior=DirichletPrior(concentration),
    )
    q = result.draws["q_matrix"]
    drawn = np.concatenate(
        [
            result.draws["guessing"],
            result.draws["slip"],
            q.sum(axis=3),
            result.draws["class_probs"][:, :, [0, -1]],
        ],
        axis=2,
    )
    error = np.array(
        [
            diagnostics.mcse_mean(x) if np.ptp(x) > 0 else 0.0
            for x in np.moveaxis(drawn.astype(float), 2, 0)
        ]
    )
    assert (abs(drawn.mean(axis=(0, 1)) - exact[:-1]) < 5 * error + 1e-3).all()
    n_mastered = result.attribute_probs.to_numpy().sum()
    np.testing.assert_allclose(n_mastered, exact[-1], atol=0.03)
    # The frequencies of the Q-matrices, up to the order of the attributes.
    flat = q.reshape(-1, *q.shape[2:])
    different, counts = np.unique(flat, axis=0, return_counts=True)
    shares = dict.fromkeys(forms, 0.0)
    for one, count in zip(different, counts, strict=True):
        shares[canonical(one)] += count / len(flat)  # a KeyError would be a forbidden Q-matrix
    difference = [shares[form] - forms[form] for form in forms]
    assert np.abs(difference).max() < 0.01
    assert result.q_matrix_prob == pytest.approx(shares[canonical(result.q_matrix)])
    assert result.q_matrix_prob == max(shares.values())
    assert max(forms.values()) - forms[canonical(result.q_matrix)] < 0.01


@pytest.mark.parametrize("constraint", ["strict", "two_identities"])
def test_permitted_set(constraint):
    rng = np.random.default_rng(0)

    def kernel_data(n_items, n_attributes):
        ones = np.ones((1, n_items))
        return make_data(
            ones,
            1 - ones,
            n_attributes,
            item_model=DINA(),
            constraint=constraint,
            guessing_prior=BetaPrior(),
            slip_prior=BetaPrior(),
            class_prior=DirichletPrior(),
        )

    for n_items, n_attributes in ((5, 2), (6, 3), (8, 3), (11, 4)):
        n_rows = 2**n_attributes - 1
        rows = rng.integers(n_rows, size=(1500, n_items))
        # Random matrices are rarely in the set for more attributes, so add neighbours of members.
        weights = 2 ** np.arange(n_attributes)[::-1]
        if n_items >= _min_items(n_attributes, constraint):
            members = np.stack(
                [
                    random_q_matrix(rng, n_items, n_attributes, constraint) @ weights - 1
                    for _ in range(500)
                ]
            )
            near = members.copy()
            near[np.arange(500), rng.integers(n_items, size=500)] = rng.integers(n_rows, size=500)
            rows = np.concatenate([rows, members, near])
            assert all(is_in_set(_matrix(r, n_attributes), constraint) for r in members)
        data = kernel_data(n_items, n_attributes)
        found = jax.vmap(lambda r, data=data: _gibbs_q.is_permitted(r, data))(jnp.asarray(rows))
        expected = [is_in_set(_matrix(r, n_attributes), constraint) for r in rows]
        np.testing.assert_array_equal(found, expected)
        assert n_items < _min_items(n_attributes, constraint) or 0 < sum(expected) < len(rows)


def _matrix(rows, n_attributes):
    return ((rows[:, None] + 1) >> np.arange(n_attributes)[::-1]) & 1


def test_smallest_number_of_items():
    for constraint, sizes in (
        ("strict", {2: 5, 3: 6}),
        ("two_identities", {2: 5, 3: 7}),
    ):
        for n_attributes, n_items in sizes.items():
            assert _min_items(n_attributes, constraint) == n_items
            assert permitted_set(n_items, n_attributes, constraint)
    assert not permitted_set(4, 2, "strict")
    assert not permitted_set(5, 3, "strict")
    rng = np.random.default_rng(0)
    for n_attributes in (1, 4, 5, 8):
        for constraint in ("strict", "two_identities"):
            fewest = _min_items(n_attributes, constraint)
            for n_items in (fewest, fewest + 1, fewest + 15):
                q = random_q_matrix(rng, n_items, n_attributes, constraint)
                assert q.shape == (n_items, n_attributes)
                assert is_in_set(q, constraint)


def test_dino_is_the_dina_model_of_the_reversed_data():
    rng = np.random.default_rng(0)
    y = rng.integers(2, size=(30, 7)).astype(float)
    rows, n_classes = jnp.asarray(rng.integers(7, size=7)), 8
    guessing, slip = rng.uniform(0.05, 0.45, (2, 7))
    log_probs = np.log(rng.dirichlet(np.ones(n_classes)))
    uniform = {"guessing_prior": BetaPrior(), "slip_prior": BetaPrior()}
    settings = {"constraint": "strict", "class_prior": DirichletPrior(), **uniform}
    dino = make_data(y, 1 - y, 3, item_model=DINO(), **settings)
    dina = make_data(1 - y, y, 3, item_model=DINA(), **settings)
    joint = _gibbs_q._log_joint(rows, guessing, slip, log_probs, dino)
    # The complement of pattern c, in counting order, is pattern n_classes - 1 - c.
    other = _gibbs_q._log_joint(rows, slip, guessing, log_probs[::-1], dina)
    np.testing.assert_allclose(joint, other[:, ::-1], rtol=1e-12)


def simulate(n_persons, model, seed):
    """20 items and 4 attributes with unequal class proportions; 3% of the responses missing."""
    rng = np.random.default_rng(seed)
    pairs = [r for r in itertools.product((0, 1), repeat=4) if sum(r) == 2]
    q = np.vstack([np.eye(4, dtype=int)] * 3 + [pairs, [[1, 1, 1, 0], [0, 1, 1, 1]]])
    probs = rng.dirichlet(np.full(16, 3.0))
    patterns = np.array(list(itertools.product((0, 1), repeat=4)))
    alpha = patterns[rng.choice(16, n_persons, p=probs)]
    met = alpha @ q.T
    eta = met > 0 if isinstance(model, DINO) else met == q.sum(axis=1)
    guessing, slip = rng.uniform(0.1, 0.25, (2, 20))
    y = (rng.random(eta.shape) < np.where(eta, 1 - slip, guessing)).astype(float)
    y[rng.random(y.shape) < 0.03] = np.nan
    return pd.DataFrame(y).add_prefix("i"), q, alpha, probs, guessing, slip


@pytest.mark.slow
@pytest.mark.filterwarnings("error::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.parametrize("model", [DINA(), DINO()])
def test_recovery(model):
    data, q, alpha, probs, guessing, slip = simulate(1000, model, seed=3)
    result = estimate_q_matrix_gibbs(
        data, n_attributes=4, key=jax.random.key(0), item_model=model, n_warmup=1000, n_draws=1000
    )
    aligned, order = align_q_matrix(result.q_matrix.to_numpy(), q)
    np.testing.assert_array_equal(aligned, q)
    assert result.q_matrix_prob > 0.5
    np.testing.assert_allclose(result.q_probs.to_numpy()[:, order], q, atol=0.5)
    table = result.summary()
    for name, truth in (("guessing", guessing), ("slip", slip)):
        part = table.loc[name]
        z = (part["mean"].to_numpy() - truth) / part["sd"].to_numpy()
        assert np.sqrt((z**2).mean()) < 1.5
    # The class proportions and the persons in the order of the true attributes.
    patterns = np.array(list(itertools.product((0, 1), repeat=4)))
    drawn = result.draws["class_probs"].mean(axis=(0, 1))
    place = [int("".join(map(str, p[np.argsort(order)])), 2) for p in patterns]
    np.testing.assert_allclose(drawn[place], probs, atol=0.04)
    mastered = result.attribute_probs.to_numpy()[:, order]
    assert ((mastered > 0.5) == alpha).mean() > 0.85
    np.testing.assert_allclose(mastered.mean(axis=0), alpha.mean(axis=0), atol=0.05)


def test_posterior_mode_ignores_the_order_of_the_attributes():
    rng = np.random.default_rng(0)
    first = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]])
    second = first.copy()
    second[4] = [1, 1, 1]
    orders = [rng.permutation(3) for _ in range(50)]
    draws = np.stack([(first if i % 5 else second)[:, o] for i, o in enumerate(orders)])
    mode, share, found = posterior_mode(draws)
    assert canonical(mode) == canonical(first)
    assert tuple(map(tuple, mode.T)) == canonical(first)
    assert share == 0.8
    for i, (one, order) in enumerate(zip(draws, found, strict=True)):
        assert (one[:, order] != mode).sum() == (0 if i % 5 else 1)


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
def test_result_reproducibility_and_inference_data():
    data, q, *_ = simulate(80, DINA(), seed=1)
    data.index = [f"p{i}" for i in range(80)]
    data.loc["p3"] = np.nan  # a person without responses
    settings = {"n_attributes": 4, "n_chains": 2, "n_warmup": 5, "n_draws": 10}
    result = estimate_q_matrix_gibbs(
        data, key=jax.random.key(0), attribute_names=list("abcd"), **settings
    )
    again = estimate_q_matrix_gibbs(
        data.to_numpy(), key=jax.random.key(0), item_names=list(data), **settings
    )
    assert isinstance(result, QMatrixGibbsResult)
    for name, values in result.draws.items():
        np.testing.assert_array_equal(values, again.draws[name])
    assert "80 persons, 20 items, 4 attributes; 2 chains x 10 draws" in repr(result)
    assert list(result.q_matrix.columns) == list("abcd")
    assert list(again.q_matrix.index) == list(data)
    assert list(result.attribute_probs.index) == list(result.person_index) == list(data.index)
    np.testing.assert_allclose(result.draws["class_probs"].sum(axis=2), 1)
    drawn = result.draws["q_matrix"]
    assert all(is_in_set(one, "strict") for one in drawn.reshape(-1, 20, 4))
    np.testing.assert_allclose(result.q_probs, drawn.mean(axis=(0, 1)))
    # Without responses the attribute probabilities follow from the class proportions.
    patterns = np.array(list(itertools.product((0, 1), repeat=4)))
    np.testing.assert_allclose(
        result.attribute_probs.loc["p3"], result.draws["class_probs"].mean(axis=(0, 1)) @ patterns
    )
    table = result.summary()
    assert len(table) == 3 * 20 + 1 + 16
    assert table.loc[("class_probs", "0101"), "mean"] > 0
    started = estimate_q_matrix_gibbs(data, key=jax.random.key(0), initial_q=q, **settings)
    assert started.settings == {"n_chains": 2, "n_warmup": 5, "n_draws": 10, "thin": 1}
    pytest.importorskip("arviz")
    converted = result.to_inference_data()
    posterior = converted["posterior"]
    assert posterior["q_matrix"].dims == ("chain", "draw", "item", "attribute")
    assert posterior["class_probs"].dims == ("chain", "draw", "class")
    np.testing.assert_array_equal(posterior["q_matrix"], drawn)
    np.testing.assert_array_equal(converted["constant_data"]["q_matrix"], result.q_matrix)


def test_errors_and_warnings():
    y = np.random.default_rng(0).integers(2, size=(20, 7)).astype(float)
    settings = {"n_attributes": 2, "key": jax.random.key(0), "n_warmup": 0, "n_draws": 4}
    with pytest.warns(ExperimentalWarning), pytest.warns(ConvergenceWarning, match="QMatrixGibbs"):
        estimate_q_matrix_gibbs(y, **settings)
    for changed, message in (
        ({"n_draws": 0}, "n_draws"),
        ({"n_attributes": 0}, "n_attributes"),
        ({"n_attributes": 5}, "at least 9"),
        ({"item_model": GDINA()}, "item_model"),
        ({"constraint": "none"}, "constraint"),
        ({"slip_prior": DirichletPrior()}, "slip_prior"),
        ({"class_prior": BetaPrior()}, "class_prior"),
        ({"initial_q": np.ones((7, 3), dtype=int)}, "7 x 2"),
        ({"initial_q": np.ones((7, 2), dtype=int)}, "does not meet"),
        ({"initial_q": np.zeros((7, 2), dtype=int)}, "does not meet"),
    ):
        with pytest.raises(SpecificationError, match=message):
            estimate_q_matrix_gibbs(y, **{**settings, **changed})
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(PrecisionError):
            estimate_q_matrix_gibbs(y, **settings)
    finally:
        jax.config.update("jax_enable_x64", True)
