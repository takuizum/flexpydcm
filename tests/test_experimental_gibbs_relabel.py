"""Label moves of the Gibbs sampler (``fit_gibbs(relabel=True)``).

The draws are checked against exact posteriors (enumeration, without the kernel). In the problem
with several modes the exact masses of the modes are known and the chains must visit each in
proportion; ``benchmarks/enumerate_gibbs_modes.py`` enumerates every table of that problem.
"""

import itertools

import jax
import numpy as np
import pytest
from scipy.special import betaln, gammaln, logsumexp

from flexpydcm import DINA, EM, GDINA, Model, fit
from flexpydcm._design import compile_design
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import GibbsPriors, fit_gibbs
from flexpydcm.experimental.gibbs import _group_prior, _relabelling
from tests.test_experimental_gibbs_mc import SMALL, SMALL_X, exact_posterior, options_frame
from tests.test_vb_mcdina import Q_OPTIONS, item_groups, simulate_options

pytestmark = [
    pytest.mark.filterwarnings("ignore::flexpydcm.experimental.ExperimentalWarning"),
    pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning"),
]


def test_mc_dina_draws_match_the_exact_posterior():
    result = fit_gibbs(
        SMALL, SMALL_X, key=jax.random.key(5), n_chains=8, n_warmup=500, n_draws=3000, relabel=True
    )
    options, class_probs, posterior = exact_posterior(SMALL, SMALL_X, 1.0, 1.0)
    table = result.summary()
    for parameter, exact in (("option_probs", options), ("class_probs", class_probs)):
        drawn = table.loc[parameter]
        assert (abs(drawn["mean"] - exact) < 5 * drawn["mcse_mean"]).all()
    np.testing.assert_allclose(result.posterior, posterior, atol=0.02)


@pytest.mark.parametrize("hierarchy", [pytest.param(False, marks=pytest.mark.slow), True])
def test_gdina_draws_match_the_exact_posterior(hierarchy):
    """Three attributes: the group of attribute symmetries and the exchanges of two classes."""
    q_matrix = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 1]])
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    if hierarchy:
        spec = spec.with_hierarchy([("A1", "A2")])
    x = np.array([[1, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 0], [0, np.nan, 0, 0], [1, 1, 1, 1]])
    result = fit_gibbs(
        spec, x, key=jax.random.key(2), n_chains=8, n_warmup=500, n_draws=3000, relabel=True
    )
    classes = [
        c
        for c in itertools.product((0, 1), repeat=3)
        if not (hierarchy and c[1] > c[0])  # A2 needs A1
    ]
    z = np.array(list(itertools.product(range(len(classes)), repeat=len(x))))
    log_weight = sum(gammaln(1 + (z == c).sum(axis=1)) for c in range(len(classes)))
    exact = []
    for j, q in enumerate(q_matrix):
        group = np.array([int("".join(str(a) for a, r in zip(c, q, strict=True) if r), 2)
                          for c in classes])  # fmt: skip
        for g in np.unique(group):
            inside = group[z] == g
            right = (inside & (x[:, j] == 1)).sum(axis=1)
            wrong = (inside & (x[:, j] == 0)).sum(axis=1)
            log_weight = log_weight + betaln(1 + right, 1 + wrong)
            exact.append((1 + right) / (2 + right + wrong))
    weights = np.exp(log_weight - logsumexp(log_weight))
    drawn = result.summary().loc["success_probs"]
    assert len(drawn) == len(exact)
    assert (abs(drawn["mean"] - np.array(exact) @ weights) < 5 * drawn["mcse_mean"]).all()


def test_chains_visit_the_modes_in_proportion_to_their_mass():
    """Ten persons with each of three response patterns: the modes put every pattern in a class."""
    vectors = {
        "i1": [[0, 0], [1, 0]],
        "i2": [[0, 0], [0, 0], [0, 1]],
        "i3": [[0, 0], [1, 0], [1, 1]],
        "i4": [[0, 0], [0, 1], [1, 1]],
        "i5": [[0, 0], [1, 0], [0, 1], [1, 1]],
    }
    spec = Model.mc_dina(q_matrix=options_frame(vectors))
    patterns = np.array([[0, 0, 1, 0, 0], [1, 1, 1, 1, 3], [1, 2, 0, 0, 1]])
    settings = {"n_chains": 16, "n_warmup": 200, "n_draws": 300, "store_classes": True}
    share, moved = {}, {}
    placements = list(itertools.permutations(range(4), 3))
    log_mass = []
    for placement in placements:
        value = 0.0
        for j, (group, _) in enumerate(item_groups(spec)):
            counts = np.zeros((group.max() + 1, len(spec.options[j])))
            np.add.at(counts, (group[list(placement)], patterns[:, j]), 10)
            value += (gammaln(1 + counts).sum(axis=1)).sum()
            value -= gammaln(counts.shape[1] + counts.sum(axis=1)).sum()
        log_mass.append(value)
    exact = np.exp(np.array(log_mass) - logsumexp(log_mass))
    assert np.sort(exact)[-3] > 0.04
    for relabel in (False, True):
        result = fit_gibbs(
            spec,
            np.repeat(patterns + 1, 10, axis=0),
            key=jax.random.key(0),
            relabel=relabel,
            **settings,
        )
        members = result.classes.reshape(16, 300, 3, 10, 1) == np.arange(4)
        main = members.sum(axis=3).argmax(axis=-1)  # class of most persons of every pattern
        share[relabel] = np.array([(main == p).all(axis=-1).mean() for p in placements])
        moved[relabel] = (main != main[:, :1]).any(axis=(1, 2))
    assert moved[False].mean() < 0.5  # most chains keep the labels they start with
    assert abs(share[False] - exact).max() > 0.1
    assert moved[True].all()
    np.testing.assert_allclose(share[True], exact, atol=0.03)


@pytest.mark.slow
def test_identified_labels_do_not_change():
    """In a large sample that determines the labels the estimates stay those of EM."""
    spec = Model.mc_dina(q_matrix=Q_OPTIONS)
    data = simulate_options(spec, 3000, seed=11)[0]
    result = fit_gibbs(
        spec, data, key=jax.random.key(1), n_chains=2, n_warmup=300, n_draws=1000, relabel=True
    )
    drawn = result.summary().loc["option_probs"]
    ml = fit(spec, data, method=EM(tol=1e-10)).parameters
    assert (drawn["rhat"] < 1.05).all()
    assert (abs(drawn["mean"].to_numpy() - ml["estimate"]) < 0.4 * drawn["sd"].to_numpy()).all()
    assert result.settings["relabel"] == 1


@pytest.mark.parametrize("hierarchy", [None, [("A1", "A2")], [("A1", "A2"), ("A2", "A3")]])
def test_permutations_form_a_group_and_keep_the_permitted_classes(hierarchy):
    spec = Model.uniform(GDINA(), q_matrix=np.eye(3, dtype=int))
    if hierarchy:
        spec = spec.with_hierarchy(hierarchy)
    design = compile_design(spec)
    prior = _group_prior(spec, design, GibbsPriors())
    group, swaps = map(np.asarray, _relabelling(spec, design, prior))
    mask = np.asarray(design.class_mask, dtype=bool)
    rows = {tuple(row) for row in group}
    assert len(rows) == len(group) == {8: 48, 6: 4, 4: 24}[mask.sum()]
    assert {tuple(a[b]) for a in group for b in group} == rows
    assert (mask[group] == mask).all()
    assert mask[swaps].all()


def test_longitudinal_models_are_rejected():
    spec = Model.uniform(GDINA(), q_matrix=np.eye(2, dtype=int)).longitudinal(times=2)
    with pytest.raises(SpecificationError, match="longitudinal models"):
        fit_gibbs(spec, np.zeros((4, 4)), key=jax.random.key(0), relabel=True)


def test_unsupported_models_are_rejected():
    x = np.zeros((4, 5))
    q_matrix = np.eye(5, dtype=int)
    for spec, match in (
        (Model.uniform(DINA(), q_matrix=q_matrix), "monotonicity"),
        (Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), "monotonicity"),
        (Model.uniform(GDINA(link="logit"), q_matrix=q_matrix), "identity link"),
        (Model.uniform(GDINA(), q_matrix=q_matrix), "at most 4 attributes"),
    ):
        with pytest.raises(SpecificationError, match=match):
            fit_gibbs(spec, x, key=jax.random.key(0), relabel=True)
