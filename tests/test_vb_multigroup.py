"""Variational Bayes for multiple-group models (``Model.with_groups`` with ``method=VB()``).

No other package fits this model, so nothing here is compared with a reference implementation.
The fits are checked against separate single-population fits, a direct NumPy implementation of the
updates and the bound, the exact log evidence of a tiny problem, and simulated parameters.
"""

from __future__ import annotations

import itertools

import jax
import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma, gammaln

import flexpydcm as fd
from flexpydcm import DINA, DINO, EM, GDINA, VB, BetaPrior, DirichletPrior, Model, Saturated, fit
from flexpydcm.bootstrap import bootstrap
from flexpydcm.errors import SpecificationError, UnsupportedResultError

TIGHT = {"tol": 1e-11, "max_iter": 20_000}
SKEWED = np.array([0.4, 0.1, 0.1, 0.05, 0.1, 0.05, 0.05, 0.15])


def two_groups(spec, sizes=(500, 300), *, seed=1, slips=(0.15, 0.15)):
    """Simulate groups a (uniform classes) and b (skewed classes), in mixed order."""
    parts = [
        fd.simulate(spec, sizes[0], guessing=0.2, slip=slips[0], seed=seed).responses,
        fd.simulate(
            spec, sizes[1], guessing=0.2, slip=slips[1], class_probs=SKEWED, seed=seed + 100
        ).responses,
    ]
    labels = np.repeat(["a", "b"], sizes)
    order = np.random.default_rng(seed).permutation(len(labels))
    data = pd.concat(parts, ignore_index=True).iloc[order].reset_index(drop=True)
    return data, labels[order]


def grouped(spec, *free):
    model = spec.with_groups(a=Saturated(), b=Saturated())
    return model.free_across_groups(items=free) if free else model


def with_missing(data):
    return data.mask(np.random.default_rng(0).random(data.shape) < 0.1)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("item_model", [DINA(), DINO(), GDINA()])
def test_free_items_equal_separate_fits(q_matrix, item_model, missing):
    spec = Model.uniform(item_model, q_matrix=q_matrix)
    data, labels = two_groups(spec)
    data = with_missing(data) if missing else data
    method = VB(item_prior=BetaPrior(2, 1.5), class_prior=DirichletPrior(0.7), **TIGHT)
    result = fit(grouped(spec, *spec.item_names), data, group=labels, method=method)
    separate = {g: fit(spec, data[labels == g], method=method) for g in ("a", "b")}
    assert result.elbo == pytest.approx(sum(s.elbo for s in separate.values()), abs=1e-7)
    for g, (name, single) in enumerate(separate.items()):
        assert np.allclose(result.dirichlet[g], single.dirichlet, rtol=1e-6)
        assert np.allclose(result.posterior[labels == name], single.posterior, atol=1e-7)
        for table in ("parameters", "item_probabilities", "classes"):
            ours = getattr(result, table)
            ours = ours[ours["group"] == name].drop(columns="group").reset_index(drop=True)
            pd.testing.assert_frame_equal(
                ours, getattr(single, table), check_exact=False, rtol=1e-6
            )


def _log_beta(*alpha):
    return sum(gammaln(a) for a in alpha) - gammaln(sum(alpha))


def numpy_update(result, data, group_index, *, item_prior, class_prior):
    """One coordinate ascent update from ``result`` and the bound there, with explicit loops.

    Returns the Beta parameters {(item row, reduced class): (a, b)}, the Dirichlet parameters
    (n_groups, L) and the bound, from the model's definition only.
    """
    design = result._design
    names = list(result.groups) or [None]
    dirichlet = np.atleast_2d(result.dirichlet)
    values = data.to_numpy(dtype=float)
    n_classes = dirichlet.shape[1]
    column = {name: k for k, name in enumerate(data.columns)}
    cells = [np.flatnonzero(design.H[j].sum(axis=0)) for j in range(len(design.item_rows))]

    log_joint = digamma(dirichlet) - digamma(dirichlet.sum(axis=1, keepdims=True))
    log_joint = log_joint[group_index]
    for j, (item, group) in enumerate(design.item_rows):
        for i in range(len(values)):
            x = values[i, column[item]]
            if np.isnan(x) or (group is not None and names[group_index[i]] != group):
                continue
            for c in range(n_classes):
                cell = design.H[j, c].argmax()
                a, b = result.beta_a[j, cell], result.beta_b[j, cell]
                log_joint[i, c] += digamma(a if x == 1 else b) - digamma(a + b)
    normaliser = np.logaddexp.reduce(log_joint, axis=1)
    r = np.exp(log_joint - normaliser[:, None])

    bound = normaliser.sum()
    for row in dirichlet:
        prior = np.full(n_classes, class_prior)
        expected = digamma(row) - digamma(row.sum())
        bound -= _log_beta(*prior) - _log_beta(*row) + ((row - prior) * expected).sum()
    a0, b0 = item_prior
    new_beta = {}
    for j, (item, group) in enumerate(design.item_rows):
        for cell in cells[j]:
            a, b = result.beta_a[j, cell], result.beta_b[j, cell]
            bound -= (
                _log_beta(a0, b0)
                - _log_beta(a, b)
                + (a - a0) * (digamma(a) - digamma(a + b))
                + (b - b0) * (digamma(b) - digamma(a + b))
            )
            in_cell = design.H[j, :, cell] == 1
            a_new, b_new = a0, b0
            for i in range(len(values)):
                x = values[i, column[item]]
                if np.isnan(x) or (group is not None and names[group_index[i]] != group):
                    continue
                a_new += r[i, in_cell].sum() * x
                b_new += r[i, in_cell].sum() * (1 - x)
            new_beta[j, cell] = a_new, b_new
    new_dirichlet = np.array(
        [class_prior + r[group_index == g].sum(axis=0) for g in range(len(names))]
    )
    return new_beta, new_dirichlet, bound


def _assert_state(result, beta, dirichlet, rtol):
    for (j, cell), (a, b) in beta.items():
        assert result.beta_a[j, cell] == pytest.approx(a, rel=rtol)
        assert result.beta_b[j, cell] == pytest.approx(b, rel=rtol)
    assert np.allclose(np.atleast_2d(result.dirichlet), dirichlet, rtol=rtol)


@pytest.mark.filterwarnings("ignore::flexpydcm.errors.ConvergenceWarning")
@pytest.mark.parametrize("n_groups", [1, 2])
def test_updates_and_bound_equal_a_numpy_implementation(q_matrix, n_groups):
    """The updates of a multiple-group model; with one group those of a single population."""
    base = Model.from_items(
        {f"item{j + 1}": (DINA(), GDINA(), DINO())[j % 3] for j in range(len(q_matrix))},
        q_matrix=q_matrix,
    )
    data, labels = two_groups(base, (60, 40), seed=3)
    data = with_missing(data)
    if n_groups == 2:
        spec, group, index = grouped(base, "item2", "item14"), labels, (labels == "b").astype(int)
    else:
        spec, group, index = base, None, np.zeros(len(data), dtype=int)
    priors = {"item_prior": BetaPrior(2, 3), "class_prior": DirichletPrior(0.5)}
    check = {"item_prior": (2, 3), "class_prior": 0.5}
    before, after = (
        fit(spec, data, group=group, method=VB(max_iter=n, tol=1e-14, **priors)) for n in (3, 4)
    )
    beta, dirichlet, bound = numpy_update(before, data, index, **check)
    assert before.elbo == pytest.approx(bound, rel=1e-10)
    _assert_state(after, beta, dirichlet, 1e-9)
    # The converged fit is a fixed point of the update.
    final = fit(spec, data, group=group, method=VB(**priors, **TIGHT))
    beta, dirichlet, bound = numpy_update(final, data, index, **check)
    assert final.elbo == pytest.approx(bound, rel=1e-10)
    _assert_state(final, beta, dirichlet, 1e-7)


def test_bound_is_below_the_exact_log_evidence():
    """Two groups, a shared and a free item: the evidence by enumerating the memberships."""
    data = pd.DataFrame(
        [[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 1]],
        columns=["x", "y", "z"],
    )
    labels = np.array(["a", "b", "a", "b", "b", "a", "b"])
    base = Model.uniform(DINA(), q_matrix=np.ones((3, 1), dtype=int), items=["x", "y", "z"])
    result = fit(grouped(base, "z"), data, group=labels, method=VB(**TIGHT))
    values = data.to_numpy()
    terms = []
    for assignment in itertools.product([0, 1], repeat=len(data)):
        z = np.array(assignment)
        term = 0.0
        for g in ("a", "b"):
            term += _log_beta(*(1 + np.sum((z == c) & (labels == g)) for c in (0, 1)))
        persons = np.ones(len(data), dtype=bool)
        for j, sets in enumerate(([persons], [persons], [labels == "a", labels == "b"])):
            for members, c in itertools.product(sets, (0, 1)):
                x = values[members & (z == c), j]
                term += _log_beta(1 + x.sum(), 1 + len(x) - x.sum())
        terms.append(term)
    log_evidence = np.logaddexp.reduce(terms)
    assert log_evidence - 3 < result.elbo <= log_evidence + 1e-10


def test_bound_never_decreases_and_history(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data, labels = two_groups(spec, seed=5)
    model = grouped(spec, "item7")
    result = fit(model, data, group=labels, method=VB(track=True))
    trace = result.history.trace
    assert (np.diff(trace["elbo"]) > -1e-8).all()
    assert trace["elbo"].iloc[-1] - trace["elbo"].iloc[0] > 1
    assert trace["elbo"].iloc[-1] == pytest.approx(result.elbo)
    for table, own in (("classes", result.classes), ("items", result.item_probabilities)):
        frame = getattr(result.history, table)
        last = frame[frame["iter"] == result.n_iter].drop(columns="iter").reset_index(drop=True)
        own = own.drop(columns="sd")
        both = [t.assign(group=t["group"].astype(object).fillna("shared")) for t in (last, own)]
        pd.testing.assert_frame_equal(*both)


@pytest.mark.parametrize("item_model", [DINA(), GDINA()])
def test_recovery_and_agreement_with_em(q_matrix, item_model):
    spec = Model.uniform(item_model, q_matrix=q_matrix)
    data, labels = two_groups(spec, (3000, 3000), seed=7)
    vb = fit(grouped(spec), data, group=labels, method=VB())
    em = fit(grouped(spec), data, group=labels, se=None)
    truth = fd.simulate(spec, 1, guessing=0.2, slip=0.15).item_class_probs
    assert vb.converged and vb.elbo < em.loglik
    assert np.abs(vb.item_class_probs - truth).max() < 0.08
    assert np.abs(vb.class_probs - [np.full(8, 1 / 8), SKEWED]).max() < 0.04
    assert np.abs(vb.item_class_probs - em.item_class_probs).max() < 0.02
    assert np.abs(vb.class_probs - em.class_probs).max() < 0.02


def test_a_free_item_recovers_the_group_difference(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data, labels = two_groups(spec, (3000, 3000), seed=8)
    # item1 is harder in group b: a correct response is lost with probability 0.4.
    lost = (labels == "b") & (np.random.default_rng(1).random(6000) < 0.4)
    data.loc[lost, "item1"] = 0
    result = fit(grouped(spec, "item1"), data, group=labels, method=VB())
    table = result.item_probabilities.query("item == 'item1'").set_index(["group", "pattern"])
    for (group, pattern), expected in {
        ("a", "0"): 0.2, ("a", "1"): 0.85, ("b", "0"): 0.12, ("b", "1"): 0.51,
    }.items():  # fmt: skip
        assert table.loc[(group, pattern), "probability"] == pytest.approx(expected, abs=0.05)


@pytest.fixture(scope="module")
def fitted():
    q = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1]])
    spec = Model.uniform(DINA(), q_matrix=q)
    data = fd.simulate(spec, 400, seed=2).responses
    labels = np.repeat(["a", "b"], [250, 150])
    shared = fit(grouped(spec), data, group=labels, method=VB())
    freed = fit(grouped(spec, "item2"), data, group=labels, method=VB())
    return data, labels, shared, freed


def test_tables_and_scores(fitted):
    data, labels, shared, freed = fitted
    em = fit(freed.spec, data, group=labels)
    assert freed.class_probs.shape == freed.dirichlet.shape == (2, 4)
    assert freed.dirichlet.sum(axis=1) == pytest.approx([250 + 4, 150 + 4])
    for table, extra in (("classes", ["sd"]), ("attributes", []), ("item_probabilities", ["sd"])):
        ours, theirs = getattr(freed, table), getattr(em, table)
        keys = [c for c in theirs.columns if c not in ("proportion", "prevalence", "probability")]
        assert list(ours.columns) == [*theirs.columns, *extra]
        pd.testing.assert_frame_equal(ours[keys], theirs[keys])
    keys = ["item", "group", "param"]
    assert list(freed.parameters.columns) == [*keys, "mean", "sd"]
    pd.testing.assert_frame_equal(freed.parameters[keys], em.parameters[keys])
    # The standard deviation of a Dirichlet component, group by group.
    for g, name in enumerate(("a", "b")):
        alpha = freed.dirichlet[g]
        p = alpha / alpha.sum()
        sd = freed.classes.loc[freed.classes["group"] == name, "sd"]
        assert np.allclose(sd, np.sqrt(p * (1 - p) / (alpha.sum() + 1)))
    eap = freed.score(data, group=labels)
    assert np.allclose(eap, freed.posterior @ freed._design.patterns)
    only_b = labels == "b"
    assert np.allclose(freed.score(data[only_b], group=labels[only_b]), eap[only_b])
    draws = freed.score(data, group=labels, method="PV", n_draws=400, key=jax.random.key(0))
    mean = draws.T.groupby(level="attribute").mean().T
    assert np.abs(mean.to_numpy() - eap.to_numpy()).max() < 0.15
    assert shared.category_probs.shape == (12, 4)
    assert "groups: a, b" in freed.summary() and "prevalence (b)" in freed.summary()


def test_other_functions_refuse_or_work(fitted):
    data, labels, shared, freed = fitted
    for call in (
        lambda: shared.classification_accuracy(data),
        lambda: shared.reliability(data),
        lambda: shared.person_fit(data),
        lambda: shared.discrimination(),
        lambda: freed.category_probs,
        lambda: bootstrap(shared, data, group=labels, n_replicates=2, key=jax.random.key(0)),
        lambda: fd.compare_fits(shared, freed),
        lambda: fd.lr_test(shared, freed),
        lambda: fd.dif_effect_sizes(freed),
        lambda: fit(shared.spec, data, group=labels, method=EM(init=shared)),
    ):
        with pytest.raises(SpecificationError):
            call()
    loaded = fd.VBFitResult.from_json(freed.to_json())
    assert loaded.spec.group_names == ("a", "b")
    pd.testing.assert_frame_equal(loaded.classes, freed.classes)
    # Methods of EM fits only, as for a VB fit of one population (tests/test_unsupported.py).
    for name in (
        "m2",
        "item_fit",
        "item_model_tests",
        "wald",
        "lagrange",
        "profile_ci",
        "bootstrap",
        "dif",
    ):
        with pytest.raises(UnsupportedResultError, match=rf"has no {name}: .*method=EM\(\)"):
            getattr(shared, name)
        assert not hasattr(shared, name)


def test_plots(fitted):
    pytest.importorskip("matplotlib").use("Agg")
    from flexpydcm import plotting

    data, labels, shared, freed = fitted
    for axes in (
        plotting.plot_classes(shared),
        plotting.plot_attributes(shared),
        plotting.plot_item_probabilities(freed, "item2"),
        plotting.plot_dif(freed, "item2"),
        plotting.plot_profile(shared, data, persons=[0], group=labels),
    ):
        assert axes.has_data()


def test_unsupported_models_and_arguments(fitted):
    data, labels, shared, _ = fitted
    method = VB()
    with pytest.raises(SpecificationError, match="group="):
        fit(shared.spec, data, method=method)
    with pytest.raises(SpecificationError, match="No persons in group a"):
        fit(shared.spec, data, group=np.full(400, "b"), method=method)
    with pytest.raises(SpecificationError, match=r"weights=.*VB"):
        fit(shared.spec, data, group=labels, weights=np.full(400, 2.0), method=method)
    base = Model.uniform(DINA(), q_matrix=np.asarray(shared.spec.q_matrix))
    structured = base.with_groups(a=fd.Independent(), b=fd.Independent())
    with pytest.raises(SpecificationError, match="Saturated"):
        fit(structured, data, group=labels, method=method)
    with pytest.raises(SpecificationError, match="fixed or equal"):
        fit(grouped(base.fix(item="item1", intercept=0.2)), data, group=labels, method=method)
    options = pd.DataFrame(
        [[0, 0], [1, 0], [0, 0], [0, 1]],
        index=pd.MultiIndex.from_tuples([("m1", 0), ("m1", 1), ("m2", 0), ("m2", 1)]),
        columns=["A", "B"],
    )
    mc = Model.mc_dina(q_matrix=options)
    mc_data = fd.simulate(mc, 400, seed=1).responses
    with pytest.raises(SpecificationError, match="MC-DINA"):
        fit(grouped(mc), mc_data, group=labels, method=method)


def test_hierarchy(q_matrix):
    """Forbidden classes stay at 0 in every group."""
    spec = Model.uniform(DINA(), q_matrix=q_matrix).with_hierarchy([("A1", "A2")])
    data, labels = two_groups(Model.uniform(DINA(), q_matrix=q_matrix), seed=9)
    result = fit(grouped(spec), data, group=labels, method=VB())
    permitted = np.asarray(result._design.class_mask)
    assert (result.class_probs[:, ~permitted] == 0).all()
    assert np.allclose(result.class_probs.sum(axis=1), 1)
    assert np.isfinite(result.elbo)
