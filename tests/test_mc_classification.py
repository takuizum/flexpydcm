"""Diagnostics of multiple-choice models: which work, and that their values are right.

``classification_accuracy()`` and ``reliability()`` are checked against a posterior and
statistics written here from their definitions, against R CDM 8.3-14 (MC-DINA; the reference
file is written by ``benchmarks/compare_mc_classification.py --write-reference``) and against
the known classes of simulated persons. ``wald()`` is checked against the information matrix of a
likelihood written in the option probabilities, ``lr_test()`` and ``compare_fits()`` against CDM.
"""

import itertools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import digamma, logsumexp

from flexpydcm import EM, VB, Model, Saturated, fit
from flexpydcm.errors import SpecificationError
from tests.test_mc_rdina import (
    MIXED,
    Q_SMALL,
    Q_UNCODED,
    branch_logit_design,
    labels_of,
    simulate_utilities,
    true_values,
)
from tests.test_vb_mcdina import Q_OPTIONS, item_groups, option_dirichlets, simulate_options

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_mc_classification import classification_differences, comparison_differences

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "mc_classification.json").read_text()
)["results"]
PATTERNS = np.array(list(itertools.product([0, 1], repeat=3)))


# -- R CDM -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(REFERENCE))
def test_classification_accuracy_matches_cdm(name):
    accuracy, consistency = classification_differences(name, REFERENCE[name])
    assert accuracy < 1e-8
    assert consistency < 5e-6  # CDM adds 1e-7 to the numerator and denominator


@pytest.mark.parametrize("name", list(REFERENCE))
def test_model_comparison_matches_cdm(name):
    differences = comparison_differences(name, REFERENCE[name])
    assert differences["df"] == differences["n_params"] == 0
    for column in ("loglik", "aic", "bic", "x2"):
        assert differences[column] < 1e-4, column
    assert differences["p"] < 1e-8


# -- independent calculation -----------------------------------------------------------------


def mc_dina_log_probs(result):
    """(Expected) log-probability of every option in every class, per item (H, L)."""
    if hasattr(result, "elbo"):
        return [
            (digamma(alpha) - digamma(alpha.sum(axis=1, keepdims=True)))[group].T
            for alpha, (group, _) in zip(
                option_dirichlets(result), item_groups(result.spec), strict=True
            )
        ]
    probs = result.category_probs
    return [np.log(probs.loc[item].to_numpy()) for item in result.spec.response_items]


def mc_rdina_log_probs(result, q_matrix):
    """Variational bound of the log-probability of every option in every class (H, L)."""
    labels = labels_of(result.spec)
    designs = branch_logit_design(result.spec, q_matrix, labels)
    tables = []
    for j, item in enumerate(result.spec.response_items):
        x, offsets = designs[item]
        n = len(labels[item])
        mu = offsets[:, None] + x @ result.mean[j, :n]
        c = np.sqrt(mu**2 + np.einsum("tlp,pq,tlq->tl", x, result.cov[j, :n, :n], x))
        stop, go = (sign * mu / 2 - np.logaddexp(c / 2, -c / 2) for sign in (1, -1))
        zeros = np.zeros((1, mu.shape[1]))
        tables.append(np.vstack([zeros, go.cumsum(axis=0)]) + np.vstack([stop, zeros]))
    return tables


def posterior(spec, data, log_probs, log_class_probs):
    """Posterior class probabilities, item by item."""
    log_joint = np.tile(log_class_probs, (len(data), 1))
    for j, item in enumerate(spec.response_items):
        for i, value in enumerate(data[item]):
            if not np.isnan(value):
                log_joint[i] += log_probs[j][list(spec.options[j]).index(int(value))]
    return np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))


def agreement(r, status, class_probs):
    """Accuracy, consistency, sensitivity and specificity of a 0/1 status, by definition."""
    out = []
    for k in range(3):
        master = PATTERNS[:, k] == 1
        as_master = [r[status[:, k] == 1, c].sum() / r[:, c].sum() for c in range(8)]
        correct = [r[i, master == status[i, k]].sum() for i in range(len(r))]
        both = sum(p * (m**2 + (1 - m) ** 2) for p, m in zip(class_probs, as_master, strict=True))
        sensitivity = r[status[:, k] == 1][:, master].sum() / r[:, master].sum()
        specificity = r[status[:, k] == 0][:, ~master].sum() / r[:, ~master].sum()
        out.append([np.mean(correct), both, sensitivity, specificity])
    return np.array(out)


def fitted_case(name, missing):
    if name.startswith("mc_dina"):
        spec = Model.mc_dina(q_matrix=Q_OPTIONS)
        data = simulate_options(spec, 600, seed=3)[0]
    else:
        spec = (
            Model.mc_rdina(q_matrix=Q_SMALL, distractor_discrimination=MIXED)
            if name == "mc_rdina"
            else Model.mc_rdina(q_matrix=Q_SMALL, order="presentation")
        )
        labels = labels_of(spec)
        values = true_values(labels, np.random.default_rng(1))
        data = simulate_utilities(spec, Q_SMALL, labels, values, 600, seed=5)[0]
    if missing:
        data = data.mask(np.random.default_rng(0).random(data.shape) < 0.1)
    if name == "mc_dina_em":
        return data, fit(spec, data, se=None)
    return data, fit(spec, data, method=VB(tol=1e-5))


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", ["mc_dina_em", "mc_dina_vb", "mc_rdina", "mc_rdina_presentation"])
def test_matches_a_direct_calculation(name, missing):
    data, result = fitted_case(name, missing)
    log_probs = (
        mc_dina_log_probs(result)
        if name.startswith("mc_dina")
        else mc_rdina_log_probs(result, Q_SMALL)
    )
    log_class_probs = (
        np.log(result.class_probs)
        if name == "mc_dina_em"
        else digamma(result.dirichlet) - digamma(result.dirichlet.sum())
    )
    r = posterior(result.spec, data, log_probs, log_class_probs)
    likelihood = posterior(result.spec, data, log_probs, np.zeros(8))
    columns = ["accuracy", "consistency", "sensitivity", "specificity"]
    for method, ranking in (("MAP", r), ("MLE", likelihood)):
        classified = ranking.argmax(axis=1)
        table = result.classification_accuracy(data, method=method)
        confusion = np.array(
            [[r[classified == d, c].sum() / r[:, c].sum() for d in range(8)] for c in range(8)]
        )
        np.testing.assert_allclose(table.confusion, confusion, atol=1e-10)
        expected = [
            r[np.arange(len(r)), classified].mean(),
            result.class_probs @ (confusion**2).sum(axis=1),
        ]
        np.testing.assert_allclose(table.patterns.iloc[0], expected, atol=1e-10)
        expected = agreement(r, PATTERNS[classified], result.class_probs)
        np.testing.assert_allclose(table.attributes[columns[:2]], expected[:, :2], atol=1e-10)
        reliability = result.reliability(data, method=method)
        np.testing.assert_allclose(reliability[columns], expected, atol=1e-10)
    reliability = result.reliability(data)
    status = (r @ PATTERNS >= 0.5).astype(int)
    np.testing.assert_allclose(
        reliability[columns], agreement(r, status, result.class_probs), atol=1e-10
    )


# -- known classes ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mc_dina_em", "mc_dina_vb", "mc_rdina"])
def test_estimates_the_agreement_with_the_true_classes(name):
    """In a large sample; in small ones the estimates are too high (see docs/accuracy.md)."""
    if name == "mc_rdina":
        spec = Model.mc_rdina(q_matrix=Q_UNCODED)
        labels = labels_of(spec)
        values = true_values(labels, np.random.default_rng(1))
        data, classes = simulate_utilities(spec, Q_UNCODED, labels, values, 20000, seed=6)
    else:
        spec = Model.mc_dina(q_matrix=Q_OPTIONS)
        data, classes, _ = simulate_options(spec, 20000, seed=6)
    result = fit(spec, data, se=None) if name == "mc_dina_em" else fit(spec, data, method=VB())
    truth = PATTERNS[classes]
    table = result.classification_accuracy(data)
    correct = result.score(data, method="MAP").to_numpy() == truth
    assert abs(table.patterns["accuracy"][0] - correct.all(axis=1).mean()) < 0.015
    assert np.abs(table.attributes["accuracy"] - correct.mean(axis=0)).max() < 0.01
    reliability = result.reliability(data)
    status = result.score(data).to_numpy() >= 0.5
    for k in range(3):
        master = truth[:, k] == 1
        assert abs(reliability["sensitivity"][k] - status[master, k].mean()) < 0.02
        assert abs(reliability["specificity"][k] - 1 + status[~master, k].mean()) < 0.02


# -- Wald tests ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def em_fit():
    spec = Model.mc_dina(q_matrix=Q_OPTIONS)
    data = simulate_options(spec, 3000, seed=11)[0]
    return data, fit(spec, data, method=EM(tol=1e-12, max_iter=20000))


def test_wald_uses_the_information_of_the_option_probabilities(em_fit):
    data, result = em_fit
    spec, groups = result.spec, item_groups(result.spec)
    positions = [np.searchsorted(spec.options[j], data.iloc[:, j]) for j in range(spec.n_items)]
    shapes = [(len(sets), len(spec.options[j])) for j, (_, sets) in enumerate(groups)]
    estimates = result.parameters["estimate"].to_numpy()

    def option_probs(x):
        """Tables (groups, options) from all probabilities but the last of every group."""
        tables, start = [], 0
        for n_groups, n_options in shapes:
            size = n_groups * (n_options - 1)
            free = x[start : start + size].reshape(n_groups, n_options - 1)
            tables.append(jnp.hstack([free, 1 - free.sum(axis=1, keepdims=True)]))
            start += size
        return tables, jnp.append(x[start:], 1 - x[start:].sum())

    def loglik(x):
        tables, class_probs = option_probs(x)
        log_joint = jnp.log(class_probs)
        for table, (group, _), position in zip(tables, groups, positions, strict=True):
            log_joint = log_joint + jnp.log(table[group][:, position]).T
        return jax.scipy.special.logsumexp(log_joint, axis=1).sum()

    free, start = [], 0
    for n_groups, n_options in shapes:
        size = n_groups * n_options
        free.append(estimates[start : start + size].reshape(n_groups, n_options)[:, :-1].ravel())
        start += size
    x = jnp.asarray(np.concatenate([*free, result.class_probs[:-1]]))
    assert np.isclose(loglik(x), result.loglik, atol=1e-6)
    cov = np.linalg.inv(-np.asarray(jax.hessian(loglik)(x)))

    # Step 1 of item1 is "not option 1": compare it between the first two groups.
    names = result.free_parameter_names()
    assert names[:2] == ["item1.step1.1", "item1.step1.2"]
    second = shapes[0][1] - 1
    contrast = np.zeros(len(x))
    contrast[[0, second]] = [1, -1]
    expected = (contrast @ x) ** 2 / (contrast @ cov @ contrast)
    test = result.wald({names[0]: 1, names[1]: -1})
    assert test["df"][0] == 1
    assert np.isclose(test["x2"][0], expected, rtol=1e-6)

    # The probability of option 2 of item1 is s1 * (1 - s2): the same in both groups.
    contrast = np.zeros(len(x))
    contrast[[1, second + 1]] = [1, -1]
    expected = (contrast @ x) ** 2 / (contrast @ cov @ contrast)
    test = result.wald(
        lambda p: (
            p["item1.step1.1"] * (1 - p["item1.step2.1"])
            - p["item1.step1.2"] * (1 - p["item1.step2.2"])
        )
    )
    assert np.isclose(test["x2"][0], expected, rtol=1e-6)


# -- what is not available -------------------------------------------------------------------

DATA_METHODS = ("m2", "item_fit", "item_pair_fit", "person_fit", "item_model_tests")


@pytest.mark.parametrize("name", [*DATA_METHODS, "validate_q_matrix", "bootstrap", "profile_ci"])
def test_binary_diagnostics_are_refused(em_fit, name):
    data, result = em_fit
    extra = {"key": jax.random.key(0)} if name == "bootstrap" else {}
    with pytest.raises(SpecificationError, match="not available for MC-DINA"):
        getattr(result, name)(data, **extra)


def test_other_diagnostics_are_refused(em_fit):
    data, result = em_fit
    with pytest.raises(SpecificationError, match="not available for MC-DINA"):
        result.discrimination()
    with pytest.raises(SpecificationError, match="not available for MC-DINA"):
        result.lagrange(data, release="equal")
    with pytest.raises(SpecificationError, match="not available for MC-DINA"):
        result.dif(data, group=np.arange(len(data)) % 2)


def test_vb_and_multiple_groups_are_refused(em_fit):
    data = em_fit[0].iloc[:500]
    spec = Model.mc_dina(q_matrix=Q_OPTIONS)
    group = np.where(np.arange(len(data)) % 2, "a", "b")
    groups = fit(spec.with_groups(a=Saturated(), b=Saturated()), data, group=group, se=None)
    for method in ("classification_accuracy", "reliability"):
        with pytest.raises(SpecificationError, match="multiple-group"):
            getattr(groups, method)(data)
    utility_data, utility = fitted_case("mc_rdina", False)
    for result, responses in (
        (fit(spec, data, method=VB(tol=1e-4)), data),
        (utility, utility_data),
    ):
        for call in (
            lambda r=result: r.discrimination(),
            lambda r=result, d=responses: r.person_fit(d),
        ):
            with pytest.raises(SpecificationError, match="not available for MC-"):
                call()
        for name in ("m2", "item_fit", "wald", "dif", "validate_q_matrix"):
            assert not hasattr(result, name)
