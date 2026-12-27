"""Sampling weights: ``fit(..., weights=...)`` and the design-based sandwich.

Integer weights must give the fit of the data with repeated rows. Weighted fits are compared with
R CDM 8.3.14 ``gdina(weights =)`` and ``se="sandwich"`` with R survey 4.5; the reference file is
written by ``benchmarks/compare_weights.py --write-reference``.
"""

import inspect
import json
import sys
import warnings
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    GDINA,
    LLM,
    VB,
    BayesNet,
    BetaPrior,
    DirichletPrior,
    FitResult,
    HigherOrder,
    Independent,
    LogLinear,
    Model,
    Saturated,
    Tetrachoric,
    compare_fits,
    dif_effect_sizes,
    dif_screen,
    fit,
    lr_test,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_weights import CASES, ITEM_MODELS, differences, our_fit, sandwich_item_block

REFERENCE = json.loads((Path(__file__).parent / "reference" / "weights.json").read_text())
Q = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1]])
N = 400
TIGHT = EM(tol=1e-10, max_iter=20000)


def reference_sample():
    return (
        np.array(REFERENCE["responses"], dtype=float),
        np.array(REFERENCE["labels"]),
        np.array(REFERENCE["weights"]),
    )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("model", list(ITEM_MODELS))
def test_matches_cdm(model, case):
    found = differences(our_fit(model, case, *reference_sample()), REFERENCE[f"{model} {case}"])
    assert found["loglik"] < 1e-8
    assert found["item_class_probs"] < 1e-7
    assert found["class_probs"] < 1e-6


def test_sandwich_matches_survey():
    ours = sandwich_item_block(our_fit("DINA", "single", *reference_sample(), se="sandwich"))
    theirs = np.array(REFERENCE["sandwich"])
    # numDeriv's derivatives limit the agreement.
    assert np.allclose(ours, theirs, rtol=0, atol=5e-5 * np.abs(theirs).max())


@pytest.fixture(scope="module")
def data():
    spec = Model.uniform(GDINA(), q_matrix=Q)
    responses = simulate(spec, N, guessing=0.2, slip=0.15, seed=5).responses
    return responses.mask(np.random.default_rng(6).random(responses.shape) < 0.05)


COUNTS = np.random.default_rng(7).integers(0, 4, N)
GROUP = np.repeat(["a", "b"], [N // 2, N - N // 2])


def weighted_fit(spec, data, *, weights=COUNTS, **options):
    """Fit without the warning about frequency weights."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*with weights=", category=FlexpydcmWarning)
        return fit(spec, data, weights=weights, **options)


def assert_same_as_repeated(spec, data, *, group=None, method=TIGHT, se="hessian"):
    repeated = data.loc[data.index.repeat(COUNTS)].reset_index(drop=True)
    weighted = weighted_fit(spec, data, group=group, method=method, se=se)
    full = fit(
        spec,
        repeated,
        group=None if group is None else np.repeat(group, COUNTS),
        method=method,
        se=se,
    )
    assert weighted.converged and full.converged
    assert weighted.loglik == pytest.approx(full.loglik, abs=1e-7)
    assert weighted.aic == pytest.approx(full.aic, abs=1e-6)
    assert weighted.bic == pytest.approx(full.bic, abs=1e-6)
    assert weighted.n_persons == (COUNTS > 0).sum()
    assert np.allclose(weighted.item_class_probs, full.item_class_probs, atol=1e-7)
    assert np.allclose(weighted.class_probs, full.class_probs, atol=1e-7)
    assert np.allclose(np.repeat(weighted.posterior, COUNTS, axis=0), full.posterior, atol=1e-6)
    if se is not None:
        assert np.allclose(weighted.vcov, full.vcov, rtol=1e-4, atol=1e-7)
    return weighted, full


@pytest.mark.parametrize("se", ["hessian", "opg"])
def test_integer_weights_equal_repeated_rows(data, se):
    assert_same_as_repeated(Model.uniform(GDINA(), q_matrix=Q), data, se=se)


SPECS = {
    "acdm independent": Model.uniform(ACDM(), q_matrix=Q).with_latent(Independent()),
    "llm loglinear": Model.uniform(LLM(), q_matrix=Q).with_latent(LogLinear(max_order=1)),
    "higher order": Model.uniform(DINA(), q_matrix=Q).with_latent(HigherOrder(slopes="equal")),
    "mixture": Model.uniform(DINA(), q_matrix=Q).with_mixture(2),
    "bayes net": Model.uniform(DINA(), q_matrix=Q).with_latent(BayesNet(edges=[("A1", "A2")])),
    "tetrachoric": Model.uniform(DINA(), q_matrix=Q).with_latent(Tetrachoric()),
    "monotone": Model.uniform(GDINA(monotone=True), q_matrix=Q),
    "fixed": Model.uniform(DINA(), q_matrix=Q).fix(item="item1", intercept=0.2),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(SPECS))
def test_integer_weights_other_models(data, name):
    # The mixture has class proportions at 0, where the covariance is not defined.
    assert_same_as_repeated(SPECS[name], data, se=None if name == "mixture" else "hessian")


@pytest.mark.slow
def test_integer_weights_sequential_and_multiple_choice():
    steps = pd.MultiIndex.from_tuples(
        [("i1", 1), ("i1", 2), ("i2", 1), ("i3", 1), ("i4", 1), ("i4", 2), ("i5", 1), ("i6", 1)]
    )
    q = pd.DataFrame(Q, index=steps, columns=["A1", "A2"])
    sequential = Model.sequential(GDINA(), q_matrix=q)
    assert_same_as_repeated(sequential, simulate(sequential, N, seed=9).responses)
    options = pd.MultiIndex.from_tuples(
        [(f"i{j}", option) for j in range(1, 7) for option in (1, 2)]
    )
    rows = np.array([[1, 1], [1, 0]] * 2 + [[1, 1], [0, 1]] * 2 + [[1, 0], [0, 0], [0, 1], [0, 0]])
    q = pd.DataFrame(rows, index=options, columns=["A1", "A2"])
    choice = Model.mc_dina(q_matrix=q)
    assert_same_as_repeated(choice, simulate(choice, N, seed=10).responses)


@pytest.mark.slow
def test_integer_weights_multiple_groups(data):
    spec = (
        Model.uniform(DINA(), q_matrix=Q)
        .with_groups(a=Saturated(), b=Saturated())
        .free_across_groups(items=["item5"])
    )
    weighted, full = assert_same_as_repeated(spec, data, group=GROUP)
    items = ["item1", "item6"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        ours = weighted.dif(data, group=GROUP, items=items)
        repeated = data.loc[data.index.repeat(COUNTS)].reset_index(drop=True)
        theirs = full.dif(repeated, group=np.repeat(GROUP, COUNTS), items=items)
    assert np.allclose(ours["x2"], theirs["x2"], rtol=1e-4)


@pytest.mark.slow
def test_dif_screen_integer_weights(data):
    spec = Model.uniform(DINA(), q_matrix=Q).with_groups(a=Saturated(), b=Saturated())
    options = {"items": ["item1", "item6"], "method": TIGHT}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*with weights=", category=FlexpydcmWarning)
        ours = dif_screen(spec, data, group=GROUP, weights=COUNTS, **options)
    repeated = data.loc[data.index.repeat(COUNTS)].reset_index(drop=True)
    theirs = dif_screen(spec, repeated, group=np.repeat(GROUP, COUNTS), **options)
    assert ours.fit.is_weighted
    assert np.allclose(ours.table["x2"], theirs.table["x2"], rtol=1e-4)


def test_dif_screen_with_weights(data, sampling):
    spec = Model.uniform(DINA(), q_matrix=Q).with_groups(a=Saturated(), b=Saturated())
    screen = dif_screen(spec, data, group=GROUP, items=["item1"], weights=sampling, se=None)
    fitted = fit(spec, data, group=GROUP, weights=sampling, se="sandwich")
    expected = fitted.dif(data, group=GROUP, items=["item1"])
    assert screen.table["x2"].item() == pytest.approx(expected["x2"].item())
    with pytest.raises(SpecificationError, match="sampling weights"):
        dif_screen(spec, data, group=GROUP, weights=sampling, test="lr")


METHODS = {
    "priors": EM(
        tol=1e-10,
        max_iter=20000,
        item_prior=BetaPrior(3, 2),
        class_prior=DirichletPrior(4.0),
    ),
    "fixed_mastery": EM(tol=1e-10, max_iter=20000, fixed_mastery={"A1": 0.3}),
    "squarem": EM(tol=1e-10, max_iter=20000, squarem=True),
    "starts": EM(tol=1e-10, max_iter=20000, n_starts=3, n_refine=1, seed=0),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=pytest.mark.slow) if name == "squarem" else name for name in METHODS],
)
def test_integer_weights_em_options(data, name):
    se = None if name == "fixed_mastery" else "hessian"
    spec = Model.uniform(DINA(), q_matrix=Q)
    weighted, full = assert_same_as_repeated(spec, data, method=METHODS[name], se=se)
    if name == "starts":
        assert np.allclose(weighted.starts["screen_loglik"], full.starts["screen_loglik"])


@pytest.fixture(scope="module")
def sampling():
    return np.random.default_rng(8).uniform(0.3, 3.0, N)


@pytest.fixture(scope="module")
def weighted(data, sampling):
    return fit(
        Model.uniform(GDINA(), q_matrix=Q), data, weights=sampling, method=TIGHT, se="sandwich"
    )


def test_sandwich_does_not_depend_on_the_scale(data, sampling, weighted):
    scaled = fit(weighted.spec, data, weights=10 * sampling, method=TIGHT, se="sandwich")
    assert np.allclose(scaled.item_class_probs, weighted.item_class_probs, atol=1e-7)
    assert np.allclose(scaled.vcov, weighted.vcov, rtol=1e-4, atol=1e-8)
    assert scaled.loglik == pytest.approx(10 * weighted.loglik)
    assert weighted.bic == pytest.approx(
        -2 * weighted.loglik + weighted.n_params * np.log(sampling.sum())
    )


def test_unit_weights_equal_no_weights(data):
    spec = Model.uniform(DINA(), q_matrix=Q)
    plain = fit(spec, data, se="sandwich")
    unit = fit(spec, data, weights=np.ones(N), se="sandwich")
    assert unit.loglik == pytest.approx(plain.loglik, abs=1e-9)
    assert unit.bic == pytest.approx(plain.bic, abs=1e-9)
    assert np.allclose(unit.vcov, plain.vcov, rtol=1e-6, atol=1e-10)


def test_weight_zero_rows_are_ignored(data, sampling):
    spec = Model.uniform(DINA(), q_matrix=Q)
    weights = np.where(np.arange(N) % 3 == 0, 0.0, sampling)
    zero = fit(spec, data, weights=pd.Series(weights), se="sandwich")
    kept = weights > 0
    dropped = fit(spec, data[kept], weights=weights[kept], se="sandwich")
    assert zero.n_persons == dropped.n_persons == kept.sum()
    assert zero.loglik == dropped.loglik
    assert np.array_equal(zero.vcov, dropped.vcov)
    assert zero.posterior.shape == (N, 4)
    assert np.allclose(zero.posterior[kept], dropped.posterior, atol=1e-12)
    assert np.allclose(zero.posterior @ zero._design.patterns, zero.score(data), atol=1e-12)


def test_summary_and_flag(weighted, data):
    assert weighted.is_weighted
    assert "sum of weights" in weighted.summary()
    plain = fit(weighted.spec, data, se=None)
    assert not plain.is_weighted
    assert "weights" not in plain.summary()


@pytest.mark.parametrize("se", ["hessian", "opg"])
def test_model_based_errors_warn(data, sampling, se):
    with pytest.warns(FlexpydcmWarning, match="se='sandwich'"):
        fit(Model.uniform(DINA(), q_matrix=Q), data, weights=sampling, se=se)


@pytest.mark.parametrize("se", ["sandwich", None])
def test_valid_errors_do_not_warn(data, sampling, se):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexpydcmWarning)
        fit(Model.uniform(DINA(), q_matrix=Q), data, weights=sampling, se=se)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (np.ones(3), "shape"),
        (np.ones((N, 1)), "shape"),
        (np.full(N, -1.0), "non-negative"),
        (np.full(N, np.nan), "finite"),
        (np.zeros(N), "all be 0"),
        (["x"] * N, "numeric"),
        ("w", "numeric"),
    ],
)
def test_invalid_weights(data, weights, message):
    with pytest.raises(SpecificationError, match=message):
        fit(Model.uniform(DINA(), q_matrix=Q), data, weights=weights)


def test_a_group_needs_weight(data):
    spec = Model.uniform(DINA(), q_matrix=Q).with_groups(a=Saturated(), b=Saturated())
    with pytest.raises(SpecificationError, match="group b"):
        fit(spec, data, group=GROUP, weights=np.where(GROUP == "a", 1.0, 0.0))


@pytest.mark.parametrize(
    ("change", "method", "message"),
    [
        (lambda spec: spec, VB(), "VB"),
        (lambda spec: spec.with_covariates(["x"]), None, "covariates"),
        (lambda spec: spec.with_clusters(2), None, "multilevel"),
        (lambda spec: spec.longitudinal(times=[1, 2]), None, "longitudinal"),
    ],
)
def test_unsupported_estimators(data, change, method, message):
    spec = change(Model.uniform(DINA(), q_matrix=Q))
    with pytest.raises(SpecificationError, match=rf"weights=.*{message}"):
        fit(spec, data, weights=np.ones(N), method=method)


# Every public method of FitResult, by what it does for a weighted fit. A new method must be
# added to one of the two: nothing may silently ignore the weights.
REFUSED = {
    "bootstrap": lambda r, d: r.bootstrap(d, key=jax.random.key(0)),
    "classification_accuracy": lambda r, d: r.classification_accuracy(d),
    "reliability": lambda r, d: r.reliability(d),
    "m2": lambda r, d: r.m2(d),
    "item_fit": lambda r, d: r.item_fit(d),
    "item_pair_fit": lambda r, d: r.item_pair_fit(d),
    "lagrange": lambda r, d: r.lagrange(d, release="fixed"),
    "profile_ci": lambda r, d: r.profile_ci(d),
    "validate_q_matrix": lambda r, d: r.validate_q_matrix(d),
}
AVAILABLE = {
    # functions of the weighted estimates and their covariance
    "discrimination",
    "free_parameter_names",
    "parameter_table",
    "prior_class_probs",
    "summary",
    "to_json",  # keeps the weights
    "wald",
    "item_model_tests",  # test="wald"; test="lr" is refused
    # one row per person, given the weighted estimates
    "component_membership",
    "person_fit",
    "score",
    # fits again with the same weights (test="wald"; test="lr" is refused)
    "dif",
}


def test_every_method_is_classified():
    methods = {
        name
        for name, _ in inspect.getmembers(FitResult, inspect.isfunction)
        if not name.startswith("_")
    }
    assert methods == set(REFUSED) | AVAILABLE


@pytest.mark.parametrize("name", list(REFUSED))
def test_refused_statistics(weighted, data, name):
    with pytest.raises(SpecificationError, match="sampling weights"):
        REFUSED[name](weighted, data)


def test_likelihood_ratio_tests_are_refused(weighted, data, sampling):
    with pytest.raises(SpecificationError, match="sampling weights"):
        weighted.item_model_tests(data, test="lr")
    dina = fit(Model.uniform(DINA(), q_matrix=Q), data, weights=sampling, se=None)
    with pytest.raises(SpecificationError, match="sampling weights"):
        lr_test(dina, weighted)
    groups = weighted.spec.with_groups(a=Saturated(), b=Saturated())
    grouped = fit(groups, data, group=GROUP, weights=sampling, se=None)
    assert np.isfinite(dif_effect_sizes(grouped)["signed_difference"]).all()
    with pytest.raises(SpecificationError, match="sampling weights"):
        grouped.dif(data, group=GROUP, test="lr")


def test_available_statistics(weighted, data):
    assert np.isfinite(weighted.item_model_tests(models=[DINA()])["x2"]).all()
    assert weighted.wald({"item1.A1": 1.0}, rhs=0.5)["df"].item() == 1
    assert len(weighted.person_fit(data)) == N
    # Plausible values are drawn from the posterior of the weighted estimates.
    draws = weighted.score(data, method="PV", n_draws=500, key=jax.random.key(0))
    means = draws.T.groupby(level="attribute").mean().T
    assert np.allclose(means, weighted.score(data), atol=0.12)


def test_compare_fits(weighted, data, sampling):
    dina = fit(Model.uniform(DINA(), q_matrix=Q), data, weights=sampling, se=None)
    table = compare_fits(dina, weighted)
    assert table[["x2", "df", "p"]].isna().all(axis=None)
    assert table["bic"].tolist() == [dina.bic, weighted.bic]
    log_n = np.log(sampling.sum())
    assert table["caic"].iloc[0] == pytest.approx(dina.deviance + (log_n + 1) * dina.n_params)
    for other in (None, 2 * sampling):
        plain = fit(dina.spec, data, weights=other, se=None)
        with pytest.raises(SpecificationError, match="same sampling weights"):
            compare_fits(plain, weighted)
