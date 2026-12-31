"""``FitResult.bootstrap()``: replicates against separate fits, tables, options and errors.

The comparison with R GDINA's ``bootSE()`` is in ``test_bootstrap_gdina.py``.
"""

from __future__ import annotations

import dataclasses
import warnings

import jax
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    BetaPrior,
    BootstrapResult,
    DirichletPrior,
    Independent,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm._data import prepare_responses
from flexpydcm.bootstrap import _resampled_rows, _simulated_responses, bootstrap
from flexpydcm.errors import ConvergenceWarning, SpecificationError

Q = pd.DataFrame(
    [[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1]],
    index=[f"q{j}" for j in range(1, 9)],
    columns=["A", "B"],
)
KEY = jax.random.key(3)
TIGHT = EM(tol=1e-9, max_iter=20_000)


def _with_missing(data: pd.DataFrame) -> pd.DataFrame:
    data = data.astype(float).copy()
    data.iloc[::7, 1] = np.nan
    data.iloc[3::11, 4] = np.nan
    return data


@pytest.fixture(scope="module")
def dina():
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = _with_missing(simulate(spec, 400, seed=1).responses)
    return spec, data, fit(spec, data)


def _cases():
    binary = Model.uniform(DINA(), q_matrix=Q)
    steps = pd.DataFrame(
        [[1, 0], [0, 1], [0, 1], [1, 0], [1, 1], [1, 0], [0, 1]],
        index=pd.MultiIndex.from_tuples(
            [("s1", 1), ("s1", 2), ("s2", 1), ("s3", 1), ("s3", 2), ("s4", 1), ("s5", 1)]
        ),
        columns=["A", "B"],
    )
    levels = np.array([[1, 0], [2, 0], [0, 1], [0, 1], [1, 1], [2, 1], [1, 0], [2, 0]])
    return {
        "binary": binary,
        "groups": binary.with_groups(g1=Saturated(), g2=Saturated()).free_across_groups(
            items=["q2"]
        ),
        "sequential": Model.sequential(DINA(), q_matrix=steps),
        "polytomous attribute": Model.uniform(DINA(), q_matrix=levels, attribute_levels=(3, 2)),
        "monotone": Model.uniform(GDINA(monotone=True), q_matrix=Q),
        "fixed": Model.uniform(DINA(), q_matrix=Q).fix(item="q1", intercept=0.2),
        "equal": binary.equal_across_items(items=["q1", "q3"], params=["intercept"]),
        "independent": binary.with_latent(Independent()),
    }


@pytest.mark.parametrize("name", list(_cases()))
def test_replicate_is_the_fit_of_the_resampled_data(name):
    """Every table and its row order, for each kind of model, against separate calls of fit()."""
    spec = _cases()[name]
    single = _cases()["binary"] if name == "groups" else spec
    data = _with_missing(simulate(single, 500, guessing=0.15, slip=0.15, seed=2).responses)
    labels = np.where(np.arange(500) % 5 < 2, "g1", "g2") if name == "groups" else None
    result = fit(spec, data, group=labels, method=TIGHT, se=None)
    boot = result.bootstrap(data, n_replicates=2, key=KEY, group=labels)
    index = np.zeros(500, dtype=int) if labels is None else (labels == "g2").astype(int)
    rows = _resampled_rows(jax.random.split(KEY, 2), index)
    for b in range(2):
        refit = fit(spec, data.iloc[rows[b]], group=labels, method=TIGHT, se=None)
        for table, column in (
            ("parameters", "estimate"),
            ("classes", "proportion"),
            ("attributes", "prevalence"),
        ):
            expected = getattr(refit, table)
            values = expected[column if column in expected else "proportion"].to_numpy()
            assert np.allclose(boot.replicates[table].iloc[b], values, atol=2e-4), (name, table)
    assert np.allclose(boot.parameters["estimate"], result.parameters["estimate"])


def test_resampling_keeps_groups_and_persons():
    groups = np.array([0, 1, 1, 0, 1, 0, 0])
    rows = _resampled_rows(jax.random.split(KEY, 300), groups)
    assert (groups[rows] == groups).all()
    # Every person of a group is drawn equally often: 300 x size / size draws of each.
    assert np.allclose(np.bincount(rows.ravel()) / 300, 1, atol=0.2)
    assert len({tuple(r) for r in rows}) > 250


@pytest.mark.parametrize("method", ["nonparametric", "parametric"])
def test_same_key_same_replicates_for_any_batch_size(dina, method):
    _, data, result = dina

    def run(key, batch_size=3):
        return result.bootstrap(
            data, n_replicates=3, method=method, key=key, batch_size=batch_size
        ).replicates

    one = run(KEY)
    pd.testing.assert_frame_equal(one, run(KEY))
    assert np.allclose(one, run(KEY, batch_size=2), atol=1e-10)
    assert not np.allclose(one, run(jax.random.key(4)), atol=1e-3)


def test_tables(dina):
    _, data, result = dina
    boot = result.bootstrap(data, n_replicates=30, key=KEY, level=0.9)
    assert isinstance(boot, BootstrapResult)
    assert (boot.n_replicates, boot.n_converged, boot.level) == (30, 30, 0.9)
    statistics = ["boot_mean", "boot_se", "bias", "lower", "upper"]
    assert list(boot.parameters) == [*result.parameters.columns, *statistics]
    assert list(boot.classes) == ["pattern", "estimate", *statistics]
    assert list(boot.attributes) == ["attribute", "estimate", *statistics]
    assert np.allclose(boot.parameters["se"], result.parameters["se"])
    for table in ("parameters", "classes", "attributes"):
        values, frame = boot.replicates[table].to_numpy(), getattr(boot, table)
        assert np.allclose(frame["boot_se"], values.std(axis=0, ddof=1))
        assert np.allclose(frame["bias"], values.mean(axis=0) - frame["estimate"])
        assert np.allclose(frame["lower"], np.quantile(values, 0.05, axis=0))
        assert np.allclose(boot.interval(0.9).loc[table, "upper"], frame["upper"])
    wide = boot.interval(0.99)
    assert (wide["lower"] <= boot.interval(0.5)["lower"]).all()
    # The prevalences are sums of the class proportions of the same replicate.
    classes = boot.replicates["classes"]
    mastered = [c for c in classes if c[0] == "1"]
    assert np.allclose(classes[mastered].sum(axis=1), boot.replicates["attributes"]["A"])
    assert ("parameters", "q1.intercept") in boot.replicates
    assert "replicates: 30  converged: 30" in boot.summary() == repr(boot)


def test_parametric_draws_follow_the_model():
    """Class and response frequencies against the fitted probabilities, with two groups."""
    n = 60_000
    spec = _cases()["sequential"]
    data = simulate(spec, 300, guessing=0.2, slip=0.1, seed=4).responses
    result = fit(spec, data, se=None)
    probs = result.item_class_probs
    class_probs = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.1, 0.1, 0.7]])
    groups = np.repeat([0, 1], n // 2)
    drawn = _simulated_responses(KEY, result._design, probs, class_probs, groups)
    first, second = probs[0], probs[1]
    for g in (0, 1):
        s1 = drawn[groups == g, 0]
        expected = [
            class_probs[g] @ (1 - first),
            class_probs[g] @ (first * (1 - second)),
            class_probs[g] @ (first * second),
        ]
        assert np.allclose([(s1 == h).mean() for h in range(3)], expected, atol=0.012)
        # s1 and s4 share attribute A, so their joint frequency depends on the classes.
        joint = ((s1 >= 1) & (drawn[groups == g, 3] == 1)).mean()
        assert joint == pytest.approx(class_probs[g] @ (first * probs[5]), abs=0.012)


def test_parametric_keeps_missing_responses(dina, monkeypatch):
    spec, data, result = dina
    import flexpydcm.bootstrap as module

    seen = []
    run = module._jit_em_batch

    def spy(problem, X, W, *args, **kwargs):
        seen.append(np.asarray(W))
        return run(problem, X, W, *args, **kwargs)

    monkeypatch.setattr(module, "_jit_em_batch", spy)
    result.bootstrap(data, n_replicates=2, method="parametric", key=KEY)
    observed = prepare_responses(spec, data, item_names=None)[1]
    assert (seen[0] == observed).all()


def test_unconverged_replicates_are_left_out(dina):
    spec, data, _ = dina
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = fit(spec, data, method=EM(max_iter=3), se=None)
    with pytest.warns(ConvergenceWarning, match="4 of 4 bootstrap replicates") as caught:
        boot = result.bootstrap(data, n_replicates=4, key=KEY)
    assert caught[0].filename == __file__
    assert boot.n_converged == 0 and boot.replicates.isna().all(axis=None)
    assert boot.parameters["boot_se"].isna().all()


def test_replicate_without_responses_to_an_item_is_left_out():
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = simulate(spec, 200, seed=6).responses.astype(float)
    data.iloc[2:, 6] = np.nan
    data.iloc[:2, 6] = [0, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit(spec, data, se=None)
    rows = _resampled_rows(jax.random.split(KEY, 12), np.zeros(200, dtype=int))
    empty = ~(rows < 2).any(axis=1)
    assert empty.any() and not empty.all()
    with pytest.warns(ConvergenceWarning, match="without responses"):
        boot = result.bootstrap(data, n_replicates=12, key=KEY)
    assert not boot.converged[empty].any()


def test_starting_proportions_leave_zero():
    """A class estimated at 0 gets the proportion that fit() finds in the resampled data."""
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = simulate(
        spec, 300, guessing=0.25, slip=0.25, class_probs=[0.47, 0.03, 0.03, 0.47], seed=10
    ).responses
    result = fit(spec, data, se=None, method=TIGHT)
    assert result.classes["proportion"].iloc[2] < 1e-4
    boot = result.bootstrap(data, n_replicates=10, key=KEY)
    values = boot.replicates["classes"].to_numpy()
    largest = int(values[:, 2].argmax())
    assert values[largest, 2] > 0.05
    rows = _resampled_rows(jax.random.split(KEY, 10), np.zeros(300, dtype=int))[largest]
    refit = fit(spec, data.iloc[rows], se=None, method=TIGHT)
    assert np.allclose(values[largest], refit.classes["proportion"], atol=2e-4)


@pytest.mark.parametrize(
    "options",
    [
        {"item_prior": BetaPrior(4, 4), "class_prior": DirichletPrior(20)},
        {"fixed_mastery": {"B": 0.4}},
    ],
    ids=["priors", "fixed mastery"],
)
def test_replicates_keep_the_em_options(options):
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = _with_missing(simulate(spec, 200, seed=2).responses)
    method = dataclasses.replace(TIGHT, **options)
    result = fit(spec, data, method=method, se=None)
    boot = result.bootstrap(data, n_replicates=2, key=KEY)
    rows = _resampled_rows(jax.random.split(KEY, 2), np.zeros(200, dtype=int))
    sample = data.iloc[rows[0]]
    refit = fit(spec, sample, method=method, se=None)
    plain = fit(spec, sample, method=TIGHT, se=None)
    for table, column in (("parameters", "estimate"), ("classes", "proportion")):
        ours = boot.replicates[table].iloc[0]
        assert np.allclose(ours, getattr(refit, table)[column], atol=2e-4)
        assert not np.allclose(ours, getattr(plain, table)[column], atol=2e-3)
    if "fixed_mastery" in options:
        assert np.allclose(boot.replicates["attributes"]["B"], 0.4)


def test_replicates_keep_the_parameter_table():
    """Fixed values, equal parameters and priors given by ``fit(..., table=...)``."""
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = _with_missing(simulate(spec, 200, seed=2).responses)
    table = spec.parameter_table()
    table.loc["q1.intercept", ["value", "free"]] = [0.3, False]
    table.loc["q7.intercept", "free_id"] = table.loc["q3.intercept", "free_id"]
    for row in table.index[table["item"] == "q2"]:
        table.at[row, "prior"] = BetaPrior(10, 10)
    result = fit(spec, data, table=table, method=TIGHT, se=None)
    boot = result.bootstrap(data, n_replicates=2, key=KEY)
    rows = _resampled_rows(jax.random.split(KEY, 2), np.zeros(200, dtype=int))
    sample = data.iloc[rows[0]]
    ours = boot.replicates["parameters"].iloc[0]
    refit = fit(spec, sample, table=table, method=TIGHT, se=None)
    assert np.allclose(ours, refit.parameters["estimate"], atol=2e-4)
    assert ours["q1.intercept"] == pytest.approx(0.3)
    assert ours["q3.intercept"] == pytest.approx(ours["q7.intercept"])
    table["prior"] = None
    without = fit(spec, sample, table=table, method=TIGHT, se=None).parameters["estimate"]
    assert not np.allclose(ours, without, atol=2e-3)


def test_every_em_setting_is_handled():
    """bootstrap() calls the EM kernel itself: a new setting of ``EM`` must be passed on there."""
    passed_on = {"tol", "max_iter", "m_step_newton_steps", "probability_bound", "squarem"}
    passed_on |= {"item_prior", "class_prior", "fixed_mastery"}
    irrelevant = {"n_starts", "seed", "screen_iter", "n_refine", "track", "init"}
    assert {f.name for f in dataclasses.fields(EM)} == passed_on | irrelevant


def test_errors(dina):
    spec, data, result = dina

    def check(match, res=result, frame=data, **kwargs):
        with pytest.raises(SpecificationError, match=match):
            bootstrap(res, frame, **{"n_replicates": 2, "key": KEY, **kwargs})

    check("Unknown method", method="wild")
    check("n_replicates", n_replicates=1)
    check("batch_size", batch_size=0)
    check("level", level=1.0)
    check("PRNG key", key=0)
    check("399 persons", frame=data.iloc[1:])
    vb = fit(spec, data, method=VB())
    check("VBFitResult", res=vb)

    ones = Model.uniform(GDINA(), q_matrix=np.ones((8, 2), dtype=int))
    frame = simulate(ones, 200, seed=1).responses
    check("interchangeable", res=fit(ones, frame, se=None), frame=frame)
    # A hierarchy tells the two attributes apart.
    ordered = Model.uniform(DINA(), q_matrix=Q).with_hierarchy([("A", "B")])
    assert fit(ordered, data, se=None).bootstrap(data, n_replicates=2, key=KEY).n_replicates == 2


def test_unsupported_models():
    spec = Model.uniform(DINA(), q_matrix=Q)
    data = simulate(spec, 300, seed=9).responses
    quick = {"method": EM(max_iter=3), "se": None}
    options = pd.DataFrame(
        [[0, 0], [1, 0], [0, 0], [0, 1], [0, 0], [1, 0], [1, 1]],
        index=pd.MultiIndex.from_tuples(
            [("m1", 0), ("m1", 1), ("m2", 0), ("m2", 1), ("m3", 0), ("m3", 1), ("m3", 2)]
        ),
        columns=["A", "B"],
    )
    mc = Model.mc_dina(q_matrix=options)
    mc_data = simulate(mc, 300, seed=9).responses
    x = pd.DataFrame({"x": np.linspace(-1, 1, 300)})
    clusters = np.arange(300) // 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = [
            ("covariates", fit(spec.with_covariates(["x"]), data, covariates=x, **quick), data),
            ("mixture", fit(spec.with_mixture(2), data, **quick), data),
            ("MC-DINA", fit(mc, mc_data, **quick), mc_data),
            (
                "MultilevelFitResult",
                fit(spec.with_clusters(2), data, cluster=clusters, **quick),
                data,
            ),
        ]
    for match, result, frame in cases:
        with pytest.raises(SpecificationError, match=match):
            bootstrap(result, frame, n_replicates=2, key=KEY)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["nonparametric", "parametric"])
def test_large_sample_agrees_with_asymptotic_errors(method):
    """With 5,000 persons and a true model, the bootstrap SEs are the asymptotic ones."""
    spec = Model.uniform(GDINA(), q_matrix=Q)
    data = simulate(spec, 5000, guessing=0.2, slip=0.15, seed=12).responses
    result = fit(spec, data)
    boot = result.bootstrap(data, n_replicates=800, method=method, key=KEY)
    ratio = (boot.parameters["boot_se"] / boot.parameters["se"]).to_numpy()
    # Monte Carlo error of one ratio: 1 / sqrt(2 x 800) = 0.025.
    assert ratio.mean() == pytest.approx(1, abs=0.03)
    assert np.abs(ratio - 1).max() < 0.12
    inside = (boot.parameters["lower"] < boot.parameters["estimate"]) & (
        boot.parameters["estimate"] < boot.parameters["upper"]
    )
    assert inside.all()
