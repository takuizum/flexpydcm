"""Forms with common items: joint and fixed estimation, and the screening of the common items.

The reference file is written by ``benchmarks/compare_linking.py --write-reference`` (R CDM 8.3.14,
GDINA 2.13.2). ``screen_common_items()`` has no reference implementation: its statistics are
recomputed from the published columns, compared with the Wald test within one fit of both forms, and
its error rates are checked by simulation (``benchmarks/simulate_common_item_screening.py``).
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpydcm import (
    ACDM,
    DINA,
    EM,
    GDINA,
    VB,
    BetaPrior,
    FitResult,
    HigherOrder,
    Model,
    Saturated,
    dif_screen,
    fit,
    fix_common_items,
    screen_common_items,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_linking import CLASS_PROBS, COMMON, FORMS, Q_MATRIX, fit_fixed, fit_together

REFERENCE = json.loads((Path(__file__).parent / "reference" / "linking.json").read_text())
DATA = pd.DataFrame(REFERENCE["responses"], columns=Q_MATRIX.index, dtype=float)
LABELS = np.array(REFERENCE["groups"])
DRIFT = "c2"


@pytest.mark.parametrize("model", ["DINA", "GDINA"])
@pytest.mark.parametrize("case", ["together cdm", "together gdina", "fixed cdm"])
def test_matches_r(model, case):
    r = REFERENCE[f"{model} {case}"]
    result = (fit_fixed if case == "fixed cdm" else fit_together)(model, DATA, LABELS)
    assert result.converged
    assert result.loglik == pytest.approx(r["loglik"], abs=1e-6)
    assert result.n_params == r["n_params"]
    assert np.allclose(result.item_class_probs, r["item_class_probs"], atol=1e-6)
    assert np.allclose(np.atleast_2d(result.class_probs), r["class_probs"], atol=1e-6)


def form(name, model=None):
    return Model.uniform(model or GDINA(), q_matrix=Q_MATRIX.loc[FORMS[name]])


def responses(name, n_persons, *, model=None, drift=False, seed=0):
    guessing = np.full(10, 0.2)
    if drift:
        guessing[COMMON.index(DRIFT)] = 0.45
    return simulate(
        form(name, model), n_persons, guessing=guessing, class_probs=CLASS_PROBS[name], seed=seed
    ).responses


@pytest.fixture(scope="module")
def drifted():
    """The two forms, the second with drift in one common item, fitted separately."""
    a, b = responses("a", 2000, seed=1), responses("b", 2000, drift=True, seed=2)
    return a, b, fit(form("a"), a), fit(form("b"), b)


def test_statistics(drifted):
    """Only the item with drift is flagged; the statistics follow from the parameters."""
    _, _, target, source = drifted
    result = screen_common_items(source, target)
    assert result.flagged_items == [DRIFT]
    assert result.kept_items == [name for name in COMMON if name != DRIFT]
    assert result.fit is None
    names = [source.free_parameter_names().index(f"{DRIFT}.{p}") for p in ("intercept", "A2")]
    assert names == [
        target.free_parameter_names().index(f"{DRIFT}.{p}") for p in ("intercept", "A2")
    ]
    d = result.parameters.query("item == @DRIFT")["difference"].to_numpy()
    V = source.vcov[np.ix_(names, names)] + target.vcov[np.ix_(names, names)]
    row = result.table.set_index("item").loc[DRIFT]
    assert row["x2"] == pytest.approx(d @ np.linalg.solve(V, d), rel=1e-8)
    assert row["p"] == pytest.approx(stats.chi2.sf(row["x2"], 2), rel=1e-8)
    assert np.allclose(result.parameters.query("item == @DRIFT")["se"], np.sqrt(np.diag(V)))
    # Both fits have the same classes: the curves can be compared directly.
    j = COMMON.index(DRIFT)
    curve = source.item_class_probs[j] - target.item_class_probs[j]
    assert row["rmsd"] == pytest.approx(np.sqrt(target.class_probs @ curve**2), abs=1e-10)
    assert row["maximum_difference"] == pytest.approx(curve[np.abs(curve).argmax()], abs=1e-10)
    by_size = screen_common_items(source, target, statistic="rmsd")
    assert by_size.flagged_items == [DRIFT]


def test_agrees_with_the_test_within_one_fit(drifted):
    """The Wald test of both forms fitted together, with every common item free."""
    a, b, target, source = drifted
    screened = screen_common_items(source, target).table
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX).with_groups(a=Saturated(), b=Saturated())
    together = dif_screen(
        spec,
        pd.concat([a, b], ignore_index=True),
        group=np.repeat(["a", "b"], 2000),
        items=COMMON,
        scheme="add_sequential",
    )
    assert together.flagged_items == [DRIFT]
    strong = screened["item"] == DRIFT
    ratio = screened.loc[strong, "x2"].item() / together.table.loc[strong, "x2"].item()
    assert ratio == pytest.approx(1, abs=0.15)  # one fit uses the shared classes
    assert np.allclose(np.sqrt(screened["x2"]), np.sqrt(together.table["x2"]), atol=0.5)


def test_refit_without_the_flagged_items(drifted):
    """The kept items get the target's values and the others are estimated."""
    _, b, target, source = drifted
    result = screen_common_items(source, target, data=b)
    by_hand = fit(fix_common_items(form("b"), target, items=result.kept_items), b)
    assert result.fit.loglik == pytest.approx(by_hand.loglik, abs=1e-6)
    fixed = result.fit.parameters["item"].isin(result.kept_items)
    assert result.fit.parameters.loc[fixed, "se"].isna().all()
    assert result.fit.parameters.loc[~fixed, "se"].notna().all()
    truth = CLASS_PROBS["b"]
    all_fixed = fit(fix_common_items(form("b"), target), b, se=None)
    assert np.abs(result.fit.class_probs - truth).max() < 0.05
    assert result.fit.loglik > all_fixed.loglik + 20
    # Item priors stay on the items that are estimated.
    prior = fit(form("b"), b, method=EM(item_prior=BetaPrior(2, 2)))
    refit = screen_common_items(prior, target, data=b).fit
    assert set(refit._method.item_prior) == {DRIFT, *FORMS["b"][5:]}


def test_estimates_do_not_depend_on_the_population():
    """Without drift the common items agree within their standard errors in a large sample."""
    fits = [fit(form(name), responses(name, 20_000, seed=s)) for s, name in enumerate(FORMS)]
    result = screen_common_items(fits[1], fits[0])
    assert result.flagged_items == []
    assert (result.table["rmsd"] < 0.02).all()
    parameters = result.parameters
    assert (parameters["difference"].abs() < 3.5 * parameters["se"]).all()
    assert np.abs(fits[0].class_probs - fits[1].class_probs).max() > 0.2


@pytest.mark.slow
def test_error_rate():
    """Unadjusted 5% tests of items without drift reject about 5%."""
    p = []
    for seed in range(60):
        fits = [
            fit(form(name, DINA()), responses(name, 1000, model=DINA(), seed=100 + 2 * seed + g))
            for g, name in enumerate(FORMS)
        ]
        p.append(screen_common_items(fits[1], fits[0], p_adjust="none").table["p"])
    rate = (np.array(p) < 0.05).mean()  # 300 tests: standard error 0.013
    assert 0.02 < rate < 0.09


def test_bank_from_a_file_and_estimates_at_the_bound():
    """A saved table gives the same model, also with probabilities at the bound of the EM."""
    guessing = np.full(10, 0.2)
    guessing[0] = 1e-6
    data = simulate(form("a"), 200, guessing=guessing, seed=3).responses
    bank = fit(form("a"), data, se=None)
    assert bank.item_class_probs[0].min() == pytest.approx(1e-4, abs=1e-8)
    saved = pd.read_csv(io.StringIO(bank.parameter_table().to_csv()))
    new = responses("b", 300, seed=4)
    results = [fit(fix_common_items(form("b"), x), new, se=None) for x in (bank, saved)]
    assert results[0].loglik == pytest.approx(results[1].loglik, abs=1e-8)
    assert np.allclose(results[0].item_class_probs[:5], bank.item_class_probs[:5], atol=1e-8)
    same = fit(fix_common_items(form("a"), bank), data, se=None)  # every item fixed
    assert same.loglik == pytest.approx(bank.loglik, abs=1e-3)
    # The Wald test is not valid at the bound; the RMSD is.
    source = fit(form("b"), new)
    with pytest.warns(FlexpydcmWarning):
        target = fit(form("a"), data, se="opg")
        table = screen_common_items(source, target).table
    assert np.isnan(table.loc[0, "x2"]) and not table.loc[0, "flagged"]
    assert np.isfinite(table["rmsd"]).all()


def test_sampling_weights(drifted):
    """The weighted estimates and covariances are compared, and the refit keeps the weights."""
    _, b, target, _ = drifted
    weights = np.random.default_rng(6).uniform(0.3, 3.0, len(b))
    source = fit(form("b"), b, weights=weights, se="sandwich")
    result = screen_common_items(source, target, data=b)
    assert result.flagged_items == [DRIFT]
    assert np.allclose(
        result.parameters.query("item == 'c1'")["source"],
        source.parameters.query("item == 'c1'")["estimate"],
    )
    by_hand = fit(
        fix_common_items(form("b"), target, items=result.kept_items),
        b,
        weights=weights,
        se="sandwich",
    )
    assert result.fit.is_weighted
    assert result.fit.loglik == pytest.approx(by_hand.loglik, abs=1e-6)
    assert np.allclose(result.fit.vcov, by_hand.vcov, rtol=1e-3, atol=1e-8)
    # The scale of the weights does not matter.
    scaled = fit(form("b"), b, weights=5 * weights, se="sandwich")
    again = screen_common_items(scaled, target)
    assert np.allclose(again.table["x2"], result.table["x2"], rtol=1e-2)


def test_bank_from_json(drifted):
    """A bank loaded with ``FitResult.from_json`` gives the same screening."""
    _, _, target, source = drifted
    loaded = FitResult.from_json(target.to_json())
    pd.testing.assert_frame_equal(
        screen_common_items(source, loaded).table, screen_common_items(source, target).table
    )
    assert fix_common_items(form("b"), loaded).fixed == fix_common_items(form("b"), target).fixed


def test_other_names_and_groups(drifted):
    a, _, target, source = drifted
    renamed = {name: f"bank_{name}" for name in COMMON}
    bank = fit(
        Model.uniform(GDINA(), q_matrix=Q_MATRIX.loc[FORMS["a"]].rename(index=renamed)),
        a.rename(columns=renamed),
    )
    expected, mapped = (
        screen_common_items(source, x, items=items)
        for x, items in ((target, COMMON), (bank, renamed))
    )
    assert np.allclose(mapped.table["x2"], expected.table["x2"])
    assert mapped.table["target_item"].tolist() == list(renamed.values())
    by_name = fix_common_items(form("b"), target).fixed
    by_mapping = fix_common_items(form("b"), bank, items=renamed).fixed
    assert [row[:2] for row in by_mapping] == [row[:2] for row in by_name]
    assert np.allclose([row[2] for row in by_mapping], [row[2] for row in by_name])
    # A target with two groups, every item free: the group's own items and proportions.
    group = np.repeat(["x", "y"], 1000)
    spec = form("a").with_groups(x=Saturated(), y=Saturated())
    grouped = fit(spec.free_across_groups(items=FORMS["a"]), a, group=group)
    alone = fit(form("a"), a[1000:])
    by_group = screen_common_items(source, grouped, target_group="y").table
    assert np.allclose(by_group["x2"], screen_common_items(source, alone).table["x2"], rtol=1e-2)
    assert np.allclose(
        by_group["rmsd"], screen_common_items(source, alone).table["rmsd"], atol=1e-3
    )
    with pytest.raises(SpecificationError, match="target_group"):
        screen_common_items(source, grouped)
    with pytest.raises(SpecificationError, match="several values"):
        fix_common_items(form("b"), grouped)


def test_sequential_items():
    """The expected score of an item with two steps, in score points."""
    index = pd.MultiIndex.from_tuples(
        [("c1", 1), ("c1", 2), ("c2", 1), ("c2", 2), ("c3", 1), ("c4", 1), ("c5", 1)]
    )
    q = pd.DataFrame(
        [[1, 0], [0, 1], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]], index=index, columns=["A1", "A2"]
    )
    spec = Model.sequential(GDINA(), q_matrix=q)
    fits = [fit(spec, simulate(spec, 1500, seed=s).responses) for s in (1, 2)]
    result = screen_common_items(*fits)
    assert result.table["df"].tolist() == [4, 6, 2, 2, 4]
    assert result.parameters["step"].max() == 2
    first, second = ((P[0] * (1 + P[1])) for P in (x.item_class_probs for x in fits))
    rmsd = np.sqrt(fits[1].class_probs @ (first - second) ** 2)
    assert result.table.loc[0, "rmsd"] == pytest.approx(rmsd, abs=1e-10)
    with pytest.raises(SpecificationError, match="several steps"):
        fix_common_items(spec, fits[0])


def test_errors(drifted):
    a, b, target, source = drifted
    with pytest.raises(SpecificationError, match="another item model"):
        fix_common_items(form("b", ACDM()), target)
    swapped = Q_MATRIX.loc[FORMS["b"]].copy()
    swapped.loc["c1"] = [0, 1]
    moved = Model.uniform(GDINA(), q_matrix=swapped)
    with pytest.raises(SpecificationError, match="another item model or other parameters"):
        fix_common_items(moved, target)
    with pytest.raises(SpecificationError, match="another item model or other parameters"):
        screen_common_items(fit(moved, b), target)
    for call in (
        lambda **options: screen_common_items(source, target, **options),
        lambda **options: fix_common_items(form("b"), target, **options),
    ):
        with pytest.raises(SpecificationError, match="Unknown common items: b1"):
            call(items=["c1", "b1"])
        with pytest.raises(SpecificationError, match="given as a list"):
            call(items="c1")
        with pytest.raises(SpecificationError, match="matched with the same item"):
            call(items={"c1": "c1", "c3": "c1"})
        with pytest.raises(SpecificationError, match="no common items"):
            call(items=[])
    without = fit(form("a"), a, se=None)
    with pytest.raises(SpecificationError, match="needs standard errors: fit target"):
        screen_common_items(source, without)
    assert screen_common_items(source, without, statistic="rmsd").table["x2"].isna().all()
    for options in ({"statistic": "robust_z"}, {"alpha": 5}, {"threshold": 0}):
        with pytest.raises(SpecificationError, match=next(iter(options))):
            screen_common_items(source, target, **options)
    with pytest.raises(SpecificationError, match="EM fit"):
        screen_common_items(source, fit(form("a"), a, method=VB()))
    with pytest.raises(SpecificationError, match="lacks the columns value"):
        fix_common_items(form("b"), target.parameters)
    structured = fit(form("a").with_latent(HigherOrder(slopes="equal")), a)
    with pytest.warns(FlexpydcmWarning, match="saturated"):
        screen_common_items(source, structured)
