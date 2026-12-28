"""Common ability of several groups (``Model.with_common_ability``).

No package estimates this model with a diagnostic measurement model. Its structural part is a
multiple-group item response model for the attributes, which is checked against R mirt 1.48
(``tests/reference/common_ability.json``, written by
``benchmarks/compare_common_ability.py --write-reference``). The whole model is checked by an
independent computation of the likelihood and its derivatives, by its reduction to the model with
covariates, by the change of the reference group, and against simulated data.
"""

import json
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    VB,
    FitResult,
    HigherOrder,
    Model,
    Saturated,
    _core,
    fit,
    link_abilities,
    lr_test,
)
from flexpydcm._design import compile_design
from flexpydcm._problem import build_problem
from flexpydcm.errors import IdentificationWarning, SpecificationError, UnsupportedResultError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_common_ability import ATTRIBUTES, CASES, model, simulate_groups

REFERENCE = json.loads((Path(__file__).parent / "reference" / "common_ability.json").read_text())
STEPS, SLOPES = ATTRIBUTES["binary"][1:]
TIGHT = EM(tol=1e-10, max_iter=20000, squarem=True)
Q4 = np.repeat(np.eye(4, dtype=int), 4, axis=0)


@pytest.fixture(scope="module")
def data():
    return simulate_groups(model((2, 2, 2, 2), "free"), STEPS, SLOPES, 1000, seed=8)


@pytest.fixture(scope="module")
def common(data):
    x, group = data
    return fit(model((2, 2, 2, 2), "free"), x, group=group, method=TIGHT)


def separate(latent: HigherOrder) -> Model:
    return Model.uniform(DINA(), q_matrix=Q4).with_groups(g1=latent, g2=latent, g3=latent)


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["name"])
def test_structural_part_matches_mirt(case):
    """The M-step on fixed class counts, iterated from the default start, finds mirt's maximum."""
    theirs = REFERENCE["results"][case["name"]]
    design = compile_design(model(tuple(case["levels"]), case["slopes"]))
    x = np.zeros((3, design.M.shape[0]))
    problem = build_problem(design, x, np.ones_like(x), np.arange(3))
    counts = np.array(list(case["counts"].values()))
    sizes = counts.sum(axis=1)
    params = jnp.tile(jnp.asarray(design.latent_start), (3, 1))
    step = jax.jit(
        lambda values: _core._m_step_shared_latent(
            design.latent_kind,
            values,
            jnp.asarray(counts / sizes[:, None]),
            jnp.asarray(sizes),
            problem,
            2,
        )
    )
    for _ in range(30):
        params = step(params)
    log_probs = _core.group_latent_log_probs(design.latent_kind, params, problem)
    values = np.asarray(params)
    n_steps = design.latent_design.shape[1]
    assert (values[:, :-2] == values[0, :-2]).all()
    assert float((counts * np.asarray(log_probs)).sum()) == pytest.approx(
        theirs["loglik"], abs=1e-6
    )
    np.testing.assert_allclose(values[0, :n_steps], theirs["intercepts"], atol=5e-5)
    if case["slopes"] != "fixed":
        np.testing.assert_allclose(
            np.broadcast_to(values[0, n_steps:-2], len(theirs["slopes"])),
            theirs["slopes"],
            atol=5e-5,
        )
    np.testing.assert_allclose(values[:, -2], theirs["means"], atol=5e-5)
    np.testing.assert_allclose(np.exp(values[:, -1]), theirs["sds"], atol=5e-5)


def direct_loglik(result: FitResult, x: np.ndarray, group: np.ndarray, latent: np.ndarray) -> float:
    """Log-likelihood by integrating over the ability person by person (binary attributes).

    ``latent`` holds the intercepts, slopes, and the mean and log SD of g2 and g3.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(61)
    weights = weights / weights.sum()
    probs = result.item_class_probs
    given_class = np.exp(x @ np.log(probs) + (1 - x) @ np.log1p(-probs))
    patterns = result._design.patterns
    total = 0.0
    for g, name in enumerate(result.groups):
        mean, sd = (0.0, 1.0) if g == 0 else (latent[6 + 2 * g], np.exp(latent[7 + 2 * g]))
        p = 1 / (1 + np.exp(-((mean + sd * nodes)[:, None] * latent[4:8] + latent[:4])))
        classes = np.prod(np.where(patterns[None] == 1, p[:, None], 1 - p[:, None]), axis=2)
        total += np.log(given_class[group == name] @ (weights @ classes)).sum()
    return float(total)


def test_likelihood_and_information_match_a_direct_computation(common, data):
    x, group = data
    n_items = common._parameterization.n_item_params
    theta = common.free_parameters["estimate"].to_numpy()[n_items:]

    def loglik(values: np.ndarray) -> float:
        return direct_loglik(common, x, group, values)

    assert loglik(theta) == pytest.approx(common.loglik, abs=1e-4)
    h = 1e-3
    steps = h * np.eye(len(theta))
    gradient = [(loglik(theta + e) - loglik(theta - e)) / (2 * h) for e in steps]
    np.testing.assert_allclose(gradient, 0, atol=2e-2)
    hessian = np.array(
        [
            [
                (
                    loglik(theta + a + b)
                    - loglik(theta + a - b)
                    - loglik(theta - a + b)
                    + loglik(theta - a - b)
                )
                / (4 * h * h)
                for b in steps
            ]
            for a in steps
        ]
    )
    information = np.linalg.inv(common.vcov)[n_items:, n_items:]
    np.testing.assert_allclose(-hessian, information, rtol=1e-3, atol=0.05)


def test_results(common, data):
    ability = common.ability
    assert list(ability["group"]) == ["g1", "g2", "g3"]
    assert ability.loc[0, ["mean", "sd"]].tolist() == [0, 1]
    assert ability.loc[0, ["mean_se", "sd_se"]].isna().all()
    assert (ability.loc[1:, ["mean_se", "sd_se"]] > 0).all(axis=None)
    names = common.free_parameter_names()
    assert common.n_params == len(names) == 32 + 8 + 4
    assert names[-5:] == [
        "latent.slope[A4]",
        "g2.latent.mean",
        "g2.latent.log(sd)",
        "g3.latent.mean",
        "g3.latent.log(sd)",
    ]
    se = np.sqrt(np.diag(common.vcov))
    np.testing.assert_allclose(ability["mean_se"][1:], se[[-4, -2]])
    np.testing.assert_allclose(ability["sd_se"][1:], ability["sd"][1:] * se[[-3, -1]])
    assert "group" not in common.latent
    np.testing.assert_allclose(common.latent["se"], se[32:40])
    wald = common.wald({"g2.latent.mean": 1.0})
    z = ability["mean"][1] / ability["mean_se"][1]
    assert float(wald.iloc[0]["x2"]) == pytest.approx(z**2)


def test_reference_group_only_changes_the_scale(common, data):
    x, group = data
    other = fit(common.spec.with_common_ability(reference="g3"), x, group=group, method=TIGHT)
    assert other.loglik == pytest.approx(common.loglik, abs=1e-6)
    ours, theirs = common.ability, other.ability
    mean, sd = ours["mean"][2], ours["sd"][2]
    np.testing.assert_allclose(theirs["mean"], (ours["mean"] - mean) / sd, atol=1e-4)
    np.testing.assert_allclose(theirs["sd"], ours["sd"] / sd, atol=1e-4)
    slopes = common.latent["estimate"].to_numpy()[4:]
    intercepts = common.latent["estimate"].to_numpy()[:4]
    np.testing.assert_allclose(
        other.latent["estimate"], [*(intercepts + slopes * mean), *(slopes * sd)], atol=1e-4
    )


@pytest.mark.slow
def test_fixed_slopes_are_the_latent_regression_on_the_groups(data):
    """With slopes 1 only the means differ: a latent regression on group indicators."""
    x, group = data[0][::4], data[1][::4]
    latent = HigherOrder(slopes="fixed")
    common = fit(separate(latent).with_common_ability(), x, group=group, method=TIGHT)
    covariates = pd.DataFrame({g: (group == g).astype(float) for g in ("g2", "g3")})
    base = Model.uniform(DINA(), q_matrix=Q4).with_latent(latent)
    regression = fit(
        base.with_covariates(["g2", "g3"]), x, covariates=covariates, method=EM(tol=1e-8)
    )
    assert common.loglik == pytest.approx(regression.loglik, abs=1e-6)
    assert common.n_params == regression.n_params
    ability = common.ability[1:]
    np.testing.assert_allclose(ability["mean"], regression.latent["estimate"][-2:], atol=1e-5)
    np.testing.assert_allclose(ability["mean_se"], regression.latent["se"][-2:], rtol=1e-4)
    assert (common.ability["sd"] == 1).all()
    assert common.ability["sd_se"].isna().all()


@pytest.mark.slow
def test_nested_in_separate_abilities_and_close_to_their_link(common, data):
    x, group = data
    own = fit(separate(HigherOrder(n_points=81)), x, group=group, method=TIGHT)
    test = lr_test(common, own)
    assert own.loglik >= common.loglik
    assert test["df"].iloc[1] == 2 * 8 - 4
    for g in (1, 2):
        link = link_abilities(own, own, source_group=f"g{g + 1}", target_group="g1")
        row = common.ability.iloc[g]
        assert abs(row["mean"] - link.B) < link.B_se
        assert abs(row["sd"] - link.A) < link.A_se


@pytest.mark.slow
def test_recovers_the_generating_values():
    levels, steps, slopes = ATTRIBUTES["polytomous"]
    spec = model(levels, "free")
    x, group = simulate_groups(spec, steps, slopes, 8000, seed=21)
    result = fit(spec, x, group=group, method=EM(tol=1e-7, max_iter=5000, squarem=True))
    ability = result.ability
    true = np.array([[0.5, 0.8], [-0.4, 1.3]])
    z = (ability[["mean", "sd"]].to_numpy()[1:] - true) / ability[["mean_se", "sd_se"]].to_numpy()[
        1:
    ]
    assert (np.abs(z) < 3.5).all()
    flat = [d for row in steps for d in row]
    z = (result.latent["estimate"] - [*flat, *slopes]) / result.latent["se"]
    assert (np.abs(z) < 3.5).all()


@pytest.mark.slow
def test_estimation_options_reach_the_same_maximum(common, data):
    x, group = data
    for method in (
        EM(tol=1e-8, max_iter=20000),
        EM(tol=1e-8, max_iter=20000, n_starts=3, seed=4),
        EM(tol=1e-8, max_iter=20000, init=common, track=True),
    ):
        result = fit(common.spec, x, group=group, method=method)
        assert result.loglik == pytest.approx(common.loglik, abs=1e-5)
        np.testing.assert_allclose(result.ability["mean"], common.ability["mean"], atol=1e-3)
    last = result.history.latent.query("iter == iter.max()")
    np.testing.assert_allclose(
        last["estimate"], result.free_parameters.query("block == 'latent'")["estimate"], atol=1e-6
    )


def test_mirrored_starts_are_reported_with_positive_slopes(common, data):
    x, group = data
    table = common.parameter_table()
    flip = table.index.str.contains("slope") | table.index.str.endswith("latent.mean")
    table.loc[flip, "value"] *= -1
    result = fit(common.spec, x, group=group, table=table, method=TIGHT)
    np.testing.assert_allclose(result.ability["mean"], common.ability["mean"], atol=1e-5)
    np.testing.assert_allclose(result.latent["estimate"], common.latent["estimate"], atol=1e-5)
    np.testing.assert_allclose(result.class_probs, common.class_probs, atol=1e-6)


def test_parameter_table_round_trip(common, data):
    x, group = data
    table = common.parameter_table()
    assert {"latent.slope[A1]", "g2.latent.mean", "g3.latent.log(sd)"} <= set(table.index)
    assert "g1.latent.mean" not in table.index
    result = fit(common.spec, x, group=group, table=table, method=TIGHT)
    assert result.n_iter <= 2
    assert result.loglik == pytest.approx(common.loglik, abs=1e-7)


@pytest.mark.slow
def test_free_items_profile_and_score_tests(common, data):
    """The tools built on the free parameters take the shared ones."""
    x, group = data
    freed = fit(common.spec.free_across_groups(items=["item1"]), x, group=group, method=TIGHT)
    assert freed.n_params == common.n_params + 4
    score = common.lagrange(x, group=group, release="group", items=["item1"])
    statistic = float(score.iloc[0][score.columns[score.columns.str.contains("x2|statistic")][0]])
    lr = 2 * (freed.loglik - common.loglik)
    assert statistic == pytest.approx(lr, abs=max(1.0, 0.3 * lr))
    interval = common.profile_ci(x, group=group, parameters=["item1.A1"])
    estimate = common.parameters.query("item == 'item1' and param == 'A1'")["estimate"].item()
    assert interval["lower"].item() < estimate < interval["upper"].item()


def test_json(common):
    text = common.to_json()
    loaded = FitResult.from_json(text)
    assert loaded.spec.ability_reference == "g1"
    pd.testing.assert_frame_equal(loaded.ability, common.ability)
    assert loaded.free_parameter_names() == common.free_parameter_names()


def test_json_of_schema_version_1_is_read(data):
    x, group = data
    old = fit(separate(Saturated()), x, group=group, se=None)  # type: ignore[arg-type]
    raw = json.loads(old.to_json())
    raw["schema_version"] = 1
    del raw["result"]["spec"]["fields"]["ability_reference"]
    loaded = FitResult.from_json(json.dumps(raw))
    assert loaded.spec.ability_reference is None
    assert loaded.loglik == old.loglik


@pytest.mark.slow
def test_warnings_when_the_slopes_are_near_zero():
    rng = np.random.default_rng(1)
    mastered = np.repeat(rng.random((1000, 4)) < 0.5, 4, axis=1)
    x = (rng.random(mastered.shape) < np.where(mastered, 0.85, 0.15)).astype(float)
    latent = HigherOrder(slopes="equal")
    spec = Model.uniform(DINA(), q_matrix=Q4).with_groups(a=latent, b=latent).with_common_ability()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(spec, x, group=np.repeat(["a", "b"], 500), method=EM(squarem=True, max_iter=3000))
    messages = [str(w.message) for w in caught if w.category is IdentificationWarning]
    assert any("not distinguishable from 0" in message for message in messages)


def test_specification_errors(common, data):
    x, group = data
    base = Model.uniform(DINA(), q_matrix=Q4)
    latent = HigherOrder()
    with pytest.raises(SpecificationError, match="needs groups"):
        base.with_latent(latent).with_common_ability()
    with pytest.raises(SpecificationError, match="HigherOrder"):
        base.with_groups(a=Saturated(), b=Saturated()).with_common_ability()
    with pytest.raises(SpecificationError, match="Unknown reference group 'z'"):
        separate(latent).with_common_ability(reference="z")
    with pytest.raises(SpecificationError, match="hierarchy"):
        base.with_hierarchy([("A1", "A2")]).with_groups(a=latent, b=latent).with_common_ability()
    one = HigherOrder(slopes="equal")
    with pytest.raises(SpecificationError, match="more than the 2 class proportions"):
        Model.uniform(DINA(), q_matrix=[[1]] * 4).with_groups(a=one, b=one).with_common_ability()
    with pytest.raises(SpecificationError, match="Saturated"):
        fit(common.spec, x, group=group, method=VB())
    with pytest.raises(SpecificationError, match="one scale already"):
        link_abilities(common, common, source_group="g2", target_group="g1")
    own = fit(separate(latent), x[::10], group=group[::10], se=None, method=EM(tol=1e-3))
    with pytest.raises(UnsupportedResultError, match="with_common_ability"):
        _ = own.ability
    assert not hasattr(own, "ability")


def test_cases_cover_every_slope_constraint():
    assert {slopes for _, slopes in CASES.values()} == {"free", "equal", "fixed"}
