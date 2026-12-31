"""``link_abilities()``: the scale of the ability of higher-order models.

The reference file is written by ``benchmarks/compare_ability_linking.py --write-reference`` (R
equateIRT 2.5.2: Haebara and Stocking-Lord constants with standard errors). The minimum distance
method has no reference implementation: it is compared with a direct minimisation over all
parameters and with exact transformations; its error rates are simulated by
``benchmarks/simulate_ability_linking.py``.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

from flexpydcm import (
    EM,
    BayesNet,
    FitResult,
    HigherOrder,
    Model,
    fit,
    link_abilities,
    simulate,
)
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_ability_linking import INTERCEPTS, SLOPES, class_probs, fit_forms, form

REFERENCE = json.loads((Path(__file__).parent / "reference" / "ability_linking.json").read_text())
METHODS = ("minimum_distance", "haebara", "stocking_lord")


@pytest.fixture(scope="module")
def forms():
    return fit_forms()


def with_latent(result, params, *, names=None):
    """The same fit with other parameters of the latent distribution."""
    changed = replace(result, _latent_params=np.asarray(params, dtype=float))
    if names is None:
        return changed
    spec = replace(result.spec, attribute_names=tuple(names))
    labels = tuple(f"{p}[{n}]" for p in ("intercept", "slope") for n in names)
    design = replace(result._design, latent_param_names=labels, latent_report_names=labels)
    return replace(changed, spec=spec, _design=design)


def transformed(result, A, B):
    """The parameters of the population whose ability is N(B, A^2) on the scale of ``result``."""
    d, a = np.split(result._latent_params, [result.spec.q_matrix.shape[1]])
    slopes = np.broadcast_to(a, d.shape) if a.size else np.ones(len(d))
    return np.concatenate([d + B * slopes, A * a])


@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
def test_matches_equateirt(forms, method):
    link, expected = link_abilities(*forms, method=method), REFERENCE[method]
    for name in ("A", "B"):
        assert getattr(link, name) == pytest.approx(expected[name], abs=1e-6)
        assert getattr(link, f"{name}_se") == pytest.approx(expected[f"{name}_se"], abs=1e-5)
    assert np.isnan(link.x2)
    assert np.isnan(link.p)


def test_minimum_distance_over_all_parameters(forms):
    """Profiling out the common parameters gives the minimum over them and (A, B)."""
    source, target = forms
    link = link_abilities(source, target)
    offset = len(source.vcov) - 10
    precision = [np.linalg.inv(f.vcov[offset:, offset:]) for f in forms]

    def distance(z):
        d, a, A, B = z[:5], z[5:10], z[10], z[11]
        r = [
            source._latent_params - jnp.concatenate([d + B * a, A * a]),
            target._latent_params - jnp.concatenate([d, a]),
        ]
        return sum(x @ P @ x for x, P in zip(r, precision, strict=True))

    start = np.concatenate([target._latent_params, [1.0, 0.0]])
    found = minimize(distance, start, jac=jax.grad(distance), method="BFGS", options={"gtol": 1e-7})
    assert link.x2 == pytest.approx(found.fun, abs=1e-6)
    assert np.allclose([link.A, link.B], found.x[10:], atol=1e-5)
    assert link.df == 8
    assert link.p == pytest.approx(stats.chi2.sf(link.x2, 8))
    # Near the inverse of half the Hessian: the efficient covariance. The Hessian is exact, not
    # the approximation of BFGS, which depends on the path of the minimisation.
    covariance = 2 * np.linalg.inv(jax.hessian(distance)(found.x))
    assert np.allclose(np.sqrt(np.diag(covariance))[10:], [link.A_se, link.B_se], rtol=0.01)
    assert np.allclose(np.sqrt(np.diag(link.vcov)), [link.A_se, link.B_se])
    assert "Invariance" in repr(link)


@pytest.mark.parametrize("method", METHODS)
def test_exact_transformations(forms, method):
    """A known transformation is recovered, whatever the sign and the names of the ability."""
    target = forms[1]
    source = with_latent(target, transformed(target, 1.3, -0.7))
    link = link_abilities(source, target, method=method)
    assert np.allclose([link.A, link.B], [1.3, -0.7], atol=1e-7)
    assert np.allclose(link.attributes["difference"], 0, atol=1e-6)
    assert np.allclose(link.attributes["linked"], link.attributes["target"], atol=1e-6)
    d, a = np.split(source._latent_params, 2)
    # theta -> -theta is the same model
    vcov = target.vcov.copy()
    vcov[-5:] *= -1
    vcov[:, -5:] *= -1
    mirrored = replace(with_latent(source, np.concatenate([d, -a])), vcov=vcov)
    again = link_abilities(mirrored, target, method=method)
    assert np.allclose([again.A, again.B], [1.3, -0.7], atol=1e-7)
    assert np.allclose(again.vcov, link.vcov, atol=1e-10)
    names = [f"S{k}" for k in range(1, 6)]
    renamed = with_latent(source, source._latent_params, names=names)
    pairs = {"S2": "A2", "S4": "A4", "S5": "A5"}
    some = link_abilities(renamed, target, attributes=pairs, method=method)
    assert np.allclose([some.A, some.B], [1.3, -0.7], atol=1e-7)
    assert some.attributes["attribute"].tolist() == ["S2", "S4", "S5"] * 2
    assert some.df == 4


@pytest.mark.parametrize("method", METHODS)
def test_standard_errors_are_the_delta_method(forms, method):
    """The covariance is that of the numerical derivative of the constants."""
    source, target = forms
    link = link_abilities(source, target, method=method)
    step = 1e-5
    rows = []
    for which in (0, 1):
        for k in range(10):
            ends = []
            for sign in (1, -1):
                moved = list(forms)
                params = forms[which]._latent_params.copy()
                params[k] += sign * step
                moved[which] = with_latent(forms[which], params)
                x = link_abilities(*moved, method=method)
                ends.append(np.r_[x.A, x.B, x.attributes["difference"]])
            rows.append((ends[0] - ends[1]) / (2 * step))
    D = np.array(rows).T
    zero = np.zeros((10, 10))
    V = np.block([[source.vcov[-10:, -10:], zero], [zero, target.vcov[-10:, -10:]]])
    total = D @ V @ D.T
    assert np.allclose(link.vcov, total[:2, :2], rtol=1e-4)
    assert np.allclose(link.attributes["se"], np.sqrt(np.diag(total)[2:]), rtol=1e-4)


@pytest.fixture(scope="module")
def two_groups():
    """One fit of two populations, N(0.4, 1) and N(0, 1), with equal and with fixed slopes."""
    results = {}
    for slopes, slope in (("equal", 1.5), ("fixed", 1.0)):
        spec = form(4, slopes=slopes)
        parts = [
            simulate(
                spec,
                1500,
                class_probs=class_probs(np.full(4, slope), INTERCEPTS[:4], mean, 1.0),
                seed=seed,
            ).responses.to_numpy()
            for seed, mean in enumerate((0.4, 0.0))
        ]
        grouped = spec.with_groups(s=spec.latent, t=spec.latent)
        group = np.repeat(["s", "t"], 1500)
        results[slopes] = fit(grouped, np.vstack(parts), group=group, method=EM(tol=1e-8))
    return results


def test_groups_of_one_fit(two_groups):
    for slopes, result in two_groups.items():
        groups = {"source_group": "s", "target_group": "t"}
        links = [link_abilities(result, result, method=m, **groups) for m in METHODS]
        for link in links:
            assert abs(link.B - 0.4) < 3 * link.B_se
            assert abs(link.A - 1.0) <= 3 * link.A_se
        assert links[0].df == 3
        if slopes == "fixed":
            assert (links[0].A, links[0].A_se) == (1.0, 0.0)
            assert set(links[0].attributes["param"]) == {"intercept"}
        # The covariance between the groups, through the shared items, is used.
        apart = link_abilities(result, replace(result), **groups)
        assert pytest.approx(links[0].B, abs=0.02) == apart.B
        assert apart.B_se != links[0].B_se


def test_fixed_slopes_have_a_closed_form(two_groups):
    """With slopes of 1, B is the generalised least squares mean of the intercept differences."""
    result = two_groups["fixed"]
    link = link_abilities(result, result, source_group="s", target_group="t")
    d = result._latent_params[0] - result._latent_params[1]
    C = np.hstack([np.eye(4), -np.eye(4)])
    P = np.linalg.inv(C @ result.vcov[-8:, -8:] @ C.T)
    one = np.ones(4)
    assert pytest.approx(one @ P @ d / (one @ P @ one), abs=1e-10) == link.B
    assert link.B_se == pytest.approx((one @ P @ one) ** -0.5, abs=1e-10)
    r = d - link.B
    assert link.x2 == pytest.approx(r @ P @ r, abs=1e-9)


def test_an_attribute_that_changed_is_detected(forms):
    source, target = forms
    params = source._latent_params.copy()
    params[1] += 1.0
    changed = with_latent(source, params)
    link = link_abilities(changed, target)
    assert link.p < 1e-6
    rows = link.attributes.query("param == 'intercept'").set_index("attribute")
    assert (rows["difference"].abs() / rows["se"]).idxmax() == "A2"
    without = link_abilities(changed, target, attributes=["A1", "A3", "A4", "A5"])
    assert without.p > 0.05


def test_a_diverging_slope_has_several_minima(forms):
    """The lowest minimum is found although least squares starts near another one."""
    source, target = forms
    pairs = {"A1": "A1", "A2": "A2", "A3": "A3"}
    ours, theirs = source._latent_params.copy(), target._latent_params.copy()
    ours[[0, 1, 2, 5, 6, 7]] = [1.57, 0.18, 25.48, 0.92, 0.75, 44.04]
    theirs[[0, 1, 2, 5, 6, 7]] = [0.46, -0.37, 0.16, 1.22, 1.22, 1.73]
    fits = with_latent(source, ours), with_latent(target, theirs)
    link = link_abilities(*fits, attributes=pairs, method="haebara")
    assert np.allclose([link.A, link.B, link.criterion], [0.651, 0.666, 0.0787], atol=5e-3)


def test_loaded_results(forms):
    source, target = (FitResult.from_json(f.to_json()) for f in forms)
    link, loaded = link_abilities(*forms), link_abilities(source, target)
    assert np.allclose(loaded.vcov, link.vcov)
    assert loaded.x2 == pytest.approx(link.x2)


def test_errors_and_warnings(forms, two_groups):
    source, target = forms
    data = simulate(source.spec, 300, class_probs=class_probs(SLOPES, INTERCEPTS), seed=9).responses

    def other(latent) -> FitResult:
        spec: Model = source.spec.with_latent(latent)
        return fit(spec, data, method=EM(max_iter=500), se="opg")

    grouped = two_groups["equal"]
    for bad, message in [
        (lambda: link_abilities(source, "x"), "must be a FitResult"),
        (lambda: link_abilities(source, target, method="mean"), "Unknown method"),
        (lambda: link_abilities(source, source), "same population"),
        (lambda: link_abilities(source, replace(target, vcov=None)), "needs the covariance"),
        (lambda: link_abilities(source, other(BayesNet())), "HigherOrder"),
        (lambda: link_abilities(source, other(HigherOrder(slopes="equal"))), "same slopes="),
        (lambda: link_abilities(source, grouped), "target_group"),
        (lambda: link_abilities(source, target, attributes="A1"), "list"),
        (lambda: link_abilities(source, target, attributes=["A9"]), "Unknown attributes"),
        (lambda: link_abilities(source, target, attributes=[]), "no common attributes"),
        (lambda: link_abilities(source, target, attributes={"A1": "A2", "A2": "A2"}), "Two"),
        (
            lambda: link_abilities(source, replace(target, vcov=-target.vcov)),
            "not positive definite",
        ),
    ]:
        with pytest.raises(SpecificationError, match=message):
            bad()
    d = source._latent_params[:5]
    opposite = with_latent(source, np.r_[d, 2.0, 0.5, -1.3, -1.0, -0.1])
    with pytest.warns(FlexpydcmWarning, match="positive A"):
        link = link_abilities(opposite, target)
    assert np.isnan([link.A, link.B, link.A_se, link.B_se, link.x2]).all()
