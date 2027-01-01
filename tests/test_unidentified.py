"""Parameters that are not identified get no standard errors and a warning (#263)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    DirichletPrior,
    Model,
    _se,
    check_identifiability,
    fit,
    propagate_bank_uncertainty,
    simulate,
)
from flexpydcm._wald import usable_covariance
from flexpydcm.datasets import load_ecpe
from flexpydcm.errors import IdentificationWarning
from flexpydcm.linking import fix_common_items

KINDS: list[Any] = ["hessian", "opg", "sandwich"]
# b is required only together with a: the classes 00 and 01 answer alike.
Q = pd.DataFrame([[1, 0]] * 4 + [[1, 1]] * 4, index=[f"i{j}" for j in range(8)], columns=["a", "b"])
SPEC = Model.uniform(DINA(), q_matrix=Q)
DATA = simulate(SPEC, 2000, class_probs=[0.45, 0.05, 0.25, 0.25], seed=1).responses


def missing(result: Any) -> list[str]:
    """Names of the free parameters without a variance."""
    lost = ~(np.diag(result.vcov) > 0)
    return [
        name for name, is_lost in zip(result.free_parameter_names(), lost, strict=True) if is_lost
    ]


@pytest.mark.parametrize("tol", [1e-4, 1e-5, 1e-9])
@pytest.mark.parametrize("se", KINDS)
def test_only_the_confounded_classes_lose_their_standard_errors(se: Any, tol: float) -> None:
    assert check_identifiability(Q, model="dina").strict is False
    with pytest.warns(IdentificationWarning, match=r"2 of 19 free .*check_identifiability"):
        result = fit(SPEC, DATA, se=se, method=EM(tol=tol))
    lost = missing(result)
    assert len(lost) == 2
    assert all(name.startswith(("latent.log(00/", "latent.log(01/")) for name in lost)
    assert result.parameters["se"].notna().all()

    # The identified model that merges the two classes has the same item standard errors.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        merged = fit(SPEC.with_hierarchy([("a", "b")]), DATA, se=se, method=EM(tol=tol))
    assert merged.loglik == pytest.approx(result.loglik, abs=1e-3)
    assert np.allclose(result.parameters["se"], merged.parameters["se"], rtol=1e-2)
    if tol < 1e-8:
        assert np.allclose(result.parameters["se"], merged.parameters["se"], rtol=1e-5)


def test_wald_test_of_an_unidentified_parameter_is_nan() -> None:
    with pytest.warns(IdentificationWarning):
        result = fit(SPEC, DATA, se="opg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(result.wald({missing(result)[0]: 1})["p"].item())
    assert np.isfinite(result.wald({"i0.a": 1})["x2"].item())
    assert not usable_covariance(np.diag([1.0, 0.0]))


def test_prior_identifies_the_classes() -> None:
    """The log posterior is curved where the likelihood is flat."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = fit(SPEC, DATA, method=EM(class_prior=DirichletPrior(2)))
    assert not missing(result)


def test_attribute_of_a_single_item() -> None:
    q = pd.DataFrame([[1, 0]] * 5 + [[0, 1]], columns=["a", "b"])
    spec = Model.uniform(DINA(), q_matrix=q)
    with pytest.warns(IdentificationWarning, match="5 of 15"):
        result = fit(spec, simulate(spec, 2000, seed=1).responses)
    item_se = result.parameters["se"].to_numpy()
    assert np.isnan(item_se[-2:]).all()
    assert np.isfinite(item_se[:-2]).all()


@pytest.mark.parametrize("se", KINDS)
@pytest.mark.parametrize("model", [DINA(), GDINA()])
def test_a_class_near_zero_is_identified(model: Any, se: Any) -> None:
    """ECPE: the log-odds of a class with a proportion near 0 have hardly any information."""
    ecpe = load_ecpe()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = fit(Model.uniform(model, q_matrix=ecpe.q_matrix), ecpe.responses, se=se)
    assert not missing(result)


@pytest.mark.parametrize("kind", KINDS)
def test_longitudinal_and_multilevel_models_warn(kind: Any) -> None:
    long = SPEC.longitudinal(times=2, transitions="independent")
    data = simulate(long, 500, seed=1).responses
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        longitudinal = fit(long, data, se=kind)
    assert longitudinal.parameters["se"].notna().all()

    multilevel = SPEC.with_clusters(2)
    with pytest.warns(IdentificationWarning, match="of 23 free parameters"):
        result = fit(multilevel, DATA, cluster=np.repeat(np.arange(100), 20), se=kind)
    assert (np.diag(result.vcov) == 0).sum() >= 4


def test_directions_on_different_scales() -> None:
    """theta_1 + theta_2 is identified, theta_3 too although its scale is 1e-5."""
    x = np.random.default_rng(0).normal(size=(200, 2))

    def person_logliks(theta: Any) -> Any:
        linear = x[:, 0] * (theta[0] + theta[1]) + 1e-5 * x[:, 1] * theta[2]
        return -0.5 * (1.0 + linear) ** 2

    theta = np.linalg.lstsq(x, -np.ones(200), rcond=None)[0]
    point = np.array([theta[0], 0.0, theta[1] * 1e5])
    for kind in KINDS:
        vcov = _se.covariance(lambda t: person_logliks(t).sum(), person_logliks, point, kind)
        assert (np.diag(vcov) == 0).tolist() == [True, True, False]
        assert np.isfinite(vcov).all()


def test_a_slope_of_zero_is_identified() -> None:
    """The scores vanish at a slope of 0 by symmetry, but the log-likelihood is curved there."""
    x = np.random.default_rng(0).normal(size=200)

    def person_logliks(theta: Any) -> Any:
        return -0.5 * (x - theta[0]) ** 2 - theta[1] ** 2

    point = np.array([x.mean(), 0.0])

    def vcov(kind: Any) -> np.ndarray:
        return _se.covariance(lambda t: person_logliks(t).sum(), person_logliks, point, kind)

    assert np.allclose(np.diag(vcov("hessian")), [1 / 200, 1 / 400])
    assert np.diag(vcov("opg"))[1] == 0  # the scores have no information on it


def test_linked_form_keeps_missing_standard_errors() -> None:
    bank_spec = Model.uniform(
        DINA(),
        q_matrix=pd.DataFrame(
            [[1, 0], [0, 1], [1, 1]] * 3,
            columns=["a", "b"],
            index=["i0", "x0", "i4", "i1", "x1", "i5", "x2", "x3", "x4"],
        ),
    )
    bank = fit(bank_spec, simulate(bank_spec, 2000, seed=2).responses)
    with pytest.warns(IdentificationWarning):
        new = fit(fix_common_items(SPEC, bank), DATA)
    linked = propagate_bank_uncertainty(new, bank, DATA)
    assert linked.parameters["se"].isna().tolist() == linked.parameters["se_fixed"].isna().tolist()
    assert linked.parameters["se"].isna().sum() == 2
