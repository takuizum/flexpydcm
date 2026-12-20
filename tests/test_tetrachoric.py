"""Tetrachoric structural models (issue #100).

No DCM package fits them by maximum likelihood (CDM's ``HOGDINA`` uses pairwise tetrachoric
correlations and a least-squares factor analysis), so the structural part is checked against R
mvtnorm (``tests/reference/tetrachoric.json``, written by ``benchmarks/compare_tetrachoric.py
--write-reference``): the class proportions against ``pmvnorm`` (Miwa and Genz-Bretz), and the
structural maximum likelihood estimates given class counts against ``optim`` on Miwa's
probabilities.
"""

import itertools
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from flexpydcm import DINA, EM, GDINA, VB, Model, Saturated, Tetrachoric, _core, fit, simulate
from flexpydcm._design import attribute_patterns
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_tetrachoric import (
    differences,
    log_probs,
    mle_spec,
    one_factor_corr,
    ours_probs,
    structural_mle,
)

REFERENCE = json.loads((Path(__file__).parent / "reference" / "tetrachoric.json").read_text())


@pytest.mark.parametrize("case", REFERENCE["probs"], ids=lambda case: case["name"])
def test_class_probs_match_mvtnorm(case):
    """Within Miwa's and Genz-Bretz's own errors (their gap) of both."""
    ours = ours_probs(case)
    theirs = REFERENCE["results"]["probs"][case["name"]]
    miwa, genz = np.asarray(theirs["miwa"]), np.asarray(theirs["genz"])
    assert np.abs(ours - miwa).max() <= np.abs(miwa - genz).max() + 1e-9
    assert np.abs(ours - genz).max() < 2e-7
    assert ours.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("case", REFERENCE["mle"], ids=lambda case: case["name"])
def test_structural_estimates_match_optim(case):
    """``fixed_point`` holds the posterior class counts of a whole EM fit (see the benchmark)."""
    K = int(np.log2(len(case["counts"])))
    spec = mle_spec(K, case["structure"], case["loadings"])
    ours = structural_mle(spec, np.asarray(case["counts"]))
    diff = differences(ours, REFERENCE["results"]["mle"][case["name"]])
    assert diff["loglik"] < 1e-6
    assert diff["thresholds"] < 1e-6
    assert diff["report"] < 1e-6


def test_one_factor_is_the_unstructured_model_with_a_factor_structure():
    """The 1D probit integral equals the orthant probabilities of λλ' + diag(1 - λ²)."""
    loadings, kappa = np.array([0.7, 0.4, 0.85]), np.array([0.3, -0.5, 0.1])
    one = ours_probs({"kappa": kappa.tolist(), "loadings": loadings.tolist(), "R": None})
    full = ours_probs({"kappa": kappa.tolist(), "R": one_factor_corr(loadings).tolist()})
    assert np.allclose(one, full, atol=1e-10)


def test_correlation_parameterisation():
    R = np.asarray(_core.correlation_matrix(jnp.array([0.5, -1.0, 2.0]), 3))
    assert np.allclose(np.diag(R), 1)
    assert np.linalg.eigvalsh(R).min() > 0
    assert np.allclose(_core.correlation_matrix(jnp.zeros(3), 3), np.eye(3))
    # At zero correlations the Plackett terms vanish: independent attributes.
    spec = mle_spec(3, "unstructured")
    probs = np.exp(np.asarray(log_probs(spec, np.array([0.2, -0.1, 0.4, 0, 0, 0]))))
    margins = norm.cdf(-np.array([0.2, -0.1, 0.4]))  # P(alpha_k = 1) = Φ(-κ_k)
    patterns = attribute_patterns(3)
    expected = np.prod(np.where(patterns == 1, margins, 1 - margins), axis=1)
    assert np.allclose(probs, expected, atol=1e-14)


Q3 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 4 + [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
KAPPA3 = np.array([-0.3, 0.2, 0.5])
R3 = np.array([[1, 0.6, 0.4], [0.6, 1, 0.5], [0.4, 0.5, 1]])


@pytest.fixture(scope="module")
def simulated():
    spec = Model.uniform(DINA(), q_matrix=Q3)
    probs = ours_probs({"kappa": KAPPA3.tolist(), "R": R3.tolist()})
    data = simulate(spec, 4000, guessing=0.1, slip=0.1, class_probs=probs, seed=21)
    return spec, data


def test_recovery_and_reported_table(simulated):
    spec, data = simulated
    result = fit(spec.with_latent(Tetrachoric()), data.responses, method=EM(tol=1e-8))
    assert result.converged
    latent = result.latent
    assert latent["param"].tolist() == [
        "threshold[A1]", "threshold[A2]", "threshold[A3]",
        "corr[A1,A2]", "corr[A1,A3]", "corr[A2,A3]",
    ]  # fmt: skip
    truth = np.concatenate([KAPPA3, [0.6, 0.4, 0.5]])
    assert np.isfinite(latent["se"]).all()
    assert ((latent["estimate"] - truth).abs() / latent["se"] < 4).all()
    # Raw parameters stay in free_parameters; the table reports the transformed ones.
    raw = result.free_parameters
    is_latent = (raw["block"] == "latent").to_numpy()
    assert raw[is_latent]["param"].str.startswith(("threshold", "chol")).all()
    # Delta method: the thresholds are estimated as they are, so their SEs are the raw ones.
    raw_se = np.sqrt(np.diag(result.vcov)[is_latent])
    assert np.allclose(latent["se"][:3], raw_se[:3])

    one = fit(spec.with_latent(Tetrachoric(structure="one_factor")), data.responses)
    assert one.latent["param"].tolist()[3:] == ["loading[A1]", "loading[A2]", "loading[A3]"]
    # Three attributes: a factor model with free loadings reproduces any correlation matrix
    # with positive correlations, so the two fits coincide.
    assert one.loglik == pytest.approx(result.loglik, abs=1e-4)
    loadings = one.latent["estimate"].to_numpy()[3:]
    implied = np.outer(loadings, loadings)[np.triu_indices(3, 1)]
    assert np.allclose(implied, latent["estimate"].to_numpy()[3:], atol=1e-3)


def test_two_attributes_are_saturated():
    q = np.array([[1, 0], [0, 1]] * 5 + [[1, 1]] * 2)
    spec = Model.uniform(GDINA(), q_matrix=q)
    probs = ours_probs({"kappa": [0.2, -0.3], "R": [[1, 0.5], [0.5, 1]]})
    data = simulate(spec, 1500, guessing=0.2, slip=0.2, class_probs=probs, seed=4).responses
    method = EM(tol=1e-10, max_iter=5000)
    tetrachoric = fit(spec.with_latent(Tetrachoric()), data, method=method, se=None)
    saturated = fit(spec.with_latent(Saturated()), data, method=method, se=None)
    assert tetrachoric.loglik == pytest.approx(saturated.loglik, abs=1e-6)
    assert tetrachoric.n_params == saturated.n_params


def test_hierarchy_and_groups():
    spec = Model.uniform(DINA(), q_matrix=Q3).with_latent(Tetrachoric(structure="one_factor"))
    probs = ours_probs({"kappa": KAPPA3.tolist(), "R": R3.tolist()})
    data = simulate(spec, 1200, guessing=0.1, slip=0.1, class_probs=probs, seed=5).responses
    restricted = fit(spec.with_hierarchy([("A1", "A2")]), data, se=None)
    forbidden = attribute_patterns(3)[:, 1] > attribute_patterns(3)[:, 0]
    assert np.allclose(np.asarray(restricted.class_probs)[forbidden], 0)
    group = np.repeat(["a", "b"], 600)
    grouped = spec.with_groups(a=spec.latent, b=spec.latent)
    result = fit(grouped, data, group=group, se=None)
    assert list(result.latent["group"].unique()) == ["a", "b"]
    assert len(result.latent) == 2 * 6


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: Tetrachoric(structure="factor"), "Unknown structure"),
        (lambda: Tetrachoric(loadings="fixed"), "Unknown loadings"),
        (lambda: Tetrachoric(loadings="equal"), "one_factor'? only"),
        (lambda: Tetrachoric(n_points=2), "n_points"),
        (
            lambda: Model.uniform(DINA(), q_matrix=np.eye(6, dtype=int)).with_latent(Tetrachoric()),
            "2 to 5 attributes",
        ),
        (
            lambda: Model.uniform(DINA(), q_matrix=np.eye(2, dtype=int)).with_latent(
                Tetrachoric(structure="one_factor")
            ),
            "at least three attributes",
        ),
        (
            lambda: Model.uniform(
                GDINA(), q_matrix=[[1, 0], [2, 0], [0, 1]], attribute_levels=(3, 2)
            ).with_latent(Tetrachoric()),
            "Polytomous attributes",
        ),
    ],
)
def test_invalid_specifications(build, match):
    with pytest.raises(SpecificationError, match=match):
        build()


def test_vb_is_not_available(simulated):
    spec, data = simulated
    with pytest.raises(SpecificationError, match="Saturated"):
        fit(spec.with_latent(Tetrachoric()), data.responses, method=VB())


def test_equal_loadings_report_one_loading():
    spec = Model.uniform(DINA(), q_matrix=Q3).with_latent(
        Tetrachoric(structure="one_factor", loadings="equal")
    )
    probs = ours_probs({"kappa": KAPPA3.tolist(), "R": one_factor_corr(np.full(3, 0.7)).tolist()})
    data = simulate(spec, 2000, guessing=0.1, slip=0.1, class_probs=probs, seed=6).responses
    result = fit(spec, data)
    assert result.latent["param"].tolist()[-1] == "loading"
    assert abs(result.latent["estimate"].iloc[-1] - 0.7) < 4 * result.latent["se"].iloc[-1]
    assert list(itertools.islice(result.latent["param"], 3)) == [
        "threshold[A1]", "threshold[A2]", "threshold[A3]",
    ]  # fmt: skip
