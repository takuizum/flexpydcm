"""Discrete factor loading method and the number of attributes, checked against R.

The reference file is written by ``benchmarks/compare_q_factor.py --write-reference`` (cdmTools
1.0.6 ``estQ()``, psych ``fa()`` and sirt ``tetrachoric2()``).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from flexpydcm import (
    DINA,
    GDINA,
    AttributeNumberComparison,
    FactorLoading,
    FactorLoadingEstimate,
    Model,
    ParallelAnalysis,
    QMatrixEstimate,
    _factor,
    align_q_matrix,
    compare_n_attributes,
    estimate_q_matrix,
    fit,
    parallel_analysis,
)
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_q_factor import TRUE_Q, match_factors

REFERENCE = json.loads((Path(__file__).parent / "reference" / "q_factor.json").read_text())
RESPONSES = np.array(REFERENCE["responses"], dtype=float)
OBSERVED = np.ones_like(RESPONSES)


def test_bivariate_normal_cdf():
    for h, k, rho in [(0.3, -0.5, 0.6), (1.2, 0.4, -0.8), (-0.7, -0.2, 0.95), (0.1, 0.2, 0.0)]:
        exact = multivariate_normal.cdf([h, k], cov=[[1, rho], [rho, 1]])
        assert float(_factor.bivariate_normal_cdf(h, k, rho)) == pytest.approx(exact, abs=1e-10)


def test_tetrachoric_matches_sirt():
    ours = _factor.tetrachoric(RESPONSES, OBSERVED)
    # sirt stops its iterations at a difference of about 1e-5.
    assert np.allclose(ours, REFERENCE["tetrachoric"], atol=1e-4)
    assert np.allclose(np.diag(ours), 1)
    assert np.allclose(ours, ours.T)


def test_tetrachoric_solves_its_equation_and_handles_missing_responses():
    rng = np.random.default_rng(0)
    observed = (rng.random(RESPONSES.shape) > 0.2).astype(float)
    ours = _factor.tetrachoric(RESPONSES * observed, observed)
    both = observed[:, 0] * observed[:, 1] == 1
    first, second = RESPONSES[both, 0], RESPONSES[both, 1]
    expected = multivariate_normal.cdf(
        [_factor.ndtri(first.mean()), _factor.ndtri(second.mean())],
        cov=[[1, ours[0, 1]], [ours[0, 1], 1]],
    )
    assert expected == pytest.approx((first * second).mean(), abs=1e-9)
    # An empty cell: the correlation is at its bound.
    perfect = np.column_stack([RESPONSES[:, 0], RESPONSES[:, 0], RESPONSES[:, 1]])
    assert _factor.tetrachoric(perfect, np.ones_like(perfect))[0, 1] == pytest.approx(
        _factor.MAX_CORRELATION
    )


def test_pearson_with_missing_responses():
    rng = np.random.default_rng(1)
    observed = (rng.random(RESPONSES.shape) > 0.2).astype(float)
    frame = pd.DataFrame(RESPONSES).mask(observed == 0)
    assert np.allclose(_factor.pearson(RESPONSES * observed, observed), frame.corr().to_numpy())
    assert np.allclose(
        np.linalg.eigvalsh(_factor.pearson(RESPONSES, OBSERVED))[::-1], REFERENCE["eigen_pearson"]
    )


def test_minres_minimises_the_residuals():
    correlation = _factor.tetrachoric(RESPONSES, OBSERVED)
    loadings, uniquenesses = _factor.minres(correlation, 3)
    assert (loadings.sum(axis=0) > 0).all()
    assert np.allclose((loadings**2).sum(axis=1), 1 - uniquenesses, atol=1e-6)

    def residual(lam, psi):
        return ((correlation - np.diag(psi) - lam @ lam.T) ** 2).sum()

    best = residual(loadings, uniquenesses)
    rng = np.random.default_rng(2)
    for _ in range(20):
        shifted = np.clip(uniquenesses + rng.normal(scale=0.01, size=20), 0.01, 1)
        other, _ = np.linalg.eigh(correlation - np.diag(shifted)), None
        values, vectors = other
        lam = vectors[:, -3:] * np.sqrt(np.maximum(values[-3:], 0))
        assert residual(lam, shifted) >= best - 1e-12


def test_quartimin_is_a_rotation_at_a_stationary_point():
    correlation = _factor.tetrachoric(RESPONSES, OBSERVED)
    unrotated, _ = _factor.minres(correlation, 3)
    rotated, phi = _factor.quartimin(unrotated)
    assert np.allclose(np.diag(phi), 1)
    # The common part of the correlations is unchanged.
    assert np.allclose(rotated @ phi @ rotated.T, unrotated @ unrotated.T, atol=1e-8)

    def criterion(loadings):
        squared = loadings**2
        return (squared * (squared @ (1 - np.eye(3)))).sum() / 4

    assert criterion(rotated) < criterion(unrotated)
    rng = np.random.default_rng(3)
    for _ in range(20):  # nearby oblique rotations are not better
        T = np.linalg.cholesky(phi).T + rng.normal(scale=1e-3, size=(3, 3))
        T = T / np.sqrt((T**2).sum(axis=0))
        base = rotated @ np.linalg.cholesky(phi)  # an orthogonal solution with the same space
        assert criterion(base @ np.linalg.inv(T).T) >= criterion(rotated) - 1e-9
    single, one = _factor.quartimin(unrotated[:, :1])
    assert np.allclose(single, unrotated[:, :1]) and one.shape == (1, 1)


@pytest.mark.parametrize("n_attributes", [2, 3, 4])
def test_matches_cdmtools(n_attributes):
    theirs = REFERENCE[f"K{n_attributes}"]
    estimate = estimate_q_matrix(RESPONSES, n_attributes=n_attributes, method=FactorLoading())
    assert isinstance(estimate, FactorLoadingEstimate)
    assert isinstance(estimate, QMatrixEstimate)
    loadings = estimate.loadings.to_numpy()
    order = list(match_factors(loadings, np.array(theirs["loadings"])))
    assert np.allclose(loadings, np.array(theirs["loadings"])[:, order], atol=5e-4)
    assert np.allclose(estimate.communalities, theirs["communality"], atol=5e-4)
    phi = np.array(theirs["phi"])[np.ix_(order, order)]
    assert np.allclose(estimate.factor_correlation.to_numpy(), phi, atol=5e-4)
    assert np.array_equal(estimate.q_matrix.to_numpy(), np.array(theirs["q_row"])[:, order])
    column = estimate_q_matrix(
        RESPONSES, n_attributes=n_attributes, method=FactorLoading(criterion="column_mean")
    )
    assert np.array_equal(column.q_matrix.to_numpy(), np.array(theirs["q_column"])[:, order])
    squares = (loadings**2).sum(axis=0)
    assert (np.diff(squares) <= 1e-12).all()  # factors by decreasing sum of squares


def test_estimate_properties():
    frame = pd.DataFrame(RESPONSES, columns=[f"q{j}" for j in range(20)])
    estimate = estimate_q_matrix(
        frame, n_attributes=3, method=FactorLoading(), attribute_names=["x", "y", "z"]
    )
    assert list(estimate.q_matrix.index) == list(frame.columns)
    assert list(estimate.loadings.columns) == ["x", "y", "z"]
    aligned, _ = align_q_matrix(estimate.q_matrix.to_numpy(), TRUE_Q)
    assert (aligned == TRUE_Q).mean() > 0.9
    assert (estimate.q_matrix.sum(axis=1) >= 1).all()
    one = estimate_q_matrix(frame, n_attributes=1, method=FactorLoading())
    assert (one.q_matrix.to_numpy() == 1).all()
    fixed = estimate_q_matrix(frame, n_attributes=3, method=FactorLoading(criterion=0.3))
    assert np.array_equal(fixed.q_matrix.to_numpy(), (fixed.loadings.to_numpy() >= 0.3))
    pearson = estimate_q_matrix(frame, n_attributes=3, method=FactorLoading(correlation="pearson"))
    assert not np.allclose(pearson.loadings, estimate.loadings)
    missing = frame.mask(np.random.default_rng(0).random(frame.shape) < 0.05)
    with_missing = estimate_q_matrix(missing, n_attributes=3, method=FactorLoading())
    aligned, _ = align_q_matrix(with_missing.q_matrix.to_numpy(), TRUE_Q)
    assert (aligned == TRUE_Q).mean() > 0.85


def test_parallel_analysis():
    result = parallel_analysis(RESPONSES, seed=0, n_replications=20)
    assert isinstance(result, ParallelAnalysis)
    assert result.n_attributes == 3
    table = result.eigenvalues
    assert np.allclose(table["data"], REFERENCE["eigen_pearson"])
    assert table["data"].sum() == pytest.approx(20)
    assert (table["reference"].diff().dropna() <= 0).all()
    assert table["reference"].sum() == pytest.approx(20)
    assert (table["data"][:3] > table["reference"][:3]).all()
    assert table["data"][3] <= table["reference"][3]
    again = parallel_analysis(RESPONSES, seed=0, n_replications=20)
    assert again.eigenvalues.equals(table)
    other = parallel_analysis(RESPONSES, seed=1, n_replications=20)
    assert not other.eigenvalues["reference"].equals(table["reference"])
    upper = parallel_analysis(RESPONSES, seed=0, n_replications=20, quantile=0.95)
    assert (upper.eigenvalues["reference"][:3] >= table["reference"][:3]).all()
    tetrachoric = parallel_analysis(
        RESPONSES[:500], seed=0, n_replications=5, correlation="tetrachoric"
    )
    assert tetrachoric.eigenvalues["data"].sum() == pytest.approx(20)


def test_compare_n_attributes():
    result = compare_n_attributes(RESPONSES, candidates=range(1, 4))
    assert isinstance(result, AttributeNumberComparison)
    assert result.criterion == "aic"
    table = result.table
    assert list(table["n_attributes"]) == [1, 2, 3]
    assert result.n_attributes == 3
    assert table["selected"].tolist() == [False, False, True]
    assert list(result.q_matrices) == [1, 2, 3]
    # The validated Q-matrix with three attributes is the true one.
    aligned, _ = align_q_matrix(result.q_matrices[3].to_numpy(), TRUE_Q)
    assert np.array_equal(aligned, TRUE_Q)
    refit = fit(Model.uniform(GDINA(), q_matrix=result.q_matrices[3]), RESPONSES, se=None)
    assert table["aic"][2] == pytest.approx(refit.aic)
    assert table["n_params"][2] == refit.n_params

    plain = compare_n_attributes(
        RESPONSES, candidates=[3, 2], criterion="bic", validation=None, item_model=DINA()
    )
    direct = estimate_q_matrix(RESPONSES, n_attributes=3, method=FactorLoading()).q_matrix
    assert plain.q_matrices[3].equals(direct)
    refit = fit(Model.uniform(DINA(), q_matrix=direct), RESPONSES, se=None)
    assert list(plain.table["n_attributes"]) == [2, 3]
    assert plain.table["bic"][1] == pytest.approx(refit.bic)
    assert plain.table["loglik"][1] == pytest.approx(refit.loglik)
    assert plain.n_attributes == plain.table["n_attributes"][plain.table["bic"].idxmin()]

    hull = compare_n_attributes(RESPONSES, candidates=[3], validation="hull")
    start = fit(Model.uniform(GDINA(), q_matrix=direct), RESPONSES, se=None)
    suggested = start.validate_q_matrix(RESPONSES, method="hull").q_matrix
    assert hull.q_matrices[3].equals(suggested)


def test_arguments():
    for settings in ({"criterion": "row"}, {"criterion": 1.5}, {"correlation": "polychoric"}):
        with pytest.raises(SpecificationError):
            FactorLoading(**settings)
    with pytest.raises(SpecificationError, match="fewer attributes"):
        estimate_q_matrix(RESPONSES[:, :3], n_attributes=3, method=FactorLoading())
    with pytest.raises(SpecificationError, match="initial_q"):
        estimate_q_matrix(RESPONSES, n_attributes=3, method=FactorLoading(), initial_q=TRUE_Q)
    with pytest.raises(SpecificationError, match="seed"):
        parallel_analysis(RESPONSES, seed=None)  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="quantile"):
        parallel_analysis(RESPONSES, seed=0, quantile=1.0)
    with pytest.raises(SpecificationError, match="correlation"):
        parallel_analysis(RESPONSES, seed=0, correlation="spearman")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="criterion"):
        compare_n_attributes(RESPONSES, criterion="caic")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="validation"):
        compare_n_attributes(RESPONSES, validation="wald")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="candidates"):
        compare_n_attributes(RESPONSES, candidates=[0, 1])
