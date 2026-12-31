r"""Exploratory factor analysis of binary items (Shell layer, NumPy).

The pieces of the discrete factor loading method for the Q-matrix (Wang, Song & Ding, 2018):
tetrachoric correlations, unweighted least squares factor analysis and the oblique quartimin
rotation.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

__all__ = [
    "bivariate_normal_cdf",
    "minres",
    "pearson",
    "quartimin",
    "tetrachoric",
    "tetrachoric_from_proportions",
]

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
MAX_CORRELATION = 0.9999
"""Bound of the tetrachoric correlations (reached when a cell of the 2 x 2 table is empty)."""
MIN_UNIQUENESS = 0.005
"""Lower bound of the uniquenesses in :func:`minres`."""


def _bivariate_density(h: np.ndarray, k: np.ndarray, rho: np.ndarray) -> np.ndarray:
    one = 1 - rho**2
    density: np.ndarray = np.exp(-(h**2 - 2 * rho * h * k + k**2) / (2 * one)) / (
        2 * np.pi * np.sqrt(one)
    )
    return density


def bivariate_normal_cdf(h: np.ndarray, k: np.ndarray, rho: np.ndarray) -> np.ndarray:
    r"""Evaluate the standard bivariate normal distribution function.

    .. math::

        \Phi_2(h, k; \rho) = \Phi(h)\Phi(k) + \int_0^\rho \phi_2(h, k; r)\,dr,

    with :math:`\phi_2` the bivariate normal density (Sheppard, 1900; Drezner & Wesolowsky,
    1990), by Gauss-Legendre quadrature with 64 nodes. Accurate for :math:`|\rho| \le 0.9999`
    at the moderate :math:`h` and :math:`k` of item thresholds.
    """
    h, k, rho = np.broadcast_arrays(*(np.asarray(value, dtype=float) for value in (h, k, rho)))
    r = rho[..., None] * (_NODES + 1) / 2
    integral = (_bivariate_density(h[..., None], k[..., None], r) * _WEIGHTS).sum(axis=-1)
    return np.asarray(ndtr(h) * ndtr(k) + integral * rho / 2)


def pearson(responses: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Pearson correlations of the items, every pair over the persons who answered both.

    Parameters
    ----------
    responses, observed : ndarray, shape (N, J)
        Responses (missing set to 0) and the observed-entry mask.

    Returns
    -------
    ndarray, shape (J, J)
    """
    values = responses * observed
    both = observed.T @ observed
    mean_first = (values.T @ observed) / both
    mean_second = mean_first.T
    covariance = (values.T @ values) / both - mean_first * mean_second
    variance_first = ((values**2).T @ observed) / both - mean_first**2
    correlation: np.ndarray = covariance / np.sqrt(variance_first * variance_first.T)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def tetrachoric_from_proportions(
    p_first: np.ndarray, p_second: np.ndarray, p_both: np.ndarray
) -> np.ndarray:
    r"""Tetrachoric correlations of 2 x 2 tables.

    With the proportions :math:`p_1`, :math:`p_2` of the two margins and :math:`p_{12}` of
    both, solves :math:`\Phi_2(\Phi^{-1}(p_1), \Phi^{-1}(p_2); \rho) = p_{12}` by Newton's
    method with bisection as a safeguard, within :data:`MAX_CORRELATION`.

    Parameters
    ----------
    p_first, p_second, p_both : ndarray, shape (n,)

    Returns
    -------
    ndarray, shape (n,)
    """
    if not len(p_both):
        return np.zeros(0)
    h, k = ndtri(p_first), ndtri(p_second)
    low = np.full(len(p_both), -MAX_CORRELATION)
    high = np.full(len(p_both), MAX_CORRELATION)
    rho = np.zeros(len(p_both))
    for _ in range(100):
        error = bivariate_normal_cdf(h, k, rho) - p_both
        high = np.where(error > 0, rho, high)
        low = np.where(error <= 0, rho, low)
        step = rho - error / _bivariate_density(h, k, rho)
        inside = (step > low) & (step < high)
        update: np.ndarray = np.where(inside, step, (low + high) / 2)
        if np.max(np.abs(update - rho)) < 1e-13:
            return update
        rho = update
    return rho


def tetrachoric(responses: np.ndarray, observed: np.ndarray) -> np.ndarray:
    r"""Tetrachoric correlations of binary items.

    For every pair of items, with :math:`p_i`, :math:`p_j` the proportions of correct
    responses and :math:`p_{ij}` the proportion of persons with both correct (among the persons
    who answered both), the correlation :math:`\rho` of the underlying bivariate normal
    variables solves

    .. math::

        \Phi_2\bigl(\Phi^{-1}(p_i), \Phi^{-1}(p_j); \rho\bigr) = p_{ij},

    which is the maximum likelihood estimate given the thresholds (the two-step estimator of
    Olsson, 1979; for a 2 x 2 table the model is saturated). Solved by Newton's method with
    bisection as a safeguard. An empty cell gives a correlation at the bound
    :data:`MAX_CORRELATION`.

    Parameters
    ----------
    responses, observed : ndarray, shape (N, J)
        Responses (missing set to 0) and the observed-entry mask.

    Returns
    -------
    ndarray, shape (J, J)
    """
    n_items = responses.shape[1]
    rows, columns = np.triu_indices(n_items, k=1)
    both = (observed.T @ observed)[rows, columns]
    correct = responses * observed
    p_first = (correct.T @ observed)[rows, columns] / both
    p_second = (observed.T @ correct)[rows, columns] / both
    p_both = (correct.T @ correct)[rows, columns] / both
    rho = tetrachoric_from_proportions(p_first, p_second, p_both)
    correlation = np.eye(n_items)
    correlation[rows, columns] = correlation[columns, rows] = rho
    return correlation


def minres(correlation: np.ndarray, n_factors: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Unweighted least squares (minimum residual) factor analysis.

    The uniquenesses :math:`\psi` minimise the sum of the squared residuals of the reduced
    correlation matrix,

    .. math::

        f(\psi) = \bigl\|R - \operatorname{diag}(\psi) - \Lambda\Lambda^\top\bigr\|_F^2
                = \sum_{m > K} e_m^2 + \sum_{m \le K} \min(e_m, 0)^2,

    where :math:`e_1 \ge e_2 \ge \dots` are the eigenvalues of :math:`R -
    \operatorname{diag}(\psi)` with eigenvectors :math:`v_m` and :math:`\Lambda = (v_m
    \sqrt{\max(e_m, 0)})_{m \le K}` (Harman & Jones, 1966; Jöreskog, 2003). The gradient is
    :math:`\partial f / \partial\psi_i = -2 \sum_m \tilde e_m v_{im}^2` with :math:`\tilde e_m`
    the residual eigenvalues.

    Parameters
    ----------
    correlation : ndarray, shape (J, J)
    n_factors : int

    Returns
    -------
    loadings : ndarray, shape (J, n_factors)
        Unrotated, columns by decreasing eigenvalue, each with a positive sum.
    uniquenesses : ndarray, shape (J,)
    """
    n_items = len(correlation)

    def decompose(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values, vectors = np.linalg.eigh(correlation - np.diag(psi))
        return values[::-1], vectors[:, ::-1]

    def objective(psi: np.ndarray) -> tuple[float, np.ndarray]:
        values, vectors = decompose(psi)
        residual = values.copy()
        residual[:n_factors] = np.minimum(values[:n_factors], 0.0)
        return float(residual @ residual), -2 * (vectors**2) @ residual

    inverse = np.linalg.pinv(correlation)
    start = np.clip(1 / np.diag(inverse), MIN_UNIQUENESS, 1.0)  # 1 - squared multiple correlation
    solution = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(MIN_UNIQUENESS, 1.0)] * n_items,
        options={"maxiter": 10000, "ftol": 1e-15, "gtol": 1e-10},
    )
    values, vectors = decompose(solution.x)
    loadings = vectors[:, :n_factors] * np.sqrt(np.maximum(values[:n_factors], 0.0))
    loadings = loadings * np.where(loadings.sum(axis=0) < 0, -1.0, 1.0)
    return loadings, solution.x


def quartimin(
    loadings: np.ndarray, *, tol: float = 1e-8, max_iter: int = 10000
) -> tuple[np.ndarray, np.ndarray]:
    r"""Oblique quartimin rotation (direct oblimin with :math:`\gamma = 0`).

    The rotated loadings :math:`L = A (T^\top)^{-1}`, with the columns of :math:`T` of unit
    length, minimise

    .. math::

        f(L) = \frac14 \sum_i \sum_{k \ne l} L_{ik}^2 L_{il}^2

    (Carroll, 1953; Jennrich & Sampson, 1966), by the gradient projection algorithm of Jennrich
    (2002) from :math:`T = I`: with :math:`G_L = L \circ (L^{\circ 2} N)`, :math:`N` the
    matrix of ones with a zero diagonal, the gradient with respect to :math:`T` is :math:`G =
    -(L^\top G_L T^{-1})^\top`, its projection :math:`G_p = G - T
    \operatorname{diag}(T^\top G)`, and the step is halved until the criterion decreases
    sufficiently. The factors are then reflected to a positive sum of loadings and ordered by
    their sum of squared loadings.

    Parameters
    ----------
    loadings : ndarray, shape (J, K)
        Unrotated loadings :math:`A`.
    tol : float
        Convergence when the norm of the projected gradient is below ``tol``.

    Returns
    -------
    rotated : ndarray, shape (J, K)
        Pattern loadings.
    factor_correlation : ndarray, shape (K, K)
        :math:`T^\top T`.
    """
    n_factors = loadings.shape[1]
    off_diagonal = 1 - np.eye(n_factors)

    def criterion(T: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        L = loadings @ np.linalg.inv(T).T
        squared = L**2
        gradient_l = L * (squared @ off_diagonal)
        gradient = -(L.T @ gradient_l @ np.linalg.inv(T)).T
        return float((squared * (squared @ off_diagonal)).sum() / 4), gradient, L

    T = np.eye(n_factors)
    value, gradient, L = criterion(T)
    step = 1.0
    for _ in range(max_iter if n_factors > 1 else 0):
        projected = gradient - T * (T * gradient).sum(axis=0)
        norm = float(np.sqrt((projected**2).sum()))
        if norm < tol:
            break
        step *= 2
        for _ in range(60):
            candidate = T - step * projected
            candidate = candidate / np.sqrt((candidate**2).sum(axis=0))
            new_value, new_gradient, new_l = criterion(candidate)
            if value - new_value > 0.5 * norm**2 * step:
                break
            step /= 2
        else:
            break
        T, value, gradient, L = candidate, new_value, new_gradient, new_l
    signs = np.where(L.sum(axis=0) < 0, -1.0, 1.0)
    order = np.argsort(-(L**2).sum(axis=0), kind="stable")
    L = (L * signs)[:, order]
    T = (T * signs)[:, order]
    return L, T.T @ T
