r"""Convergence diagnostics of MCMC draws.

Rank-normalized split-:math:`\hat R` and bulk / tail effective sample sizes of Vehtari, Gelman,
Simpson, Carpenter & Bürkner (2021), with Geyer's (1992) initial monotone sequence, following the
definitions of the R package ``posterior``. Plain NumPy, outside jit. Each function takes the draws
of one scalar quantity as an array of shape ``(n_chains, n_draws)``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri
from scipy.stats import rankdata

__all__ = ["ess_basic", "ess_bulk", "ess_tail", "mcse_mean", "mcse_sd", "rhat", "rhat_basic"]

_Float = NDArray[np.float64]


def _as_draws(x: ArrayLike) -> _Float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"draws must have shape (n_chains, n_draws); got shape {arr.shape}")
    return arr


def _split_chains(x: _Float) -> _Float:
    """Split each chain into halves; with an odd length the middle draw is dropped."""
    n = x.shape[1]
    if n < 2:
        return x
    half = n // 2
    return np.concatenate([x[:, :half], x[:, n - half :]], axis=0)


def _z_scale(x: _Float) -> _Float:
    r"""Rank-normalize: :math:`z=\Phi^{-1}((r-3/8)/(S+1/4))` with pooled average ranks :math:`r`."""
    ranks = rankdata(x, method="average").reshape(x.shape)
    return np.asarray(ndtri((ranks - 0.375) / (x.size + 0.25)), dtype=np.float64)


def _is_constant(x: _Float) -> bool:
    return bool(np.ptp(x) <= np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(x)))))


def _autocovariance(x: _Float) -> _Float:
    """Biased autocovariances of each chain (rows) at lags 0..n-1, by FFT."""
    n = x.shape[1]
    centered = x - x.mean(axis=1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(centered, n=size, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :n]
    return np.asarray(acov / n, dtype=np.float64)


def _ess(x: _Float) -> float:
    """ESS of chains in the rows of ``x`` (already split), Geyer's initial monotone sequence."""
    n_chains, n = x.shape
    if n < 3 or not np.all(np.isfinite(x)) or _is_constant(x):
        return float("nan")
    acov_means = _autocovariance(x).mean(axis=0)
    mean_var = acov_means[0] * n / (n - 1)
    var_plus = mean_var * (n - 1) / n
    if n_chains > 1:
        var_plus += np.var(x.mean(axis=1), ddof=1)
    rho = np.zeros(n)
    t = 0
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - acov_means[1]) / var_plus
    rho[1] = rho_odd
    while t < n - 5 and np.isfinite(rho_even + rho_odd) and rho_even + rho_odd > 0:
        t += 2
        rho_even = 1.0 - (mean_var - acov_means[t]) / var_plus
        rho_odd = 1.0 - (mean_var - acov_means[t + 1]) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t] = rho_even
            rho[t + 1] = rho_odd
    max_t = t
    if rho_even > 0:
        rho[max_t] = rho_even
    t = 0
    while t <= max_t - 4:
        t += 2
        if rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1]:
            rho[t] = (rho[t - 2] + rho[t - 1]) / 2.0
            rho[t + 1] = rho[t]
    total = n_chains * n
    tau = -1.0 + 2.0 * float(np.sum(rho[:max_t])) + float(rho[max_t])
    tau = max(tau, 1.0 / np.log10(total))
    return float(total / tau)


def _rhat_split(x: _Float) -> float:
    n = x.shape[1]
    if n < 2 or not np.all(np.isfinite(x)) or _is_constant(x):
        return float("nan")
    var_between = n * np.var(x.mean(axis=1), ddof=1)
    var_within = float(np.mean(np.var(x, axis=1, ddof=1)))
    with np.errstate(divide="ignore"):  # chains that are constant but differ: infinite
        return float(np.sqrt((var_between / var_within + n - 1) / n))


def rhat_basic(draws: ArrayLike) -> float:
    r"""Split-:math:`\hat R` of the raw draws (Gelman et al., 2013).

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        :math:`\sqrt{(B/W + n - 1)/n}` over the split chains; NaN for constant draws.
    """
    return _rhat_split(_split_chains(_as_draws(draws)))


def rhat(draws: ArrayLike) -> float:
    r"""Rank-normalized split-:math:`\hat R` (Vehtari et al., 2021).

    The larger of the split-:math:`\hat R` of the rank-normalized draws and of the rank-normalized
    folded draws :math:`|x-\operatorname{median}(x)|`.

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        :math:`\hat R`; values above 1.01 suggest the chains have not mixed.
    """
    x = _as_draws(draws)
    bulk = _rhat_split(_z_scale(_split_chains(x)))
    folded = np.abs(x - np.median(x))
    tail = _rhat_split(_z_scale(_split_chains(folded)))
    return float(max(bulk, tail))


def ess_basic(draws: ArrayLike) -> float:
    """Effective sample size of the raw split draws (``posterior::ess_basic``).

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        ESS for the posterior mean.
    """
    return _ess(_split_chains(_as_draws(draws)))


def ess_bulk(draws: ArrayLike) -> float:
    """Bulk effective sample size: ESS of the rank-normalized split draws (Vehtari et al., 2021).

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        Bulk ESS.
    """
    return _ess(_z_scale(_split_chains(_as_draws(draws))))


def ess_tail(draws: ArrayLike) -> float:
    """Tail effective sample size: the smaller ESS of the 5% and 95% quantile indicators.

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        Tail ESS (Vehtari et al., 2021).
    """
    x = _as_draws(draws)
    values = []
    for prob in (0.05, 0.95):
        q = np.quantile(x, prob)
        # As posterior: the lower tail by x <= q, the upper tail by x >= q.
        indicator = (x <= q) if prob < 0.5 else (x >= q)
        values.append(_ess(_split_chains(indicator.astype(np.float64))))
    return float(min(values))


def mcse_mean(draws: ArrayLike) -> float:
    r"""Monte Carlo standard error of the posterior mean, :math:`\mathrm{SD}/\sqrt{\mathrm{ESS}}`.

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        MCSE with the ESS of :func:`ess_basic`.
    """
    x = _as_draws(draws)
    return float(np.std(x, ddof=1) / np.sqrt(ess_basic(x)))


def mcse_sd(draws: ArrayLike) -> float:
    r"""Monte Carlo standard error of the posterior SD (``posterior::mcse_sd``).

    With :math:`s_t=(x_t-\bar x)^2`, :math:`\hat\sigma^2=\bar s` and the ESS of :math:`s` from
    :func:`ess_basic`, :math:`\mathrm{MCSE}=\sqrt{\widehat{\operatorname{Var}}(s)/
    (\mathrm{ESS}\cdot4\hat\sigma^2)}` (delta method for :math:`\sqrt{\cdot}`).

    Parameters
    ----------
    draws : array_like, shape (n_chains, n_draws)
        Draws of one quantity.

    Returns
    -------
    float
        MCSE of the posterior SD.
    """
    x = _as_draws(draws)
    sq = (x - x.mean()) ** 2
    ess = ess_basic(sq)
    expected_var = float(sq.mean())
    var_of_var = float(np.mean((sq - expected_var) ** 2)) / ess
    return float(np.sqrt(var_of_var / expected_var / 4.0))
