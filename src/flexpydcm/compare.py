"""Comparison of several models fitted to the same data."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.result import FitResult, lr_test

__all__ = ["compare_fits"]

LOGLIK_TOLERANCE = 1e-4
"""Decrease of the log-likelihood from a model to a larger one that EM's stopping rule explains."""


def _check_same_data(results: Sequence[FitResult], labels: Sequence[str]) -> None:
    """Raise unless all fits have the same number of persons and the same items."""
    n_persons = [result.n_persons for result in results]
    if len(set(n_persons)) > 1:
        raise SpecificationError(
            f"The fits have different numbers of persons "
            f"({dict(zip(labels, n_persons, strict=True))}); they must be fitted to the same data."
        )
    if any(result.spec.item_names != results[0].spec.item_names for result in results):
        raise SpecificationError("The fits must have the same items in the same order.")
    weights = [result._weights for result in results]
    if any(result.is_weighted for result in results) and not all(
        w is not None and weights[0] is not None and np.array_equal(w, weights[0]) for w in weights
    ):
        raise SpecificationError("The fits must have the same sampling weights (weights=).")


def _labels(names: Sequence[str] | None, n_results: int) -> list[str]:
    if names is None:
        return [f"model{number}" for number in range(1, n_results + 1)]
    if isinstance(names, str):
        raise SpecificationError("names must be a sequence of str, not a single str.")
    labels = [str(name) for name in names]
    if len(labels) != n_results:
        raise SpecificationError(f"names has {len(labels)} labels for {n_results} fits.")
    if len(set(labels)) != len(labels):
        raise SpecificationError(f"names must be distinct, got {labels}.")
    return labels


def compare_fits(*results: FitResult, names: Sequence[str] | None = None) -> pd.DataFrame:
    r"""Information criteria and likelihood ratio tests of several models for the same data.

    With :math:`\ell` the marginal log-likelihood, :math:`q` the number of free parameters and
    :math:`N` the number of persons,

    .. math::

        \mathrm{AIC} &= -2\ell + 2q, & \mathrm{BIC} &= -2\ell + q \log N, \\
        \mathrm{CAIC} &= -2\ell + q (\log N + 1), &
        \mathrm{SABIC} &= -2\ell + q \log\frac{N + 2}{24}

    (Akaike, 1974; Schwarz, 1978; Bozdogan, 1987; Sclove, 1987). Every model from the second on
    is tested against the model before it with :func:`lr_test`,

    .. math::

        X^2 = 2(\ell_m - \ell_{m - 1}) \sim \chi^2_{q_m - q_{m - 1}}

    (Wilks, 1938), so give nested models from the most restricted to the least restricted. The
    test is left out (NaN) when a model does not have more parameters than the one before it,
    the condition under which :func:`lr_test` refuses a pair: the models are then not nested in
    this order. As in :func:`lr_test`, more parameters is all that is checked. A model may have
    more parameters without containing the other one (for example LLM after DINO); its test has
    no meaning, and such models are compared by the information criteria only. Nor does the
    :math:`\chi^2` distribution hold when the restriction puts parameters on the boundary of
    the parameter space.

    A mastery proportion fixed by ``EM(fixed_mastery=...)`` is not a free parameter, so such a
    fit before the fit without it is tested with one degree of freedom. The log-likelihood of a
    fit with ``EM(item_prior=...)`` or ``EM(class_prior=...)`` is that of the posterior mode, not
    a maximum; the criteria and tests assume maximum likelihood.

    For fits with sampling weights (``fit(..., weights=...)``, the same in every fit)
    :math:`\ell` is the weighted log-likelihood and :math:`N` the sum of the weights, so the
    criteria depend on the scale of the weights. The tests are left out (NaN): the
    :math:`\chi^2` distribution does not hold for the weighted log-likelihood.

    Corresponds to ``anova()`` of R GDINA, which tests every model against the one with the most
    parameters, and ``IRT.compareModels()`` of R CDM, which tests all pairs.

    Parameters
    ----------
    *results : FitResult
        Two or more fits of the same responses.
    names : sequence of str, optional
        Distinct labels of the models; default ``model1``, ``model2``, ...

    Returns
    -------
    DataFrame
        One row per model (index: its name) in the order given; columns ``n_params``,
        ``loglik``, ``deviance``, ``aic``, ``bic``, ``caic``, ``sabic``, and ``x2``, ``df``,
        ``p`` of the test against the previous row (NaN in the first row and where the test is
        left out).

    Raises
    ------
    SpecificationError
        If there are fewer than two results, one is not a :class:`FitResult`, they differ in the
        number of persons or in the items, or ``names`` does not have one distinct label per
        result.

    Warns
    -----
    FlexpydcmWarning
        If a model with more parameters has a lower log-likelihood than the one before it: the
        models are not nested, or a fit stopped at a local maximum.

    Examples
    --------
    >>> dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), data)
    >>> gdina = fit(Model.uniform(GDINA(), q_matrix=q_matrix), data)
    >>> compare_fits(dina, gdina, names=["DINA", "G-DINA"])
    """
    if not all(isinstance(result, FitResult) for result in results):
        raise SpecificationError("compare_fits compares FitResult objects (EM fits).")
    if len(results) < 2:
        raise SpecificationError("compare_fits needs at least two fits.")
    labels = _labels(names, len(results))
    _check_same_data(results, labels)

    log_n = np.log(results[0]._sample_size)
    log_adjusted_n = np.log((results[0]._sample_size + 2) / 24)
    table = pd.DataFrame(
        {
            "n_params": [result.n_params for result in results],
            "loglik": [result.loglik for result in results],
            "deviance": [result.deviance for result in results],
            "aic": [result.aic for result in results],
            "bic": [result.bic for result in results],
            "caic": [result.deviance + (log_n + 1) * result.n_params for result in results],
            "sabic": [result.deviance + log_adjusted_n * result.n_params for result in results],
            "x2": np.nan,
            "df": np.nan,
            "p": np.nan,
        },
        index=labels,
    )
    decreasing = []
    for current in range(1, len(results)):
        restricted, full = results[current - 1], results[current]
        if full.n_params <= restricted.n_params:
            continue
        if not full.is_weighted:
            test = lr_test(restricted, full).loc["full", ["x2", "df", "p"]]
            table.loc[labels[current], ["x2", "df", "p"]] = test.to_numpy(dtype=float)
        if full.loglik < restricted.loglik - LOGLIK_TOLERANCE:
            decreasing.append(f"{labels[current - 1]} -> {labels[current]}")
    if decreasing:
        warnings.warn(
            f"The log-likelihood decreases although parameters are added ({', '.join(decreasing)}):"
            " the models are not nested, or a fit stopped at a local maximum.",
            FlexpydcmWarning,
            stacklevel=2,
        )
    return table
