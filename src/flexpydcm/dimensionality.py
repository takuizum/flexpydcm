"""Number of attributes (Shell layer)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from flexpydcm import _factor
from flexpydcm._data import prepare_responses
from flexpydcm._polars import frame_to_pandas
from flexpydcm._precision import check_x64
from flexpydcm.errors import SpecificationError
from flexpydcm.fit import fit
from flexpydcm.items import DINA, GDINA, ItemModel
from flexpydcm.method import EM
from flexpydcm.model import Model
from flexpydcm.q_estimation import FactorLoading, estimate_q_matrix
from flexpydcm.result import QValidationMethod

__all__ = [
    "AttributeNumberComparison",
    "ParallelAnalysis",
    "compare_n_attributes",
    "parallel_analysis",
]

Correlation = Literal["pearson", "tetrachoric"]
InformationCriterion = Literal["aic", "bic"]


@dataclass(frozen=True)
class ParallelAnalysis:
    """Result of :func:`parallel_analysis`.

    Attributes
    ----------
    n_attributes : int
        Number of leading eigenvalues of the data above their reference.
    eigenvalues : DataFrame
        ``component``, ``data`` (eigenvalues of the correlation matrix) and ``reference``
        (mean or quantile over the permuted data sets).
    """

    n_attributes: int
    eigenvalues: pd.DataFrame


@dataclass(frozen=True)
class AttributeNumberComparison:
    """Result of :func:`compare_n_attributes`.

    Attributes
    ----------
    n_attributes : int
        Number of attributes with the smallest ``criterion``.
    criterion : str
        ``"aic"`` or ``"bic"``.
    table : DataFrame
        One row per number of attributes: ``n_attributes``, ``loglik``, ``n_params``, ``aic``,
        ``bic``, ``converged`` and ``selected``.
    q_matrices : dict of int to DataFrame
        Q-matrix compared for every number of attributes.
    """

    n_attributes: int
    criterion: str
    table: pd.DataFrame
    q_matrices: dict[int, pd.DataFrame]


def _responses(
    data: Any, item_names: Sequence[str] | None
) -> tuple[np.ndarray, np.ndarray, Sequence[str] | None]:
    data = frame_to_pandas(data)
    if isinstance(data, pd.DataFrame):
        names: Sequence[str] | None = [str(column) for column in data.columns]
    else:
        names = item_names
    n_items = np.shape(data)[1] if np.ndim(data) == 2 else 0
    if n_items == 0:
        raise SpecificationError("data must have persons as rows and items as columns.")
    spec = Model.uniform(DINA(), q_matrix=np.ones((n_items, 1), dtype=int), items=names)
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    return responses, observed, names


def _correlation(responses: np.ndarray, observed: np.ndarray, kind: str) -> np.ndarray:
    if kind == "tetrachoric":
        return _factor.tetrachoric(responses, observed)
    return _factor.pearson(responses, observed)


def parallel_analysis(
    data: Any,
    *,
    seed: int,
    n_replications: int = 100,
    correlation: Correlation = "pearson",
    quantile: float | None = None,
    item_names: Sequence[str] | None = None,
) -> ParallelAnalysis:
    r"""Suggest the number of attributes by parallel analysis (Horn, 1965).

    The eigenvalues :math:`e_1 \ge e_2 \ge \dots` of the correlation matrix of the items are
    compared with those of data sets in which the responses of every item are permuted over
    the persons independently, which keeps the proportions correct and removes the
    association (Buja & Eyuboglu, 1992). The suggestion is the number of leading eigenvalues
    above the mean (or the ``quantile``) of the permuted ones: the :math:`m` with :math:`e_1 >
    \bar e_1, \dots, e_m > \bar e_m` and :math:`e_{m+1} \le \bar e_{m+1}`. For the number of
    attributes of diagnostic classification models, Nájera, Abad & Sorrel (2021) recommend
    principal components of the Pearson correlations with the mean.

    The permutations are random: the reference eigenvalues depend on ``seed`` and are the
    same for the same ``seed``.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing (pairwise deletion).
    seed : int
        Seed of the permutations.
    n_replications : int
        Number of permuted data sets.
    correlation : {"pearson", "tetrachoric"}
    quantile : float, optional
        Quantile of the permuted eigenvalues in (0, 1), for example 0.95; default: their mean.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.

    Returns
    -------
    ParallelAnalysis

    Raises
    ------
    SpecificationError
        If an argument is invalid.
    """
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise SpecificationError(f"seed must be an integer, got {seed!r}.")
    if correlation not in get_args(Correlation):
        raise SpecificationError(
            f"Unknown correlation={correlation!r}; use 'pearson' or 'tetrachoric'."
        )
    if n_replications < 1:
        raise SpecificationError(f"n_replications must be at least 1, got {n_replications}.")
    if quantile is not None and not 0.0 < quantile < 1.0:
        raise SpecificationError(f"quantile must be in (0, 1), got {quantile}.")
    responses, observed, _ = _responses(data, item_names)

    def eigenvalues(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        values: np.ndarray = np.linalg.eigvalsh(_correlation(x, w, correlation))[::-1]
        return values

    observed_values = eigenvalues(responses, observed)
    rng = np.random.default_rng(seed)
    permuted = np.empty((n_replications, responses.shape[1]))
    for replication in range(n_replications):
        order = rng.permuted(
            np.tile(np.arange(len(responses))[:, None], (1, responses.shape[1])), axis=0
        )
        permuted[replication] = eigenvalues(
            np.take_along_axis(responses, order, axis=0),
            np.take_along_axis(observed, order, axis=0),
        )
    reference = (
        permuted.mean(axis=0) if quantile is None else np.quantile(permuted, quantile, axis=0)
    )
    below = np.flatnonzero(observed_values <= reference)
    n_attributes = int(below[0]) if len(below) else len(reference)
    return ParallelAnalysis(
        n_attributes=n_attributes,
        eigenvalues=pd.DataFrame(
            {
                "component": np.arange(1, len(reference) + 1),
                "data": observed_values,
                "reference": reference,
            }
        ),
    )


def compare_n_attributes(
    data: Any,
    *,
    candidates: Iterable[int] = range(1, 8),
    criterion: InformationCriterion = "aic",
    q_method: FactorLoading | None = None,
    validation: QValidationMethod | None = "pvaf",
    item_model: ItemModel | None = None,
    method: EM | None = None,
    item_names: Sequence[str] | None = None,
) -> AttributeNumberComparison:
    r"""Suggest the number of attributes by comparing the fit of models.

    For every number of attributes the Q-matrix is estimated from the factor loadings
    (:class:`flexpydcm.FactorLoading`) and, unless ``validation`` is None, replaced by the
    suggestion of that method from a G-DINA fit (:meth:`flexpydcm.FitResult.validate_q_matrix`,
    applied once); the model with that Q-matrix is fitted, and the number with the smallest
    information criterion is suggested (Nájera, Abad & Sorrel, 2021, who validate with the Hull
    method and recommend the AIC).

    The suggestion is not more than a comparison of these particular Q-matrices. An item that
    requires several attributes together (:math:`\\alpha_1\\alpha_2 = 1`, as in the DINA model)
    is described almost as well by one more attribute, with fewer G-DINA parameters, so with
    the default ``GDINA()`` such data may favour too many attributes whichever ``validation``
    is used; compare with :func:`parallel_analysis` and inspect ``q_matrices``.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing.
    candidates : iterable of int
        Numbers of attributes to compare.
    criterion : {"aic", "bic"}
    q_method : FactorLoading, optional
        Settings of the Q-matrix estimation; default ``FactorLoading()``.
    validation : {"pvaf", "stepwise_wald", "hull"}, optional
        Method that validates every estimated Q-matrix once (not with one attribute); None
        compares the estimated Q-matrices as they are.
    item_model : ItemModel, optional
        Item model of every item; default ``GDINA()``.
    method : EM, optional
        Estimation settings of the model; default ``EM()``.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.

    Returns
    -------
    AttributeNumberComparison

    Raises
    ------
    PrecisionError
        If ``jax_enable_x64`` is disabled.
    SpecificationError
        If an argument is invalid.
    """
    check_x64()
    if criterion not in get_args(InformationCriterion):
        raise SpecificationError(f"Unknown criterion={criterion!r}; use 'aic' or 'bic'.")
    if validation is not None and validation not in get_args(QValidationMethod):
        raise SpecificationError(
            f"Unknown validation={validation!r}; use 'pvaf', 'stepwise_wald', 'hull' or None."
        )
    numbers = sorted({int(number) for number in candidates})
    if not numbers or numbers[0] < 1:
        raise SpecificationError("candidates must be positive numbers of attributes.")
    q_method = FactorLoading() if q_method is None else q_method
    if not isinstance(q_method, FactorLoading):
        raise SpecificationError(f"q_method must be FactorLoading, got {type(q_method).__name__}.")
    item_model = GDINA() if item_model is None else item_model
    method = EM() if method is None else method
    rows, q_matrices = [], {}
    for number in numbers:
        estimate = estimate_q_matrix(
            data, n_attributes=number, method=q_method, item_names=item_names
        )
        q_matrix = estimate.q_matrix
        if validation is not None and number > 1:
            saturated = fit(
                Model.uniform(GDINA(), q_matrix=q_matrix),
                data,
                method=method,
                se=None,
                item_names=item_names,
            )
            q_matrix = saturated.validate_q_matrix(
                data, method=validation, item_names=item_names
            ).q_matrix
        q_matrices[number] = q_matrix
        result = fit(
            Model.uniform(item_model, q_matrix=q_matrix),
            data,
            method=method,
            se=None,
            item_names=item_names,
        )
        rows.append(
            {
                "n_attributes": number,
                "loglik": result.loglik,
                "n_params": result.n_params,
                "aic": result.aic,
                "bic": result.bic,
                "converged": result.converged,
            }
        )
    table = pd.DataFrame(rows)
    selected = int(np.argmin(table[criterion].to_numpy()))
    table["selected"] = table.index == selected
    return AttributeNumberComparison(
        n_attributes=numbers[selected], criterion=criterion, table=table, q_matrices=q_matrices
    )
