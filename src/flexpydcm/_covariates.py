r"""Person covariates of the structural model: design and data (Shell layer).

A model with :meth:`flexpydcm.Model.with_covariates` gives every person :math:`i` its own class
proportions through the covariates :math:`z_i = (1, x_i)`. Both supported forms are linear in
one coefficient matrix :math:`B` of shape (E, p + 1) on the log scale,

.. math::

    \log\pi_{ic} = D_c B z_i - \log\sum_{c'} \exp(D_{c'} B z_i),

with an effect design :math:`D` of shape (L, E): the identity for the saturated distribution
(multinomial logit) and the log-linear design for ``LogLinear`` and ``Independent``. Entries of
:math:`B` that are not free are 0: the row of the reference class of the multinomial logit, and
the covariate columns of the interactions of the log-linear model. See
:func:`flexpydcm._core.regression_log_priors`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core
from flexpydcm._design import Design, pattern_labels
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

__all__ = [
    "INTERCEPT",
    "CovariateDesign",
    "covariate_design",
    "covariate_frame",
    "prepare_covariates",
]

INTERCEPT = "(intercept)"
"""Name of the constant column of the covariates in the result tables."""


@dataclass(frozen=True, eq=False)
class CovariateDesign:
    """Effect design and free coefficients of a structural model with covariates.

    Attributes
    ----------
    covariate_names : tuple of str
        Covariates, without the intercept.
    effects : ndarray, shape (n_classes, n_effects)
        Effect design :math:`D`.
    effect_names : tuple of str
        Name of every effect (row of :math:`B`).
    free : ndarray of bool, shape (n_effects, n_covariates + 1)
        Free entries of :math:`B`; column 0 is the intercept.
    reference : int or None
        Reference class of the multinomial logit (saturated distribution); ``None`` for the
        log-linear model.
    """

    covariate_names: tuple[str, ...]
    effects: np.ndarray
    effect_names: tuple[str, ...]
    free: np.ndarray
    reference: int | None

    @property
    def free_index(self) -> np.ndarray:
        """Indices of the free entries in the row-major flattened :math:`B`."""
        return np.flatnonzero(self.free.ravel())

    @property
    def n_free(self) -> int:
        """Number of free coefficients."""
        return int(self.free.sum())

    @property
    def labels(self) -> tuple[list[str], list[str]]:
        """Effect and covariate name of every free coefficient, in the order of the vector."""
        rows, columns = np.nonzero(self.free)
        covariates = (INTERCEPT, *self.covariate_names)
        return [self.effect_names[r] for r in rows], [covariates[c] for c in columns]

    def coefficients(self, free: np.ndarray) -> np.ndarray:
        """Return the full coefficient matrix :math:`B` of the free coefficients."""
        matrix = np.zeros(self.free.size)
        matrix[self.free_index] = free
        return matrix.reshape(self.free.shape)

    def regression(self, covariates: np.ndarray) -> _core.Regression:
        """Bundle the covariate matrix (with its constant column) for the kernels."""
        return _core.Regression(
            covariates=jnp.asarray(covariates),
            effects=jnp.asarray(self.effects),
            free_index=jnp.asarray(self.free_index),
        )

    def log_priors(self, free: np.ndarray, covariates: np.ndarray, class_mask: np.ndarray) -> Any:
        r"""Return :math:`\log\pi_{ic}` of persons with ``covariates``, shape (N, L)."""
        return np.asarray(
            _core.regression_log_priors(
                jnp.asarray(free), self.regression(covariates), jnp.asarray(class_mask)
            )
        )

    def start(self, latent_params: np.ndarray) -> np.ndarray:
        """Return starting coefficients: intercepts from a model without covariates, slopes 0.

        ``latent_params`` are the latent parameters of the model without covariates (log class
        proportions for the saturated distribution).
        """
        intercepts = np.asarray(latent_params, dtype=float)
        if self.reference is not None:
            intercepts = intercepts - intercepts[self.reference]
        matrix = np.zeros(self.free.shape)
        matrix[:, 0] = np.where(np.isfinite(intercepts), intercepts, 0.0)
        start: np.ndarray = matrix.ravel()[self.free_index]
        return start


def covariate_design(spec: Model, design: Design) -> CovariateDesign:
    """Build the effect design of a model with covariates (:meth:`Model.with_covariates`)."""
    n_columns = len(spec.covariate_names) + 1
    if design.latent_kind == "saturated":
        L = len(design.class_mask)
        labels = pattern_labels(design.patterns)
        reference = 0  # the pattern of no mastered attribute, permitted by every hierarchy
        free = np.zeros((L, n_columns), dtype=bool)
        free[design.class_mask & (np.arange(L) != reference)] = True
        return CovariateDesign(
            covariate_names=spec.covariate_names,
            effects=np.eye(L),
            effect_names=tuple(f"log({label}/{labels[reference]})" for label in labels),
            free=free,
            reference=reference,
        )
    if design.latent_kind != "log_linear":
        raise SpecificationError(
            "Covariates are available for the Saturated, Independent and LogLinear latent "
            "distributions yet."
        )
    effects = design.latent_design
    free = np.zeros((effects.shape[1], n_columns), dtype=bool)
    free[:, 0] = True
    free[: spec.n_attributes, 1:] = True  # the main effects come first (see _design)
    return CovariateDesign(
        covariate_names=spec.covariate_names,
        effects=effects,
        effect_names=design.latent_param_names,
        free=free,
        reference=None,
    )


def prepare_covariates(
    spec: Model,
    covariates: Any,
    n_persons: int,
    *,
    index: pd.Index | None = None,
    full_rank: bool = True,
) -> np.ndarray:
    """Return the covariate matrix with a leading constant column, shape (N, p + 1).

    Parameters
    ----------
    spec : Model
        Model specification; its :attr:`Model.covariate_names` select the columns.
    covariates : DataFrame or None
        One row per person, in the order of the responses; columns named by the model's
        covariates (others are ignored). Numeric or boolean, without missing values.
    n_persons : int
        Number of persons in the response data.
    index : Index, optional
        Row labels of the response data; when given, a ``covariates`` table must have the same.
    full_rank : bool
        Require that the constant and the covariates are linearly independent (needed to
        estimate their coefficients, not to score persons with estimated ones).

    Raises
    ------
    SpecificationError
        If ``covariates`` is missing or given when it should not be, lacks a covariate, has
        the wrong rows, non-numeric or missing values, or (with ``full_rank``) collinear
        columns.
    """
    names = spec.covariate_names
    if not names:
        if covariates is not None:
            raise SpecificationError(
                "covariates are given, but the model has none; use with_covariates()."
            )
        return np.ones((n_persons, 1))
    if covariates is None:
        raise SpecificationError(
            f"The model has covariates ({', '.join(names)}); give them with covariates=, a "
            "DataFrame with one row per person."
        )
    if not isinstance(covariates, pd.DataFrame):
        raise SpecificationError(
            f"covariates must be a DataFrame, got {type(covariates).__name__}."
        )
    frame = covariates.set_axis(covariates.columns.astype(str), axis=1)
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise SpecificationError(f"covariates lacks the columns {', '.join(missing)}.")
    if len(frame) != n_persons:
        raise SpecificationError(
            f"covariates has {len(frame)} rows, but the data have {n_persons} persons."
        )
    if index is not None and not frame.index.equals(index):
        raise SpecificationError(
            "The rows of covariates must have the same index as the responses, in the same order."
        )
    selected = frame[list(names)]
    non_numeric = [
        name
        for name in names
        if not (
            pd.api.types.is_numeric_dtype(selected[name])
            or pd.api.types.is_bool_dtype(selected[name])
        )
    ]
    if non_numeric:
        raise SpecificationError(
            f"Covariates must be numeric or boolean; code {', '.join(non_numeric)} as numbers "
            "(for example with pandas.get_dummies)."
        )
    values = selected.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        bad = [names[k] for k in np.flatnonzero(~np.isfinite(values).all(axis=0))]
        raise SpecificationError(
            f"Covariates must not be missing or infinite; not so for {', '.join(bad)}."
        )
    matrix = np.column_stack([np.ones(n_persons), values])
    if full_rank and np.linalg.matrix_rank(matrix) < matrix.shape[1]:
        raise SpecificationError(
            "The covariates are collinear with each other or with the intercept (for example "
            "a constant column); their coefficients are not identified."
        )
    return matrix


def covariate_frame(
    covariate: CovariateDesign, estimates: np.ndarray, se: np.ndarray
) -> pd.DataFrame:
    """Table of the structural coefficients: ``param``, ``covariate``, ``estimate``, ``se``."""
    params, covariates = covariate.labels
    return pd.DataFrame(
        {
            "param": params,
            "covariate": covariates,
            "estimate": np.asarray(estimates, dtype=float),
            "se": np.asarray(se, dtype=float),
        }
    )
