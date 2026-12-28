r"""Free-parameter vector of a fitted model (Shell layer).

The marginal likelihood is a function of the padded item parameters :math:`\delta` and the log
class proportions :math:`\log\pi`. Standard errors and the statistics built on them need it as a
function of one vector :math:`\theta` of free parameters instead:

.. math::

    \theta = (\delta_{\text{free}}, \lambda)

where :math:`\delta_{\text{free}}` are the item parameters not removed by padding, in the row
order of ``FitResult.parameters`` (with fixed and equal item parameters, the free parameters
:math:`\phi` of :math:`\delta = A\phi + b`: a fixed parameter is not in :math:`\theta`, and
equal parameters appear once, at the first of them), and :math:`\lambda` are the parameters
of the latent distribution. For ``Saturated`` :math:`\lambda_c = \log(\pi_c / \pi_r)` are the
log-odds of the permitted classes against a reference class :math:`r` (the largest estimated
class), so that :math:`\pi = \operatorname{softmax}(0, \lambda)` needs no constraint. For the other
distributions :math:`\lambda` are the parameters reported in ``FitResult.latent``. In a
multiple-group model :math:`\lambda` holds one such block per group, in group order, and every
group has its own reference class; with a common ability
(:meth:`flexpydcm.Model.with_common_ability`) the shared intercepts and slopes, then the mean and
the log standard deviation of the ability of every group but the reference. With covariates
(:meth:`flexpydcm.Model.with_covariates`) :math:`\lambda` are the free structural coefficients of
:class:`~flexpydcm._covariates.CovariateDesign`, in the rows of ``FitResult.latent``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpydcm import _core
from flexpydcm._covariates import CovariateDesign
from flexpydcm._design import Design, pattern_labels

__all__ = ["FreeParameterization"]


@dataclass(frozen=True, eq=False)
class FreeParameterization:
    """Map between the free-parameter vector and the padded kernel parameters.

    Build it with :meth:`from_estimates`; the reference classes of the saturated distribution
    are fixed at construction.

    Attributes
    ----------
    design : Design
        Compiled design of the model.
    references : ndarray of int, shape (n_groups,)
        Reference class of the saturated distribution of every group (empty if not saturated).
    others : ndarray of int, shape (n_groups, n_permitted - 1)
        Permitted classes other than the reference of every group, in class order (no columns
        if not saturated).
    covariates : CovariateDesign or None
        Structural model with covariates, whose free coefficients are the latent parameters.
    """

    design: Design
    references: np.ndarray
    others: np.ndarray
    covariates: CovariateDesign | None = None

    @classmethod
    def with_covariates(cls, design: Design, covariates: CovariateDesign) -> FreeParameterization:
        """Parameterization of a structural model with covariates."""
        return cls(
            design=design,
            references=np.zeros(0, dtype=int),
            others=np.zeros((1, 0), dtype=int),
            covariates=covariates,
        )

    @classmethod
    def from_estimates(cls, design: Design, latent_params: np.ndarray) -> FreeParameterization:
        """Choose the reference classes from estimated latent parameters.

        ``latent_params`` has one row per group (shape (n_groups, ...)). For the saturated
        distribution the rows are log class proportions and the largest class of each group
        becomes its reference.
        """
        latent_params = np.atleast_2d(latent_params)
        n_groups = design.n_groups
        if design.latent_kind != "saturated":
            return cls(
                design=design,
                references=np.zeros(0, dtype=int),
                others=np.zeros((n_groups, 0), dtype=int),
            )
        references = np.argmax(latent_params, axis=1)
        permitted = np.flatnonzero(design.class_mask)
        others = np.array([permitted[permitted != reference] for reference in references])
        return cls(design=design, references=references, others=others.reshape(n_groups, -1))

    @classmethod
    def from_probabilities(
        cls, design: Design, item_class_probs: np.ndarray, class_probs: np.ndarray
    ) -> tuple[FreeParameterization, np.ndarray]:
        r"""Free parameters of a saturated-latent model given by its probabilities.

        The item parameters solve :math:`g(P_j) = M_j \delta_j` by least squares,
        :math:`\delta_j = M_j^{+} g(P_j)`, exact when :math:`P_j` follows the item model. Used
        to evaluate statistics at estimates from other software.

        Parameters
        ----------
        design : Design
            Compiled design; its latent distribution must be saturated.
        item_class_probs : ndarray, shape (n_items, n_classes)
        class_probs : ndarray, shape (n_classes,) or (n_groups, n_classes)

        Returns
        -------
        parameterization : FreeParameterization
        theta : ndarray
        """
        if design.latent_kind != "saturated":
            raise ValueError("from_probabilities needs the saturated latent distribution.")
        eta = np.asarray(
            _core._link(jnp.asarray(item_class_probs), jnp.asarray(design.link_id)[:, None])
        )
        delta = np.einsum("jpl,jl->jp", design.M_pinv, eta)
        with np.errstate(divide="ignore"):
            log_class_probs = np.log(np.atleast_2d(np.asarray(class_probs, dtype=float)))
        parameterization = cls.from_estimates(design, log_class_probs)
        return parameterization, parameterization.pack(delta, log_class_probs)

    @property
    def saturated(self) -> bool:
        """Whether the latent distribution is saturated, without covariates."""
        return self.design.latent_kind == "saturated" and self.covariates is None

    @property
    def free(self) -> tuple[np.ndarray, np.ndarray]:
        """Indices of the free item parameters in the padded (n_items, n_params) array.

        With equal parameters, the first of each tied set.
        """
        entries = self.design.free_entries
        return entries[:, 0], entries[:, 1]

    @property
    def n_item_params(self) -> int:
        """Number of free item parameters."""
        return self.design.n_free_item_params

    @property
    def n_params(self) -> int:
        """Length of the free-parameter vector."""
        if self.covariates is not None:
            return self.n_item_params + self.covariates.n_free
        return self.n_item_params + self.design.n_free_latent_params

    def pack(self, delta: np.ndarray, latent_params: np.ndarray) -> np.ndarray:
        """Return the free-parameter vector of padded item and latent parameters.

        ``latent_params`` has one row per group (with covariates: the free coefficients).
        Saturated log proportions below
        ``log(MIN_CLASS_PROBABILITY)`` are raised to it, so that classes estimated empty keep a
        finite log-odds.
        """
        latent_params = np.atleast_2d(latent_params)
        if self.covariates is not None:
            latent = latent_params
        elif self.saturated:
            floor = np.log(_core.MIN_CLASS_PROBABILITY)
            rows = np.arange(len(self.references))[:, None]
            latent = (
                np.maximum(latent_params[rows, self.others], floor)
                - latent_params[rows[:, 0], self.references][:, None]
            )
        else:
            latent = latent_params[self.design.free_latent_entries]
        return np.concatenate([np.asarray(delta)[self.free], np.ravel(latent)])

    def unpack(self, theta: Array, problem: _core.Problem) -> tuple[Array, Array]:
        """Return the padded item parameters and the log class proportions.

        A pure function of ``theta``, differentiable with JAX.

        Returns
        -------
        delta : Array, shape (n_items, n_params)
        log_class_probs : Array, shape (n_classes,), or (n_groups, n_classes) for a
            multiple-group model, or (n_persons, n_classes) with covariates
        """
        n_items = self.n_item_params
        design = self.design
        n_groups = design.n_groups
        delta = _core.constrained_delta(
            theta[:n_items], jnp.asarray(design.item_map), jnp.asarray(design.item_offset)
        )
        if self.covariates is not None:
            if problem.regression is None:
                raise ValueError("The problem has no covariates.")
            return delta, _core.covariate_log_priors(self.covariates.kind, theta[n_items:], problem)
        latent = (
            theta[n_items:].reshape(n_groups, -1)
            if problem.latent_map is None
            else problem.latent_map @ theta[n_items:]
        )
        if self.saturated:
            rows = jnp.arange(n_groups)[:, None]
            log_odds = (
                jnp.zeros((n_groups, len(design.class_mask))).at[rows, self.others].set(latent)
            )
            log_class_probs = jax.nn.log_softmax(
                jnp.where(problem.class_mask, log_odds, -jnp.inf), axis=1
            )
        else:
            log_class_probs = _core.group_latent_log_probs(design.latent_kind, latent, problem)
        return delta, log_class_probs if design.group_names else log_class_probs[0]

    def log_likelihood(
        self, theta: Array, problem: _core.Problem, bound: float, *, complete: bool = False
    ) -> Array:
        """Marginal log-likelihood as a function of the free-parameter vector.

        ``complete`` asserts that no response is missing (see :func:`_core.class_posterior`).
        """
        delta, log_class_probs = self.unpack(theta, problem)
        return _core.marginal_loglik(delta, log_class_probs, problem, bound, complete=complete)

    def person_log_likelihoods(
        self, theta: Array, problem: _core.Problem, bound: float, *, complete: bool = False
    ) -> Array:
        """Marginal log-likelihood of each person, shape (n_persons,)."""
        delta, log_class_probs = self.unpack(theta, problem)
        return _core.person_logliks(delta, log_class_probs, problem, bound, complete=complete)

    def frame(self, theta: np.ndarray) -> pd.DataFrame:
        """Describe the free-parameter vector: columns ``block``, ``item``, ``param``, ``estimate``.

        Saturated log-odds are named ``log(<class>/<reference>)`` with the attribute patterns of
        the two classes, e.g. ``log(101/000)``. A multiple-group model has a ``group`` column
        after ``item``: the group of a latent parameter or of an item freed across groups,
        ``None`` for a shared item or latent parameter.
        """
        item_index, param_index = self.free
        design = self.design
        if self.covariates is not None:
            latent_names = self.covariates.parameter_names
        elif self.saturated:
            labels = pattern_labels(design.patterns)
            latent_names = [
                f"log({labels[c]}/{labels[reference]})"
                for reference, others in zip(self.references, self.others, strict=True)
                for c in others
            ]
        else:
            latent_names = [name for _, name in design.free_latent_labels]
        n_latent = len(latent_names)
        columns: dict[str, Any] = {
            "block": ["item"] * len(item_index) + ["latent"] * n_latent,
            "item": [design.item_rows[j][0] for j in item_index] + [None] * n_latent,
        }
        if design.sequential:
            columns["step"] = [int(design.item_step[j]) for j in item_index] + [None] * n_latent
        if design.group_names:
            if self.saturated:
                per_group = n_latent // design.n_groups
                latent_groups: list[str | None] = [
                    name for name in design.group_names for _ in range(per_group)
                ]
            else:
                latent_groups = [group for group, _ in design.free_latent_labels]
            columns["group"] = [design.item_rows[j][1] for j in item_index] + latent_groups
        columns["param"] = [
            design.param_names[j][p] for j, p in zip(item_index, param_index, strict=True)
        ] + latent_names
        return pd.DataFrame({**columns, "estimate": np.asarray(theta, dtype=float)})
