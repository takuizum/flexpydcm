r"""Free-parameter vector of a fitted model (Shell layer).

The marginal likelihood is a function of the padded item parameters :math:`\delta` and the log
class proportions :math:`\log\pi`. Standard errors and the statistics built on them need it as a
function of one vector :math:`\theta` of free parameters instead:

.. math::

    \theta = (\delta_{\text{free}}, \lambda)

where :math:`\delta_{\text{free}}` are the item parameters not removed by padding, in the row
order of ``FitResult.parameters``, and :math:`\lambda` are the parameters of the latent
distribution. For ``Saturated`` :math:`\lambda_c = \log(\pi_c / \pi_r)` are the log-odds of the
permitted classes against a reference class :math:`r` (the largest estimated class), so that
:math:`\pi = \operatorname{softmax}(0, \lambda)` needs no constraint. For the other
distributions :math:`\lambda` are the parameters reported in ``FitResult.latent``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpydcm import _core
from flexpydcm._design import Design, pattern_labels

__all__ = ["FreeParameterization"]


@dataclass(frozen=True, eq=False)
class FreeParameterization:
    """Map between the free-parameter vector and the padded kernel parameters.

    Build it with :meth:`from_estimates`; the reference class of the saturated distribution is
    fixed at construction.

    Attributes
    ----------
    design : Design
        Compiled design of the model.
    reference : int
        Reference class of the saturated distribution (``-1`` for other distributions).
    others : ndarray of int
        Permitted classes other than the reference, in class order (empty if not saturated).
    """

    design: Design
    reference: int
    others: np.ndarray

    @classmethod
    def from_estimates(cls, design: Design, latent_params: np.ndarray) -> FreeParameterization:
        """Choose the reference class from estimated latent parameters.

        For the saturated distribution ``latent_params`` are log class proportions and the
        largest class becomes the reference.
        """
        if design.latent_kind != "saturated":
            return cls(design=design, reference=-1, others=np.zeros(0, dtype=int))
        reference = int(np.argmax(latent_params))
        others = np.array(
            [c for c in np.flatnonzero(design.class_mask) if c != reference], dtype=int
        )
        return cls(design=design, reference=reference, others=others)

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
        class_probs : ndarray, shape (n_classes,)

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
            log_class_probs = np.log(np.asarray(class_probs, dtype=float))
        parameterization = cls.from_estimates(design, log_class_probs)
        return parameterization, parameterization.pack(delta, log_class_probs)

    @property
    def saturated(self) -> bool:
        """Whether the latent distribution is saturated."""
        return self.design.latent_kind == "saturated"

    @property
    def free(self) -> tuple[np.ndarray, np.ndarray]:
        """Indices of the free item parameters in the padded (n_items, n_params) array."""
        item_index, param_index = np.nonzero(self.design.mask)
        return item_index, param_index

    @property
    def n_item_params(self) -> int:
        """Number of free item parameters."""
        return int(self.design.mask.sum())

    @property
    def n_params(self) -> int:
        """Length of the free-parameter vector."""
        return self.n_item_params + self.design.n_latent_params

    def pack(self, delta: np.ndarray, latent_params: np.ndarray) -> np.ndarray:
        """Return the free-parameter vector of padded item and latent parameters.

        Saturated log proportions below ``log(MIN_CLASS_PROBABILITY)`` are raised to it, so
        that classes estimated empty keep a finite log-odds.
        """
        if self.saturated:
            floor = np.log(_core.MIN_CLASS_PROBABILITY)
            latent = np.maximum(latent_params[self.others], floor) - latent_params[self.reference]
        else:
            latent = np.asarray(latent_params)
        return np.concatenate([np.asarray(delta)[self.free], latent])

    def unpack(self, theta: Array, problem: _core.Problem) -> tuple[Array, Array]:
        """Return the padded item parameters and the log class proportions.

        A pure function of ``theta``, differentiable with JAX.

        Returns
        -------
        delta : Array, shape (n_items, n_params)
        log_class_probs : Array, shape (n_classes,)
        """
        n_items = self.n_item_params
        delta = jnp.zeros(self.design.mask.shape).at[self.free].set(theta[:n_items])
        if self.saturated:
            log_odds = jnp.zeros(len(self.design.class_mask)).at[self.others].set(theta[n_items:])
            log_class_probs = jax.nn.log_softmax(jnp.where(problem.class_mask, log_odds, -jnp.inf))
        else:
            log_class_probs = _core.latent_log_probs(
                self.design.latent_kind, theta[n_items:], problem
            )
        return delta, log_class_probs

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

    def frame(self, item_names: tuple[str, ...], theta: np.ndarray) -> pd.DataFrame:
        """Describe the free-parameter vector: columns ``block``, ``item``, ``param``, ``estimate``.

        Saturated log-odds are named ``log(<class>/<reference>)`` with the attribute patterns of
        the two classes, e.g. ``log(101/000)``.
        """
        item_index, param_index = self.free
        design = self.design
        if self.saturated:
            labels = pattern_labels(design.patterns)
            latent_names = [f"log({labels[c]}/{labels[self.reference]})" for c in self.others]
        else:
            latent_names = list(design.latent_param_names)
        n_latent = len(latent_names)
        return pd.DataFrame(
            {
                "block": ["item"] * len(item_index) + ["latent"] * n_latent,
                "item": [item_names[j] for j in item_index] + [None] * n_latent,
                "param": [
                    design.param_names[j][p] for j, p in zip(item_index, param_index, strict=True)
                ]
                + latent_names,
                "estimate": np.asarray(theta, dtype=float),
            }
        )
