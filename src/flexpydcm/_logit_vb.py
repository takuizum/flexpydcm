r"""Variational Bayes with normal priors on the logit scale (LLM, log-linear CDM), and its result.

Every item is a Bayesian logistic regression on its effects given the persons' classes, so
Pólya-Gamma augmentation makes the updates closed form. An item is a single branch of the
stick-breaking form of the MC-rDINA model, so the kernel is shared
(:func:`flexpydcm._core.utility_cavi`). Nothing here depends on the structure of an item: the
effects enter only through the design rows of its groups (:func:`group_rows`).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import expit

from flexpydcm import _core
from flexpydcm._design import Design, starting_delta
from flexpydcm._json import JSONResult
from flexpydcm._report import run_reported
from flexpydcm._tables import parameter_frame
from flexpydcm._unsupported import VB_RESULT, ExplainsUnsupported
from flexpydcm.errors import SpecificationError
from flexpydcm.latent import Saturated
from flexpydcm.method import VB
from flexpydcm.model import Model
from flexpydcm.result import _BaseResult

__all__ = ["LogitVBFitResult"]

_utility_cavi = jax.jit(_core.utility_cavi, static_argnames=("on_iteration",))

START_VARIANCE = 0.1
"""Starting posterior variance of the parameters."""
N_NODES = 61
"""Gauss-Hermite nodes for the posterior moments of the success probabilities."""


def needs_logit_vb(design: Design, method: VB) -> bool:
    """Whether the items get normal priors on the logit scale.

    Always if an item is additive on that scale, as no Beta prior is conjugate then; for items
    with a success probability of their own in every group with ``logit_prior="normal"`` only. (An
    LLM item that requires one attribute is of the second kind.)
    """
    is_logit = np.array([link == "logit" for link in design.links])
    if method.logit_prior == "normal":
        return bool(is_logit.any())
    return bool((is_logit & ~design.closed_form).any())


def _check_supported(spec: Model, method: VB) -> None:
    """Raise unless the model is one that :func:`fit_logit_items` estimates."""
    others = sorted(
        {
            f"{type(model).__name__} with link={model.link!r}"
            for _, model in spec.items
            if model.link != "logit"
        }
    )
    if others:
        raise SpecificationError(
            "VB does not support items with normal priors on the logit scale (LLM, or "
            "GDINA(link='logit') with logit_prior='normal') together with other items yet, got "
            f"{', '.join(others)}."
        )
    if method.logit_prior == "beta" and any(m.structure != "additive" for _, m in spec.items):
        raise SpecificationError(
            "VB does not support LLM items together with items that have a Beta prior; use "
            "VB(logit_prior='normal') for normal priors on all of them."
        )
    if spec.groups is not None:
        raise SpecificationError(
            "VB does not support multiple groups with normal priors on the logit scale (LLM "
            "items, or logit_prior='normal') yet; use EM."
        )
    if not isinstance(spec.latent, Saturated):
        raise SpecificationError(
            f"VB supports the Saturated latent distribution only, got {type(spec.latent).__name__}."
        )
    if method.track:
        raise SpecificationError(
            "VB(track=True) does not support normal priors on the logit scale (LLM items, or "
            "logit_prior='normal') yet."
        )


def group_rows(design: Design) -> np.ndarray:
    r"""Design rows :math:`x_{jg}` of the groups of every item, shape (J, G, P), zero-padded.

    :math:`\operatorname{logit} P(X_j = 1 \mid g) = x_{jg}^\top\delta_j`; all classes of a
    group have the same row of ``design.M``.
    """
    first = design.H.argmax(axis=1)  # (J, G)
    rows = np.take_along_axis(design.M, first[:, :, None], axis=1)
    has_class = design.H.any(axis=1)
    padded: np.ndarray = np.where(has_class[:, :, None] & design.mask[:, None, :], rows, 0.0)
    return padded


def success_moments(
    mean: np.ndarray, cov: np.ndarray, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Posterior mean and variance of the success probability of every group, each (J, G).

    Moments of :math:`\sigma(\psi_{jg})` with :math:`\psi_{jg} \sim
    \mathcal{N}(x_{jg}^\top m_j,\; x_{jg}^\top V_j x_{jg})`, by Gauss-Hermite quadrature.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(N_NODES)
    weights = weights / weights.sum()
    center = np.einsum("jgp,jp->jg", rows, mean)
    variance = np.einsum("jgp,jpq,jgq->jg", rows, cov, rows)
    probs = expit(center[..., None] + np.sqrt(np.maximum(variance, 0.0))[..., None] * nodes)
    first = probs @ weights
    return first, ((probs - first[..., None]) ** 2) @ weights


def fit_logit_items(
    spec: Model, design: Design, problem: _core.Problem, method: VB, *, progress: bool = False
) -> LogitVBFitResult:
    r"""Estimate a model of items with the logit link and normal priors by variational Bayes.

    With :math:`\delta_j \sim \mathcal{N}(m_0, \mathrm{diag}(\lambda_0)^{-1})`,
    :math:`\pi \sim \mathrm{Dir}(\alpha_0)` and a Pólya-Gamma variable
    :math:`\omega_{ij} \sim \mathrm{PG}(1, 0)` per response (Polson, Scott & Windle, 2013),
    the posterior is approximated by
    :math:`q(\pi)\prod_j q(\delta_j)\prod_i q(z_i)\prod_j q(\omega_{ij} \mid z_i)`. The
    optimal factors are, with :math:`\mu_{jg} = x_{jg}^\top m_j`,
    :math:`c_{jg}^2 = \mu_{jg}^2 + x_{jg}^\top V_j x_{jg}` and
    :math:`\bar\omega_{jg} = \tanh(c_{jg}/2)/(2c_{jg})`,

    .. math::

        q(\omega_{ij} \mid z_i \in g) &= \mathrm{PG}(1, c_{jg}), \\
        q(z_i = l) &\propto \exp\Bigl\{E[\log\pi_l] + \sum_j
            \bigl[(x_{ij} - \tfrac12)\mu_{jg(l)} - \log 2 - \log\cosh(c_{jg(l)}/2)\bigr]\Bigr\}, \\
        V_j^{-1} &= \mathrm{diag}(\lambda_0)
            + \sum_g N_{jg}\,\bar\omega_{jg}\,x_{jg}x_{jg}^\top, \\
        m_j &= V_j\Bigl(\mathrm{diag}(\lambda_0)m_0
            + \sum_g (R_{jg} - \tfrac12 N_{jg})\,x_{jg}\Bigr),

    where :math:`N_{jg}` and :math:`R_{jg}` are the expected numbers of persons of group
    :math:`g` who answer and who solve item :math:`j`. Integrating out the Pólya-Gamma variables
    gives the bound of Jaakkola & Jordan (2000) (Durante & Rigon, 2019), which Wang, Zhang & Lu
    (2025) use for the saturated log-linear CDM, with other priors. In
    :func:`flexpydcm._core.utility_cavi` a step succeeds with probability :math:`\sigma(-\psi)`,
    hence the negative design.
    """
    _check_supported(spec, method)
    class_mask = design.class_mask
    n_items, n_params = design.mask.shape
    n_persons = int(problem.X.shape[0])
    rows = group_rows(design)
    is_intercept = np.arange(n_params) == 0
    intercept, effect = method.intercept_prior, method.effect_prior
    prior_mean = np.where(
        design.mask, np.where(is_intercept, float(intercept.mean), float(effect.mean)), 0.0
    )
    prior_sd = np.where(
        design.mask, np.where(is_intercept, float(intercept.sd), float(effect.sd)), 1.0
    )
    start_variance = np.where(design.mask, START_VARIANCE, 1.0)
    prior_dirichlet = np.where(class_mask, float(method.class_prior.concentration), 0.0)
    arrays = (jnp.asarray(-rows), jnp.zeros(n_items), jnp.arange(n_items))
    out = run_reported(
        "VB",
        lambda on_iteration: _utility_cavi(
            problem.X,
            problem.W,
            problem.H,
            problem.class_mask,
            *arrays,
            jnp.asarray(starting_delta(design)),
            jnp.asarray(np.stack([np.diag(v) for v in start_variance])),
            jnp.asarray(prior_dirichlet + class_mask * n_persons / class_mask.sum()),
            prior_mean=jnp.asarray(prior_mean),
            prior_precision=jnp.asarray(1 / prior_sd**2),
            prior_dirichlet=jnp.asarray(prior_dirichlet),
            tol=method.tol,
            max_iter=method.max_iter,
            on_iteration=on_iteration,
        ),
        objective="ELBO",
        value_of=lambda out: out.elbo,
        max_iter=method.max_iter,
        tol=method.tol,
        progress=progress,
    )
    mean, cov, dirichlet = np.asarray(out.mean), np.asarray(out.cov), np.asarray(out.dirichlet)
    expected_logs = _core.utility_expected_logs(
        out.mean, out.cov, out.dirichlet, *arrays, problem.H, problem.class_mask
    )
    return LogitVBFitResult(
        spec=spec,
        item_class_probs=np.einsum("jg,jlg->jl", success_moments(mean, cov, rows)[0], design.H),
        class_probs=dirichlet / dirichlet.sum(),
        posterior=np.asarray(out.posterior),
        n_persons=n_persons,
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        elbo=float(out.elbo),
        mean=mean,
        cov=cov,
        dirichlet=dirichlet,
        _design=design,
        _expected_logs=tuple(np.asarray(values) for values in expected_logs),  # type: ignore[arg-type]
    )


@dataclass(frozen=True, eq=False, repr=False)
class LogitVBFitResult(ExplainsUnsupported, JSONResult, _BaseResult):
    """Result of variational Bayes with normal priors on the logit scale (LLM, log-linear CDM).

    The posterior of every item's parameters is normal, that of the class proportions Dirichlet.
    ``item_class_probs`` and ``class_probs`` are posterior means. Scoring (:meth:`score`) uses the
    variational bounds of the expected log probabilities, as the class update of the fit does.
    """

    _unsupported = VB_RESULT

    elbo: float
    """Evidence lower bound, a lower bound of the log marginal likelihood."""
    mean: np.ndarray
    """Posterior means of the parameters of every item, shape (n_items, P), zero-padded in
    the order of :attr:`parameters`."""
    cov: np.ndarray
    """Posterior covariances of the parameters of every item, shape (n_items, P, P)."""
    dirichlet: np.ndarray
    """Parameters of the Dirichlet posterior of the class proportions, shape (n_classes,)."""

    @property
    def parameters(self) -> pd.DataFrame:
        """Posterior of the item parameters on the logit scale.

        Columns ``item``, ``param`` (e.g. ``"intercept"``, ``"A1"``, ``"A1:A2"``), ``mean``
        and ``sd``.
        """
        sd = np.sqrt(np.diagonal(self.cov, axis1=1, axis2=2))
        return parameter_frame(self._design, {"mean": self.mean, "sd": sd})

    @property
    def item_probabilities(self) -> pd.DataFrame:
        """Posterior of the success probability for each reduced pattern of each item.

        Columns ``item``, ``pattern``, ``probability`` (posterior mean) and ``sd``.
        """
        design = self._design
        variance = success_moments(self.mean, self.cov, group_rows(design))[1]
        return self._per_reduced_pattern(
            {
                "probability": self.item_class_probs,
                "sd": np.sqrt(np.einsum("jg,jlg->jl", variance, design.H)),
            }
        )

    @property
    def classes(self) -> pd.DataFrame:
        """Posterior of the class proportions: ``pattern``, ``proportion`` (mean) and ``sd``."""
        mean, total = self.class_probs, self.dirichlet.sum()
        return super().classes.assign(sd=np.sqrt(mean * (1 - mean) / (total + 1)))

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        return "\n".join(
            [
                *self._header("Diagnostic classification model, variational Bayes"),
                f"  ELBO: {self.elbo:.4f}",
                self._prevalence_line(),
            ]
        )

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()
