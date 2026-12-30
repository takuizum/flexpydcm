r"""Bayesian estimation of the MC-SDT model by Gibbs sampling (experimental).

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`fit_mc_sdt_gibbs` emits :class:`~flexpydcm.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import expit

from flexpydcm._precision import check_x64
from flexpydcm._progress import check_progress
from flexpydcm._report import stage
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import _arviz, _gibbs_mc_sdt
from flexpydcm.experimental._warnings import ExperimentalWarning
from flexpydcm.experimental.gibbs import (
    PolyaGammaMethod,
    check_count,
    check_polya_gamma,
    summarize,
    warn_high_rhat,
)
from flexpydcm.mc_sdt import _Design, _prepare
from flexpydcm.priors import BetaPrior, NormalPrior

__all__ = ["MCSDTGibbsResult", "fit_mc_sdt_gibbs"]


@dataclass(frozen=True, eq=False)
class MCSDTGibbsResult:
    """Posterior draws of :func:`fit_mc_sdt_gibbs`."""

    items: tuple[str, ...]
    """Item names."""
    options: tuple[tuple[int, ...], ...]
    """Option codes of every item in stick-breaking order (the key first)."""
    param_names: tuple[tuple[str, ...], ...]
    """Names of the parameters of every item: ``"intercept:h"`` for the distractor with code
    ``h``, and ``"discrimination"``."""
    draws: dict[str, np.ndarray]
    """Kept draws, shape (n_chains, n_draws, ...): ``item_params`` (n_items, n_params), in the
    order of ``param_names``, and ``option_probs`` (n_items, 2, n_options), the option
    probabilities without and with knowing the answer, in the order of ``options`` (NaN where an
    item has fewer); with ``store_abilities=True`` also ``abilities`` (n_persons)."""
    loglik: np.ndarray
    """Marginal log-likelihood (knowledge states and abilities integrated out) at every kept
    draw, shape (n_chains, n_draws)."""
    abilities: pd.DataFrame
    r"""Posterior ``mean`` and ``sd`` of every person's :math:`\lambda_i`, from the conditional
    moments given the item parameters, averaged over the draws of all chains."""
    knowledge: pd.DataFrame
    r"""Posterior probability that the person knows the answer, :math:`P(S_{ij} = 1 \mid y)`, with
    the persons as rows and the items as columns; NaN for missing responses."""
    intercept_prior: NormalPrior
    discrimination_prior: NormalPrior
    ability_prior: BetaPrior
    settings: dict[str, int]
    """``n_chains``, ``n_warmup``, ``n_draws``, ``thin``, ``monotone`` and
    ``exact_polya_gamma`` (0 or 1)."""

    @property
    def n_chains(self) -> int:
        """Number of chains."""
        return int(self.loglik.shape[0])

    @property
    def n_draws(self) -> int:
        """Number of kept draws per chain."""
        return int(self.loglik.shape[1])

    @property
    def person_index(self) -> pd.Index:
        """Row labels of the data."""
        return self.abilities.index

    def _entries(self) -> list[tuple[str, str, np.ndarray]]:
        """Return (parameter, name, draws) of every item parameter and option probability."""
        params, probs = self.draws["item_params"], self.draws["option_probs"]
        entries = [
            ("item_params", f"{item}[{name}]", params[:, :, j, p])
            for j, item in enumerate(self.items)
            for p, name in enumerate(self.param_names[j])
        ]
        entries += [
            ("option_probs", f"{item}[{s}]:{code}", probs[:, :, j, s, h])
            for j, item in enumerate(self.items)
            for s in range(2)
            for h, code in enumerate(self.options[j])
        ]
        return entries

    def summary(self) -> pd.DataFrame:
        r"""Posterior summary and convergence diagnostics of the item parameters.

        Returns
        -------
        DataFrame
            One row per (``parameter``, ``name``): ``item_params``, e.g. ``item3[intercept:2]`` and
            ``item3[discrimination]``, and ``option_probs``, e.g. ``item3[1]:2``, the probability
            that a person who knows the answer to ``item3`` (``[0]``: does not know) chooses
            option 2. The columns are those of :meth:`GibbsResult.summary`.
        """
        return summarize(self._entries())

    def to_inference_data(self) -> Any:
        """Convert the draws to ArviZ.

        Needs the optional extra ``flexpydcm[arviz]`` (``uv add "flexpydcm[arviz]"``).

        Returns
        -------
        arviz.InferenceData or xarray.DataTree
            As :meth:`GibbsResult.to_inference_data`. Group ``posterior`` holds ``draws`` with the
            dims ``item`` and ``param``, ``item``, ``knowledge`` and ``option``, and ``person``;
            group ``constant_data`` the ``param_names`` and ``option_codes``.

        Raises
        ------
        MissingDependencyError
            If ArviZ is not installed.
        """
        return _arviz.mc_sdt_to_inference_data(self)

    def __repr__(self) -> str:
        """Return a short text summary."""
        return (
            f"MCSDTGibbsResult({len(self.abilities)} persons, {len(self.items)} items; "
            f"{self.n_chains} chains x {self.n_draws} draws)"
        )


def _data(
    design: _Design,
    reached: np.ndarray,
    chosen: np.ndarray,
    observed: np.ndarray,
    intercept_prior: NormalPrior,
    discrimination_prior: NormalPrior,
    ability_prior: BetaPrior,
) -> _gibbs_mc_sdt.SDTData:
    """Collect the kernel's input; padded parameters get the prior N(0, 1)."""
    kinds = design.kinds
    priors = [intercept_prior, discrimination_prior]
    mean = np.select([kinds == 0, kinds == 1], [p.mean for p in priors], 0.0)
    sd = np.select([kinds == 0, kinds == 1], [p.sd for p in priors], 1.0)
    return _gibbs_mc_sdt.SDTData(
        reached=jnp.asarray(reached),
        chosen=jnp.asarray(chosen),
        observed=jnp.asarray(observed),
        branch_design=jnp.asarray(design.branch_design),
        offsets=jnp.asarray(design.offsets),
        prior_mean=jnp.asarray(mean),
        prior_precision=jnp.asarray(1 / sd**2),
        is_discrimination=jnp.asarray(kinds == 1),
        ability_a=jnp.asarray(float(ability_prior.a)),
        ability_b=jnp.asarray(float(ability_prior.b)),
    )


def _option_probs(design: _Design, item_params: np.ndarray) -> np.ndarray:
    """Option probabilities (..., J, 2, H) at the parameters (..., J, P); NaN for padding."""
    logits = design.offsets[:, :, None] + np.einsum(
        "jtsp,...jp->...jts", design.branch_design, item_params
    )
    stop, go_on = np.moveaxis(expit(logits), -1, -2), np.moveaxis(expit(-logits), -1, -2)
    reach = np.cumprod(np.concatenate([np.ones((*stop.shape[:-1], 1)), go_on], axis=-1), axis=-1)
    probs = np.full(reach.shape, np.nan)
    for j, codes in enumerate(design.options):
        last = len(codes) - 1
        probs[..., j, :, :last] = reach[..., j, :, :last] * stop[..., j, :, :last]
        probs[..., j, :, last] = reach[..., j, :, last]
    return probs


def fit_mc_sdt_gibbs(
    data: pd.DataFrame,
    *,
    keys: Mapping[Any, int] | pd.Series,
    key: jax.Array,
    options: Mapping[Any, Iterable[int]] | None = None,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    intercept_prior: NormalPrior | None = None,
    discrimination_prior: NormalPrior | None = None,
    ability_prior: BetaPrior | None = None,
    monotone: bool = True,
    store_abilities: bool = False,
    polya_gamma: PolyaGammaMethod = "approximate",
    progress: bool = False,
) -> MCSDTGibbsResult:
    r"""Draw from the posterior of the multiple-choice signal detection model.

    The model and the priors are those of :func:`flexpydcm.fit_mc_sdt` (DeCarlo, 2021): person
    :math:`i` knows the answer to item :math:`j` (:math:`S_{ij} = 1`) with probability
    :math:`\lambda_i \sim \mathrm{Beta}(a_0, b_0)`, and knowing it raises the utility of the key by
    :math:`d_j` relative to every distractor, whose utilities are :math:`b_{jh}`. There the
    posterior is approximated; here it is not. A sweep draws

    1. the parameters :math:`(b_j, d_j)` of every item given the knowledge states, jointly from a
       normal distribution given the sums of the Pólya-Gamma variables of the binary choices of the
       stick-breaking form (Polson, Scott & Windle, 2013; Linderman, Johnson & Adams, 2015);
    2. the ability and all knowledge states of every person together given the item parameters.
       With :math:`\ell_{ijs} = P(y_{ij} \mid S_{ij} = s)`, :math:`n_i` observed responses and
       :math:`e_{ik}` the coefficient of :math:`x^k` in :math:`\prod_j (\ell_{ij0} +
       \ell_{ij1}x)`,

       .. math::

           p(\lambda_i \mid y_i, b, d) \propto \sum_{k=0}^{n_i} e_{ik}\, B(a_0 + k, b_0 + n_i - k)\,
               \mathrm{Beta}(\lambda_i;\, a_0 + k, b_0 + n_i - k),

       and given :math:`\lambda_i` the states are independent,
       :math:`P(S_{ij} = 1 \mid \cdot) \propto \lambda_i\,\ell_{ij1}`.

    The model is the same when knowing and not knowing are exchanged for all items
    (:math:`b_{jh} - d_j`, :math:`-d_j`, :math:`1 - \lambda_i`), so without a constraint the
    posterior has a second mode with negative :math:`d_j`. With ``monotone=True`` the prior of
    :math:`d_j` is truncated to :math:`d_j > 0`, which fixes the meaning of :math:`S_{ij} = 1`.

    Parameters
    ----------
    data : DataFrame, shape (n_persons, n_items)
        The option codes (integers) chosen by every person; NaN is missing (MAR).
    keys : mapping or Series
        The code of the key of every item (every column of ``data``).
    key : jax.Array
        PRNG key, e.g. ``jax.random.key(0)``. The draws are a deterministic function of the
        data, the settings and the key.
    options : mapping, optional
        The option codes of some or all items. Default: the codes observed in ``data`` and
        the key; give the options when some are never chosen.
    n_chains : int
        Number of independent chains, run together with ``vmap`` from dispersed random starts.
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    intercept_prior, discrimination_prior : NormalPrior, optional
        Priors of :math:`b_{jh}` and :math:`d_j` (before the truncation); default
        ``NormalPrior(0, 2)``.
    ability_prior : BetaPrior, optional
        Prior of :math:`\lambda_i`; default ``BetaPrior(1, 1)``. It is the distribution of the
        ability in the population, so more persons do not reduce its influence, and
        :math:`d_j` depends on it: a wider prior than the true distribution gives smaller
        :math:`d_j`. Compare the results of several priors before reading the size of
        :math:`d_j`.
    monotone : bool
        Constrain every :math:`d_j` to be positive. With ``False`` the chains start at positive
        values, and an item with a wrong key can show a negative :math:`d_j`, but with few
        persons the chains may exchange the two states.
    store_abilities : bool
        Keep every draw of the persons' abilities; otherwise only their means and standard
        deviations.
    polya_gamma : {"approximate", "exact"}
        How step 1 draws the Pólya-Gamma variables. Only their sum over the persons in the same
        knowledge state matters. ``"approximate"`` draws the sum at once, so that the time of this
        step hardly depends on the number of persons: 32 terms of its series, and the rest as one
        gamma variate. The mean and the variance are exact, and the error of the skewness is below
        1e-7 for logits within 10 of 0. ``"exact"`` draws one variable per response without
        approximation, in a time proportional to the number of persons. The two give different draws
        for the same ``key``.
    progress : bool
        Show a status line on ``sys.stderr``.

    Returns
    -------
    MCSDTGibbsResult
        The draws, :meth:`~MCSDTGibbsResult.summary` with :math:`\hat R` and effective sample
        sizes, and the persons' abilities and knowledge.

    Raises
    ------
    SpecificationError
        If the data, a prior or a setting is not valid.
    PrecisionError
        If JAX is not in 64-bit mode.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    ConvergenceWarning
        If :math:`\hat R` of a parameter exceeds 1.05.

    References
    ----------
    DeCarlo, L. T. (2021). A signal detection model for multiple-choice exams. *Applied
    Psychological Measurement*, 45(6), 423-440.

    Linderman, S. W., Johnson, M. J., & Adams, R. P. (2015). Dependent multinomial models made
    easy: Stick-breaking with the Pólya-gamma augmentation. *Advances in Neural Information
    Processing Systems*, 28.

    Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference for logistic models using
    Pólya-Gamma latent variables. *Journal of the American Statistical Association*, 108(504),
    1339-1349. doi:10.1080/01621459.2013.829001
    """
    warnings.warn(
        "fit_mc_sdt_gibbs is experimental; its API may change without notice.",
        ExperimentalWarning,
        stacklevel=2,
    )
    check_x64()
    check_progress(progress)
    check_count("n_chains", n_chains, 1)
    check_count("n_warmup", n_warmup, 0)
    check_count("n_draws", n_draws, 1)
    check_count("thin", thin, 1)
    exact = check_polya_gamma(polya_gamma)
    intercept_prior = NormalPrior(0, 2) if intercept_prior is None else intercept_prior
    discrimination_prior = (
        NormalPrior(0, 2) if discrimination_prior is None else discrimination_prior
    )
    ability_prior = BetaPrior() if ability_prior is None else ability_prior
    for name, prior in (
        ("intercept_prior", intercept_prior),
        ("discrimination_prior", discrimination_prior),
    ):
        if not isinstance(prior, NormalPrior):
            raise SpecificationError(f"{name} must be a NormalPrior.")
    if not isinstance(ability_prior, BetaPrior):
        raise SpecificationError("ability_prior must be a BetaPrior.")
    index, design, reached, chosen, observed = _prepare(data, keys, options)
    settings = {"n_chains": n_chains, "n_warmup": n_warmup, "n_draws": n_draws, "thin": thin}
    with stage("Gibbs sampling", progress=progress):
        out = jax.device_get(
            _gibbs_mc_sdt.run_chains(
                key,
                _data(
                    design,
                    reached,
                    chosen,
                    observed,
                    intercept_prior,
                    discrimination_prior,
                    ability_prior,
                ),
                monotone=bool(monotone),
                exact=exact,
                store_abilities=bool(store_abilities),
                **settings,
            )
        )
    item_params = np.asarray(out.item_params)
    draws = {
        "item_params": np.where(design.kinds >= 0, item_params, np.nan),
        "option_probs": _option_probs(design, item_params),
    }
    if out.abilities is not None:
        draws["abilities"] = np.asarray(out.abilities)
    mean, square = np.asarray(out.ability_moments).mean(axis=0).T
    result = MCSDTGibbsResult(
        items=design.items,
        options=design.options,
        param_names=tuple(
            tuple(param if code is None else f"{param}:{code}" for param, code in labels)
            for labels in design.labels
        ),
        draws=draws,
        loglik=np.asarray(out.loglik),
        abilities=pd.DataFrame(
            {"mean": mean, "sd": np.sqrt(np.maximum(square - mean**2, 0.0))}, index=index
        ),
        knowledge=pd.DataFrame(
            np.where(observed, np.asarray(out.state_probs).mean(axis=0), np.nan),
            index=index,
            columns=design.items,
        ),
        intercept_prior=intercept_prior,
        discrimination_prior=discrimination_prior,
        ability_prior=ability_prior,
        settings={**settings, "monotone": int(monotone), "exact_polya_gamma": int(exact)},
    )
    warn_high_rhat(result._entries(), "MCSDTGibbsResult.summary()")
    return result
