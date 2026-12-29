r"""Gibbs sampling of the Q-matrix of a saturated probit model (experimental).

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`estimate_general_q_matrix_gibbs` emits
   :class:`~flexpydcm.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import norm

from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm._precision import check_x64
from flexpydcm._progress import check_progress
from flexpydcm._report import stage
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import _arviz, _gibbs_general_q
from flexpydcm.experimental._warnings import ExperimentalWarning
from flexpydcm.experimental.gibbs import check_count, summarize, warn_high_rhat
from flexpydcm.experimental.gibbs_q import posterior_mode
from flexpydcm.priors import BetaPrior, DirichletPrior, NormalPrior
from flexpydcm.q_estimation import prepare_exploratory

__all__ = ["GeneralQMatrixGibbsResult", "estimate_general_q_matrix_gibbs"]


@dataclass(frozen=True, eq=False)
class GeneralQMatrixGibbsResult:
    """Posterior draws of :func:`estimate_general_q_matrix_gibbs`.

    The order of the attributes is arbitrary. Every draw has its attributes in the order that
    agrees best with ``q_matrix``.
    """

    q_matrix: pd.DataFrame
    """Posterior mode: the Q-matrix drawn most often, whatever the order of its columns. The
    columns are in descending order, read as binary numbers with the first item leading."""
    q_matrix_prob: float
    """Share of the draws with this Q-matrix, an estimate of its posterior probability."""
    q_probs: pd.DataFrame
    """Posterior probability that the item requires the attribute, with items as rows."""
    effect_probs: pd.DataFrame
    """Posterior probability that the effect is not zero, with items as rows and one column for
    every set of attributes, such as ``A1`` and ``A1:A2``."""
    attribute_probs: pd.DataFrame
    """Posterior probability that the person has the attribute, averaged over the draws."""
    draws: dict[str, np.ndarray]
    """Kept draws, shape (n_chains, n_draws, ...): ``q_matrix`` (n_items, n_attributes),
    ``item_params`` (n_items, n_classes; the intercept and then the effects as in
    ``effect_probs``), ``inclusion_prob`` () and ``class_probs`` (n_classes), the classes in the
    order 000, 001, 010, ..."""
    loglik: np.ndarray
    """Marginal log-likelihood (classes summed out) at every draw, shape (n_chains, n_draws)."""
    effect_prior: NormalPrior
    inclusion_prior: BetaPrior
    class_prior: DirichletPrior
    settings: dict[str, int]
    """``n_chains``, ``n_warmup``, ``n_draws`` and ``thin``."""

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
        return self.attribute_probs.index

    def _order_free(self) -> list[tuple[str, str, np.ndarray]]:
        """Return (parameter, name, draws) of what the order of the attributes does not affect."""
        params = self.draws["item_params"]
        entries = [
            (parameter, item, values[:, :, j])
            for parameter, values in (
                ("prob_none", norm.cdf(params[..., 0])),
                ("prob_all", norm.cdf(params.sum(axis=3))),
                ("n_required", self.draws["q_matrix"].sum(axis=3).astype(float)),
            )
            for j, item in enumerate(self.q_matrix.index)
        ]
        inclusion = ("inclusion_prob", "", self.draws["inclusion_prob"])
        return [*entries, inclusion, ("loglik", "", self.loglik)]

    def summary(self) -> pd.DataFrame:
        r"""Posterior summary and convergence diagnostics.

        Returns
        -------
        DataFrame
            One row per (``parameter``, ``name``): of every item ``prob_none`` and ``prob_all``,
            the success probabilities without and with all attributes, and ``n_required``, the
            number of attributes that it requires; ``inclusion_prob``, ``loglik``; and then
            ``class_probs`` and ``item_params``, which the order of the attributes affects. An
            effect that is not active counts as 0. The columns are those of
            :meth:`GibbsResult.summary`; :math:`\hat R` of a quantity that never changes is NaN.
        """
        labels = pattern_labels(attribute_patterns(self.q_matrix.shape[1]))
        probs, params = self.draws["class_probs"], self.draws["item_params"]
        classes = [("class_probs", label, probs[:, :, c]) for c, label in enumerate(labels)]
        effects = [
            ("item_params", f"{item}[{effect}]", params[:, :, j, p])
            for j, item in enumerate(self.q_matrix.index)
            for p, effect in enumerate(["intercept", *self.effect_probs.columns])
        ]
        return summarize([*self._order_free(), *classes, *effects])

    def threshold_q_matrix(self, cutoff: float = 0.5) -> pd.DataFrame:
        r"""Q-matrix from the size of the effects, the rule of Chen, Culpepper & Liang (2020).

        With :math:`\hat\beta` the posterior means and :math:`s_{jk}` the sum of
        :math:`\hat\beta_{jp}` over the effects :math:`p` that contain attribute :math:`k`, item
        :math:`j` requires the attribute if :math:`s_{jk} / \max_l s_{jl}` exceeds ``cutoff``.
        Unlike ``q_matrix`` it leaves out attributes with small effects only.

        Parameters
        ----------
        cutoff : float
            Between 0 and 1. The paper uses 0.5.
        """
        if not 0 <= cutoff < 1:
            raise SpecificationError(f"cutoff must be in [0, 1), got {cutoff!r}.")
        patterns = attribute_patterns(self.q_matrix.shape[1])
        size = self.draws["item_params"].mean(axis=(0, 1)) @ patterns
        largest = size.max(axis=1, keepdims=True)
        required = (size > cutoff * largest) & (largest > 0)
        return pd.DataFrame(
            required.astype(int), index=self.q_matrix.index, columns=self.q_matrix.columns
        )

    def to_inference_data(self) -> Any:
        """Convert the draws to ArviZ.

        Needs the optional extra ``flexpydcm[arviz]`` (``uv add "flexpydcm[arviz]"``).

        Returns
        -------
        arviz.InferenceData or xarray.DataTree
            As :meth:`GibbsResult.to_inference_data`. Group ``posterior`` holds ``draws`` with the
            dims ``item``, ``attribute``, ``effect`` and ``class``; group ``constant_data`` the
            ``q_matrix``.

        Raises
        ------
        MissingDependencyError
            If ArviZ is not installed.
        """
        return _arviz.general_q_matrix_to_inference_data(self)

    def __repr__(self) -> str:
        """Return a short text summary."""
        n_items, n_attributes = self.q_matrix.shape
        return (
            f"GeneralQMatrixGibbsResult({len(self.attribute_probs)} persons, {n_items} items, "
            f"{n_attributes} attributes; {self.n_chains} chains x {self.n_draws} draws; "
            f"P(q_matrix) = {self.q_matrix_prob:.2f})"
        )


def make_data(
    correct: np.ndarray,
    incorrect: np.ndarray,
    n_attributes: int,
    *,
    effect_prior: NormalPrior,
    inclusion_prior: BetaPrior,
    class_prior: DirichletPrior,
) -> _gibbs_general_q.GeneralQData:
    """Collect the kernel's input."""
    patterns = attribute_patterns(n_attributes)
    design = (patterns[:, None, :] >= patterns[None, :, :]).all(axis=2)
    return _gibbs_general_q.GeneralQData(
        correct=jnp.asarray(correct),
        incorrect=jnp.asarray(incorrect),
        design=jnp.asarray(design, dtype=float),
        patterns=jnp.asarray(patterns),
        main=jnp.asarray(_gibbs_general_q.main_effects(n_attributes)),
        sd=jnp.asarray(float(effect_prior.sd)),
        inclusion=jnp.array([inclusion_prior.a, inclusion_prior.b], dtype=float),
        concentration=jnp.asarray(float(class_prior.concentration)),
    )


def random_start(
    rng: np.random.Generator, n_items: int, n_attributes: int
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Draw starting values from the permitted set.

    Two items per attribute have only its main effect. The effects of the others are active with
    probability 1/2, and every main effect in one of them at least. All effects are positive.
    """
    n_coefficients = 2**n_attributes
    main = _gibbs_general_q.main_effects(n_attributes)
    active = np.zeros((n_items, n_coefficients), dtype=bool)
    active[:, 0] = True
    active[np.arange(2 * n_attributes), np.tile(main, 2)] = True
    n_free = n_items - 2 * n_attributes
    active[2 * n_attributes :, 1:] = rng.random((n_free, n_coefficients - 1)) < 0.5
    active[rng.integers(2 * n_attributes, n_items, n_attributes), main] = True
    values = rng.standard_normal((n_items, n_coefficients))
    values[:, 1:] = np.abs(values[:, 1:])
    order = rng.permutation(n_items)
    class_probs = rng.dirichlet(np.ones(n_coefficients))
    return (values * active)[order], active[order], rng.uniform(0.1, 0.9), np.log(class_probs)


def estimate_general_q_matrix_gibbs(
    data: Any,
    *,
    n_attributes: int,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 2000,
    n_draws: int = 2000,
    thin: int = 1,
    effect_prior: NormalPrior | None = None,
    inclusion_prior: BetaPrior | None = None,
    class_prior: DirichletPrior | None = None,
    item_names: Sequence[str] | None = None,
    attribute_names: Iterable[Any] | None = None,
    progress: bool = False,
) -> GeneralQMatrixGibbsResult:
    r"""Draw the Q-matrix of a general model from its posterior, with the other parameters.

    The model is that of Chen, Culpepper & Liang (2020), a G-DINA model with a probit link in which
    every effect can be zero. With :math:`p` running over all sets of attributes and
    :math:`a_{cp} = 1` if class :math:`c` has all attributes in :math:`p`,

    .. math::

        P(Y_{ij} = 1 \mid \alpha_i = c) &= \Phi\Bigl(\sum_p a_{cp}\,\beta_{jp}\Bigr), \qquad
        \beta_{jp} \mid \delta_{jp} = 1 \sim \mathrm N(0, \sigma^2), \qquad
        \beta_{jp} \mid \delta_{jp} = 0 \equiv 0, \\
        \delta_{jp} &\sim \mathrm{Bernoulli}(\omega), \qquad
        \omega \sim \mathrm{Beta}(w_0, w_1), \qquad \pi \sim \mathrm{Dir}(d).

    The intercept is always active. An item requires attribute :math:`k` if one of its active
    effects contains it. The prior is restricted to

    - monotone items: persons without attributes have the lowest success probability, and persons
      with all required attributes a higher one than persons who lack one;
    - patterns of active effects for which the model is strictly identifiable (Theorem 2 of the
      paper): for every attribute at least two items have only its main effect, and at least one
      other item has its main effect.

    A sweep draws :math:`\pi`; the latent responses of the probit model; for every item other
    active effects together with all of its coefficients, by Metropolis steps, and then every
    :math:`(\delta_{jp}, \beta_{jp})` given the others; :math:`\omega`; exchanges of the
    coefficients of two items, by Metropolis steps with the classes summed out; and the classes.

    Notes
    -----
    This differs from the paper in three points.

    1. The probability of :math:`\delta_{jp} = 1` does not have the printed factor
       :math:`\Phi(-L/\sigma)^{-1}`, with :math:`L` the lower bound of :math:`\beta_{jp}`. With it
       the conditional distributions do not belong to one joint distribution.
    2. The parameters of the Beta distribution of :math:`\omega` are :math:`w_0 + \sum\delta` and
       :math:`w_1 + \sum(1 - \delta)`. The paper prints the two sums exchanged.
    3. The Metropolis steps are not in the paper. Without them the chains mix slowly.

    An item without active effects is permitted, as in the paper: it measures nothing, and its row
    of the Q-matrix is 0.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing (MAR).
    n_attributes : int
        Number of attributes. At least :math:`2K + 1` items are needed.
    key : jax.Array
        PRNG key, e.g. ``jax.random.key(0)``. The draws are a deterministic function of the
        data, the settings and the key.
    n_chains : int
        Number of independent chains, run together with ``vmap``, each from random values.
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    effect_prior : NormalPrior, optional
        Prior of the intercepts and the active effects on the probit scale; default
        ``NormalPrior(0, 2)``. The mean must be 0.
    inclusion_prior : BetaPrior, optional
        Prior of :math:`\omega`; default ``BetaPrior(1, 1)``.
    class_prior : DirichletPrior, optional
        Prior of the class proportions; default ``DirichletPrior(1)``.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    attribute_names : iterable, optional
        Attribute names; default ``A1, A2, ...``.
    progress : bool
        Show a status line on ``sys.stderr``.

    Returns
    -------
    GeneralQMatrixGibbsResult
        The posterior mode of the Q-matrix, the posterior probability of every entry and effect,
        the draws and :meth:`~GeneralQMatrixGibbsResult.summary` with :math:`\hat R` and effective
        sample sizes.

    Raises
    ------
    SpecificationError
        If the data, a prior or a setting is not valid, or there are too few items.
    PrecisionError
        If JAX is not in 64-bit mode.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    ConvergenceWarning
        If :math:`\hat R` of a quantity that does not depend on the order of the attributes
        exceeds 1.05.

    References
    ----------
    Albert, J. H., & Chib, S. (1993). Bayesian analysis of binary and polychotomous response data.
    *Journal of the American Statistical Association*, 88(422), 669-679.
    doi:10.1080/01621459.1993.10476321

    Chen, Y., Culpepper, S., & Liang, F. (2020). A sparse latent class model for cognitive
    diagnosis. *Psychometrika*, 85(1), 121-153. doi:10.1007/s11336-019-09693-2
    """
    warnings.warn(
        "estimate_general_q_matrix_gibbs is experimental; its API may change without notice.",
        ExperimentalWarning,
        stacklevel=2,
    )
    check_x64()
    check_progress(progress)
    check_count("n_chains", n_chains, 1)
    check_count("n_warmup", n_warmup, 0)
    check_count("n_draws", n_draws, 1)
    check_count("thin", thin, 1)
    effect_prior = NormalPrior() if effect_prior is None else effect_prior
    inclusion_prior = BetaPrior() if inclusion_prior is None else inclusion_prior
    class_prior = DirichletPrior() if class_prior is None else class_prior
    if not isinstance(effect_prior, NormalPrior) or effect_prior.mean != 0:
        raise SpecificationError("effect_prior must be a NormalPrior with mean 0.")
    if not isinstance(inclusion_prior, BetaPrior):
        raise SpecificationError("inclusion_prior must be a BetaPrior.")
    if not isinstance(class_prior, DirichletPrior):
        raise SpecificationError("class_prior must be a DirichletPrior.")
    spec, responses, observed, index = prepare_exploratory(
        data, n_attributes, item_names=item_names, attribute_names=attribute_names
    )
    n_items, n_attributes = spec.q_matrix.shape
    if n_items < 2 * n_attributes + 1:
        raise SpecificationError(
            f"{n_attributes} attributes need at least {2 * n_attributes + 1} items, got {n_items}."
        )
    kernel_data = make_data(
        observed * responses,
        observed * (1 - responses),
        n_attributes,
        effect_prior=effect_prior,
        inclusion_prior=inclusion_prior,
        class_prior=class_prior,
    )
    start_key, chain_key = jax.random.split(key)
    rng = np.random.default_rng(np.asarray(jax.random.bits(start_key, (4,))))
    starts = [random_start(rng, n_items, n_attributes) for _ in range(n_chains)]
    coefficients, active, inclusion, log_class_probs = (
        jnp.asarray(np.stack(values)) for values in zip(*starts, strict=True)
    )
    start = (coefficients, active, inclusion, log_class_probs)
    settings = {"n_warmup": n_warmup, "n_draws": n_draws, "thin": thin}
    patterns = attribute_patterns(n_attributes)
    with stage("Gibbs sampling", progress=progress):
        out = jax.device_get(_gibbs_general_q.run_chains(chain_key, kernel_data, start, **settings))
        flat = _gibbs_general_q.GeneralQDraws(
            *(values.reshape(-1, *values.shape[2:]) for values in out)
        )
        active_draws = np.asarray(flat.active)
        q = (active_draws[:, :, 1:, None] * patterns[1:]).max(axis=2).astype(int)
        mode, share, orders = posterior_mode(q)
        probs = _gibbs_general_q.mastery(flat, jnp.asarray(orders), kernel_data)
    q = np.take_along_axis(q, orders[:, None, :], axis=2)
    # Attribute k of the common order is attribute orders[k] of the draw. Classes and coefficients
    # have the same patterns.
    weights = _gibbs_general_q.main_effects(n_attributes)
    place = (weights[orders] @ patterns.T).astype(int)
    class_probs = np.take_along_axis(np.exp(np.asarray(flat.log_class_probs)), place, axis=1)
    params = np.take_along_axis(np.asarray(flat.coefficients), place[:, None, :], axis=2)
    active_probs = np.take_along_axis(active_draws, place[:, None, :], axis=2).mean(axis=0)
    names, attributes = list(spec.item_names), list(spec.attribute_names)
    effects = [
        ":".join(str(a) for a, has in zip(attributes, pattern, strict=True) if has)
        for pattern in patterns[1:]
    ]
    shape = (n_chains, n_draws)
    result = GeneralQMatrixGibbsResult(
        q_matrix=pd.DataFrame(mode, index=names, columns=attributes),
        q_matrix_prob=share,
        q_probs=pd.DataFrame(q.mean(axis=0), index=names, columns=attributes),
        effect_probs=pd.DataFrame(active_probs[:, 1:], index=names, columns=effects),
        attribute_probs=pd.DataFrame(np.asarray(probs), index=index, columns=attributes),
        draws={
            "q_matrix": q.reshape(*shape, n_items, n_attributes).astype(np.int8),
            "item_params": params.reshape(*shape, n_items, -1),
            "inclusion_prob": np.asarray(out.inclusion),
            "class_probs": class_probs.reshape(*shape, -1),
        },
        loglik=np.asarray(out.loglik),
        effect_prior=effect_prior,
        inclusion_prior=inclusion_prior,
        class_prior=class_prior,
        settings={"n_chains": n_chains, **settings},
    )
    warn_high_rhat(result._order_free(), "GeneralQMatrixGibbsResult.summary()")
    return result
