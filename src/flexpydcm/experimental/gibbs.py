r"""Bayesian estimation of diagnostic classification models by Gibbs sampling (experimental).

.. warning::
   Experimental: the API may change without a deprecation period. Calling :func:`fit_gibbs`
   emits :class:`~flexpydcm.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm._data import prepare_responses
from flexpydcm._design import Design, compile_design, pattern_labels
from flexpydcm._precision import check_x64
from flexpydcm._progress import check_progress
from flexpydcm._report import stage
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.experimental import _arviz, _gibbs
from flexpydcm.experimental._warnings import ExperimentalWarning
from flexpydcm.experimental.diagnostics import ess_bulk, ess_tail, mcse_mean, rhat
from flexpydcm.items import DINA, DINO, GDINA
from flexpydcm.latent import Saturated
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior, DirichletPrior

__all__ = ["GibbsPriors", "GibbsResult", "ProfileMethod", "fit_gibbs"]

ProfileMethod = Literal["EAP", "MAP"]

RHAT_LIMIT = 1.05
"""Largest R-hat accepted without a :class:`~flexpydcm.errors.ConvergenceWarning`."""


@dataclass(frozen=True)
class GibbsPriors:
    r"""Priors of :func:`fit_gibbs`.

    For the DINA and DINO models :math:`g_j \sim \mathrm{Beta}(a_g, b_g)` and
    :math:`s_j \sim \mathrm{Beta}(a_s, b_s)`, jointly truncated to :math:`g_j < 1 - s_j`, and
    :math:`\pi \sim \mathrm{Dir}(\delta, \dots, \delta)` over the permitted classes. The
    defaults are uniform, as in the R package ``dina``. For a G-DINA item the success probability
    of every reduced attribute pattern is :math:`\mathrm{Beta}(a, b)`, for ``monotone=True``
    jointly truncated to the monotonicity constraint (Yamaguchi & Templin, 2022).

    Parameters
    ----------
    guessing : BetaPrior
        Prior of every guessing probability :math:`g_j`, before truncation.
    slip : BetaPrior
        Prior of every slip probability :math:`s_j` (not of the success probability
        :math:`1 - s_j`), before truncation.
    class_probs : DirichletPrior
        Prior of the latent class proportions.
    success : BetaPrior
        Prior of every success probability of the G-DINA items, before truncation.
    """

    guessing: BetaPrior = field(default_factory=BetaPrior)
    slip: BetaPrior = field(default_factory=BetaPrior)
    class_probs: DirichletPrior = field(default_factory=DirichletPrior)
    success: BetaPrior = field(default_factory=BetaPrior)

    def __post_init__(self) -> None:
        """Validate the types of the priors."""
        for name in ("guessing", "slip", "success"):
            if not isinstance(getattr(self, name), BetaPrior):
                raise SpecificationError(f"{name} must be a BetaPrior.")
        if not isinstance(self.class_probs, DirichletPrior):
            raise SpecificationError("class_probs must be a DirichletPrior.")


@dataclass(frozen=True, eq=False)
class GibbsResult:
    """Posterior draws of :func:`fit_gibbs`."""

    spec: Model
    """Model specification that was estimated."""
    draws: dict[str, np.ndarray]
    """Kept draws of every parameter, shape (n_chains, n_draws, ...): ``guessing`` and ``slip``
    (n_items) or, for a model with G-DINA items, ``success_probs`` (n_items, n_groups);
    ``class_probs`` (n_classes) and ``attribute_probs``, the attribute prevalences
    (n_attributes). The groups of an item are named by ``group_labels``; ``success_probs`` is NaN
    where an item has fewer groups or only forbidden classes belong to the group."""
    loglik: np.ndarray
    """Marginal log-likelihood (class memberships summed out) at every kept draw, shape
    (n_chains, n_draws)."""
    posterior: np.ndarray
    """Posterior class membership of the persons, shape (n_persons, n_classes): the conditional
    class probabilities averaged over the draws of all chains, so that the uncertainty of the
    parameters is included."""
    patterns: np.ndarray
    """Attribute patterns of the latent classes, shape (n_classes, n_attributes)."""
    class_mask: np.ndarray
    """Whether the attribute hierarchy permits each class, shape (n_classes,)."""
    person_index: pd.Index
    """Row labels of the data."""
    priors: GibbsPriors
    """The priors used."""
    settings: dict[str, int]
    """``n_chains``, ``n_warmup``, ``n_draws`` and ``thin``."""
    classes: np.ndarray | None = None
    """Draws of the persons' class (row of ``patterns``), shape (n_chains, n_draws, n_persons),
    with ``store_classes=True``."""
    group_labels: tuple[tuple[str, ...], ...] = ()
    """For ``success_probs``, the groups of every item: the reduced attribute patterns of a
    G-DINA item (over its required attributes in Q-matrix column order, e.g. ``"10"``), and
    ``"0"`` and ``"1"``, the ideal response, for a DINA or DINO item."""

    @property
    def n_chains(self) -> int:
        """Number of chains."""
        return int(self.loglik.shape[0])

    @property
    def n_draws(self) -> int:
        """Number of kept draws per chain."""
        return int(self.loglik.shape[1])

    def _entries(self) -> list[tuple[str, str, np.ndarray]]:
        """Return (parameter, name, draws) of every free scalar quantity."""
        labels: dict[tuple[str, ...], tuple[str, ...]] = {
            ("item",): self.spec.item_names,
            ("class",): tuple(pattern_labels(self.patterns)),
            ("attribute",): self.spec.attribute_names,
        }
        entries = []
        for parameter, values in self.draws.items():
            if parameter == "success_probs":
                entries += [
                    (parameter, f"{item}[{label}]", values[:, :, j, g])
                    for j, item in enumerate(self.spec.item_names)
                    for g, label in enumerate(self.group_labels[j])
                    if not np.isnan(values[0, 0, j, g])
                ]
                continue
            entries += [
                (parameter, name, values[:, :, i])
                for i, name in enumerate(labels[_arviz.DIMS[parameter]])
                if parameter != "class_probs" or self.class_mask[i]
            ]
        return entries

    def summary(self) -> pd.DataFrame:
        r"""Posterior summary and convergence diagnostics of every parameter.

        Returns
        -------
        DataFrame
            One row per (``parameter``, ``name``): ``guessing`` and ``slip`` per item or
            ``success_probs`` per item and group (e.g. ``item3[10]``),
            ``class_probs`` per permitted attribute pattern and ``attribute_probs`` (prevalence)
            per attribute. Columns ``mean``, ``sd``, ``q2.5``, ``q50``, ``q97.5`` (the central
            95% interval and the median), ``mcse_mean``, ``rhat`` (rank-normalized
            split-:math:`\hat R`), ``ess_bulk`` and ``ess_tail`` (Vehtari et al., 2021).
        """
        rows = []
        for parameter, name, x in self._entries():
            low, median, high = np.quantile(x, [0.025, 0.5, 0.975])
            rows.append(
                {
                    "parameter": parameter,
                    "name": name,
                    "mean": float(x.mean()),
                    "sd": float(x.std(ddof=1)),
                    "q2.5": float(low),
                    "q50": float(median),
                    "q97.5": float(high),
                    "mcse_mean": mcse_mean(x),
                    "rhat": rhat(x),
                    "ess_bulk": ess_bulk(x),
                    "ess_tail": ess_tail(x),
                }
            )
        return pd.DataFrame(rows).set_index(["parameter", "name"])

    def profiles(self, *, method: ProfileMethod = "EAP") -> pd.DataFrame:
        """Attribute profiles of the fitted persons.

        Parameters
        ----------
        method : {"EAP", "MAP"}
            ``"EAP"``: posterior mastery probability of each attribute. ``"MAP"``: the 0/1
            pattern of the class with the highest posterior probability.

        Returns
        -------
        DataFrame
            One row per person and one column per attribute.
        """
        if method not in get_args(ProfileMethod):
            raise SpecificationError(f"Unknown method={method!r}; use 'EAP' or 'MAP'.")
        values = (
            self.posterior @ self.patterns
            if method == "EAP"
            else self.patterns[self.posterior.argmax(axis=1)].astype(int)
        )
        return pd.DataFrame(
            values, index=self.person_index, columns=list(self.spec.attribute_names)
        )

    def to_inference_data(self) -> Any:
        """Convert the draws to ArviZ.

        Needs the optional extra ``flexpydcm[arviz]`` (``uv add "flexpydcm[arviz]"``).

        Returns
        -------
        arviz.InferenceData or xarray.DataTree
            ``az.InferenceData`` under ArviZ 0.x, ``xarray.DataTree`` (its successor, with the
            same groups) under ArviZ 1.x. Group ``posterior`` holds ``draws`` with the dims
            ``chain``, ``draw`` and ``item``, ``class`` or ``attribute`` (and ``classes``, dim
            ``person``, when stored); ``success_probs`` has the dims ``item`` and ``group``. The
            proportions of classes that the attribute hierarchy forbids are 0. Group
            ``sample_stats`` holds ``loglik`` and group ``constant_data`` the ``q_matrix`` (and
            ``group_labels``). The ``attrs`` hold the settings and the priors.

        Raises
        ------
        MissingDependencyError
            If ArviZ is not installed.
        """
        return _arviz.to_inference_data(self)

    def __repr__(self) -> str:
        """Return a short text summary."""
        return (
            f"GibbsResult({self.posterior.shape[0]} persons, {self.spec.n_items} items, "
            f"{self.spec.n_attributes} attributes; {self.n_chains} chains x {self.n_draws} draws)"
        )


def _check_supported(spec: Model) -> None:
    """Raise unless the sampler covers the items and the latent distribution of ``spec``."""
    unsupported = [
        (spec.is_longitudinal, "longitudinal models"),
        (spec.is_mc or spec.is_mc_rdina, "multiple-choice models"),
        (spec.is_sequential, "sequential models"),
        (bool(spec.group_names), "multiple-group models"),
        (bool(spec.components), "mixture models"),
        (bool(spec.cluster_classes), "multilevel models"),
        (spec.has_covariates, "covariates"),
        (spec.has_polytomous_attributes, "polytomous attributes"),
        (bool(spec.constrained_items), "fixed or equal item parameters"),
        (type(spec.latent) is not Saturated, f"the latent model {type(spec.latent).__name__}"),
    ]
    for is_present, what in unsupported:
        if is_present:
            raise SpecificationError(f"fit_gibbs() does not support {what} yet.")
    others = sorted({type(m).__name__ for _, m in spec.items if type(m) not in (DINA, DINO, GDINA)})
    if others:
        raise SpecificationError(
            f"fit_gibbs() supports DINA, DINO and GDINA items only, got {', '.join(others)}."
        )
    links = sorted({m.link for _, m in spec.items if type(m) is GDINA and m.link != "identity"})
    if links:
        raise SpecificationError(
            f"fit_gibbs() supports GDINA items with link='identity' only, got {', '.join(links)}."
        )


def _has_groups(design: Design) -> np.ndarray:
    """Whether a permitted class belongs to each group of each item, shape (J, G)."""
    used: np.ndarray = design.H[:, np.asarray(design.class_mask, dtype=bool)].any(axis=1)
    return used


def _is_gdina(spec: Model) -> np.ndarray:
    """Which items are G-DINA items (a design calls one-attribute DINA items saturated, too)."""
    return np.array([type(model) is GDINA for _, model in spec.items])


def _group_labels(spec: Model, design: Design) -> tuple[tuple[str, ...], ...]:
    """Reduced patterns of the G-DINA items, ideal responses of the others."""
    return tuple(
        labels if is_gdina else ("0", "1")
        for is_gdina, labels in zip(_is_gdina(spec), design.reduced_labels, strict=True)
    )


def _group_prior(spec: Model, design: Design, priors: GibbsPriors) -> _gibbs.GroupPrior:
    r"""Prior and order of the groups of every item for :data:`_gibbs.GROUP_ITEMS`.

    DINA and DINO items keep their priors: :math:`\theta_{j0} = g_j`, and
    :math:`\theta_{j1} = 1 - s_j \sim \mathrm{Beta}(b_s, a_s)`, always with
    :math:`\theta_{j0} \le \theta_{j1}`.
    """
    n_items, _, n_groups = design.H.shape
    groups = np.arange(n_groups)
    prior_a = np.full((n_items, n_groups), float(priors.success.a))
    prior_b = np.full((n_items, n_groups), float(priors.success.b))
    is_gdina = _is_gdina(spec)
    prior_a[~is_gdina, :2] = priors.guessing.a, priors.slip.b
    prior_b[~is_gdina, :2] = priors.guessing.b, priors.slip.a
    # The first required attribute is the most significant bit of the group number.
    subset = (groups[:, None] & ~groups[None, :]) == 0
    ordered = np.asarray(design.monotone, dtype=bool) | ~is_gdina
    used = _has_groups(design)
    below = subset & ~np.eye(n_groups, dtype=bool) & ordered[:, None, None]
    below = below & used[:, :, None] & used[:, None, :]
    n_required = np.where(is_gdina, design.n_required, 1)
    n_mastered = np.array([int(g).bit_count() for g in groups])
    return _gibbs.GroupPrior(
        a=jnp.asarray(prior_a),
        b=jnp.asarray(prior_b),
        below=jnp.asarray(below),
        share=jnp.asarray(np.minimum(n_mastered / n_required[:, None], 1.0)),
    )


def _check_count(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SpecificationError(f"{name} must be an integer >= {minimum}, got {value!r}.")


def fit_gibbs(
    spec: Model,
    data: Any,
    *,
    key: jax.Array,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    priors: GibbsPriors | None = None,
    item_names: Sequence[str] | None = None,
    store_classes: bool = False,
    progress: bool = False,
) -> GibbsResult:
    r"""Draw from the posterior of a DINA, DINO or G-DINA model by Gibbs sampling.

    For DINA and DINO items (Culpepper, 2015), with the ideal response :math:`\eta_{jc}` of class
    :math:`c` to item :math:`j` (1 when the class has all, for DINO any, of the required
    attributes),

    .. math::

        P(x_{ij} = 1 \mid z_i = c) = (1 - s_j)^{\eta_{jc}} g_j^{1 - \eta_{jc}}, \qquad
        P(z_i = c) = \pi_c,

    with the priors of :class:`GibbsPriors` and the monotonicity constraint
    :math:`g_j < 1 - s_j`. A sweep draws, each from its full conditional,

    1. :math:`g_j \mid s_j` and :math:`s_j \mid g_j` from Beta distributions with the counts of
       correct and incorrect responses of the persons with :math:`\eta = 0` and :math:`\eta = 1`,
       truncated to the constraint;
    2. :math:`\pi` from :math:`\mathrm{Dir}(\delta + n_1, \dots, \delta + n_C)`, :math:`n_c` the
       number of persons in class :math:`c`;
    3. the class of every person from :math:`P(z_i = c \mid \cdot) \propto
       \pi_c \prod_j P_{jc}^{x_{ij}} (1 - P_{jc})^{1 - x_{ij}}`.

    A G-DINA item (Yamaguchi & Templin, 2022) has a success probability
    :math:`\theta_{jg}` for every reduced attribute pattern :math:`g`. Step 1 draws each from
    its Beta distribution given the responses of the persons in the group. With
    ``GDINA(monotone=True)`` the distribution is truncated between the largest probability of
    the patterns with a subset of the attributes of :math:`g` and the smallest one of the patterns
    with a superset, so that mastering more attributes never lowers the success probability; with
    the default ``monotone=False`` it is not. The constraint also keeps the meaning of the
    classes from changing along a chain and is recommended.

    Missing responses (NaN) are skipped. The item models may be mixed, and an attribute hierarchy
    (:meth:`Model.with_hierarchy`) restricts the classes; the success probability of a pattern
    that only forbidden classes have is left out of the model.

    Parameters
    ----------
    spec : Model
        Model with :class:`~flexpydcm.DINA`, :class:`~flexpydcm.DINO` and
        :class:`~flexpydcm.GDINA` (identity link) items and the :class:`~flexpydcm.Saturated`
        latent distribution.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing.
    key : jax.Array
        PRNG key, e.g. ``jax.random.key(0)``. The draws are a deterministic function of the
        data, the settings and the key.
    n_chains : int
        Number of independent chains, run together with ``vmap`` from dispersed random starts.
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    priors : GibbsPriors, optional
        Priors; uniform by default.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    store_classes : bool
        Keep every draw of the persons' classes; otherwise only the posterior probabilities.
    progress : bool
        Show a status line on ``sys.stderr``.

    Returns
    -------
    GibbsResult
        The draws, :meth:`~GibbsResult.summary` with :math:`\hat R` and effective sample sizes,
        and the persons' profiles.

    Raises
    ------
    SpecificationError
        If the model is not supported, or the data or a setting is not valid.
    PrecisionError
        If JAX is not in 64-bit mode.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    ConvergenceWarning
        If :math:`\hat R` of a parameter exceeds 1.05.

    Notes
    -----
    The truncated Beta variates are drawn by inversion of the distribution function. The formulas
    of the DINA model were checked against the source of Culpepper's R package ``dina``, not
    against the text of the paper.

    References
    ----------
    Culpepper, S. A. (2015). Bayesian estimation of the DINA model with Gibbs sampling. Journal
    of Educational and Behavioral Statistics, 40(5), 454-476. doi:10.3102/1076998615595403

    Yamaguchi, K., & Templin, J. (2022). A Gibbs sampling algorithm with monotonicity constraints
    for diagnostic classification models. Journal of Classification, 39, 24-54.
    doi:10.1007/s00357-021-09392-7
    """
    warnings.warn(
        "fit_gibbs is experimental; its API may change without notice.",
        ExperimentalWarning,
        stacklevel=2,
    )
    check_x64()
    check_progress(progress)
    _check_count("n_chains", n_chains, 1)
    _check_count("n_warmup", n_warmup, 0)
    _check_count("n_draws", n_draws, 1)
    _check_count("thin", thin, 1)
    if priors is None:
        priors = GibbsPriors()
    elif not isinstance(priors, GibbsPriors):
        raise SpecificationError("priors must be a GibbsPriors.")
    _check_supported(spec)
    responses, observed, index = prepare_responses(spec, data, item_names=item_names)
    design = compile_design(spec)
    has_guessing = all(type(model) in (DINA, DINO) for _, model in spec.items)
    item_prior: Any
    if has_guessing:
        item_block = _gibbs.DINA_ITEMS
        item_prior = _gibbs.TwoGroupPrior(
            guessing_a=jnp.asarray(float(priors.guessing.a)),
            guessing_b=jnp.asarray(float(priors.guessing.b)),
            slip_a=jnp.asarray(float(priors.slip.a)),
            slip_b=jnp.asarray(float(priors.slip.b)),
        )
    else:
        item_block = _gibbs.GROUP_ITEMS
        item_prior = _group_prior(spec, design, priors)
    settings = {"n_chains": n_chains, "n_warmup": n_warmup, "n_draws": n_draws, "thin": thin}
    with stage("Gibbs sampling", progress=progress):
        out = jax.device_get(
            _gibbs.run_chains(
                key,
                _gibbs.Data(
                    correct=jnp.asarray(observed * responses),
                    incorrect=jnp.asarray(observed * (1 - responses)),
                    H=jnp.asarray(design.H),
                    class_mask=jnp.asarray(design.class_mask),
                    item_prior=item_prior,
                    class_concentration=jnp.asarray(float(priors.class_probs.concentration)),
                ),
                item_block=item_block,
                latent_block=_gibbs.SATURATED_CLASSES,
                store_classes=bool(store_classes),
                **settings,
            )
        )
    class_probs = np.exp(out.latent["log_class_probs"])
    item_draws = {name: np.asarray(values) for name, values in out.items.items()}
    if not has_guessing:
        item_draws["success_probs"] = np.where(
            _has_groups(design), item_draws["success_probs"], np.nan
        )
    result = GibbsResult(
        spec=spec,
        draws={
            **item_draws,
            "class_probs": class_probs,
            "attribute_probs": class_probs @ design.patterns,
        },
        loglik=np.asarray(out.loglik),
        posterior=np.asarray(out.posterior).mean(axis=0),
        patterns=design.patterns,
        class_mask=np.asarray(design.class_mask, dtype=bool),
        person_index=index,
        priors=priors,
        settings=settings,
        classes=None if out.classes is None else np.asarray(out.classes),
        group_labels=() if has_guessing else _group_labels(spec, design),
    )
    _warn_convergence(result)
    return result


def _warn_convergence(result: GibbsResult) -> None:
    """Warn when R-hat of a parameter exceeds :data:`RHAT_LIMIT` (NaN: too few draws to tell)."""
    values = [(rhat(x), parameter, name) for parameter, name, x in result._entries()]
    high = [value for value in values if value[0] > RHAT_LIMIT]
    if high:
        largest, parameter, name = max(high)
        warnings.warn(
            f"R-hat exceeds {RHAT_LIMIT} for {len(high)} of {len(values)} parameters (largest "
            f"{largest:.3f}, {parameter} of {name}): the chains have not mixed. Increase n_warmup "
            "and n_draws, and compare the chains; see GibbsResult.summary().",
            ConvergenceWarning,
            stacklevel=3,
        )
