r"""Bayesian estimation of diagnostic classification models by Gibbs sampling (experimental).

.. warning::
   Experimental: the API may change without a deprecation period. Calling :func:`fit_gibbs`
   emits :class:`~flexpydcm.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.special

from flexpydcm._data import expand_responses, prepare_responses
from flexpydcm._design import Design, compile_design, option_step_probs, pattern_labels
from flexpydcm._longitudinal import TransitionStructure, time_arrays
from flexpydcm._mc_rdina import UtilityDesign, utility_design
from flexpydcm._precision import check_x64
from flexpydcm._problem import vb_item_priors
from flexpydcm._progress import check_progress
from flexpydcm._report import stage
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.experimental import _arviz, _checks, _gibbs
from flexpydcm.experimental._warnings import ExperimentalWarning
from flexpydcm.experimental.diagnostics import ess_bulk, ess_tail, mcse_mean, rhat
from flexpydcm.items import DINA, DINO, GDINA, LLM
from flexpydcm.latent import HigherOrder, Saturated
from flexpydcm.method import VB
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior, DirichletPrior, NormalPrior

__all__ = ["GibbsPriors", "GibbsResult", "PolyaGammaMethod", "ProfileMethod", "fit_gibbs"]

ProfileMethod = Literal["EAP", "MAP"]
PolyaGammaMethod = Literal["approximate", "exact"]

MAX_RELABEL_ATTRIBUTES = 4
"""Largest number of attributes for ``relabel=True`` (384 permutations)."""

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
    jointly truncated to the monotonicity constraint (Yamaguchi & Templin, 2022). Items on the
    logit scale (LLM, and G-DINA with the logit link) have independent normal priors on the
    intercept and on the effects, truncated to the constraint for ``monotone=True``. The option
    probabilities of every group of an MC-DINA item are
    :math:`\mathrm{Dir}(a, \dots, a)` (Yamaguchi, 2020). The option utilities of an MC-rDINA item
    have independent normal priors. Every row of every transition matrix of a
    longitudinal model is :math:`\mathrm{Dir}(\epsilon, \dots, \epsilon)` over the classes that can
    be reached; with ``transitions="independent"`` the learning and forgetting probabilities of
    every attribute have Beta priors instead. In a higher-order model the intercepts and slopes of
    the attributes have independent normal priors, those of the slopes truncated to positive
    values.

    Parameters
    ----------
    guessing : BetaPrior
        Prior of every guessing probability :math:`g_j`, before truncation.
    slip : BetaPrior
        Prior of every slip probability :math:`s_j` (not of the success probability
        :math:`1 - s_j`), before truncation.
    class_probs : DirichletPrior
        Prior of the latent class proportions (of a longitudinal model, at the first time point).
    success : BetaPrior
        Prior of every success probability of the G-DINA items with the identity link, before
        truncation.
    intercept : NormalPrior
        Prior of the intercept of every item on the logit scale, and of the baseline utility
        :math:`b_{jh}` of every distractor of an MC-rDINA item.
    effects : NormalPrior
        Prior of every main effect and interaction of the items on the logit scale, before
        truncation, and of the effects :math:`d_{jh}` of the key's attributes on the utilities of
        an MC-rDINA item.
    options : DirichletPrior
        Prior of the option probabilities in every group of an MC-DINA item.
    transitions : DirichletPrior
        Prior of every row of the transition matrices of a longitudinal model, over the classes
        that ``no_forgetting`` leaves.
    learning : BetaPrior
        Prior of the learning probability :math:`P_k(0 \to 1)` of every attribute, for
        ``transitions="independent"``.
    forgetting : BetaPrior
        Prior of the forgetting probability :math:`P_k(1 \to 0)` of every attribute that can be
        forgotten, for ``transitions="independent"``.
    attribute_intercepts : NormalPrior
        Prior of the intercept :math:`d_k` of every attribute in a higher-order model.
    attribute_slopes : NormalPrior
        Prior of the slopes :math:`a_k` in a higher-order model, before truncation to
        :math:`a_k > 0`; with ``slopes="equal"`` of the common slope.
    """

    guessing: BetaPrior = field(default_factory=BetaPrior)
    slip: BetaPrior = field(default_factory=BetaPrior)
    class_probs: DirichletPrior = field(default_factory=DirichletPrior)
    success: BetaPrior = field(default_factory=BetaPrior)
    intercept: NormalPrior = field(default_factory=NormalPrior)
    effects: NormalPrior = field(default_factory=NormalPrior)
    options: DirichletPrior = field(default_factory=DirichletPrior)
    transitions: DirichletPrior = field(default_factory=DirichletPrior)
    learning: BetaPrior = field(default_factory=BetaPrior)
    forgetting: BetaPrior = field(default_factory=BetaPrior)
    attribute_intercepts: NormalPrior = field(default_factory=NormalPrior)
    attribute_slopes: NormalPrior = field(default_factory=NormalPrior)

    def __post_init__(self) -> None:
        """Validate the types of the priors."""
        for name in ("guessing", "slip", "success", "learning", "forgetting"):
            if not isinstance(getattr(self, name), BetaPrior):
                raise SpecificationError(f"{name} must be a BetaPrior.")
        for name in ("intercept", "effects", "attribute_intercepts", "attribute_slopes"):
            if not isinstance(getattr(self, name), NormalPrior):
                raise SpecificationError(f"{name} must be a NormalPrior.")
        for name in ("class_probs", "options", "transitions"):
            if not isinstance(getattr(self, name), DirichletPrior):
                raise SpecificationError(f"{name} must be a DirichletPrior.")


def summarize(entries: list[tuple[str, str, np.ndarray]]) -> pd.DataFrame:
    """Table of :meth:`GibbsResult.summary` from (parameter, name, draws) of every quantity."""
    rows = []
    for parameter, name, x in entries:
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


@dataclass(frozen=True, eq=False)
class GibbsResult:
    """Posterior draws of :func:`fit_gibbs`."""

    spec: Model
    """Model specification that was estimated."""
    draws: dict[str, np.ndarray]
    """Kept draws of every parameter, shape (n_chains, n_draws, ...): ``guessing`` and ``slip``
    (n_items) or, for a model with G-DINA items, ``success_probs`` (n_items, n_groups); for items
    on the logit scale also ``item_params`` (n_items, n_params), the intercept and the effects of
    ``param_names`` (NaN where an item has fewer); for an MC-DINA model ``option_probs`` (n_items,
    n_groups, n_options), for an MC-rDINA model with ``item_params``, the utilities of the
    distractors; ``class_probs`` (n_classes) and ``attribute_probs``, the attribute
    prevalences (n_attributes). A longitudinal model has instead of ``class_probs``
    ``initial_probs`` (n_classes), the proportions at the first time point, and
    ``transition_probs`` (n_times - 1, n_classes, n_classes), from the row to the column class;
    its ``attribute_probs`` are (n_times, n_attributes). With ``transitions="independent"`` it also
    has ``learning_probs`` and ``forgetting_probs`` (n_times - 1, n_attributes). A higher-order
    model also has ``attribute_intercepts`` and, unless they are fixed, ``attribute_slopes``
    (n_attributes; a common slope is repeated); its ``class_probs`` follow from them. Homogeneous
    transitions are repeated for every pair of time points, and impossible moves have probability
    0. The groups of an item are named by
    ``group_labels``; ``success_probs`` is NaN where an item has fewer groups or only forbidden
    classes belong to the group."""
    loglik: np.ndarray
    """Marginal log-likelihood (class memberships summed out) at every kept draw, shape
    (n_chains, n_draws)."""
    posterior: np.ndarray
    """Posterior class membership of the persons, shape (n_persons, n_classes), for a longitudinal
    model (n_persons, n_times, n_classes): the conditional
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
    """``n_chains``, ``n_warmup``, ``n_draws``, ``thin``, ``relabel`` (0 or 1) and, for items on
    the logit scale and MC-rDINA models, ``exact_polya_gamma`` (0 or 1)."""
    classes: np.ndarray | None = None
    """Draws of the persons' class (row of ``patterns``), shape (n_chains, n_draws, n_persons),
    for a longitudinal model (n_chains, n_draws, n_persons, n_times), with
    ``store_classes=True``."""
    group_labels: tuple[tuple[str, ...], ...] = ()
    """For ``success_probs``, the groups of every item: the reduced attribute patterns of a
    G-DINA item (over its required attributes in Q-matrix column order, e.g. ``"10"``), and
    ``"0"`` and ``"1"``, the ideal response, for a DINA or DINO item. For ``option_probs``, the
    options coded for the group, e.g. ``"2,3"``."""
    param_names: tuple[tuple[str, ...], ...] = ()
    """For ``item_params``, the names of the coefficients of every item, e.g. ``"intercept"``,
    ``"A1"`` and ``"A1:A2"``; for an MC-rDINA model with the codes of the distractors, e.g.
    ``"intercept:2"`` and ``"discrimination:2"``, or ``"discrimination:2,3"`` when they share the
    effect."""
    option_codes: tuple[tuple[int, ...], ...] = ()
    """For ``option_probs``, the response codes of the options of every item."""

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
        item_names = self.spec.measurement_model().response_items
        classes, times = pattern_labels(self.patterns), self.spec.times
        attributes = self.spec.attribute_names
        pairs = [f"{before}->{after}" for before, after in itertools.pairwise(times)]
        free: dict[str, np.ndarray] = {"class_probs": self.class_mask}
        if times:
            structure = TransitionStructure.of(
                self.spec, compile_design(self.spec.measurement_model())
            )
            if structure.homogeneous:
                pairs = ["*"]
            allowed = structure.allowed
            is_random = allowed & (allowed.sum(axis=1, keepdims=True) > 1)
            free["transition_probs"] = np.tile(is_random.ravel(), len(pairs))
            free["forgetting_probs"] = np.tile(structure.can_forget, len(pairs))
        labels: dict[str, list[str]] = {
            "guessing": list(item_names),
            "slip": list(item_names),
            "class_probs": classes,
            "initial_probs": classes,
            "transition_probs": [
                f"{pair}: {origin}->{destination}"
                for pair in pairs
                for origin in classes
                for destination in classes
            ],
            "learning_probs": [f"{pair}: {name}" for pair in pairs for name in attributes],
            "forgetting_probs": [f"{pair}: {name}" for pair in pairs for name in attributes],
            "attribute_intercepts": list(attributes),
            "attribute_slopes": list(attributes),
            "attribute_probs": [
                f"{name}_{time}" if times else name
                for time in times or ("",)
                for name in attributes
            ],
        }
        if isinstance(self.spec.latent, HigherOrder) and self.spec.latent.slopes == "equal":
            labels["attribute_slopes"] = ["*"]
        by_item = {"success_probs": self.group_labels, "item_params": self.param_names}
        entries = []
        for parameter, values in self.draws.items():
            if parameter == "option_probs":
                entries += [
                    (parameter, f"{item}[{group}]:{code}", values[:, :, j, g, h])
                    for j, item in enumerate(self.spec.response_items)
                    for g, group in enumerate(self.group_labels[j])
                    for h, code in enumerate(self.option_codes[j])
                    if not np.isnan(values[0, 0, j, g, h])
                ]
                continue
            if parameter in by_item:
                entries += [
                    (parameter, f"{item}[{label}]", values[:, :, j, g])
                    for j, item in enumerate(item_names)
                    for g, label in enumerate(by_item[parameter][j])
                    if not np.isnan(values[0, 0, j, g])
                ]
                continue
            flat = values.reshape(*values.shape[:2], -1)
            entries += [
                (parameter, name, flat[:, :, i])
                for i, name in enumerate(labels[parameter])
                if parameter not in free or free[parameter][i]
            ]
        return entries

    def summary(self) -> pd.DataFrame:
        r"""Posterior summary and convergence diagnostics of every parameter.

        Returns
        -------
        DataFrame
            One row per (``parameter``, ``name``): ``guessing`` and ``slip`` per item or
            ``success_probs`` per item and group (e.g. ``item3[10]``) and ``item_params`` per item
            and coefficient (e.g. ``item3[A1:A2]``), or ``option_probs`` per item, group and option
            (e.g. ``item3[2]:1``, option 1 in the group coded to option 2; an MC-rDINA model also
            has ``item_params``, e.g. ``item3[discrimination:1]``),
            ``class_probs`` per permitted attribute pattern and ``attribute_probs`` (prevalence)
            per attribute. For a longitudinal model ``initial_probs`` per pattern,
            ``transition_probs`` (e.g. ``pre->post: 00->10``) and ``attribute_probs`` per attribute
            and time point (e.g. ``A1_pre``), and with ``transitions="independent"``
            ``learning_probs`` and ``forgetting_probs`` (e.g. ``pre->post: A1``); homogeneous
            transitions are listed once (``*: 00->10``), impossible and certain moves not at all.
            For a higher-order model also ``attribute_intercepts`` and ``attribute_slopes`` per
            attribute (a common slope once, as ``*``).
            Columns ``mean``, ``sd``, ``q2.5``, ``q50``, ``q97.5`` (the central 95%
            interval and the median), ``mcse_mean``, ``rhat`` (rank-normalized
            split-:math:`\hat R`), ``ess_bulk`` and ``ess_tail`` (Vehtari et al., 2021).
        """
        return summarize(self._entries())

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
            One row per person and one column per attribute; for a longitudinal model the columns
            are (``time``, ``attribute``).
        """
        if method not in get_args(ProfileMethod):
            raise SpecificationError(f"Unknown method={method!r}; use 'EAP' or 'MAP'.")
        values = (
            self.posterior @ self.patterns
            if method == "EAP"
            else self.patterns[self.posterior.argmax(axis=-1)].astype(int)
        )
        if self.spec.is_longitudinal:
            columns = pd.MultiIndex.from_product(
                [self.spec.times, self.spec.attribute_names], names=["time", "attribute"]
            )
            return pd.DataFrame(
                values.reshape(len(values), -1), index=self.person_index, columns=columns
            )
        return pd.DataFrame(
            values, index=self.person_index, columns=list(self.spec.attribute_names)
        )

    def _check_binary(self) -> None:
        """Raise for a multiple-choice model."""
        if self.spec.is_mc:
            raise SpecificationError(
                "label_switching() and posterior_predictive_check() do not support "
                f"{self.spec.polytomous_kind} yet."
            )

    def _item_class_probs(self) -> np.ndarray:
        """Success probability of every item in every class at every draw, (M, S, J, C).

        The items are those of ``spec.measurement_model()``.
        """
        self._check_binary()
        if "success_probs" in self.draws:
            groups = np.nan_to_num(self.draws["success_probs"])
        else:
            groups = np.stack([self.draws["guessing"], 1 - self.draws["slip"]], axis=-1)
        H = compile_design(self.spec.measurement_model()).H
        probs: np.ndarray = np.einsum("jcg,msjg->msjc", H, groups, optimize=True)
        return probs

    def label_switching(self) -> _checks.LabelSwitching:
        r"""Look for classes that change their meaning along a chain or between the chains.

        Without a monotonicity constraint the posterior can have modes in which classes exchange
        their roles (for example mastery and non-mastery of an attribute). Averages over such
        draws mean nothing. The classes of every draw are matched to common labels by their success
        probabilities; a draw counts as relabelled when another labelling fits better by more than
        10 units of expected log-likelihood (Stephens, 2000, gives the general approach).

        Labels that all chains share are not questioned: check that the success probabilities rise
        with the attributes. When there are switches, use ``GDINA(monotone=True)``, or a prior on
        the effects with a positive mean for items on the logit scale.

        In a longitudinal model with invariant item parameters the labels are the same at all time
        points and change together. Without invariance the classes of every time point can exchange
        their roles separately, so every time point is matched for itself: ``chains`` has a row
        per chain and time point, and ``permutations`` an axis for the time points.

        Returns
        -------
        LabelSwitching
            ``within`` and ``between`` (bool), the table ``chains`` and the ``permutations``.

        Raises
        ------
        SpecificationError
            For a multiple-choice model.
        """
        permitted = np.flatnonzero(self.class_mask)
        labels = pattern_labels(self.patterns[permitted])

        def find(success: np.ndarray, class_probs: np.ndarray) -> _checks.LabelSwitching:
            found = _checks.find_label_switching(
                success[..., permitted],
                class_probs[..., permitted],
                self.posterior.shape[0],
                list(labels),
            )
            permutations = np.tile(np.arange(len(self.patterns)), (self.n_chains, self.n_draws, 1))
            permutations[..., permitted] = permitted[found.permutations]
            return _checks.LabelSwitching(chains=found.chains, permutations=permutations)

        success, times = self._item_class_probs(), self.spec.times
        if not times:
            return find(success, self.draws["class_probs"])
        by_time = _checks.time_marginals(
            self.draws["initial_probs"], self.draws["transition_probs"]
        )
        if self.spec.invariant:
            return find(success, by_time.sum(axis=2))
        n_items = success.shape[2] // len(times)
        every = [
            find(success[:, :, t * n_items : (t + 1) * n_items], by_time[:, :, t])
            for t in range(len(times))
        ]
        for time, found in zip(times, every, strict=True):
            found.chains.insert(1, "time", time)
        return _checks.LabelSwitching(
            chains=pd.concat([found.chains for found in every], ignore_index=True),
            permutations=np.stack([found.permutations for found in every], axis=2),
        )

    def posterior_predictive_check(
        self,
        data: Any,
        *,
        key: jax.Array,
        n_replicates: int = 500,
        item_names: Sequence[str] | None = None,
    ) -> _checks.PosteriorPredictiveCheck:
        r"""Compare fit statistics of the data with data sets drawn from the posterior.

        The statistics are those of :meth:`FitResult.item_fit` and :meth:`FitResult.item_pair_fit`:
        the proportion correct of every item, the correlation and the log odds ratio of every item
        pair, and the largest :math:`|z|` over the pairs of an item. For ``n_replicates`` draws of
        the parameters, evenly spaced over all chains, new classes and responses are drawn for as
        many persons as in the data, with the same missing responses. The posterior predictive
        p-value of a statistic is the share of the replicates that reach the observed value
        (Gelman, Meng & Stern, 1996).

        The data are used twice, to estimate and to check, so these p-values are not uniform under
        the right model but closer to 0.5: an extreme value is evidence of misfit, an inconspicuous
        one is weak evidence of fit. The proportions correct in particular are fitted almost
        exactly by most models.

        The items of a longitudinal model are the columns of its data, one per item and time point
        (e.g. ``item1_pre``), and the pairs include those of different time points. A new person
        gets a path of classes. With invariant item parameters the proportions correct are no
        longer fitted freely, so their p-values show items whose difficulty changes over time.
        With many classes and few persons per class the default prior of the transitions makes the
        classes less stable than they are, which shows as p-values near 0 of the pairs of
        different time points.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to (0/1, NaN missing).
        key : jax.Array
            PRNG key of the replicates.
        n_replicates : int
            Number of replicated data sets, at most the number of draws over all chains.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.

        Returns
        -------
        PosteriorPredictiveCheck
            The tables ``items`` and ``pairs`` and the ``overall`` p-values.

        Raises
        ------
        SpecificationError
            For a multiple-choice model, or ``data`` other than those of the fit.
        """
        self._check_binary()
        check_x64()
        check_count("n_replicates", n_replicates, 1)
        if self.spec.n_items < 2:
            raise SpecificationError("posterior_predictive_check() needs at least two items.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        if len(responses) != len(self.posterior):
            raise SpecificationError(
                f"data must be the {len(self.posterior)} persons the model was fitted to, got "
                f"{len(responses)}."
            )
        n_total = self.n_chains * self.n_draws
        if n_replicates > n_total:
            raise SpecificationError(
                f"n_replicates must be at most the {n_total} draws, got {n_replicates}."
            )
        chosen = np.linspace(0, n_total - 1, n_replicates).round().astype(int)

        def thinned(values: np.ndarray) -> np.ndarray:
            picked: np.ndarray = values.reshape(n_total, *values.shape[2:])[chosen]
            return picked

        success, transitions = thinned(self._item_class_probs()), None
        if self.spec.is_longitudinal:
            transitions = thinned(self.draws["transition_probs"])
            if self.spec.invariant:
                success = np.tile(success, (1, len(self.spec.times), 1))
        return _checks.predictive_check(
            key,
            success,
            thinned(self.draws["class_probs" if transitions is None else "initial_probs"]),
            np.where(observed > 0, responses, 0.0),
            np.asarray(observed, dtype=float),
            self.spec.response_items,
            transitions,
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
            ``person``, when stored); ``success_probs`` has the dims ``item`` and ``group``, and
            ``item_params`` ``item`` and ``param``; for a longitudinal model ``transition_probs``
            has the dims ``interval``, ``class`` and ``to_class``, ``learning_probs`` and
            ``forgetting_probs`` ``interval`` and ``attribute``, and ``attribute_probs`` and
            ``classes`` also ``time``. The
            proportions of classes that the attribute hierarchy forbids are 0. Group
            ``sample_stats`` holds ``loglik`` and group ``constant_data`` the ``q_matrix`` (and
            ``group_labels`` and ``param_names``). The ``attrs`` hold the settings and the priors.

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
        (spec.is_sequential and not spec.is_mc, "sequential models"),
        (bool(spec.group_names), "multiple-group models"),
        (bool(spec.components), "mixture models"),
        (bool(spec.cluster_classes), "multilevel models"),
        (spec.has_covariates, "covariates"),
        (spec.has_polytomous_attributes, "polytomous attributes"),
        (bool(spec.constrained_items), "fixed or equal item parameters"),
        (
            type(spec.latent) not in (Saturated, HigherOrder),
            f"the latent model {type(spec.latent).__name__}",
        ),
        (
            type(spec.latent) is HigherOrder and bool(spec.hierarchy_steps),
            "a higher-order model with an attribute hierarchy",
        ),
    ]
    for is_present, what in unsupported:
        if is_present:
            raise SpecificationError(f"fit_gibbs() does not support {what} yet.")
    if spec.is_mc:
        return
    supported = (DINA, DINO, GDINA, LLM)
    others = sorted({type(m).__name__ for _, m in spec.items if type(m) not in supported})
    if others:
        raise SpecificationError(
            f"fit_gibbs() supports DINA, DINO, GDINA and LLM items only, got {', '.join(others)}."
        )
    links = {m.link for _, m in spec.items if type(m) is GDINA}
    if "log" in links:
        raise SpecificationError("fit_gibbs() does not support GDINA items with link='log' yet.")
    if 0 < sum(_is_logit(spec)) < len(spec.items):
        raise SpecificationError(
            "fit_gibbs() does not support items on the logit scale (LLM, GDINA with link='logit') "
            "together with other items yet."
        )


def _is_logit(spec: Model) -> list[bool]:
    """Which items have normal priors on the logit scale."""
    return [
        type(model) is LLM or (type(model) is GDINA and model.link == "logit")
        for _, model in spec.items
    ]


def _has_groups(design: Design) -> np.ndarray:
    """Whether a permitted class belongs to each group of each item, shape (J, G)."""
    used: np.ndarray = design.H[:, np.asarray(design.class_mask, dtype=bool)].any(axis=1)
    return used


def _has_patterns(spec: Model) -> np.ndarray:
    """Which items distinguish all reduced patterns: G-DINA and LLM, not DINA and DINO.

    (A design calls one-attribute DINA items saturated, too.)
    """
    return np.array([type(model) in (GDINA, LLM) for _, model in spec.items])


def _is_subset(n_groups: int) -> np.ndarray:
    """Whether the attributes mastered in a group are among those of another, shape (G, G).

    The first required attribute is the most significant bit of the group number.
    """
    groups = np.arange(n_groups)
    subset: np.ndarray = (groups[:, None] & ~groups[None, :]) == 0
    return subset


def _group_labels(spec: Model, design: Design) -> tuple[tuple[str, ...], ...]:
    """Reduced patterns of the G-DINA and LLM items, ideal responses of the others."""
    return tuple(
        labels if is_gdina else ("0", "1")
        for is_gdina, labels in zip(_has_patterns(spec), design.reduced_labels, strict=True)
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
    is_gdina = _has_patterns(spec)
    prior_a[~is_gdina, :2] = priors.guessing.a, priors.slip.b
    prior_b[~is_gdina, :2] = priors.guessing.b, priors.slip.a
    ordered = np.asarray(design.monotone, dtype=bool) | ~is_gdina
    used = _has_groups(design)
    below = _is_subset(n_groups) & ~np.eye(n_groups, dtype=bool) & ordered[:, None, None]
    below = below & used[:, :, None] & used[:, None, :]
    n_required = np.where(is_gdina, design.n_required, 1)
    n_mastered = np.array([int(g).bit_count() for g in groups])
    return _gibbs.GroupPrior(
        a=jnp.asarray(prior_a),
        b=jnp.asarray(prior_b),
        below=jnp.asarray(below),
        share=jnp.asarray(np.minimum(n_mastered / n_required[:, None], 1.0)),
    )


def _group_rows(design: Design) -> np.ndarray:
    """Design rows of the groups of every item, shape (J, G, P); 0 for groups without a class."""
    permitted = np.asarray(design.class_mask, dtype=bool)
    H = design.H[:, permitted]
    first = np.eye(H.shape[1])[H.argmax(axis=1)] * H.any(axis=1)[:, :, None]  # (J, G, C)
    rows: np.ndarray = np.einsum("jgc,jcp->jgp", first, design.M[:, permitted])
    return rows


def _logit_prior(design: Design, priors: GibbsPriors) -> _gibbs.LogitPrior:
    """Design, priors and order constraints of the items for :data:`_gibbs.LOGIT_ITEMS`."""
    n_items, n_params = design.mask.shape
    mask = np.asarray(design.mask, dtype=bool)
    is_intercept = np.arange(n_params) == 0
    mean = np.where(is_intercept, priors.intercept.mean, priors.effects.mean)
    sd = np.where(is_intercept, priors.intercept.sd, priors.effects.sd)
    matrix = np.where(mask[:, None, :], design.M, 0.0)
    permitted = np.asarray(design.class_mask, dtype=bool)
    rows, used = _group_rows(design), _has_groups(design)
    n_groups = used.shape[1]
    lower, higher = np.nonzero(_is_subset(n_groups) & ~np.eye(n_groups, dtype=bool))
    n_mastered = np.array([g.bit_count() for g in range(n_groups)])
    increases, rise = [], np.zeros((n_items, n_params))
    for j in range(n_items):
        both = used[j, lower] & used[j, higher] & bool(design.monotone[j])
        increases.append(np.unique((rows[j, higher] - rows[j, lower])[both], axis=0))
        share = design.H[j][permitted] @ n_mastered / design.n_required[j]
        rise[j, mask[j]] = np.linalg.lstsq(matrix[j][permitted][:, mask[j]], share)[0]
    padded = np.zeros((n_items, max(map(len, increases)), n_params))
    for j, differences in enumerate(increases):
        padded[j, : len(differences)] = differences
    return _gibbs.LogitPrior(
        mean=jnp.asarray(np.where(mask, mean, 0.0)),
        precision=jnp.asarray(np.where(mask, 1 / sd**2, 1.0)),
        design=jnp.asarray(matrix),
        monotone=jnp.asarray(design.monotone, dtype=bool),
        increases=jnp.asarray(padded),
        rise=jnp.asarray(rise),
    )


def _option_prior(design: Design, priors: GibbsPriors) -> _gibbs.GroupPrior:
    """Beta priors of the steps of MC-DINA items and starting values that favour coded options."""
    prior_a, prior_b = vb_item_priors(design, VB(option_prior=priors.options))
    share = np.full(prior_a.shape, 0.5)
    for j, option_sets in enumerate(design.option_sets):
        share[j, : len(option_sets)] = option_step_probs(
            option_sets, int(design.item_step[j]), design.n_options(j)
        )
    return _gibbs.GroupPrior(
        a=jnp.asarray(prior_a),
        b=jnp.asarray(prior_b),
        below=jnp.zeros((*prior_a.shape, prior_a.shape[1]), dtype=bool),
        share=jnp.asarray(share),
    )


def _utility_prior(
    utilities: UtilityDesign, design: Design, priors: GibbsPriors
) -> _gibbs.UtilityPrior:
    """Branch design and priors of MC-rDINA items for :data:`_gibbs.UTILITY_ITEMS`."""
    kinds = utilities.kinds  # 0 intercept, 1 effect, -1 padding
    mean = np.select([kinds == 0, kinds == 1], [priors.intercept.mean, priors.effects.mean], 0.0)
    sd = np.select([kinds == 0, kinds == 1], [priors.intercept.sd, priors.effects.sd], 1.0)
    return _gibbs.UtilityPrior(
        design=jnp.asarray(np.einsum("jlg,jgp->jlp", design.H, utilities.branch_design)),
        offsets=jnp.asarray(utilities.offsets),
        row_item=jnp.asarray(utilities.row_item),
        mean=jnp.asarray(mean),
        precision=jnp.asarray(1 / sd**2),
        is_effect=jnp.asarray(kinds == 1),
    )


def _pass_probs(utilities: UtilityDesign, item_params: np.ndarray) -> np.ndarray:
    r"""Probabilities :math:`1 - \sigma(\psi_{tg})` of passing every branch, (..., J, G)."""
    logits = utilities.offsets[:, None] + np.einsum(
        "...jp,jgp->...jg", item_params[..., utilities.row_item, :], utilities.branch_design
    )
    probs: np.ndarray = scipy.special.expit(-logits)
    return probs


def _option_probs(design: Design, steps: np.ndarray) -> np.ndarray:
    r"""Option probabilities :math:`(1 - s_{jg,h+1})\prod_{x \le h} s_{jgx}` from the steps.

    ``steps`` has shape (..., J, G) over the design rows; the result (..., n_items, G, H), NaN for
    options and groups that an item does not have.
    """
    used = _has_groups(design)
    n_items = int(design.item_source.max()) + 1
    n_options = max(design.n_options(j) for j in range(len(design.item_step)))
    probs = np.full((*steps.shape[:-2], n_items, steps.shape[-1], n_options), np.nan)
    for j in range(n_items):
        rows = np.flatnonzero(design.item_source == j)
        rows = rows[np.argsort(design.item_step[rows])]
        groups = np.flatnonzero(used[rows[0]])
        step = np.moveaxis(steps[..., rows, :][..., groups], -2, -1)  # (..., group, step)
        one = np.ones((*step.shape[:-1], 1))
        reach = np.concatenate([one, np.cumprod(step, axis=-1)], axis=-1)
        values = reach * np.concatenate([1 - step, one], axis=-1)
        for g, group in enumerate(groups):
            probs[..., j, group, : len(rows) + 1] = values[..., g, :]
    return probs


def _relabelling(spec: Model, design: Design, prior: Any) -> _gibbs.Relabelling:
    """Permutations of the permitted classes that ``relabel=True`` draws from.

    All of them for up to 4 classes; otherwise those that rename attributes and exchange mastery
    and non-mastery, and the exchanges of two classes.
    """
    if spec.is_longitudinal:
        raise SpecificationError("relabel=True does not support longitudinal models yet.")
    if type(spec.latent) is not Saturated:
        raise SpecificationError("relabel=True needs the saturated latent distribution.")
    if not isinstance(prior, _gibbs.GroupPrior) or bool(np.asarray(prior.below).any()):
        raise SpecificationError(
            "relabel=True needs an MC-DINA model, or GDINA items with the identity link and "
            "monotone=False only: a monotonicity constraint already fixes the labels."
        )
    n_attributes = spec.n_attributes
    if n_attributes > MAX_RELABEL_ATTRIBUTES:
        raise SpecificationError(
            f"relabel=True supports at most {MAX_RELABEL_ATTRIBUTES} attributes, got "
            f"{n_attributes}."
        )
    mask = np.asarray(design.class_mask, dtype=bool)
    permitted, n_classes = np.flatnonzero(mask), len(mask)
    if len(permitted) <= 4:
        group = np.tile(np.arange(n_classes), (math.factorial(len(permitted)), 1))
        group[:, permitted] = list(itertools.permutations(permitted))
        swaps = np.zeros((0, 2), dtype=int)
    else:
        patterns = np.asarray(design.patterns, dtype=int)
        number = {tuple(pattern): c for c, pattern in enumerate(patterns)}
        candidates = np.array(
            [
                [number[tuple(row)] for row in patterns[:, list(order)] ^ np.array(flips)]
                for order in itertools.permutations(range(n_attributes))
                for flips in itertools.product((0, 1), repeat=n_attributes)
            ]
        )
        group = candidates[(mask[candidates] == mask).all(axis=1)]
        swaps = np.array(list(itertools.combinations(permitted, 2)))
    return _gibbs.Relabelling(group=jnp.asarray(group), swaps=jnp.asarray(swaps))


def _transition_prior(spec: Model, design: Design, priors: GibbsPriors) -> _gibbs.TransitionPrior:
    """Restrictions and prior of the transitions of a longitudinal model."""
    structure = TransitionStructure.of(spec, design)
    n_pairs, n_blocks = structure.n_pairs, structure.n_blocks
    learning, forgetting = priors.learning, priors.forgetting
    shapes = [[learning.b, learning.a], [forgetting.a, forgetting.b]]
    return _gibbs.TransitionPrior(
        block=jnp.zeros(n_pairs, dtype=int) if structure.homogeneous else jnp.arange(n_pairs),
        allowed=jnp.asarray(structure.allowed),
        can_forget=jnp.asarray(structure.can_forget),
        patterns=jnp.asarray(structure.patterns, dtype=float),
        concentration=jnp.full(n_blocks, float(priors.transitions.concentration)),
        attribute_shapes=jnp.asarray(shapes, dtype=float),
    )


def _ability_prior(design: Design, priors: GibbsPriors) -> _gibbs.AbilityPrior:
    """Quadrature and priors of a higher-order model."""
    intercept, slope = priors.attribute_intercepts, priors.attribute_slopes
    return _gibbs.AbilityPrior(
        nodes=jnp.asarray(design.nodes),
        log_weights=jnp.asarray(design.log_weights),
        patterns=jnp.asarray(design.patterns, dtype=float),
        intercept_mean=jnp.asarray(float(intercept.mean)),
        intercept_precision=jnp.asarray(1 / float(intercept.sd) ** 2),
        slope_mean=jnp.asarray(float(slope.mean)),
        slope_precision=jnp.asarray(1 / float(slope.sd) ** 2),
    )


def check_count(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SpecificationError(f"{name} must be an integer >= {minimum}, got {value!r}.")


def check_polya_gamma(value: object) -> bool:
    """Check the option ``polya_gamma`` and return whether the draws are exact."""
    if value not in get_args(PolyaGammaMethod):
        raise SpecificationError(f"polya_gamma must be 'approximate' or 'exact', got {value!r}.")
    return value == "exact"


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
    relabel: bool = False,
    polya_gamma: PolyaGammaMethod = "approximate",
    progress: bool = False,
) -> GibbsResult:
    r"""Draw from the posterior of a DINA, DINO, G-DINA, LLM, MC-DINA or MC-rDINA model.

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

    A G-DINA item with the identity link (Yamaguchi & Templin, 2022) has a success probability
    :math:`\theta_{jg}` for every reduced attribute pattern :math:`g`. Step 1 draws each from
    its Beta distribution given the responses of the persons in the group. With
    ``GDINA(monotone=True)`` the distribution is truncated between the largest probability of
    the patterns with a subset of the attributes of :math:`g` and the smallest one of the patterns
    with a superset, so that mastering more attributes never lowers the success probability; with
    the default ``monotone=False`` it is not. The constraint also keeps the meaning of the
    classes from changing along a chain and is recommended.

    An item on the logit scale (Balamuta & Culpepper, 2022), :class:`~flexpydcm.LLM` or
    ``GDINA(link="logit")`` (the log-linear CDM), has normal priors on its intercept and effects,

    .. math::

        \operatorname{logit} P(x_{ij} = 1 \mid z_i = c) = \beta_{j0}
            + \sum_k \beta_{jk}\alpha_{ck} + \sum_{k<k'} \beta_{jkk'}\alpha_{ck}\alpha_{ck'}
            + \dots

    Step 1 draws the sum of the Pólya-Gamma variables of the persons in each class, given which the
    likelihood is normal in the coefficients, and then the coefficients: jointly from a normal
    distribution, or with ``monotone=True`` one at a time from normal distributions truncated to the
    monotonicity constraint, for the LLM :math:`\beta_{jk} \ge 0`. Without the constraint a class
    may change its meaning along a chain; :math:`\hat R` shows it, and a prior on the effects with a
    positive mean helps.

    A multiple-choice item of :meth:`Model.mc_dina` has option probabilities :math:`p_{jgh}` in
    every group :math:`g` of the classes, with the prior :math:`\mathrm{Dir}(a, \dots, a)` of
    Yamaguchi (2020). Step 1 draws them from :math:`\mathrm{Dir}(a + n_{jg0}, \dots,
    a + n_{jg,H_j-1})`, :math:`n_{jgh}` the number of persons in the group who chose option
    :math:`h`. No constraint relates the groups. The chains start where every group prefers its
    coded options, and with many persons they do not visit the modes of the posterior in which the
    classes have other labels, unless ``relabel=True``.

    An item of the MC-rDINA model (:meth:`Model.mc_rdina`; DeCarlo, 2025) has a utility
    :math:`u_{jh} = b_{jh} + d_{jh}\xi_j` for every distractor, relative to the key, with normal
    priors on the :math:`b_{jh}` (``intercept``) and :math:`d_{jh}` (``effects``). In
    stick-breaking form the choice is a sequence of binary choices (Linderman, Johnson & Adams,
    2015). Step 1 draws the sums of their Pólya-Gamma variables per class and then all utilities of
    an item jointly from a normal distribution. No constraint makes masters prefer the key; the
    chains start where they do.

    In a longitudinal model (:meth:`Model.longitudinal`) the classes of a person follow a Markov
    chain with the initial proportions :math:`\pi` and transition matrices :math:`\tau^{(t)}`. Step
    1 then counts the responses at all time points (with ``invariant=False``, at the time point of
    the item). Step 2 draws :math:`\pi` from the counts at the first time point, and every row
    :math:`\tau^{(t)}_{c\cdot}` from :math:`\mathrm{Dir}(\epsilon + n^{(t)}_{c1}, \dots,
    \epsilon + n^{(t)}_{cC})`, :math:`n^{(t)}_{cc'}` the number of persons who move from class
    :math:`c` to :math:`c'`. With ``no_forgetting`` the row covers only the classes that keep these
    attributes, and with ``homogeneous`` the counts are summed over :math:`t`. With
    ``transitions="independent"`` step 2 draws instead, for every attribute, the learning
    probability :math:`P_k(0 \to 1)` from :math:`\mathrm{Beta}(a_l + n_k(0,1), b_l + n_k(0,0))` and
    the forgetting probability from :math:`\mathrm{Beta}(a_f + n_k(1,0), b_f + n_k(1,1))`,
    :math:`n_k(a,b)` the number of moves of attribute :math:`k` from level :math:`a` to :math:`b`;
    the transition matrix is the product over the attributes. Step 3 draws the whole path
    of a person at once by forward filtering and backward sampling (Carter & Kohn, 1994).

    In a higher-order model (:class:`~flexpydcm.HigherOrder`; de la Torre & Douglas, 2004) the
    attributes depend on an ability,

    .. math::

        \operatorname{logit} P(\alpha_{ik} = 1 \mid \theta_i) = a_k\theta_i + d_k, \qquad
        \theta_i \sim N(0, 1),

    on the quadrature grid that EM uses. The slopes are positive, which fixes the direction of the
    ability. Step 2 updates the intercepts and slopes by slice sampling (Neal, 2003) given the
    numbers of persons in the classes, with the abilities integrated out; :math:`\pi` follows from
    them, and step 3 is unchanged. An attribute hierarchy is not
    supported with this model.

    Missing responses (NaN) are skipped. The item models may be mixed, except items on the logit
    scale with others, and an attribute hierarchy
    (:meth:`Model.with_hierarchy`) restricts the classes; the success probability of a pattern
    that only forbidden classes have is left out of the model.

    Parameters
    ----------
    spec : Model
        Model with :class:`~flexpydcm.DINA`, :class:`~flexpydcm.DINO` and
        :class:`~flexpydcm.GDINA` (identity link) items, or with :class:`~flexpydcm.LLM` and
        :class:`~flexpydcm.GDINA` (logit link) items, or an MC-DINA or MC-rDINA model
        (:meth:`Model.mc_dina`, :meth:`Model.mc_rdina`), and the :class:`~flexpydcm.Saturated`
        latent distribution or :class:`~flexpydcm.HigherOrder`.
        Binary models may be longitudinal, also with restricted transitions.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1, or the option codes of a multiple-choice model; NaN is missing.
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
        Priors; by default uniform, and N(0, 2²) on the logit scale.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    store_classes : bool
        Keep every draw of the persons' classes; otherwise only the posterior probabilities.
    relabel : bool
        Start every sweep by redrawing the labels of the classes from their posterior given the
        partition of the persons, so that the chains travel between the modes that differ in the
        labels. For MC-DINA models, and for :class:`~flexpydcm.GDINA` items with the identity link
        and ``monotone=False``, with at most 4 attributes; not for longitudinal
        models. Use it to see whether the data
        determine the labels: if they do, the results do not change; if not, averages over the
        draws mix classes with different meanings.
    polya_gamma : {"approximate", "exact"}
        How step 1 draws the Pólya-Gamma variables of items on the logit scale and of MC-rDINA
        models. Only their sum over the persons in the same class matters. ``"approximate"`` draws
        the sum at once, so that the time of this step hardly depends on the number of persons: 32
        terms of its series, and the rest as one gamma variate. The mean and the variance are exact,
        and the error of the skewness is below 1e-7 for logits within 10 of 0. ``"exact"`` draws one
        variable per response without approximation, in a time proportional to the number of
        persons. The two give different draws for the same ``key``. It has no effect on the other
        models, which have no such variables.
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
    Balamuta, J. J., & Culpepper, S. A. (2022). Exploratory restricted latent class models with
    monotonicity requirements under Pólya-gamma data augmentation. Psychometrika, 87(3), 903-945.
    doi:10.1007/s11336-021-09815-9

    Carter, C. K., & Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika, 81(3),
    541-553. doi:10.1093/biomet/81.3.541

    Culpepper, S. A. (2015). Bayesian estimation of the DINA model with Gibbs sampling. Journal
    of Educational and Behavioral Statistics, 40(5), 454-476. doi:10.3102/1076998615595403

    DeCarlo, L. T. (2025). On a reparameterization of the MC-DINA model. Applied Psychological
    Measurement. doi:10.1177/01466216251324938

    de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive
    diagnosis. Psychometrika, 69(3), 333-353. doi:10.1007/BF02295640

    Linderman, S. W., Johnson, M. J., & Adams, R. P. (2015). Dependent multinomial models made
    easy: Stick-breaking with the Pólya-gamma augmentation. Advances in Neural Information
    Processing Systems, 28.

    Neal, R. M. (2003). Slice sampling. Annals of Statistics, 31(3), 705-767.
    doi:10.1214/aos/1056562461

    Yamaguchi, K., & Templin, J. (2022). A Gibbs sampling algorithm with monotonicity constraints
    for diagnostic classification models. Journal of Classification, 39, 24-54.
    doi:10.1007/s00357-021-09392-7

    Yamaguchi, K. (2020). Variational Bayesian inference for the multiple-choice DINA model.
    Behaviormetrika, 47(1), 159-187. doi:10.1007/s41237-020-00104-w
    """
    warnings.warn(
        "fit_gibbs is experimental; its API may change without notice.",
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
    if priors is None:
        priors = GibbsPriors()
    elif not isinstance(priors, GibbsPriors):
        raise SpecificationError("priors must be a GibbsPriors.")
    _check_supported(spec)
    responses, observed, index = prepare_responses(spec, data, item_names=item_names)
    n_persons, n_times = len(responses), len(spec.times)
    # The items of the design: for a longitudinal model those of one time point or, without
    # measurement invariance, of every time point.
    items_spec = spec.measurement_model()
    design = compile_design(items_spec)
    if spec.is_longitudinal:
        by_time = time_arrays(spec, design, responses, observed)
        responses, observed = (x.reshape(n_persons * n_times, -1) for x in by_time)
    if spec.is_mc:
        one_group = np.zeros(len(responses), dtype=int)
        responses, observed = expand_responses(design, responses, observed, one_group)
    has_guessing = all(type(model) in (DINA, DINO) for _, model in spec.items)
    utilities = utility_design(spec, design) if spec.is_mc_rdina else None
    item_prior: Any
    if has_guessing:
        item_block = _gibbs.DINA_ITEMS
        item_prior = _gibbs.TwoGroupPrior(
            guessing_a=jnp.asarray(float(priors.guessing.a)),
            guessing_b=jnp.asarray(float(priors.guessing.b)),
            slip_a=jnp.asarray(float(priors.slip.a)),
            slip_b=jnp.asarray(float(priors.slip.b)),
        )
    elif utilities is not None:
        item_block = _gibbs.EXACT_UTILITY_ITEMS if exact else _gibbs.UTILITY_ITEMS
        item_prior = _utility_prior(utilities, design, priors)
    elif spec.is_mc:
        item_block = _gibbs.OPTION_ITEMS
        item_prior = _option_prior(design, priors)
    elif all(_is_logit(spec)):
        item_block = _gibbs.EXACT_LOGIT_ITEMS if exact else _gibbs.LOGIT_ITEMS
        item_prior = _logit_prior(design, priors)
    else:
        item_block = _gibbs.GROUP_ITEMS
        item_prior = _group_prior(items_spec, design, priors)
    latent_block = _gibbs.SATURATED_CLASSES
    if spec.is_longitudinal:
        is_independent = spec.transition_kind == "independent"
        latent_block = _gibbs.INDEPENDENT_ATTRIBUTES if is_independent else _gibbs.MARKOV_CLASSES
    elif isinstance(spec.latent, HigherOrder):
        latent_block = _gibbs.HIGHER_ORDER_CLASSES[spec.latent.slopes]
    relabelling = _relabelling(spec, design, item_prior) if relabel else None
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
                    transitions=(
                        _transition_prior(spec, design, priors) if spec.is_longitudinal else None
                    ),
                    relabelling=relabelling,
                    ability=(
                        _ability_prior(design, priors)
                        if isinstance(spec.latent, HigherOrder)
                        else None
                    ),
                ),
                item_block=item_block,
                latent_block=latent_block,
                store_classes=bool(store_classes),
                **settings,
            )
        )
    posterior = np.asarray(out.posterior).mean(axis=0)
    classes = None if out.classes is None else np.asarray(out.classes)
    latent_draws = {
        name.removeprefix("log_"): np.exp(values) if name.startswith("log_") else np.asarray(values)
        for name, values in out.latent.items()
    }
    if isinstance(spec.latent, HigherOrder) and spec.latent.slopes == "fixed":
        del latent_draws["attribute_slopes"]
    if spec.is_longitudinal:
        posterior = posterior.reshape(n_persons, n_times, -1)
        if classes is not None:
            classes = classes.reshape(*classes.shape[:2], n_persons, n_times)
        proportions = [latent_draws["initial_probs"]]
        for t in range(n_times - 1):
            step = latent_draws["transition_probs"][:, :, t]
            proportions.append(np.einsum("msc,mscd->msd", proportions[-1], step))
        latent_draws["attribute_probs"] = np.stack(proportions, axis=2) @ design.patterns
    else:
        latent_draws["attribute_probs"] = latent_draws["class_probs"] @ design.patterns
    item_draws = {name: np.asarray(values) for name, values in out.items.items()}
    param_names: tuple[tuple[str, ...], ...] = ()
    if utilities is not None:
        param_names = tuple(
            tuple(f"{kind}:{','.join(map(str, codes))}" for kind, codes in labels)
            for labels in utilities.labels
        )
        item_params = item_draws["item_params"]
        item_draws = {
            "item_params": np.where(utilities.kinds >= 0, item_params, np.nan),
            "option_probs": _option_probs(design, _pass_probs(utilities, item_params)),
        }
    elif "item_params" in item_draws:
        param_names = tuple(design.param_names)
        logits = np.einsum("...jp,jgp->...jg", item_draws["item_params"], _group_rows(design))
        item_draws["success_probs"] = scipy.special.expit(logits)
        item_draws["item_params"] = np.where(design.mask, item_draws["item_params"], np.nan)
    if spec.is_mc and utilities is None:
        item_draws = {"option_probs": _option_probs(design, item_draws["success_probs"])}
    elif not spec.is_mc and not has_guessing:
        item_draws["success_probs"] = np.where(
            _has_groups(design), item_draws["success_probs"], np.nan
        )
    group_labels: tuple[tuple[str, ...], ...] = ()
    if spec.is_mc:
        group_labels = tuple(
            tuple(design.param_names[int(np.flatnonzero(design.item_source == j)[0])])
            for j in range(spec.n_items)
        )
    elif not has_guessing:
        group_labels = _group_labels(items_spec, design)
    options = {"relabel": int(relabel)}
    if "item_params" in item_draws:
        options["exact_polya_gamma"] = int(exact)
    result = GibbsResult(
        spec=spec,
        draws={**item_draws, **latent_draws},
        loglik=np.asarray(out.loglik),
        posterior=posterior,
        patterns=design.patterns,
        class_mask=np.asarray(design.class_mask, dtype=bool),
        person_index=index,
        priors=priors,
        settings={**settings, **options},
        classes=classes,
        group_labels=group_labels,
        param_names=param_names,
        option_codes=tuple(spec.options) if spec.is_mc else (),
    )
    _warn_convergence(result)
    return result


def _warn_convergence(result: GibbsResult) -> None:
    """Warn when R-hat of a parameter exceeds :data:`RHAT_LIMIT`."""
    is_checked = not (result.spec.is_mc or result.spec.is_longitudinal)
    method = "" if not is_checked else " and label_switching()"
    warn_high_rhat(result._entries(), f"GibbsResult.summary(){method}")


def warn_high_rhat(entries: list[tuple[str, str, np.ndarray]], see: str) -> None:
    """Warn when R-hat of an entry exceeds :data:`RHAT_LIMIT` (NaN: too few draws to tell)."""
    values = [(rhat(x), parameter, name) for parameter, name, x in entries]
    high = [value for value in values if value[0] > RHAT_LIMIT]
    if high:
        largest, parameter, name = max(high)
        warnings.warn(
            f"R-hat exceeds {RHAT_LIMIT} for {len(high)} of {len(values)} parameters (largest "
            f"{largest:.3f}, {parameter} of {name}): the chains have not mixed. Increase n_warmup "
            f"and n_draws, and compare the chains; see {see}.",
            ConvergenceWarning,
            stacklevel=4,
        )
