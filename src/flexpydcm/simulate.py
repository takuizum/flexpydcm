"""Data simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from flexpydcm._design import Design, compile_design, option_step_probs, starting_delta
from flexpydcm._tables import option_parameter_frame, parameter_frame
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

__all__ = ["SimulatedData", "simulate"]


@dataclass(frozen=True, eq=False)
class SimulatedData:
    """Simulated responses with the generating values."""

    responses: pd.DataFrame
    """Responses coded 0/1 (0, ..., H for sequential items, the option codes for an MC-DINA
    model), shape (n_persons, n_items). A longitudinal model has one column per item and time
    point (:attr:`flexpydcm.Model.response_items`)."""
    attributes: pd.DataFrame
    """True attribute patterns coded 0/1, shape (n_persons, n_attributes). For a longitudinal
    model the columns are (``time``, ``attribute``), shape (n_persons, T * n_attributes)."""
    parameters: pd.DataFrame
    """Generating item parameters: columns ``item``, ``param`` and ``value`` (``item``,
    ``group``, ``option`` and ``value``, the option probabilities, for an MC-DINA model)."""
    item_class_probs: np.ndarray
    """Generating success (step) probabilities, shape (n_rows, n_classes)."""
    class_probs: np.ndarray
    """Generating class proportions (at the first time point of a longitudinal model), shape
    (n_classes,), or (n_persons, n_classes) when given per person."""
    transition_probs: np.ndarray | None = None
    """Generating transition probabilities of a longitudinal model, shape
    (T - 1, n_classes, n_classes); ``None`` otherwise."""


def simulate(
    spec: Model,
    n_persons: int,
    *,
    guessing: Any = 0.2,
    slip: Any = 0.2,
    class_probs: Any = None,
    transition_probs: Any = None,
    seed: int | np.random.Generator | None = None,
) -> SimulatedData:
    r"""Simulate responses from a model specification.

    Persons mastering none of an item's required attributes succeed with probability
    ``guessing`` and those mastering all of them with ``1 - slip``; partial mastery is
    interpolated additively on the link scale of the item model. For a sequential model
    these are the probabilities of every step (see :meth:`Model.sequential`), and an item's
    response is the number of steps passed before the first failure.

    For an MC-DINA model (see :meth:`Model.mc_dina`) a person chooses one of the options coded
    for their group with total probability ``1 - slip`` and one of the other options with
    total probability ``slip``, evenly within both sets; a group with no or every option coded
    chooses evenly among all options. ``guessing`` is not used.

    For a longitudinal model (see :meth:`Model.longitudinal`) the class at the first time
    point is drawn from ``class_probs`` and the later ones from the Markov chain with
    ``transition_probs``:

    .. math::

        P(\alpha_{i1} = c) = \pi_c, \qquad
        P(\alpha_{i,t+1} = c' \mid \alpha_{it} = c) = \tau^{(t)}_{cc'}.

    Parameters
    ----------
    spec : Model
        Model specification; not an MC-rDINA model, nor one with groups, mixture components or
        clusters (simulate each of them from the model without them and concatenate).
    n_persons : int
        Number of persons.
    guessing, slip : float or array-like of shape (n_rows,)
        Guessing and slip probabilities per Q-matrix row (item, or step of a sequential
        item; item and time point of a longitudinal model without measurement invariance),
        with ``guessing < 1 - slip``. For an MC-DINA model ``slip`` is per item.
    class_probs : array-like of shape (n_classes,) or (n_persons, n_classes), optional
        Class proportions in counting order of the attribute patterns (default:
        uniform over the patterns permitted by the attribute hierarchy). The latent
        distribution of ``spec`` is not used. One row per person gives every person its own
        proportions, as in a model with covariates (for example
        :meth:`FitResult.prior_class_probs`); not for a longitudinal model.
    transition_probs : array-like of shape (n_classes, n_classes) or (T - 1, n_classes, \
n_classes), optional
        Transition probabilities of a longitudinal model, from the row class to the column
        class, the same for every pair of consecutive time points or one matrix per pair;
        every row is normalised. Default: the attributes change independently, an attribute
        that is not mastered is acquired with probability 0.3 and a mastered one is lost
        with probability 0.1.
    seed : int or numpy.random.Generator, optional
        Seed or generator.

    Returns
    -------
    SimulatedData

    Raises
    ------
    SpecificationError
        If ``spec`` is not supported or the generating values are not valid.
    """
    if spec.groups is not None:
        raise SpecificationError(
            "simulate() does not support multiple-group models; simulate each group and "
            "concatenate."
        )
    if spec.is_mc_rdina:
        raise SpecificationError("simulate() does not support MC-rDINA models yet.")
    if spec.components:
        raise SpecificationError(
            "simulate() does not support mixture models; simulate each component and concatenate."
        )
    if spec.cluster_classes:
        raise SpecificationError(
            "simulate() does not support multilevel models; simulate each cluster from the model "
            "without with_clusters(), with the class_probs of its cluster class, and concatenate."
        )
    if transition_probs is not None and not spec.is_longitudinal:
        raise SpecificationError("transition_probs is only for longitudinal models.")
    guessing = np.asarray(guessing, dtype=float)
    slip = np.asarray(slip, dtype=float)
    if spec.is_mc:
        if (slip <= 0).any() or (slip >= 1).any():
            raise SpecificationError("slip must satisfy 0 < slip < 1.")
    elif (guessing <= 0).any() or (slip <= 0).any() or (guessing >= 1 - slip).any():
        raise SpecificationError("guessing and slip must satisfy 0 < guessing < 1 - slip < 1.")
    if n_persons < 1:
        raise SpecificationError(f"n_persons must be >= 1, got {n_persons}.")
    n_classes = spec.n_classes
    design = compile_design(spec.measurement_model())
    if class_probs is None:
        proportions = design.class_mask / design.class_mask.sum()
    else:
        proportions = np.asarray(class_probs, dtype=float)
        per_person = proportions.ndim == 2 and not spec.is_longitudinal
        if (
            proportions.shape not in ((n_classes,), (n_persons, n_classes))
            or (proportions.ndim == 2 and not per_person)
            or (proportions < 0).any()
            or (proportions.sum(axis=-1) <= 0).any()
        ):
            raise SpecificationError(
                f"class_probs must be {n_classes} non-negative values with a positive sum, or "
                f"one such row per person ({n_persons}, not for a longitudinal model)."
            )
        proportions = proportions / proportions.sum(axis=-1, keepdims=True)

    if spec.is_mc:
        delta = _option_delta(spec, design, 1 - slip)
    else:
        delta = starting_delta(design, low=guessing, high=1 - slip)
    eta = np.einsum("jlp,jp->jl", design.M, delta)
    link_id = design.link_id[:, None]
    probs = np.where(link_id == 0, eta, np.where(link_id == 1, 1 / (1 + np.exp(-eta)), np.exp(eta)))

    rng = np.random.default_rng(seed)
    if proportions.ndim == 2:  # inverse-CDF draw of every person's class
        cumulative = np.cumsum(proportions, axis=1)
        draws = rng.random((n_persons, 1)) * cumulative[:, -1:]
        classes = np.minimum((cumulative <= draws).sum(axis=1), n_classes - 1)
    else:
        classes = rng.choice(n_classes, size=n_persons, p=proportions)
    if spec.is_longitudinal:
        return _simulate_longitudinal(
            spec, design, delta, probs, proportions, transition_probs, classes, rng
        )
    success = rng.random((n_persons, len(design.item_step))) < probs[:, classes].T
    responses = np.zeros((n_persons, spec.n_items))
    for j in range(spec.n_items):  # a sequential item stops at the first failed step
        rows = np.flatnonzero(design.item_source == j)
        ordered = success[:, rows[np.argsort(design.item_step[rows])]]
        responses[:, j] = np.cumprod(ordered, axis=1).sum(axis=1)
        if spec.is_mc:  # the steps passed are the position of the chosen option
            responses[:, j] = np.asarray(spec.options[j])[responses[:, j].astype(int)]
    if spec.is_mc:
        parameters = option_parameter_frame(spec, design, delta, None)
        parameters = parameters.drop(columns="se").rename(columns={"estimate": "value"})
    else:
        parameters = parameter_frame(design, {"value": delta})
    return SimulatedData(
        responses=pd.DataFrame(responses, columns=list(spec.response_items)),
        attributes=pd.DataFrame(
            design.patterns[classes].astype(int), columns=list(spec.attribute_names)
        ),
        parameters=parameters,
        item_class_probs=probs,
        class_probs=proportions,
    )


def _option_delta(spec: Model, design: Design, coded: np.ndarray) -> np.ndarray:
    """Step probabilities of an MC-DINA model whose groups choose their coded options.

    ``coded`` is the total probability of the coded options, a scalar or one per item (see
    :func:`flexpydcm._design.option_step_probs`).
    """
    if coded.ndim > 0 and coded.shape != (spec.n_items,):
        raise SpecificationError(
            f"slip of an MC-DINA model must be a scalar or one value per item ({spec.n_items})."
        )
    coded = np.broadcast_to(coded, (spec.n_items,))
    delta = np.zeros(design.mask.shape)
    for row in range(design.mask.shape[0]):
        option_sets = design.option_sets[row]
        delta[row, : len(option_sets)] = option_step_probs(
            option_sets,
            int(design.item_step[row]),
            design.n_options(row),
            float(coded[design.item_source[row]]),
        )
    return delta


def _default_transition(
    patterns: np.ndarray, acquire: float = 0.3, lose: float = 0.1
) -> np.ndarray:
    r"""Transition matrix of attributes that change independently.

    :math:`\tau_{cc'} = \prod_k P(\alpha'_k \mid \alpha_k)` with
    :math:`P(1 \mid 0) =` ``acquire`` and :math:`P(0 \mid 1) =` ``lose``.
    """
    before = patterns[:, None, :]
    after = patterns[None, :, :]
    stay = np.where(before == 1, 1 - lose, 1 - acquire)
    move = np.where(before == 1, lose, acquire)
    transition: np.ndarray = np.where(before == after, stay, move).prod(axis=2)
    return transition


def _simulate_longitudinal(
    spec: Model,
    design: Design,
    delta: np.ndarray,
    probs: np.ndarray,
    proportions: np.ndarray,
    transition_probs: Any,
    first: np.ndarray,
    rng: np.random.Generator,
) -> SimulatedData:
    """Simulate a hidden Markov model given the classes at the first time point."""
    n_times, n_base, n_classes = len(spec.times), len(spec.items), spec.n_classes
    if transition_probs is None:
        transition = _default_transition(design.patterns)
    else:
        transition = np.asarray(transition_probs, dtype=float)
    if transition.ndim == 2:
        transition = np.broadcast_to(transition, (n_times - 1, *transition.shape))
    if (
        transition.shape != (n_times - 1, n_classes, n_classes)
        or (transition < 0).any()
        or (transition.sum(axis=2) <= 0).any()
    ):
        raise SpecificationError(
            f"transition_probs must have shape ({n_classes}, {n_classes}) or "
            f"({n_times - 1}, {n_classes}, {n_classes}), with non-negative rows of positive sum."
        )
    transition = transition / transition.sum(axis=2, keepdims=True)
    classes = np.empty((len(first), n_times), dtype=int)
    classes[:, 0] = first
    for t in range(n_times - 1):
        cumulative = np.cumsum(transition[t][classes[:, t]], axis=1)
        draw = rng.random(len(first))[:, None]
        classes[:, t + 1] = np.minimum((draw > cumulative).sum(axis=1), n_classes - 1)
    responses = np.zeros((len(first), n_times * n_base))
    for t in range(n_times):
        # With invariant item parameters every time point uses the same design rows.
        rows = np.arange(n_base) + (0 if spec.invariant else t * n_base)
        success = rng.random((len(first), n_base)) < probs[np.ix_(rows, classes[:, t])].T
        responses[:, t * n_base : (t + 1) * n_base] = success
    columns = pd.MultiIndex.from_product(
        [spec.times, spec.attribute_names], names=["time", "attribute"]
    )
    return SimulatedData(
        responses=pd.DataFrame(responses, columns=list(spec.response_items)),
        attributes=pd.DataFrame(
            design.patterns[classes].astype(int).reshape(len(first), -1), columns=columns
        ),
        parameters=parameter_frame(design, {"value": delta}),
        item_class_probs=probs,
        class_probs=proportions,
        transition_probs=transition,
    )
