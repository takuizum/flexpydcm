"""Data simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from flexpydcm._design import compile_design, starting_delta
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model
from flexpydcm.result import parameter_frame

__all__ = ["SimulatedData", "simulate"]


@dataclass(frozen=True, eq=False)
class SimulatedData:
    """Simulated responses with the generating values."""

    responses: pd.DataFrame
    """Responses coded 0/1 (0, ..., H for sequential items), shape (n_persons, n_items)."""
    attributes: pd.DataFrame
    """True attribute patterns coded 0/1, shape (n_persons, n_attributes)."""
    parameters: pd.DataFrame
    """Generating item parameters: columns ``item``, ``param`` and ``value``."""
    item_class_probs: np.ndarray
    """Generating success (step) probabilities, shape (n_rows, n_classes)."""
    class_probs: np.ndarray
    """Generating class proportions, shape (n_classes,)."""


def simulate(
    spec: Model,
    n_persons: int,
    *,
    guessing: Any = 0.2,
    slip: Any = 0.2,
    class_probs: Any = None,
    seed: int | np.random.Generator | None = None,
) -> SimulatedData:
    """Simulate responses from a model specification.

    Persons mastering none of an item's required attributes succeed with probability
    ``guessing`` and those mastering all of them with ``1 - slip``; partial mastery is
    interpolated additively on the link scale of the item model. For a sequential model
    these are the probabilities of every step (see :meth:`Model.sequential`), and an item's
    response is the number of steps passed before the first failure.

    Parameters
    ----------
    spec : Model
        Model specification.
    n_persons : int
        Number of persons.
    guessing, slip : float or array-like of shape (n_rows,)
        Guessing and slip probabilities per Q-matrix row (item, or step of a sequential
        item), with ``guessing < 1 - slip``.
    class_probs : array-like of shape (n_classes,), optional
        Class proportions in binary counting order of the attribute patterns (default:
        uniform over the patterns permitted by the attribute hierarchy). The latent
        distribution of ``spec`` is not used.
    seed : int or numpy.random.Generator, optional
        Seed or generator.

    Returns
    -------
    SimulatedData
    """
    if spec.groups is not None:
        raise SpecificationError(
            "simulate() does not support multiple-group models; simulate each group and "
            "concatenate."
        )
    if spec.is_longitudinal:
        raise SpecificationError("simulate() does not support longitudinal models yet.")
    if spec.is_mc:
        raise SpecificationError("simulate() does not support MC-DINA models yet.")
    guessing = np.asarray(guessing, dtype=float)
    slip = np.asarray(slip, dtype=float)
    if (guessing <= 0).any() or (slip <= 0).any() or (guessing >= 1 - slip).any():
        raise SpecificationError("guessing and slip must satisfy 0 < guessing < 1 - slip < 1.")
    if n_persons < 1:
        raise SpecificationError(f"n_persons must be >= 1, got {n_persons}.")
    n_classes = spec.n_classes
    design = compile_design(spec)
    if class_probs is None:
        proportions = design.class_mask / design.class_mask.sum()
    else:
        proportions = np.asarray(class_probs, dtype=float)
        if proportions.shape != (n_classes,) or (proportions < 0).any() or proportions.sum() <= 0:
            raise SpecificationError(
                f"class_probs must be {n_classes} non-negative values with a positive sum."
            )
        proportions = proportions / proportions.sum()

    delta = starting_delta(design, low=guessing, high=1 - slip)
    eta = np.einsum("jlp,jp->jl", design.M, delta)
    link_id = design.link_id[:, None]
    probs = np.where(link_id == 0, eta, np.where(link_id == 1, 1 / (1 + np.exp(-eta)), np.exp(eta)))

    rng = np.random.default_rng(seed)
    classes = rng.choice(n_classes, size=n_persons, p=proportions)
    success = rng.random((n_persons, len(design.item_step))) < probs[:, classes].T
    responses = np.zeros((n_persons, spec.n_items))
    for j in range(spec.n_items):  # a sequential item stops at the first failed step
        rows = np.flatnonzero(design.item_source == j)
        ordered = success[:, rows[np.argsort(design.item_step[rows])]]
        responses[:, j] = np.cumprod(ordered, axis=1).sum(axis=1)
    return SimulatedData(
        responses=pd.DataFrame(responses, columns=list(spec.response_items)),
        attributes=pd.DataFrame(
            design.patterns[classes].astype(int), columns=list(spec.attribute_names)
        ),
        parameters=parameter_frame(design, {"value": delta}),
        item_class_probs=probs,
        class_probs=proportions,
    )
