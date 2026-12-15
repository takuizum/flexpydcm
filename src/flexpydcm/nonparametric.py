r"""Nonparametric classification of the attribute patterns (Shell layer).

These methods assign every person to the attribute pattern whose *ideal response vector* is
closest to the person's responses. They fit no item parameters and no distribution of the
attribute patterns, so they work with samples too small for marginal maximum likelihood.

- :class:`NPC`, the nonparametric classification method (Chiu & Douglas, 2013): the ideal
  responses of the DINA (``gate="and"``) or DINO (``gate="or"``) model, and the Hamming
  distance, optionally weighted by the item variances and with separate weights of guesses
  and slips. The classification is consistent for the DINA and DINO models and their
  generalisations with the same ideal responses (Wang & Douglas, 2015).
- :class:`GNPC`, the general nonparametric classification method (Chiu, Sun & Bian, 2018):
  the ideal response of a pattern that masters some, but not all, of the attributes an item
  requires lies between the DINA and DINO ones and is estimated from the data, alternately
  with the classification. Consistent for any item model of the G-DINA family (Chiu & Köhn,
  2019).

Both are checked against R NPCDTools (``NPC()`` and ``GNPC()``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args, overload

import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _nonparametric
from flexpydcm._data import prepare_responses
from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm._precision import check_x64
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.items import DINA
from flexpydcm.model import Model

__all__ = [
    "GNPC",
    "NPC",
    "GNPCResult",
    "NPCResult",
    "classify",
]

Gate = Literal["and", "or"]
Distance = Literal["hamming", "weighted_hamming"]

MAX_ITEM_WEIGHT = 1.0 / (0.95 * 0.05)
r"""Largest weight :math:`1 / \{\bar p_j (1 - \bar p_j)\}` of the weighted Hamming distance.

The weight of an item that (almost) everyone or no one answers correctly is that of
:math:`\bar p_j = 0.95` (as in R NPCDTools).
"""
EMPTY_GROUP_IDEAL = 0.01
"""Ideal response of a latent group of :class:`GNPC` that no person belongs to (as in NPCDTools).

Only latent groups that master some, but not all, of the required attributes are estimated;
this is the value of such a group without any observed response.
"""
TIE_TOLERANCE = 1e-10
"""Relative tolerance below which two distances are taken as equal (a tie)."""


@dataclass(frozen=True)
class NPC:
    r"""Settings of the nonparametric classification method (Chiu & Douglas, 2013).

    The ideal response of attribute pattern :math:`\alpha_m` to item :math:`j` is that of the
    DINA model (``gate="and"``) or of the DINO model (``gate="or"``),

    .. math::

        \eta^{\mathrm{and}}_{mj} = \prod_k \alpha_{mk}^{q_{jk}}, \qquad
        \eta^{\mathrm{or}}_{mj} = 1 - \prod_k (1 - \alpha_{mk})^{q_{jk}},

    and person :math:`i` is assigned to the pattern that minimises

    .. math::

        d(y_i, \eta_m) = \sum_j w_j \Bigl[ \omega_g\, y_{ij} (1 - \eta_{mj})
            + \omega_s (1 - y_{ij}) \eta_{mj} \Bigr]

    over the observed responses. ``distance="hamming"`` uses :math:`w_j = 1`, and
    ``"weighted_hamming"`` :math:`w_j = 1 / \{\bar p_j (1 - \bar p_j)\}` with the proportion
    correct :math:`\bar p_j`, so that a disagreement on an item with an extreme proportion
    correct counts more (at most :data:`MAX_ITEM_WEIGHT`). :math:`\omega_g` (``guess_weight``)
    and :math:`\omega_s` (``slip_weight``) weigh a correct response the pattern should fail and
    an incorrect response it should pass; unequal weights give the penalised Hamming distance
    of Chiu & Douglas (2013). R NPCDTools' ``distance = "penalized"`` is
    ``"weighted_hamming"`` with these weights.

    Parameters
    ----------
    gate : {"and", "or"}
        Conjunctive (DINA) or disjunctive (DINO) ideal responses; NPCDTools' ``gate``.
    distance : {"hamming", "weighted_hamming"}
        Item weights :math:`w_j`.
    guess_weight, slip_weight : float
        :math:`\omega_g` and :math:`\omega_s`, positive; NPCDTools' ``wg`` and ``ws``.
    """

    gate: Gate = "and"
    distance: Distance = "hamming"
    guess_weight: float = 1.0
    slip_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate settings."""
        if self.gate not in get_args(Gate):
            raise SpecificationError(f"Unknown gate={self.gate!r}; use 'and' or 'or'.")
        if self.distance not in get_args(Distance):
            raise SpecificationError(
                f"Unknown distance={self.distance!r}; use 'hamming' or 'weighted_hamming'."
            )
        for name in ("guess_weight", "slip_weight"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise SpecificationError(f"{name} must be positive and finite, got {value!r}.")


@dataclass(frozen=True)
class GNPC:
    r"""Settings of the general nonparametric classification method (Chiu, Sun & Bian, 2018).

    The ideal response of pattern :math:`\alpha_m` to item :math:`j` is a weighted mean of the
    conjunctive and disjunctive ideal responses of :class:`NPC`,

    .. math::

        \eta^{(w)}_{mj} = w_{mj}\, \eta^{\mathrm{or}}_{mj}
            + (1 - w_{mj})\, \eta^{\mathrm{and}}_{mj},

    so it is 1 for a pattern that masters all the attributes the item requires, 0 for one that
    masters none, and :math:`w_{mj} \in [0, 1]` otherwise. The weight depends on the pattern
    only through its latent group for the item, the required attributes it masters
    (:math:`\alpha_m \circ q_j`), as in the G-DINA model. Starting from a classification, the
    method alternates

    1. the least-squares weights given the classes :math:`c_i`: the proportion correct of the
       persons in the latent group,

       .. math::

           \hat w_{mj} = \frac{\sum_{i: c_i \in G_{mj}} y_{ij}}{\#\{i: c_i \in G_{mj}\}},

       (:data:`EMPTY_GROUP_IDEAL` for a latent group without persons), and
    2. the classification by the squared Euclidean distance
       :math:`\sum_j (y_{ij} - \eta^{(w)}_{mj})^2`,

    until at most a proportion ``tol`` of the persons change class. Both steps decrease the
    total distance :math:`\sum_i \sum_j (y_{ij} - \eta^{(w)}_{c_i j})^2`, so with
    ``tol=0`` the method stops at a classification that the next pair of steps leaves
    unchanged. A person whose current class is among the closest patterns keeps it.

    Parameters
    ----------
    start : NPC or "proportional"
        Starting classification: :class:`NPC` with these settings (the default is NPCDTools'),
        or the classification by the squared distance to the ideal responses with the fixed
        weights :math:`w_{mj} = \sum_k \alpha_{mk} q_{jk} / \sum_k q_{jk}` (NPCDTools'
        ``fixed.w = TRUE``).
    tol : float
        Stop when the proportion of persons who change class is at most ``tol``; NPCDTools'
        default is 0.001.
    max_iter : int
        Largest number of iterations.
    """

    start: NPC | Literal["proportional"] = NPC()
    tol: float = 0.0
    max_iter: int = 1000

    def __post_init__(self) -> None:
        """Validate settings."""
        if not isinstance(self.start, NPC) and self.start != "proportional":
            raise SpecificationError(
                f"start must be an NPC instance or 'proportional', got {self.start!r}."
            )
        if not (0 <= self.tol < 1):
            raise SpecificationError(f"tol must be in [0, 1), got {self.tol!r}.")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int | np.integer):
            raise SpecificationError(f"max_iter must be an integer, got {self.max_iter!r}.")
        if self.max_iter < 1:
            raise SpecificationError(f"max_iter must be at least 1, got {self.max_iter}.")


@dataclass(frozen=True)
class NPCResult:
    """Result of :func:`classify` with :class:`NPC`.

    Attributes
    ----------
    method : NPC
        Settings.
    q_matrix : DataFrame
        Q-matrix: items as the index, attributes as the columns.
    patterns : DataFrame
        Estimated attribute pattern (0/1) of every person: the index of the data as the index,
        the attributes as the columns.
    classes : Series
        Label of the estimated pattern of every person (such as ``"101"``).
    distances : DataFrame
        Distance of every person (rows) to the ideal responses of every pattern (columns, in
        the order ``000, 001, 010, ...``).
    n_tied : Series
        Number of patterns at the smallest distance; above 1 the class was drawn uniformly
        among them.
    ideal_responses : DataFrame
        Ideal response of every pattern (rows) to every item (columns).
    item_weights : Series
        Weight :math:`w_j` of every item in the distance.
    """

    method: NPC
    q_matrix: pd.DataFrame
    patterns: pd.DataFrame
    classes: pd.Series
    distances: pd.DataFrame
    n_tied: pd.Series
    ideal_responses: pd.DataFrame
    item_weights: pd.Series

    def __repr__(self) -> str:
        """Summarise the classification."""
        return _summary(self, f"Nonparametric classification (NPC, {self._description()})")

    def _description(self) -> str:
        method = self.method
        text = f"gate {method.gate}, {method.distance.replace('_', ' ')}"
        if (method.guess_weight, method.slip_weight) != (1.0, 1.0):
            text += f", guess weight {method.guess_weight:g}, slip weight {method.slip_weight:g}"
        return text


@dataclass(frozen=True)
class GNPCResult:
    r"""Result of :func:`classify` with :class:`GNPC`.

    Attributes
    ----------
    method : GNPC
        Settings.
    q_matrix : DataFrame
        Q-matrix: items as the index, attributes as the columns.
    patterns : DataFrame
        Estimated attribute pattern (0/1) of every person.
    classes : Series
        Label of the estimated pattern of every person (such as ``"101"``).
    distances : DataFrame
        Squared distance of every person (rows) to the final ideal responses of every pattern
        (columns, in the order ``000, 001, 010, ...``).
    n_tied : Series
        Number of patterns at the smallest distance in the last classification.
    ideal_responses : DataFrame
        Estimated ideal response :math:`\eta^{(w)}_{mj}` of every pattern (rows) to every item
        (columns), from the classes of the previous iteration.
    history : DataFrame
        One row per iteration: ``iteration``, ``changed`` (proportion of persons who changed
        class) and ``total_distance`` (the sum of the squared distances of the persons to
        their classes).
    n_iter : int
        Number of iterations.
    converged : bool
        Whether the proportion of persons who changed class fell to ``tol``.
    """

    method: GNPC
    q_matrix: pd.DataFrame
    patterns: pd.DataFrame
    classes: pd.Series
    distances: pd.DataFrame
    n_tied: pd.Series
    ideal_responses: pd.DataFrame
    history: pd.DataFrame
    n_iter: int
    converged: bool

    def __repr__(self) -> str:
        """Summarise the classification."""
        status = "converged" if self.converged else "not converged"
        return _summary(
            self,
            "General nonparametric classification (GNPC)",
            f"  iterations: {self.n_iter}  {status}  "
            f"total distance: {self.history['total_distance'].iloc[-1]:.4f}",
        )


def _summary(result: NPCResult | GNPCResult, title: str, *extra: str) -> str:
    persons, attributes = result.patterns.shape
    prevalence = ", ".join(f"{name}={value:.3f}" for name, value in result.patterns.mean().items())
    lines = [
        title,
        f"  persons: {persons}  items: {len(result.q_matrix)}  attributes: {attributes}",
        *extra,
        f"  ties: {int((result.n_tied > 1).sum())} persons",
        f"  attribute prevalence: {prevalence}",
    ]
    return "\n".join(lines)


@overload
def classify(
    data: Any,
    *,
    q_matrix: Any,
    method: NPC = ...,
    seed: int = ...,
    item_names: Sequence[str] | None = ...,
) -> NPCResult: ...


@overload
def classify(
    data: Any,
    *,
    q_matrix: Any,
    method: GNPC,
    seed: int = ...,
    item_names: Sequence[str] | None = ...,
) -> GNPCResult: ...


def classify(
    data: Any,
    *,
    q_matrix: Any,
    method: NPC | GNPC = NPC(),
    seed: int = 0,
    item_names: Sequence[str] | None = None,
) -> NPCResult | GNPCResult:
    """Classify persons into attribute patterns without a parametric model.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing. A missing response does not enter the distance
        (and, for :class:`GNPC`, the ideal responses); R NPCDTools does not accept missing
        responses.
    q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
        Binary Q-matrix. The index and columns of a DataFrame give the item and attribute
        names; the columns of a DataFrame ``data`` are matched to its index.
    method : NPC or GNPC
        Method and its settings.
    seed : int
        Seed of the uniform draw among the patterns at the smallest distance (a tie). The
        result is the same for the same seed.
    item_names : sequence of str, optional
        Column names when ``data`` is an array and ``q_matrix`` is not a DataFrame.

    Returns
    -------
    NPCResult or GNPCResult

    Raises
    ------
    PrecisionError
        If ``jax_enable_x64`` is disabled.
    SpecificationError
        If an argument is invalid.
    """
    check_x64()
    if not isinstance(method, NPC | GNPC):
        raise SpecificationError(f"method must be NPC or GNPC, got {type(method).__name__}.")
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise SpecificationError(f"seed must be an integer, got {seed!r}.")
    items: Sequence[str] | None = None
    if not isinstance(q_matrix, pd.DataFrame):
        if isinstance(data, pd.DataFrame):
            items = [str(column) for column in data.columns]
        elif item_names is not None:
            items = [str(name) for name in item_names]
    spec = Model.uniform(DINA(), q_matrix=q_matrix, items=items)
    responses, observed, index = prepare_responses(spec, data, item_names=item_names)
    if responses.shape[0] == 0:
        raise SpecificationError("data has no persons.")
    problem = _Problem.build(spec, responses, observed)
    rng = np.random.default_rng(seed)
    if isinstance(method, NPC):
        classes, distances, n_tied, ideal, weights = _npc(problem, method, rng)
        return NPCResult(
            method=method,
            q_matrix=problem.q_frame,
            ideal_responses=problem.frame(ideal),
            item_weights=pd.Series(weights, index=list(spec.item_names), name="weight"),
            **problem.outputs(classes, distances, n_tied, index),
        )
    return _gnpc(problem, method, rng, index)


@dataclass(frozen=True)
class _Problem:
    """Arrays shared by the methods."""

    responses: np.ndarray
    observed: np.ndarray
    patterns: np.ndarray
    labels: list[str]
    conjunctive: np.ndarray
    disjunctive: np.ndarray
    group: np.ndarray
    share: np.ndarray
    q_frame: pd.DataFrame

    @classmethod
    def build(cls, spec: Model, responses: np.ndarray, observed: np.ndarray) -> _Problem:
        q = spec.q_matrix.astype(float)
        n_attributes = q.shape[1]
        patterns = attribute_patterns(n_attributes)
        mastered = patterns @ q.T  # (M, J): required attributes mastered
        required = q.sum(axis=1)
        powers = 2 ** np.arange(n_attributes - 1, -1, -1)
        group = ((patterns[:, None, :] * q[None, :, :]) @ powers).astype(int)  # (M, J)
        return cls(
            responses=responses,
            observed=observed,
            patterns=patterns,
            labels=pattern_labels(patterns),
            conjunctive=(mastered == required).astype(float),
            disjunctive=(mastered > 0).astype(float),
            group=group,
            share=mastered / required,
            q_frame=pd.DataFrame(
                spec.q_matrix, index=list(spec.item_names), columns=list(spec.attribute_names)
            ),
        )

    def distances(
        self,
        ideal: np.ndarray,
        power: int,
        weights: Any = 1.0,
        guess: float = 1.0,
        slip: float = 1.0,
    ) -> np.ndarray:
        correct = self.observed * self.responses * weights * guess
        incorrect = self.observed * (1.0 - self.responses) * weights * slip
        return np.asarray(
            _nonparametric.distances(
                jnp.asarray(correct), jnp.asarray(incorrect), jnp.asarray(ideal), power
            )
        )

    def frame(self, ideal: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame(ideal, index=self.labels, columns=self.q_frame.index)
        frame.index.name = "pattern"
        return frame

    def outputs(
        self, classes: np.ndarray, distances: np.ndarray, n_tied: np.ndarray, index: pd.Index
    ) -> dict[str, Any]:
        labels = np.asarray(self.labels, dtype=object)
        return {
            "patterns": pd.DataFrame(
                self.patterns[classes].astype(int), index=index, columns=self.q_frame.columns
            ),
            "classes": pd.Series(labels[classes], index=index, name="pattern"),
            "distances": pd.DataFrame(distances, index=index, columns=self.labels),
            "n_tied": pd.Series(n_tied, index=index, name="n_tied"),
        }


def _assign(
    distances: np.ndarray, rng: np.random.Generator, current: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Closest pattern of every person, with ties drawn uniformly (or the current class kept)."""
    smallest = distances.min(axis=1, keepdims=True)
    tied = distances <= smallest + TIE_TOLERANCE * np.maximum(1.0, np.abs(smallest))
    n_tied = tied.sum(axis=1)
    keys = np.where(tied, rng.random(distances.shape), -1.0)
    if current is not None:
        rows = np.arange(len(current))
        keys[rows, current] = np.where(tied[rows, current], 2.0, -1.0)
    return keys.argmax(axis=1), n_tied


def _npc(
    problem: _Problem, method: NPC, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify by the NPC method; returns classes, distances, ties, ideal responses, weights."""
    ideal = problem.conjunctive if method.gate == "and" else problem.disjunctive
    n_items = problem.responses.shape[1]
    if method.distance == "hamming":
        weights = np.ones(n_items)
    else:
        n_observed = problem.observed.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (problem.observed * problem.responses).sum(axis=0) / n_observed
            weights = np.minimum(1.0 / (p * (1.0 - p)), MAX_ITEM_WEIGHT)
        weights = np.where(n_observed > 0, weights, MAX_ITEM_WEIGHT)
    distances = problem.distances(ideal, 1, weights, method.guess_weight, method.slip_weight)
    classes, n_tied = _assign(distances, rng)
    return classes, distances, n_tied, ideal, weights


def gnpc_ideal_responses(problem: _Problem, classes: np.ndarray) -> np.ndarray:
    r"""Ideal responses :math:`\eta^{(w)}_{mj}` of :class:`GNPC` given the classes, shape (M, J)."""
    sums, counts = (
        np.asarray(array)
        for array in _nonparametric.group_totals(
            jnp.asarray(problem.responses),
            jnp.asarray(problem.observed),
            jnp.asarray(classes),
            jnp.asarray(problem.group),
            len(problem.labels),
        )
    )
    columns = np.arange(problem.group.shape[1])
    group_sums = sums[problem.group, columns]
    group_counts = counts[problem.group, columns]
    with np.errstate(divide="ignore", invalid="ignore"):
        estimated = np.where(group_counts > 0, group_sums / group_counts, EMPTY_GROUP_IDEAL)
    return np.where(
        problem.conjunctive == 1, 1.0, np.where(problem.disjunctive == 0, 0.0, estimated)
    )


def _gnpc(problem: _Problem, method: GNPC, rng: np.random.Generator, index: pd.Index) -> GNPCResult:
    """Classify by the GNPC method."""
    if isinstance(method.start, NPC):
        classes = _npc(problem, method.start, rng)[0]
    else:
        fixed = problem.conjunctive + (problem.disjunctive - problem.conjunctive) * problem.share
        classes = _assign(problem.distances(fixed, 2), rng)[0]
    rows = np.arange(len(classes))
    history = []
    converged = False
    for iteration in range(1, method.max_iter + 1):
        ideal = gnpc_ideal_responses(problem, classes)
        distances = problem.distances(ideal, 2)
        updated, n_tied = _assign(distances, rng, current=classes)
        changed = float(np.mean(updated != classes))
        history.append((iteration, changed, float(distances[rows, updated].sum())))
        classes = updated
        if changed <= method.tol:
            converged = True
            break
    if not converged:
        warnings.warn(
            f"GNPC stopped after max_iter={method.max_iter} iterations with "
            f"{history[-1][1]:.4f} of the persons changing class (tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    return GNPCResult(
        method=method,
        q_matrix=problem.q_frame,
        ideal_responses=problem.frame(ideal),
        history=pd.DataFrame(history, columns=["iteration", "changed", "total_distance"]),
        n_iter=len(history),
        converged=converged,
        **problem.outputs(classes, distances, n_tied, index),
    )
