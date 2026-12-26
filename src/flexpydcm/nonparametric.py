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

- :class:`MCNPC`, the nonparametric classification method for multiple-choice items (Wang,
  Chiu & Köhn, 2023): distractors coded to attributes make the ideal response an option.
- :func:`refine_q_matrix`, the Q-matrix refinement method (QR; Chiu, 2013): the q-vector of
  the item with the largest residual sum of squares under the NPC classification is replaced
  by the one that minimises it, item by item.

All are checked against R NPCDTools (``NPC()``, ``GNPC()``, ``MCNPC()`` and ``QR()``).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args, overload

import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _nonparametric
from flexpydcm._data import prepare_responses
from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm._polars import frame_to_pandas, q_to_pandas
from flexpydcm._precision import check_x64
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.items import DINA
from flexpydcm.model import Model

__all__ = [
    "GNPC",
    "MCNPC",
    "NPC",
    "GNPCResult",
    "MCNPCResult",
    "NPCResult",
    "QRefinement",
    "classify",
    "refine_q_matrix",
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
class MCNPC:
    r"""Settings of the nonparametric classification for multiple-choice items (MC-NPC).

    Wang, Chiu & Köhn (2023). Every option :math:`h` of item :math:`j` has a q-vector
    :math:`q_{jh}`; an option with a non-zero q-vector is *coded*. One coded option is the key.
    Unlike the MC-DINA model, the q-vectors of the coded distractors need not be nested in the
    key's. The coded options are ordered: the distractors by their number of attributes (ties by
    the q-vector read as a binary number, then by response code), then the key. The ideal
    response :math:`\eta_{mj}` of pattern :math:`\alpha_m` is the last coded option in this
    order whose attributes it masters all of, :math:`q_{jh} \preceq \alpha_m`; when it masters
    none, every non-coded option agrees with it. Person :math:`i` is assigned to the pattern
    that minimises

    .. math::

        d(x_i, \eta_m) = \sum_j w_{mj}\, 1\{x_{ij} \text{ disagrees with } \eta_{mj}\},

    over the observed responses, with :math:`w_{mj} = 1` when the ideal response is a coded
    option and otherwise, for an item with :math:`H_j` options of which :math:`C_j` are coded,

    .. math::

        w_{mj} = \frac{H_j - C_j + 1}{H_j} \quad (C_j < H_j), \qquad
        w_{mj} = 0 \quad (C_j = H_j),

    which downweights the disagreement of a pattern that should pick one of few non-coded
    options. The ordering and the weights are those of R NPCDTools' ``MCNPC()``.

    Parameters
    ----------
    keys : mapping of str to int, optional
        Key (response code) of every item. By default the key of an item is its option whose
        q-vector contains those of all other options; give the keys when no option does.
    """

    keys: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        """Validate settings."""
        if self.keys is None:
            return
        if not isinstance(self.keys, Mapping):
            raise SpecificationError("keys must be a mapping from items to options.")
        try:
            keys = {str(item): int(option) for item, option in self.keys.items()}
        except (TypeError, ValueError) as error:
            raise SpecificationError("The options in keys must be integers.") from error
        object.__setattr__(self, "keys", keys)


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


@dataclass(frozen=True)
class MCNPCResult:
    """Result of :func:`classify` with :class:`MCNPC`.

    Attributes
    ----------
    method : MCNPC
        Settings.
    q_matrix : DataFrame
        Option-level Q-matrix: (item, option) as the index, attributes as the columns.
    keys : Series
        Key of every item.
    patterns : DataFrame
        Estimated attribute pattern (0/1) of every person.
    classes : Series
        Label of the estimated pattern of every person (such as ``"101"``).
    distances : DataFrame
        Distance of every person (rows) to the ideal responses of every pattern (columns, in
        the order ``000, 001, 010, ...``).
    n_tied : Series
        Number of patterns at the smallest distance; above 1 the class was drawn uniformly
        among them.
    ideal_responses : DataFrame
        Ideal option of every pattern (rows) for every item (columns); NaN where the pattern
        masters no coded option, so that every non-coded option agrees with it.
    item_weights : DataFrame
        Weight :math:`w_{mj}` of every pattern (rows) and item (columns) in the distance.
    """

    method: MCNPC
    q_matrix: pd.DataFrame
    keys: pd.Series
    patterns: pd.DataFrame
    classes: pd.Series
    distances: pd.DataFrame
    n_tied: pd.Series
    ideal_responses: pd.DataFrame
    item_weights: pd.DataFrame

    def __repr__(self) -> str:
        """Summarise the classification."""
        return _summary(self, "Nonparametric classification of multiple-choice items (MC-NPC)")


@dataclass(frozen=True)
class QRefinement:
    r"""Result of :func:`refine_q_matrix`.

    Attributes
    ----------
    method : NPC
        Classification settings.
    q_matrix : DataFrame
        Refined Q-matrix: items as the index, attributes as the columns.
    initial_q_matrix : DataFrame
        Provisional Q-matrix.
    modified : DataFrame
        One row per changed entry: ``item``, ``attribute``, ``initial`` and ``refined``.
    initial_classes, classes : Series
        Pattern label of every person by :class:`NPC` with the provisional and the refined
        Q-matrix.
    rss : Series
        Residual sum of squares :math:`\sum_i (y_{ij} - \eta_{c_i j})^2` of every item under
        the refined Q-matrix and the classification ``classes``.
    history : DataFrame
        One row per step: ``sweep``, ``step``, ``item`` (the item updated), ``total_rss``
        (summed over the items, before the update) and ``changed`` (whether its q-vector
        changed).
    n_iter : int
        Number of sweeps over the items.
    converged : bool
        Whether the last sweep changed no q-vector.
    """

    method: NPC
    q_matrix: pd.DataFrame
    initial_q_matrix: pd.DataFrame
    modified: pd.DataFrame
    initial_classes: pd.Series
    classes: pd.Series
    rss: pd.Series
    history: pd.DataFrame
    n_iter: int
    converged: bool

    def __repr__(self) -> str:
        """Summarise the refinement."""
        status = "converged" if self.converged else "not converged"
        lines = [
            "Q-matrix refinement (QR)",
            f"  items: {len(self.q_matrix)}  attributes: {self.q_matrix.shape[1]}  "
            f"persons: {len(self.classes)}",
            f"  sweeps: {self.n_iter}  {status}",
            f"  modified entries: {len(self.modified)}",
            f"  total RSS: {float(self.history['total_rss'].iloc[0]):.4f} (provisional) -> "
            f"{float(self.rss.sum()):.4f} (refined)",
        ]
        return "\n".join(lines)


def _summary(result: NPCResult | GNPCResult | MCNPCResult, title: str, *extra: str) -> str:
    persons, attributes = result.patterns.shape
    prevalence = ", ".join(f"{name}={value:.3f}" for name, value in result.patterns.mean().items())
    n_items = result.ideal_responses.shape[1]
    lines = [
        title,
        f"  persons: {persons}  items: {n_items}  attributes: {attributes}",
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


@overload
def classify(
    data: Any,
    *,
    q_matrix: Any,
    method: MCNPC,
    seed: int = ...,
    item_names: Sequence[str] | None = ...,
) -> MCNPCResult: ...


def classify(
    data: Any,
    *,
    q_matrix: Any,
    method: NPC | GNPC | MCNPC = NPC(),
    seed: int = 0,
    item_names: Sequence[str] | None = None,
) -> NPCResult | GNPCResult | MCNPCResult:
    """Classify persons into attribute patterns without a parametric model.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1 (for :class:`MCNPC`, the chosen options); NaN is missing. A
        missing response does not enter the distance (and, for :class:`GNPC`, the ideal
        responses); R NPCDTools does not accept missing responses.
    q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
        Binary Q-matrix. The index and columns of a DataFrame give the item and attribute
        names; the columns of a DataFrame ``data`` are matched to its index. For
        :class:`MCNPC`, a DataFrame with one row for every option of every item and a
        two-level index (item, option), as in :meth:`Model.mc_dina`; the options are integer
        response codes and a non-coded option has a row of zeros. An array ``data`` has the
        items in the order of their first row.
    method : NPC, GNPC or MCNPC
        Method and its settings.
    seed : int
        Seed of the uniform draw among the patterns at the smallest distance (a tie). The
        result is the same for the same seed.
    item_names : sequence of str, optional
        Column names when ``data`` is an array and ``q_matrix`` is not a DataFrame.

    Returns
    -------
    NPCResult, GNPCResult or MCNPCResult

    Raises
    ------
    PrecisionError
        If ``jax_enable_x64`` is disabled.
    SpecificationError
        If an argument is invalid.
    """
    check_x64()
    if not isinstance(method, NPC | GNPC | MCNPC):
        raise SpecificationError(f"method must be NPC, GNPC or MCNPC, got {type(method).__name__}.")
    _check_seed(seed)
    rng = np.random.default_rng(seed)
    if isinstance(method, MCNPC):
        return _mcnpc(data, q_matrix, method, rng)
    problem, index = _prepare(data, q_matrix, item_names)
    if isinstance(method, NPC):
        classes, distances, n_tied, ideal, weights = _npc(problem, method, rng)
        return NPCResult(
            method=method,
            q_matrix=problem.q_frame,
            ideal_responses=problem.frame(ideal),
            item_weights=pd.Series(weights, index=problem.q_frame.index, name="weight"),
            **problem.outputs(classes, distances, n_tied, index),
        )
    return _gnpc(problem, method, rng, index)


def _check_seed(seed: Any) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise SpecificationError(f"seed must be an integer, got {seed!r}.")


def _prepare(
    data: Any, q_matrix: Any, item_names: Sequence[str] | None
) -> tuple[_Problem, pd.Index]:
    """Validate binary responses and an item-level Q-matrix."""
    data = frame_to_pandas(data)
    columns = [str(c) for c in data.columns] if isinstance(data, pd.DataFrame) else item_names
    q_matrix = q_to_pandas(q_matrix, items=columns)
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
    return _Problem.build(spec, responses, observed), index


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
        q_frame = pd.DataFrame(
            spec.q_matrix, index=list(spec.item_names), columns=list(spec.attribute_names)
        )
        return cls.from_q(q_frame, responses, observed)

    @classmethod
    def from_q(cls, q_frame: pd.DataFrame, responses: np.ndarray, observed: np.ndarray) -> _Problem:
        q = q_frame.to_numpy(dtype=float)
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
            q_frame=q_frame,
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
        return _outputs(
            self.patterns, self.labels, self.q_frame.columns, classes, distances, n_tied, index
        )


def _outputs(
    patterns: np.ndarray,
    labels: list[str],
    attributes: pd.Index,
    classes: np.ndarray,
    distances: np.ndarray,
    n_tied: np.ndarray,
    index: pd.Index,
) -> dict[str, Any]:
    """Patterns, classes, distances and ties of the persons as pandas objects."""
    return {
        "patterns": pd.DataFrame(patterns[classes].astype(int), index=index, columns=attributes),
        "classes": pd.Series(
            np.asarray(labels, dtype=object)[classes], index=index, name="pattern"
        ),
        "distances": pd.DataFrame(distances, index=index, columns=labels),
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


@dataclass(frozen=True)
class _OptionItems:
    """Option-level Q-matrix of multiple-choice items, validated."""

    q_frame: pd.DataFrame
    items: list[str]
    codes: list[np.ndarray]
    vectors: list[np.ndarray]
    keys: list[int]

    @classmethod
    def build(cls, q_matrix: Any, keys: Mapping[str, int] | None) -> _OptionItems:
        q_matrix = q_to_pandas(q_matrix, levels=2)
        if not isinstance(q_matrix, pd.DataFrame) or q_matrix.index.nlevels != 2:
            raise SpecificationError(
                "q_matrix of MCNPC must be a DataFrame indexed by (item, option)."
            )
        try:
            q = q_matrix.to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise SpecificationError("q_matrix must be numeric.") from error
        if q.size == 0 or not np.isin(q, (0.0, 1.0)).all():
            raise SpecificationError("q_matrix of MCNPC must be binary (0/1).")
        names = [str(item) for item in q_matrix.index.get_level_values(0)]
        try:
            option_codes = [int(option) for option in q_matrix.index.get_level_values(1)]
        except (TypeError, ValueError) as error:
            raise SpecificationError(
                "The options in the q_matrix index must be integers."
            ) from error
        items = list(dict.fromkeys(names))
        if keys is not None and set(keys) - set(items):
            unknown = ", ".join(sorted(set(keys) - set(items)))
            raise SpecificationError(f"keys names items not in the q_matrix: {unknown}.")
        codes, vectors, key_positions = [], [], []
        for item in items:
            chosen = sorted(
                (code, i)
                for i, (name, code) in enumerate(zip(names, option_codes, strict=True))
                if name == item
            )
            item_codes = np.array([code for code, _ in chosen])
            if len(set(item_codes)) != len(item_codes) or len(item_codes) < 2:
                raise SpecificationError(
                    f"Item {item!r} needs at least two options, each listed once."
                )
            item_vectors = q[[i for _, i in chosen]].astype(int)
            if keys is not None and item in keys:
                found = np.flatnonzero(item_codes == keys[item])
                if len(found) == 0:
                    raise SpecificationError(
                        f"The key {keys[item]} of item {item!r} is not one of its options."
                    )
                key = int(found[0])
            else:
                contains = np.flatnonzero((item_vectors >= item_vectors.max(axis=0)).all(axis=1))
                if len(contains) != 1:
                    raise SpecificationError(
                        f"Give the key of item {item!r} in MCNPC(keys=...): no single option has "
                        "a q-vector that contains those of all its other options."
                    )
                key = int(contains[0])
            if not item_vectors[key].any():
                raise SpecificationError(f"The key of item {item!r} must have a non-zero q-vector.")
            codes.append(item_codes)
            vectors.append(item_vectors)
            key_positions.append(key)
        frame = q_matrix.astype(int)
        return cls(q_frame=frame, items=items, codes=codes, vectors=vectors, keys=key_positions)

    def order(self, j: int) -> np.ndarray:
        """Positions of the coded options of item ``j``, the key last."""
        vectors = self.vectors[j]
        n_attributes = vectors.shape[1]
        values = vectors @ (2 ** np.arange(n_attributes - 1, -1, -1))
        distractors = [h for h in range(len(vectors)) if h != self.keys[j] and vectors[h].any()]
        distractors.sort(key=lambda h: (int(vectors[h].sum()), int(values[h]), h))
        return np.array([*distractors, self.keys[j]])

    def responses(self, data: Any) -> tuple[np.ndarray, np.ndarray, pd.Index]:
        """One-hot chosen options (N, S), the observed indicator (N, J) and the person index."""
        data = frame_to_pandas(data)
        if isinstance(data, pd.DataFrame):
            columns = [str(column) for column in data.columns]
            if set(columns) != set(self.items) or len(columns) != len(self.items):
                raise SpecificationError(
                    "The columns of data must be exactly the q_matrix's items."
                )
            frame = data.set_axis(columns, axis=1)[self.items]
        else:
            values = np.asarray(data)
            if values.ndim != 2 or values.shape[1] != len(self.items):
                raise SpecificationError(
                    f"data must have one column for each of the {len(self.items)} items."
                )
            frame = pd.DataFrame(values, columns=self.items)
        try:
            values = frame.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise SpecificationError("Responses must be numeric option codes or NaN.") from error
        if values.shape[0] == 0:
            raise SpecificationError("data has no persons.")
        observed = ~np.isnan(values)
        blocks, bad = [], []
        for j, codes in enumerate(self.codes):
            block = (values[:, j, None] == codes[None, :]).astype(float)
            if not (block.sum(axis=1) == observed[:, j]).all():
                bad.append(self.items[j])
            blocks.append(block)
        if bad:
            raise SpecificationError(
                "Responses of a multiple-choice item must be one of its options (the q_matrix "
                f"index) or NaN; not so for {', '.join(bad)}."
            )
        return np.hstack(blocks), observed.astype(float), frame.index


def mcnpc_ideal_responses(
    options: _OptionItems, patterns: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Ideal options, weights and agreement of :class:`MCNPC`.

    Returns
    -------
    ideal : ndarray of int, shape (M, J)
        Position of the ideal option of every pattern and item; -1 when the pattern masters no
        coded option.
    weights : ndarray, shape (M, J)
        :math:`w_{mj}`.
    matches : ndarray, shape (M, S)
        :math:`w_{mj} e_{mjh}` over the options of all items.
    """
    n_patterns = len(patterns)
    ideal = np.full((n_patterns, len(options.items)), -1)
    weights = np.ones((n_patterns, len(options.items)))
    blocks = []
    for j, vectors in enumerate(options.vectors):
        n_options = len(vectors)
        coded = vectors.any(axis=1)
        n_coded = int(coded.sum())
        for h in options.order(j):
            masters = (patterns >= vectors[h]).all(axis=1)
            ideal[masters, j] = h
        uncoded_weight = (n_options - n_coded + 1) / n_options if n_coded < n_options else 0.0
        none = ideal[:, j] < 0
        weights[none, j] = uncoded_weight
        agree = ideal[:, j, None] == np.arange(n_options)[None, :]
        agree[none] = ~coded
        blocks.append(agree * weights[:, j, None])
    return ideal, weights, np.hstack(blocks)


def _mcnpc(data: Any, q_matrix: Any, method: MCNPC, rng: np.random.Generator) -> MCNPCResult:
    """Classify multiple-choice responses by the MC-NPC method."""
    options = _OptionItems.build(q_matrix, method.keys)
    chosen, observed, index = options.responses(data)
    patterns = attribute_patterns(options.q_frame.shape[1])
    labels = pattern_labels(patterns)
    ideal, weights, matches = mcnpc_ideal_responses(options, patterns)
    distances = np.asarray(
        _nonparametric.option_distances(
            jnp.asarray(chosen), jnp.asarray(observed), jnp.asarray(weights), jnp.asarray(matches)
        )
    )
    classes, n_tied = _assign(distances, rng)
    codes = np.column_stack(
        [
            np.where(ideal[:, j] >= 0, c[np.maximum(ideal[:, j], 0)], np.nan)
            for j, c in enumerate(options.codes)
        ]
    )
    pattern_index = pd.Index(labels, name="pattern")
    return MCNPCResult(
        method=method,
        q_matrix=options.q_frame,
        keys=pd.Series(
            [int(c[k]) for c, k in zip(options.codes, options.keys, strict=True)],
            index=options.items,
            name="key",
        ),
        ideal_responses=pd.DataFrame(codes, index=pattern_index, columns=options.items),
        item_weights=pd.DataFrame(weights, index=pattern_index, columns=options.items),
        **_outputs(patterns, labels, options.q_frame.columns, classes, distances, n_tied, index),
    )


def refine_q_matrix(
    data: Any,
    *,
    q_matrix: Any,
    method: NPC = NPC(),
    max_iter: int = 50,
    seed: int = 0,
    item_names: Sequence[str] | None = None,
) -> QRefinement:
    r"""Refine a provisional Q-matrix by the Q-matrix refinement method (Chiu, 2013).

    Given the classes :math:`c_i` of the persons by :class:`NPC` with the current Q-matrix, the
    residual sum of squares of item :math:`j` is

    .. math::

        \mathrm{RSS}_j = \sum_i \bigl(y_{ij} - \eta_{c_i j}\bigr)^2,

    with the ideal responses :math:`\eta` of the method's gate. In a sweep, each item is updated
    once: among the items not yet updated in the sweep, the one with the largest
    :math:`\mathrm{RSS}_j` gets the non-zero q-vector that minimises its RSS given the
    classes, and the persons are classified again. Chiu (2013) showed that the expected RSS is
    smallest at the correct q-vector. The method stops after a sweep that changes no q-vector.
    Ties are drawn uniformly, except that an item keeps its q-vector when it is among the
    best.

    R NPCDTools' ``QR()`` always classifies with the conjunctive gate (whatever its ``gate``)
    and stops when the summed RSS does not change in a sweep.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing and does not enter the distances and the RSS.
    q_matrix : DataFrame or array-like, shape (n_items, n_attributes)
        Provisional binary Q-matrix, as in :func:`classify`.
    method : NPC
        Classification settings; its gate also defines the ideal responses of the candidate
        q-vectors.
    max_iter : int
        Largest number of sweeps.
    seed : int
        Seed of the draws among ties.
    item_names : sequence of str, optional
        Column names when ``data`` is an array and ``q_matrix`` is not a DataFrame.

    Returns
    -------
    QRefinement

    Raises
    ------
    PrecisionError
        If ``jax_enable_x64`` is disabled.
    SpecificationError
        If an argument is invalid.

    Warns
    -----
    ConvergenceWarning
        If the last of ``max_iter`` sweeps still changed a q-vector.
    """
    check_x64()
    if not isinstance(method, NPC):
        raise SpecificationError(f"method must be NPC, got {type(method).__name__}.")
    _check_seed(seed)
    if isinstance(max_iter, bool) or not isinstance(max_iter, int | np.integer) or max_iter < 1:
        raise SpecificationError(f"max_iter must be a positive integer, got {max_iter!r}.")
    problem, index = _prepare(data, q_matrix, item_names)
    initial = problem.q_frame
    if (initial.to_numpy() > 1).any():
        raise SpecificationError("q_matrix must be binary (0/1).")
    rng = np.random.default_rng(seed)
    q = initial.to_numpy(dtype=int).copy()
    n_items, n_attributes = q.shape
    candidates = problem.patterns[1:]
    table = candidate_ideal_responses(problem.patterns, method.gate)
    powers = 2 ** np.arange(n_attributes - 1, -1, -1)
    responses, observed = problem.responses, problem.observed

    def classify_with(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = pd.DataFrame(q, index=initial.index, columns=initial.columns)
        current = _Problem.from_q(frame, responses, observed)
        classes, _, _, ideal, _ = _npc(current, method, rng)
        return classes, residual_sums(responses, observed, ideal[classes])

    initial_classes: np.ndarray | None = None
    history = []
    converged = False
    for sweep in range(1, max_iter + 1):
        visited = np.zeros(n_items, dtype=bool)
        changed_any = False
        for step in range(1, n_items + 1):
            classes, rss = classify_with(q)
            if initial_classes is None:
                initial_classes = classes
            top = rss[~visited].max()
            item = int(rng.choice(np.flatnonzero(~visited & (rss >= top - _tie(top)))))
            visited[item] = True
            column = slice(item, item + 1)
            candidate_rss = residual_sums(responses[:, column], observed[:, column], table[classes])
            best = candidate_rss <= candidate_rss.min() + _tie(candidate_rss.min())
            current = int(q[item] @ powers) - 1
            chosen = current if best[current] else int(rng.choice(np.flatnonzero(best)))
            changed = chosen != current
            q[item] = candidates[chosen]
            changed_any |= changed
            history.append((sweep, step, str(initial.index[item]), float(rss.sum()), changed))
        if not changed_any:
            converged = True
            break
    if not converged:
        warnings.warn(
            f"Q-matrix refinement stopped after max_iter={max_iter} sweeps that still changed "
            "q-vectors.",
            ConvergenceWarning,
            stacklevel=2,
        )
    classes, rss = classify_with(q)
    assert initial_classes is not None
    refined = pd.DataFrame(q, index=initial.index, columns=initial.columns)
    rows, columns = np.nonzero(q != initial.to_numpy())
    labels = np.asarray(problem.labels, dtype=object)
    return QRefinement(
        method=method,
        q_matrix=refined,
        initial_q_matrix=initial,
        modified=pd.DataFrame(
            {
                "item": initial.index[rows].astype(str),
                "attribute": initial.columns[columns].astype(str),
                "initial": initial.to_numpy()[rows, columns],
                "refined": q[rows, columns],
            }
        ),
        initial_classes=pd.Series(labels[initial_classes], index=index, name="pattern"),
        classes=pd.Series(labels[classes], index=index, name="pattern"),
        rss=pd.Series(rss, index=initial.index, name="rss"),
        history=pd.DataFrame(history, columns=["sweep", "step", "item", "total_rss", "changed"]),
        n_iter=sweep,
        converged=converged,
    )


def candidate_ideal_responses(patterns: np.ndarray, gate: Gate) -> np.ndarray:
    r"""Ideal responses of every pattern (rows) to an item with every non-zero q-vector.

    The candidates (columns) are the patterns but the first, in counting order; the ideal
    response is :math:`\prod_k \alpha_{mk}^{q_k}` for ``gate="and"`` and
    :math:`1 - \prod_k (1 - \alpha_{mk})^{q_k}` for ``gate="or"``.
    """
    candidates = patterns[1:]
    mastered = patterns @ candidates.T
    ideal = mastered == candidates.sum(axis=1) if gate == "and" else mastered > 0
    return np.asarray(ideal, dtype=float)


def residual_sums(responses: np.ndarray, observed: np.ndarray, expected: np.ndarray) -> np.ndarray:
    r"""Residual sums of squares :math:`\sum_i r_{ij} (y_{ij} - \eta_{ij})^2` of every column.

    ``responses`` and ``observed`` have shape (N, J) and ``expected`` (N, J), or (N, C) with
    ``J = 1`` to score C candidate ideal responses against one item.
    """
    return np.asarray((observed * (responses - expected) ** 2).sum(axis=0), dtype=float)


def _tie(value: float) -> float:
    """Absolute tolerance below which a value ties with ``value``."""
    return TIE_TOLERANCE * max(1.0, abs(float(value)))
