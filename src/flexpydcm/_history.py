"""Iteration history of an estimation (``EM(track=True)``, ``VB(track=True)``).

The kernels record their state after every iteration in buffers of ``max_iter + 1`` rows
(:func:`flexpydcm._core._record`); this module trims them, joins the runs of a multi-start
fit and tabulates them in the layout of the result's own tables, with an ``iter`` column.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core
from flexpydcm._design import Design, pattern_labels
from flexpydcm._tables import parameter_frame

__all__ = [
    "History",
    "em_history",
    "history_arrays",
    "hmm_em_history",
    "hmm_vb_history",
    "join_history",
    "vb_history",
]

HistoryArrays = tuple[np.ndarray, ...]
"""Iteration number, objective, convergence criterion and parameters, one row per iteration."""


@dataclass(frozen=True, eq=False)
class History:
    """Iteration history of an estimation, recorded with ``EM(track=True)`` or ``VB(track=True)``.

    Every table has a leading ``iter`` column. Row ``iter = t`` holds the state after ``t``
    iterations, from the starting values (``t = 0``) to the estimates (``t = n_iter``), whose
    rows equal the result's own tables. For a multi-start fit (``EM(n_starts > 1)``) the
    history follows the selected start through its screening and its refinement, so that it
    has fewer iterations than the result's ``n_iter``, which counts every start. EM with SQUAREM
    (the default where it is supported) has rows for the accepted points only: ``iter`` skips the
    extrapolated points, whose log-likelihood may be lower.
    """

    trace: pd.DataFrame
    """Columns ``iter``, ``loglik`` (EM; ``elbo`` for VB) at the parameters after ``iter``
    iterations, and ``max_change``, the convergence criterion of iteration ``iter``: the
    largest absolute change of the item success probabilities and class proportions (NaN for
    ``iter = 0``). EM never decreases ``loglik`` (with priors, the log posterior instead) and
    VB never decreases ``elbo``."""
    items: pd.DataFrame
    """Success probability of every reduced pattern of every item: ``iter`` and the columns of
    the result's ``item_probabilities`` without ``sd`` (posterior means for VB)."""
    classes: pd.DataFrame
    """Class proportions: ``iter`` and the columns of the result's ``classes`` without ``sd``
    (posterior means for VB)."""
    parameters: pd.DataFrame | None = None
    """Item parameters of an EM fit: ``iter`` and the columns of the result's ``parameters``
    without ``se``; ``None`` for VB and for an MC-DINA model, whose probabilities are in
    :attr:`items`."""
    latent: pd.DataFrame | None = None
    """Parameters of the latent distribution of an EM fit: ``iter`` and the columns of the
    result's ``latent`` without ``se``; ``None`` for the saturated distribution and for VB."""
    transitions: pd.DataFrame | None = None
    """Transition probabilities of a longitudinal model: ``iter`` and the columns of the
    result's ``transitions`` without ``sd``; ``None`` otherwise."""


def history_arrays(out: Any, *, squarem: bool = False) -> HistoryArrays:
    """Return the recorded rows ``0, ..., n_iter`` of a kernel output's ``history``.

    With ``squarem`` the rows of the extrapolated and rejected points, which the kernel leaves
    empty (see :func:`flexpydcm._core.em`), are dropped.
    """
    n_rows = int(out.n_iter) + 1
    iterations = np.arange(n_rows)
    arrays = [np.asarray(values)[:n_rows] for values in out.history]
    if squarem:
        iterations = np.flatnonzero(~np.isnan(arrays[0]))
        arrays = [values[iterations] for values in arrays]
    return iterations, *arrays


def join_history(first: HistoryArrays, second: HistoryArrays) -> HistoryArrays:
    """Continue ``first`` by a run that started from its last state."""
    shifted = (second[0] + first[0][-1], *second[1:])
    return tuple(np.concatenate([a, b[1:]]) for a, b in zip(first, shifted, strict=True))


def _stack(
    template: pd.DataFrame, iterations: np.ndarray, values: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Repeat ``template`` once per iteration with value columns of shape (n_steps, n_rows)."""
    n_rows = len(template)
    n_steps = len(iterations)
    frame = template.iloc[np.tile(np.arange(n_rows), n_steps)].reset_index(drop=True)
    frame.insert(0, "iter", np.repeat(iterations, n_rows))
    for name, value in values.items():
        frame[name] = np.asarray(value, dtype=float).reshape(n_steps, n_rows).ravel()
    return frame


def _trace(arrays: HistoryArrays, objective: str) -> pd.DataFrame:
    return pd.DataFrame({"iter": arrays[0], objective: arrays[1], "max_change": arrays[2]})


def _items(
    design: Design, iterations: np.ndarray, probs: np.ndarray, *, cross_sectional: bool
) -> pd.DataFrame:
    """Success probabilities (n_steps, J, L) in the layout of ``item_probabilities``.

    Cross-sectional results have the ``step`` and ``group`` columns of sequential and
    multiple-group models and NaN for the patterns that only forbidden classes have (see
    :meth:`flexpydcm.FitResult.item_probabilities`); longitudinal results have neither.
    """
    columns: dict[str, list[Any]] = {"item": [], "step": [], "group": [], "pattern": []}
    rows, classes, occurs = [], [], []
    for j, (item, group) in enumerate(design.item_rows):
        labels, item_classes = design.reduced_patterns(j)
        columns["item"] += [item] * len(labels)
        columns["step"] += [design.item_step[j]] * len(labels)
        columns["group"] += [group] * len(labels)
        columns["pattern"] += labels
        rows += [j] * len(labels)
        classes += list(item_classes)
        occurs += list(np.isin(np.arange(len(labels)), design.reduced[j][design.class_mask]))
    if not (cross_sectional and design.sequential):
        del columns["step"]
    if not (cross_sectional and design.group_names):
        del columns["group"]
    values = probs[:, rows, classes]
    if cross_sectional:
        values = np.where(occurs, values, np.nan)
    return _stack(pd.DataFrame(columns), iterations, {"probability": values})


def _classes(design: Design, iterations: np.ndarray, class_probs: np.ndarray) -> pd.DataFrame:
    """Class proportions (n_steps, n_groups, L) in the layout of ``classes``."""
    labels = pattern_labels(design.patterns)
    n_groups = class_probs.shape[1]
    template = pd.DataFrame({"pattern": labels * n_groups})
    if design.group_names:
        template.insert(0, "group", np.repeat(design.group_names, len(labels)))
    return _stack(template, iterations, {"proportion": class_probs})


def em_history(
    design: Design, problem: _core.Problem, arrays: HistoryArrays, bound: float, *, mc: bool
) -> History:
    """Tabulate the history of :func:`flexpydcm._core.em` (``mc``: an MC-DINA model)."""
    iterations, _, _, delta, latent_params, log_class_probs = arrays
    probs = np.asarray(
        jax.vmap(lambda d: _core.item_probabilities(d, problem.M, problem.link_id, bound))(
            jnp.asarray(delta)
        )
    )
    item_index, param_index = np.nonzero(design.mask)
    latent = None
    if design.latent_kind != "saturated":
        labels = design.free_latent_labels
        template = pd.DataFrame({"param": [name for _, name in labels]})
        if design.group_names:
            template.insert(0, "group", [group for group, _ in labels])
        rows, columns = design.free_latent_entries
        latent = _stack(template, iterations, {"estimate": latent_params[:, rows, columns]})
    return History(
        trace=_trace(arrays, "loglik"),
        items=_items(design, iterations, probs, cross_sectional=True),
        classes=_classes(design, iterations, np.exp(log_class_probs)),
        parameters=None
        if mc
        else _stack(
            parameter_frame(design, {}), iterations, {"estimate": delta[:, item_index, param_index]}
        ),
        latent=latent,
    )


def vb_history(design: Design, arrays: HistoryArrays) -> History:
    """Tabulate the history of :func:`flexpydcm._core.cavi` (posterior means)."""
    iterations, _, _, beta_a, beta_b, dirichlet = arrays
    probs = np.einsum("sjg,jlg->sjl", beta_a / (beta_a + beta_b), design.H)
    class_probs = dirichlet / dirichlet.sum(axis=2, keepdims=True)
    return History(
        trace=_trace(arrays, "elbo"),
        items=_items(design, iterations, probs, cross_sectional=True),
        classes=_classes(design, iterations, class_probs),
    )


def _longitudinal_tables(
    design: Design,
    iterations: np.ndarray,
    times: Sequence[Any],
    initial: np.ndarray,
    transition: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classes and transitions of initial (n_steps, L) and transition (n_steps, T - 1, L, L)."""
    labels = pattern_labels(design.patterns)
    L = len(labels)
    marginals = [initial]
    for t in range(transition.shape[1]):
        marginals.append(np.einsum("sc,scd->sd", marginals[-1], transition[:, t]))
    classes = _stack(
        pd.DataFrame({"time": np.repeat(times, L), "pattern": labels * len(times)}),
        iterations,
        {"proportion": np.stack(marginals, axis=1)},
    )
    transitions = _stack(
        pd.DataFrame(
            {
                "from_time": np.repeat(times[:-1], L * L),
                "to_time": np.repeat(times[1:], L * L),
                "from": np.tile(np.repeat(labels, L), len(times) - 1),
                "to": labels * L * (len(times) - 1),
            }
        ),
        iterations,
        {"probability": transition},
    )
    return classes, transitions


def hmm_em_history(
    design: Design,
    problem: _core.Problem,
    times: Sequence[Any],
    arrays: HistoryArrays,
    bound: float,
) -> History:
    """Tabulate the history of :func:`flexpydcm._core.hmm_em`."""
    iterations, _, _, delta, log_initial, log_transition = arrays
    probs = np.asarray(
        jax.vmap(lambda d: _core.item_probabilities(d, problem.M, problem.link_id, bound))(
            jnp.asarray(delta)
        )
    )
    classes, transitions = _longitudinal_tables(
        design, iterations, times, np.exp(log_initial), np.exp(log_transition)
    )
    item_index, param_index = np.nonzero(design.mask)
    return History(
        trace=_trace(arrays, "loglik"),
        items=_items(design, iterations, probs, cross_sectional=False),
        classes=classes,
        parameters=_stack(
            parameter_frame(design, {}), iterations, {"estimate": delta[:, item_index, param_index]}
        ),
        transitions=transitions,
    )


def hmm_vb_history(design: Design, times: Sequence[Any], arrays: HistoryArrays) -> History:
    """Tabulate the history of :func:`flexpydcm._core.hmm_cavi` (posterior means)."""
    iterations, _, _, beta_a, beta_b, initial, transition = arrays
    probs = np.einsum("sjg,jlg->sjl", beta_a / (beta_a + beta_b), design.H)
    classes, transitions = _longitudinal_tables(
        design,
        iterations,
        times,
        initial / initial.sum(axis=1, keepdims=True),
        transition / transition.sum(axis=3, keepdims=True),
    )
    return History(
        trace=_trace(arrays, "elbo"),
        items=_items(design, iterations, probs, cross_sectional=False),
        classes=classes,
        transitions=transitions,
    )
