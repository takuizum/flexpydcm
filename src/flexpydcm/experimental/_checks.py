r"""Checks of Gibbs draws: label switching and posterior predictive checks.

Both work on the success probabilities of the items in every class, whatever the item model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array, random
from scipy.optimize import linear_sum_assignment

from flexpydcm._itemfit import margin_fit_tables

__all__ = ["LabelSwitching", "PosteriorPredictiveCheck", "find_label_switching", "predictive_check"]

MIN_GAIN = 10.0
"""Smallest gain in expected log-likelihood at which a draw counts as relabelled."""

MAX_SHARE = 0.05
"""Share of switched draws of a chain above which its labels count as changing."""

_MAX_REFERENCE_UPDATES = 20


@dataclass(frozen=True, eq=False)
class LabelSwitching:
    """Label switching along and between the chains (``GibbsResult.label_switching``)."""

    chains: pd.DataFrame
    """One row per chain (and time point, for a longitudinal model without invariant item
    parameters): ``chain`` (and ``time``); ``labels``, how the most frequent labels of the chain
    differ from those most frequent over all chains, e.g. ``"00>10, 10>00"`` (the class the chain
    calls 00 is called 10 elsewhere; empty when they agree); ``n_switches``, the changes of labels
    between successive draws; and ``share_switched``, the share of the draws with other labels than
    the most frequent ones of the chain."""
    permutations: np.ndarray
    """For every draw and class, the class that it corresponds to under the most frequent labels
    (row of ``GibbsResult.patterns``), shape (n_chains, n_draws, n_classes); (n_chains, n_draws,
    n_times, n_classes) for a longitudinal model without invariant item parameters."""

    @property
    def within(self) -> bool:
        """Whether more than 5% of the draws of a chain have other labels than the rest.

        A few isolated draws do not count: the matching of a draw is uncertain when its classes
        are far from the reference.
        """
        return bool((self.chains["share_switched"] > MAX_SHARE).any())

    @property
    def between(self) -> bool:
        """Whether the most frequent labels differ between the chains."""
        return bool(self.chains["labels"].nunique() > 1)


@dataclass(frozen=True, eq=False)
class PosteriorPredictiveCheck:
    r"""Observed fit statistics against their posterior predictive distribution.

    A ``ppp`` is a posterior predictive p-value: the share of the replicates in which the statistic
    is at least the observed one (ties count half). It is about 0.5 under a well fitting model.
    """

    items: pd.DataFrame
    """One row per item: ``proportion``, ``predicted_proportion`` (mean over the replicates),
    ``ppp_proportion`` (values near 0 and near 1 are extreme), ``ppp_max_z_correlation`` and
    ``ppp_max_z_log_odds_ratio`` (values near 0 are extreme)."""
    pairs: pd.DataFrame
    """One row per item pair: ``correlation`` and ``log_odds_ratio``, each observed, with prefix
    ``predicted_`` and with prefix ``ppp_`` (near 0: the items are more associated than the model
    predicts; near 1: less)."""
    overall: pd.Series
    r"""``ppp_correlation`` and ``ppp_log_odds_ratio`` of the sum of the squared :math:`z` over all
    pairs (values near 0 are extreme)."""
    n_replicates: int = field(default=0)
    """Number of replicated data sets."""


def find_label_switching(
    success: np.ndarray, class_probs: np.ndarray, n_persons: int, labels: list[str]
) -> LabelSwitching:
    r"""Match the classes of every draw to a common reference.

    With the profile :math:`P^{(t)}_{jc}` and proportion :math:`\pi^{(t)}_c` of class :math:`c` in
    draw :math:`t` and a reference :math:`R`, giving class :math:`c` the label :math:`c'` costs the
    expected log-likelihood

    .. math::

        C^{(t)}_{cc'} = N \pi^{(t)}_c \sum_j \Bigl[P^{(t)}_{jc}\log\frac{P^{(t)}_{jc}}{R_{jc'}}
        + (1-P^{(t)}_{jc})\log\frac{1-P^{(t)}_{jc}}{1-R_{jc'}}\Bigr].

    The permutation with the smallest total cost relabels the draw if it saves more than
    :data:`MIN_GAIN` against keeping the labels, so that neither empty classes nor classes with
    almost the same profile count as switched. As in the algorithms of Stephens (2000, "Dealing
    with label switching in mixture models", JRSS B, 62, 795-809) the matching alternates with the
    update of the reference, the mean of the relabelled draws; it starts from a central draw. The
    labels are finally expressed relative to the most frequent permutation.

    Parameters
    ----------
    success : ndarray, shape (n_chains, n_draws, n_items, n_classes)
    class_probs : ndarray, shape (n_chains, n_draws, n_classes)
        The proportions :math:`\pi`; summed over the time points when the classes of all of them
        have the same success probabilities, as every person then counts once per time point.
    n_persons : int
    labels : list of str
        Names of the classes.
    """
    n_chains, n_draws, n_items, n_classes = success.shape
    low = 0.5 / (n_persons + 1)
    profiles = np.clip(success.reshape(-1, n_items, n_classes), low, 1 - low)
    weights = n_persons * class_probs.reshape(-1, n_classes)
    entropy = (profiles * np.log(profiles) + (1 - profiles) * np.log1p(-profiles)).sum(axis=1)

    def match(reference: np.ndarray) -> np.ndarray:
        cross = np.einsum("tjc,jd->tcd", profiles, np.log(reference), optimize=True)
        cross += np.einsum("tjc,jd->tcd", 1 - profiles, np.log1p(-reference), optimize=True)
        cost = weights[:, :, None] * (entropy[:, :, None] - cross)
        kept = np.einsum("tcc->tc", cost)
        permutations = np.tile(np.arange(n_classes), (len(cost), 1))
        # The sum of the row minima bounds the saving; the rest needs the assignment problem.
        for t in np.flatnonzero((kept - cost.min(axis=2)).sum(axis=1) > MIN_GAIN):
            rows, columns = linear_sum_assignment(cost[t])
            if kept[t].sum() - cost[t][rows, columns].sum() > MIN_GAIN:
                permutations[t] = columns
        return permutations

    # Any single draw has labels of its own mode, unlike a mean over modes.
    reference = profiles[_central_draw(profiles, weights)]
    permutations = match(reference)
    for _ in range(_MAX_REFERENCE_UPDATES):
        # Class c of the draw is class d = permutations[c] of the reference.
        inverse = np.argsort(permutations, axis=1)
        reference = np.take_along_axis(profiles, inverse[:, None, :], axis=2).mean(axis=0)
        updated = match(reference)
        if (updated == permutations).all():
            break
        permutations = updated

    common = _most_frequent(permutations)
    relative = np.argsort(common)[permutations].reshape(n_chains, n_draws, n_classes)
    rows = []
    for m, chain in enumerate(relative):
        main = _most_frequent(chain)
        moved = [f"{labels[c]}>{labels[d]}" for c, d in enumerate(main) if c != d]
        rows.append(
            {
                "chain": m,
                "labels": ", ".join(moved),
                "n_switches": int((np.diff(chain, axis=0) != 0).any(axis=1).sum()),
                "share_switched": float((chain != main).any(axis=1).mean()),
            }
        )
    return LabelSwitching(chains=pd.DataFrame(rows), permutations=relative)


def _central_draw(profiles: np.ndarray, weights: np.ndarray, n_sampled: int = 200) -> int:
    """Draw with the smallest median distance to the others, among evenly spaced ones."""
    chosen = np.unique(np.linspace(0, len(profiles) - 1, n_sampled).astype(int))
    scaled = profiles[chosen] * np.sqrt(weights.mean(axis=0) + 1)
    flat = scaled.reshape(len(chosen), -1)
    norms = (flat**2).sum(axis=1)
    distance = norms[:, None] + norms[None, :] - 2 * flat @ flat.T
    return int(chosen[np.median(distance, axis=1).argmin()])


def _most_frequent(permutations: np.ndarray) -> np.ndarray:
    values, counts = np.unique(permutations, axis=0, return_counts=True)
    most: np.ndarray = values[counts.argmax()]
    return most


def time_marginals(initial: np.ndarray, transitions: np.ndarray) -> np.ndarray:
    r"""Class proportions at every time point, :math:`\pi_{t+1} = \pi_t A_t`.

    ``initial`` (..., C) and ``transitions`` (..., T - 1, C, C) give (..., T, C).
    """
    marginals = [initial]
    for t in range(transitions.shape[-3]):
        marginals.append(np.einsum("...c,...cd->...d", marginals[-1], transitions[..., t, :, :]))
    return np.stack(marginals, axis=-2)


def path_margins(
    success: np.ndarray, initial: np.ndarray, transitions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Model-implied margins of the responses at all time points.

    With :math:`P_t` the success probabilities at time :math:`t` (items by classes),
    :math:`\pi_t` the class proportions and :math:`A_t` the transition matrices, for
    :math:`t \le u`

    .. math::

        P(X_{tj} = 1) = [P_t \pi_t]_j, \qquad
        P(X_{tj} = 1, X_{uk} = 1) = \bigl[P_t\, \mathrm{diag}(\pi_t)\, A_t \cdots A_{u-1}
        P_u^\top\bigr]_{jk}.

    Parameters
    ----------
    success : ndarray, shape (T J, C)
        The items of the first time point, then those of the second, and so on.
    initial : ndarray, shape (C,)
    transitions : ndarray, shape (T - 1, C, C)
        No matrices (T = 1) for a cross-sectional model.

    Returns
    -------
    first : ndarray, shape (T J,)
    second : ndarray, shape (T J, T J)
        Its diagonal is ``first``.
    """
    marginals = time_marginals(initial, transitions)
    by_time = success.reshape(len(marginals), -1, success.shape[1])
    n_items = by_time.shape[1]
    first = np.einsum("tjc,tc->tj", by_time, marginals).ravel()
    second = np.empty((len(first), len(first)))
    for t, marginal in enumerate(marginals):
        rows = slice(t * n_items, (t + 1) * n_items)
        joint = by_time[t] * marginal  # P(X_tj = 1, z_u = c), at first for u = t
        for u in range(t, len(marginals)):
            columns = slice(u * n_items, (u + 1) * n_items)
            if u > t:
                joint = joint @ transitions[u - 1]
            second[rows, columns] = joint @ by_time[u].T
            second[columns, rows] = second[rows, columns].T
    np.fill_diagonal(second, first)
    return first, second


@partial(jax.jit, static_argnames="n_persons")
def _replicate(
    key: Array, success: Array, class_probs: Array, transitions: Array, n_persons: int
) -> Array:
    """Responses of new persons from the model, shape (n_persons, n_items)."""
    class_key, response_key = random.split(key)
    n_times = transitions.shape[0] + 1
    classes = [random.categorical(class_key, jnp.log(class_probs), shape=(n_persons,))]
    for t in range(n_times - 1):
        moves = jnp.log(transitions[t])[classes[-1]]
        classes.append(random.categorical(random.fold_in(class_key, t), moves, axis=1))
    by_time = success.reshape(n_times, -1, success.shape[1])
    probs = jnp.concatenate([by_time[t][:, classes[t]].T for t in range(n_times)], axis=1)
    uniform = random.uniform(response_key, probs.shape, dtype=success.dtype)
    return (uniform < probs).astype(success.dtype)


def predictive_check(
    key: Array,
    success: np.ndarray,
    class_probs: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    item_names: tuple[str, ...],
    transitions: np.ndarray | None = None,
) -> PosteriorPredictiveCheck:
    r"""Compare the statistics of :func:`~flexpydcm._itemfit.item_fit_tables` with replicates.

    For every draw :math:`\theta^{(r)}` of the parameters (``success`` (R, J, C) and
    ``class_probs`` (R, C)) one data set :math:`x^{(r)}` is drawn from the model: a new class for
    every person from :math:`\pi^{(r)}` (for a longitudinal model a path, with ``transitions``
    (R, T - 1, C, C), ``class_probs`` at the first time point and the items of all time points in
    ``success``), then the responses, missing where the data are. The expected statistics follow
    from :func:`path_margins`. The
    p-value of a statistic :math:`T` that may depend on the parameters is

    .. math::

        \mathrm{ppp} = \frac1R\sum_r \Bigl[\mathbf 1\{T(x^{(r)}, \theta^{(r)}) >
        T(x, \theta^{(r)})\} + \tfrac12\,\mathbf 1\{T(x^{(r)}, \theta^{(r)}) =
        T(x, \theta^{(r)})\}\Bigr]

    (Gelman, Meng & Stern, 1996, "Posterior predictive assessment of model fitness via realized
    discrepancies", Statistica Sinica, 6, 733-807). The proportion correct, the correlation and
    the log odds ratio do not depend on the parameters; the largest :math:`|z|` of an item and the
    sum of the squared :math:`z` over the pairs do. A replicate without the statistic (an empty
    cell of the table of a pair) is left out.
    """
    n_persons = responses.shape[0]
    if transitions is None:
        transitions = np.empty((len(success), 0, success.shape[2], success.shape[2]))
    replicated: list[dict[str, np.ndarray]] = []
    realized: list[dict[str, np.ndarray]] = []
    for r, r_key in enumerate(random.split(key, len(success))):
        x = np.asarray(
            _replicate(
                r_key,
                jnp.asarray(success[r]),
                jnp.asarray(class_probs[r]),
                jnp.asarray(transitions[r]),
                n_persons,
            )
        )
        margins = path_margins(success[r], class_probs[r], transitions[r])
        for data, kept in ((x, replicated), (responses, realized)):
            tables = margin_fit_tables(*margins, data, observed, p_adjust="none")
            kept.append(_statistics(tables.items, tables.pairs))
            first, second = tables.first_item, tables.second_item

    def ppp(name: str) -> np.ndarray:
        new = np.stack([statistics[name] for statistics in replicated])
        old = np.stack([statistics[name] for statistics in realized])
        valid = np.isfinite(new) & np.isfinite(old)
        above = np.where(valid, (new > old) + 0.5 * (new == old), 0.0).sum(axis=0)
        with np.errstate(invalid="ignore"):
            values: np.ndarray = above / valid.sum(axis=0)
        return values

    def columns(name: str) -> dict[str, np.ndarray]:
        new = np.stack([statistics[name] for statistics in replicated])
        valid = np.isfinite(new)
        with np.errstate(invalid="ignore"):
            mean = np.where(valid, new, 0.0).sum(axis=0) / valid.sum(axis=0)
        return {name: realized[0][name], f"predicted_{name}": mean, f"ppp_{name}": ppp(name)}

    names = np.asarray(item_names, dtype=object)
    maxima = ("max_z_correlation", "max_z_log_odds_ratio")
    return PosteriorPredictiveCheck(
        items=pd.DataFrame(
            {
                "item": names,
                **columns("proportion"),
                **{f"ppp_{name}": ppp(name) for name in maxima},
            }
        ),
        pairs=pd.DataFrame(
            {
                "item_1": names[first],
                "item_2": names[second],
                **columns("correlation"),
                **columns("log_odds_ratio"),
            }
        ),
        overall=pd.Series(
            {f"ppp_{name}": float(ppp(f"sum_{name}")) for name in ("correlation", "log_odds_ratio")}
        ),
        n_replicates=len(success),
    )


def _statistics(
    items: dict[str, np.ndarray], pairs: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    return {
        "proportion": items["proportion"],
        "max_z_correlation": items["max_z_correlation"],
        "max_z_log_odds_ratio": items["max_z_log_odds_ratio"],
        "correlation": pairs["correlation"],
        "log_odds_ratio": pairs["log_odds_ratio"],
        "sum_correlation": np.asarray(np.nansum(pairs["z_correlation"] ** 2)),
        "sum_log_odds_ratio": np.asarray(np.nansum(pairs["z_log_odds_ratio"] ** 2)),
    }
