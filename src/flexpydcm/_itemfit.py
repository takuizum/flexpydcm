r"""Item and item-pair fit statistics of Chen, de la Torre & Zhang (2013) (Shell layer).

For each item the residual of the proportion correct, and for each pair of items the residuals
of the Fisher-transformed correlation and of the log odds ratio, each divided by its standard
error under the model. The expected values are computed exactly from the item-by-class
probabilities and the class proportions; R GDINA's ``itemfit()`` approximates the same
expectations by simulating responses.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy import stats

from flexpydcm import _core
from flexpydcm._padjust import PAdjust, adjust_p

__all__ = [
    "ItemFitTables",
    "item_fit_tables",
    "margin_fit_tables",
    "sequential_item_fit_tables",
]


@dataclass(frozen=True)
class ItemFitTables:
    """Columns of the item-level and the pair-level tables, before naming the items.

    ``items`` has one row per item, or per step of every item for a sequential model.
    """

    items: dict[str, np.ndarray]
    pairs: dict[str, np.ndarray]
    first_item: np.ndarray
    second_item: np.ndarray


def _two_sided(z: np.ndarray) -> np.ndarray:
    return np.asarray(2.0 * stats.norm.sf(np.abs(z)), dtype=float)


def _fisher_z(r: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * np.log((1 + r) / (1 - r)), dtype=float)


def item_fit_tables(
    item_class_probs: np.ndarray,
    class_probs: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    *,
    p_adjust: PAdjust,
) -> ItemFitTables:
    r"""Compute the item and item-pair fit statistics.

    With model-implied :math:`\hat p_j = \sum_c \pi_c P_{jc}` and
    :math:`\hat p_{jk} = \sum_c \pi_c P_{jc} P_{kc}`:

    .. math::

        z_j = \frac{p_j - \hat p_j}{\sqrt{\hat p_j (1 - \hat p_j) / N_j}}, \qquad
        z^{(r)}_{jk} = \frac{Z(r_{jk}) - Z(\hat r_{jk})}{\sqrt{1 / (N_{jk} - 3)}}, \qquad
        z^{(l)}_{jk} = \frac{l_{jk} - \hat l_{jk}}{\sqrt{\sum_{a, b} 1 / (N_{jk} \hat p^{ab}_{jk})}}

    where :math:`Z(r) = \tfrac12 \log\tfrac{1 + r}{1 - r}`, :math:`r_{jk}` and
    :math:`l_{jk} = \log\tfrac{n^{11} n^{00}}{n^{10} n^{01}}` are the sample correlation and log
    odds ratio, :math:`\hat p^{ab}_{jk}` are the model-implied probabilities of the four
    response combinations and :math:`N_j`, :math:`N_{jk}` count the persons who answered the
    item(s) (Chen, de la Torre & Zhang, 2013). p-values are two-sided normal.

    Item-level columns (as R GDINA's ``max.itemlevel.fit``): for each item, the largest
    :math:`|z|` over its pairs, its p-value and that p-value adjusted over the item's
    :math:`J - 1` pairs. Pair-level adjusted p-values are adjusted over all pairs.
    """
    first, second = _core.model_margins(jnp.asarray(item_class_probs), jnp.asarray(class_probs))
    return margin_fit_tables(
        np.asarray(first), np.asarray(second), responses, observed, p_adjust=p_adjust
    )


def margin_fit_tables(
    first: np.ndarray,
    second: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    *,
    p_adjust: PAdjust,
) -> ItemFitTables:
    r"""Compute the statistics of :func:`item_fit_tables` from the model-implied margins.

    ``first`` (J,) holds :math:`\hat p_j` and ``second`` (J, J) :math:`\hat p_{jk}`.
    """
    n_items = len(first)
    first_item, second_item = (a.astype(int) for a in np.triu_indices(n_items, k=1))
    expected_p = first
    expected_joint = second[first_item, second_item]
    p_first, p_second = expected_p[first_item], expected_p[second_item]

    correct = responses * observed
    n_item = observed.sum(axis=0)
    n_pair_matrix = observed.T @ observed
    n_pair = n_pair_matrix[first_item, second_item]
    with np.errstate(divide="ignore", invalid="ignore"):
        proportion = correct.sum(axis=0) / n_item
        z_proportion = (proportion - expected_p) / np.sqrt(expected_p * (1 - expected_p) / n_item)

        # Sample correlations over the persons who answered both items.
        joint = (correct.T @ correct) / n_pair_matrix
        conditional = (correct.T @ observed) / n_pair_matrix
        covariance = joint - conditional * conditional.T
        variance = conditional - conditional**2
        correlation = (covariance / np.sqrt(variance * variance.T))[first_item, second_item]
        expected_correlation = (expected_joint - p_first * p_second) / np.sqrt(
            p_first * (1 - p_first) * p_second * (1 - p_second)
        )
        z_correlation = (_fisher_z(correlation) - _fisher_z(expected_correlation)) * np.sqrt(
            n_pair - 3
        )

        # Log odds ratios; a zero cell gives NaN.
        n11 = (correct.T @ correct)[first_item, second_item]
        n1_ = (correct.T @ observed)[first_item, second_item]
        n_1 = (observed.T @ correct)[first_item, second_item]
        n10, n01 = n1_ - n11, n_1 - n11
        n00 = n_pair - n11 - n10 - n01
        counts = np.stack([n11, n10, n01, n00])
        log_odds_ratio = np.where(
            (counts > 0).all(axis=0), np.log(n11) + np.log(n00) - np.log(n10) - np.log(n01), np.nan
        )
        cells = np.stack(
            [
                expected_joint,
                p_first - expected_joint,
                p_second - expected_joint,
                1 - p_first - p_second + expected_joint,
            ]
        )
        expected_log_odds_ratio = np.log(cells[0]) + np.log(cells[3]) - np.log(cells[1:3]).sum(0)
        se_log_odds_ratio = np.sqrt((1 / cells).sum(axis=0) / n_pair)
        z_log_odds_ratio = (log_odds_ratio - expected_log_odds_ratio) / se_log_odds_ratio

    p_correlation = _two_sided(z_correlation)
    p_log_odds_ratio = _two_sided(z_log_odds_ratio)
    pairs = {
        "n": n_pair.astype(int),
        "correlation": correlation,
        "expected_correlation": expected_correlation,
        "z_correlation": z_correlation,
        "p_correlation": p_correlation,
        "adj_p_correlation": adjust_p(p_correlation, p_adjust),
        "log_odds_ratio": log_odds_ratio,
        "expected_log_odds_ratio": expected_log_odds_ratio,
        "z_log_odds_ratio": z_log_odds_ratio,
        "p_log_odds_ratio": p_log_odds_ratio,
        "adj_p_log_odds_ratio": adjust_p(p_log_odds_ratio, p_adjust),
    }

    items: dict[str, np.ndarray] = {
        "proportion": proportion,
        "expected_proportion": expected_p,
        "z_proportion": z_proportion,
        "p_proportion": _two_sided(z_proportion),
    }
    items |= _largest_over_pairs(n_items, first_item, second_item, pairs, p_adjust)
    return ItemFitTables(items, pairs, first_item, second_item)


def _largest_over_pairs(
    n_items: int,
    first_item: np.ndarray,
    second_item: np.ndarray,
    pairs: dict[str, np.ndarray],
    p_adjust: PAdjust,
) -> dict[str, np.ndarray]:
    """Return the largest ``|z|`` over the pairs of every item, with its p-values."""
    columns: dict[str, np.ndarray] = {}
    for statistic in ("correlation", "log_odds_ratio"):
        z, p = pairs[f"z_{statistic}"], pairs[f"p_{statistic}"]
        largest = np.full(n_items, np.nan)
        p_largest = np.full(n_items, np.nan)
        adjusted_largest = np.full(n_items, np.nan)
        for item in range(n_items):
            mine = np.flatnonzero((first_item == item) | (second_item == item))
            size = np.abs(z[mine])
            if mine.size == 0 or np.isnan(size).all():
                continue
            at = int(np.nanargmax(size))
            largest[item] = size[at]
            p_largest[item] = p[mine][at]
            adjusted_largest[item] = adjust_p(p[mine], p_adjust)[at]
        columns[f"max_z_{statistic}"] = largest
        columns[f"p_max_z_{statistic}"] = p_largest
        columns[f"adj_p_max_z_{statistic}"] = adjusted_largest
    return columns


def sequential_item_fit_tables(
    step_probs: np.ndarray,
    class_probs: np.ndarray,
    item_source: np.ndarray,
    item_step: np.ndarray,
    responses: np.ndarray,
    observed: np.ndarray,
    *,
    p_adjust: PAdjust,
) -> ItemFitTables:
    r"""Item and item-pair fit of a sequential model with scores :math:`0, \dots, H_j`.

    The statistics of :func:`item_fit_tables` for the indicators :math:`1\{X_j \ge h\}` of
    the steps and for the scores. With :math:`P(X_j \ge h \mid \alpha_c) =
    \prod_{x \le h} S_{jx}(\alpha_c)` (Ma & de la Torre, 2016):

    - Every step: :math:`z_{jh}` of the proportion :math:`P(X_j \ge h)` over all persons who
      answered the item, not only those who reached the step.
    - Every pair, correlation: the Pearson correlation of the scores against

      .. math::

          \hat r_{jk} = \frac{E[X_j X_k] - E[X_j] E[X_k]}{\sqrt{V[X_j]\, V[X_k]}}, \qquad
          E[X_j X_k] = \sum_{h, h'} P(X_j \ge h, X_k \ge h'), \qquad
          E[X_j^2] = \sum_h (2h - 1) P(X_j \ge h),

      Fisher-transformed with the standard error :math:`1 / \sqrt{N_{jk} - 3}`.
    - Every pair, log odds ratio: :math:`z^{(l)}` of the 2 x 2 table of
      :math:`1\{X_j \ge h\}` and :math:`1\{X_k \ge h'\}` for each of the :math:`H_j H_k`
      pairs of steps. The one with the largest :math:`|z|` is reported (``step_1``,
      ``step_2``), with its p-value multiplied by the number of pairs of steps (Bonferroni).
      Pairs of steps with an empty cell are left out, also from that number.

    With one step per item these are the statistics of :func:`item_fit_tables`. Chen, de la
    Torre & Zhang (2013) define them for binary responses only; this extension is not from the
    literature.

    Parameters
    ----------
    step_probs : ndarray, shape (R, L)
        Step probabilities :math:`S_{jh}`, one row per step.
    class_probs : ndarray, shape (L,)
    item_source, item_step : ndarray of int, shape (R,)
        Item (column of the data) and step (from 1) of every row.
    responses, observed : ndarray, shape (N, J)
    p_adjust : {"holm", "BH", "none"}
    """
    n_items, n_rows = responses.shape[1], len(item_source)
    reach = np.array(
        [
            step_probs[(item_source == j) & (item_step <= h)].prod(axis=0)
            for j, h in zip(item_source, item_step, strict=True)
        ]
    )
    first, second = (
        np.asarray(m) for m in _core.model_margins(jnp.asarray(reach), jnp.asarray(class_probs))
    )
    steps = margin_fit_tables(
        first,
        second,
        (responses[:, item_source] >= item_step).astype(float),
        observed[:, item_source],
        p_adjust="none",
    )

    first_item, second_item = (a.astype(int) for a in np.triu_indices(n_items, k=1))
    at_pair = (first_item, second_item)
    member = np.zeros((n_items, n_rows))
    member[item_source, np.arange(n_rows)] = 1.0
    mean = member @ first
    variance = member @ ((2 * item_step - 1) * first) - mean**2
    scores = responses * observed
    n_pair_matrix = observed.T @ observed
    n_pair = n_pair_matrix[at_pair]
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_correlation = (
            (member @ second @ member.T - np.outer(mean, mean))
            / np.sqrt(np.outer(variance, variance))
        )[at_pair]
        conditional = (scores.T @ observed) / n_pair_matrix
        sample_variance = ((scores**2).T @ observed) / n_pair_matrix - conditional**2
        correlation = (
            ((scores.T @ scores) / n_pair_matrix - conditional * conditional.T)
            / np.sqrt(sample_variance * sample_variance.T)
        )[at_pair]
        z_correlation = (_fisher_z(correlation) - _fisher_z(expected_correlation)) * np.sqrt(
            n_pair - 3
        )

    # The pair of steps with the largest |z| of every item pair.
    source_1, source_2 = item_source[steps.first_item], item_source[steps.second_item]
    z_steps = steps.pairs["z_log_odds_ratio"]
    n_pairs = len(first_item)
    chosen = np.zeros(n_pairs, dtype=int)
    n_step_pairs = np.zeros(n_pairs, dtype=int)
    for pair, (j, k) in enumerate(zip(first_item, second_item, strict=True)):
        mine = np.flatnonzero((source_1 == j) & (source_2 == k))
        defined = mine[np.isfinite(z_steps[mine])]
        n_step_pairs[pair] = len(defined)
        chosen[pair] = defined[np.abs(z_steps[defined]).argmax()] if len(defined) else mine[0]
    some = n_step_pairs > 0

    def of_chosen(values: np.ndarray) -> np.ndarray:
        return np.where(some, values[chosen], np.nan)

    p_correlation = _two_sided(z_correlation)
    p_log_odds_ratio = np.minimum(of_chosen(_two_sided(z_steps)) * n_step_pairs, 1.0)
    pairs = {
        "n": n_pair.astype(int),
        "correlation": correlation,
        "expected_correlation": expected_correlation,
        "z_correlation": z_correlation,
        "p_correlation": p_correlation,
        "adj_p_correlation": adjust_p(p_correlation, p_adjust),
        "step_1": of_chosen(item_step[steps.first_item]),
        "step_2": of_chosen(item_step[steps.second_item]),
        "log_odds_ratio": of_chosen(steps.pairs["log_odds_ratio"]),
        "expected_log_odds_ratio": of_chosen(steps.pairs["expected_log_odds_ratio"]),
        "z_log_odds_ratio": of_chosen(z_steps),
        "p_log_odds_ratio": p_log_odds_ratio,
        "adj_p_log_odds_ratio": adjust_p(p_log_odds_ratio, p_adjust),
    }
    proportions = ("proportion", "expected_proportion", "z_proportion", "p_proportion")
    largest = _largest_over_pairs(n_items, first_item, second_item, pairs, p_adjust)
    items = {name: steps.items[name] for name in proportions} | {
        name: values[item_source] for name, values in largest.items()
    }
    return ItemFitTables(items, pairs, first_item, second_item)
