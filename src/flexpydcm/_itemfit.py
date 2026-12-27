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

__all__ = ["ItemFitTables", "item_fit_tables", "margin_fit_tables"]


@dataclass(frozen=True)
class ItemFitTables:
    """Columns of the item-level and the pair-level tables, before naming the items."""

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
    for statistic, z, p in [
        ("correlation", z_correlation, p_correlation),
        ("log_odds_ratio", z_log_odds_ratio, p_log_odds_ratio),
    ]:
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
        items[f"max_z_{statistic}"] = largest
        items[f"p_max_z_{statistic}"] = p_largest
        items[f"adj_p_max_z_{statistic}"] = adjusted_largest
    return ItemFitTables(items, pairs, first_item, second_item)
