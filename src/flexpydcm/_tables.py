"""Tables of the item parameters (long ``item``, ``param``, ... data frames)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flexpydcm._design import Design
from flexpydcm.model import Model

__all__ = ["option_parameter_frame", "option_posterior_frame", "parameter_frame"]


def parameter_frame(design: Design, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    """Tabulate padded (n_items, n_params) arrays as a long ``item``, ``param``, ... table.

    A multiple-group model has a ``group`` column after ``item`` (``None`` for shared items),
    a mixture model likewise a ``component`` column,
    a sequential model a ``step`` column.
    """
    item_index, param_index = np.nonzero(design.mask)
    column = "component" if design.component_names else "group"
    groups = (
        {column: [design.item_rows[j][1] for j in item_index]}
        if design.group_names or design.component_names
        else {}
    )
    steps = {"step": design.item_step[item_index]} if design.sequential else {}
    return pd.DataFrame(
        {
            "item": [design.item_rows[j][0] for j in item_index],
            **steps,
            **groups,
            "param": [
                design.param_names[j][p] for j, p in zip(item_index, param_index, strict=True)
            ],
            **{name: values[item_index, param_index] for name, values in columns.items()},
        }
    )


def option_parameter_frame(
    spec: Model, design: Design, delta: np.ndarray, vcov: np.ndarray | None
) -> pd.DataFrame:
    r"""Tabulate the option probabilities of an MC-DINA model with delta-method standard errors.

    The probabilities follow from the step probabilities :math:`S_{jhg}` of group :math:`g`
    as :math:`p_{jgh} = (1 - S_{j,h+1,g}) \prod_{x \le h} S_{jxg}`, so that
    :math:`\partial p_{jgh} / \partial S_{jxg}` is :math:`p_{jgh} / S_{jxg}` for
    :math:`x \le h`, :math:`-p_{jgh} / (1 - S_{j,h+1,g})` for :math:`x = h + 1` and 0
    otherwise.

    Returns
    -------
    DataFrame
        Columns ``item``, ``group`` (the options coded for the group), ``option``,
        ``estimate`` and ``se`` (NaN without ``vcov``).
    """
    frames = []
    for j, item in enumerate(spec.response_items):
        rows = np.flatnonzero(design.item_source == j)
        rows = rows[np.argsort(design.item_step[rows])]
        labels = design.param_names[rows[0]]
        steps = delta[rows][:, : len(labels)]  # (H - 1, n_groups)
        n_options = len(rows) + 1
        reach = np.vstack([np.ones(len(labels)), np.cumprod(steps, axis=0)])
        stop = np.vstack([1 - steps, np.ones(len(labels))])
        probs = reach * stop  # (H, n_groups)
        se = np.full(probs.shape, np.nan)
        if vcov is not None:
            for g in range(len(labels)):
                jacobian = np.zeros((n_options, n_options - 1))
                for h in range(n_options):
                    jacobian[h, :h] = probs[h, g] / steps[:h, g]
                    if h < n_options - 1:
                        jacobian[h, h] = -probs[h, g] / (1 - steps[h, g])
                position = design.entry_column[rows, g]
                variance = np.einsum(
                    "hx,xy,hy->h", jacobian, vcov[np.ix_(position, position)], jacobian
                )
                se[:, g] = np.sqrt(np.where(variance > 0, variance, np.nan))
        frames.append(
            pd.DataFrame(
                {
                    "item": item,
                    "group": np.repeat(labels, n_options),
                    "option": np.tile(spec.options[j], len(labels)),
                    "estimate": probs.T.ravel(),
                    "se": se.T.ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def option_posterior_frame(
    spec: Model, design: Design, beta_a: np.ndarray, beta_b: np.ndarray
) -> pd.DataFrame:
    r"""Tabulate the posterior of the option probabilities of an MC-DINA model.

    With independent step probabilities :math:`S_{jhg} \sim \mathrm{Beta}(a_{jhg}, b_{jhg})`
    and :math:`p_{jgh} = (1 - S_{j,h+1,g}) \prod_{x \le h} S_{jxg}`,

    .. math::

        E[p_{jgh}^m] = E[(1 - S_{j,h+1,g})^m] \prod_{x \le h} E[S_{jxg}^m], \qquad m = 1, 2,

    which are the moments of the Dirichlet posterior
    :math:`\mathrm{Dir}(b_{j1g}, \dots, b_{j,H-1,g}, a_{j,H-1,g})` (see
    :func:`flexpydcm._problem.vb_item_priors`).

    Returns
    -------
    DataFrame
        Columns ``item``, ``group`` (the options coded for the group), ``option``, ``mean``
        and ``sd``.
    """
    frames = []
    for j, item in enumerate(spec.response_items):
        rows = np.flatnonzero(design.item_source == j)
        rows = rows[np.argsort(design.item_step[rows])]
        labels = design.param_names[rows[0]]
        a = beta_a[rows][:, : len(labels)]  # (H - 1, n_groups)
        b = beta_b[rows][:, : len(labels)]
        ones = np.ones((1, len(labels)))
        moments = []
        for m in (1, 2):
            passed = np.prod([(a + k) / (a + b + k) for k in range(m)], axis=0)
            stopped = np.prod([(b + k) / (a + b + k) for k in range(m)], axis=0)
            reach = np.vstack([ones, np.cumprod(passed, axis=0)])
            moments.append(reach * np.vstack([stopped, ones]))  # (H, n_groups)
        mean = moments[0]
        sd = np.sqrt(np.maximum(moments[1] - mean**2, 0.0))
        frames.append(
            pd.DataFrame(
                {
                    "item": item,
                    "group": np.repeat(labels, len(rows) + 1),
                    "option": np.tile(spec.options[j], len(labels)),
                    "mean": mean.T.ravel(),
                    "sd": sd.T.ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
