r"""Figures of fitted models and of their diagnostics, drawn with matplotlib.

matplotlib is an optional dependency (``pip install "flexpydcm[plot]"``). It is imported when a
plot function is called, never by ``import flexpydcm`` or ``import flexpydcm.plotting``; without
it the plot functions raise :class:`~flexpydcm.errors.MissingDependencyError`.

The functions are thin: every number they draw comes from a table of a result object (or of one
of its methods, such as ``score`` or ``item_pair_fit``), and only those numbers are validated.
Each draws into one matplotlib ``Axes``, returns it and never calls ``plt.show()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import pandas as pd

from flexpydcm._history import History
from flexpydcm.errors import MissingDependencyError, SpecificationError

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from flexpydcm.dif import DIFScreenResult, EffectWeights
    from flexpydcm.result import FitResult

__all__ = [
    "plot_attributes",
    "plot_classes",
    "plot_dif",
    "plot_dif_effects",
    "plot_history",
    "plot_item_pair_fit",
    "plot_item_probabilities",
    "plot_parameter_ellipses",
    "plot_profile",
    "plot_q_validation",
    "plot_transitions",
]

DIFKind = Literal["probability", "difference"]
DIFLevel = Literal["item", "test"]
PairStatistic = Literal["correlation", "log_odds_ratio"]
MesaKind = Literal["best", "all"]

_GROUP_WIDTH = 0.8
"""Share of the space between two x positions taken by the series of a grouped chart."""
_LEGEND_ROWS = 20
"""Most rows of a legend; more entries use more columns."""
_ANNOTATE_LIMIT = 8
"""Largest number of classes whose transition probabilities are written in the cells."""
_INNER_FILL_ALPHA = 0.18
"""Fill opacity of the innermost ellipse of :func:`plot_parameter_ellipses`."""
_FILL_ALPHA_RATIO = 0.4
"""Each further ellipse is filled at this fraction of the opacity of the one inside it."""


def _pyplot() -> ModuleType:
    """Import and return ``matplotlib.pyplot``, or raise a clear error when it is missing."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise MissingDependencyError(
            "flexpydcm.plotting needs matplotlib, which is not installed; install it with "
            '`pip install "flexpydcm[plot]"` (or `uv add "flexpydcm[plot]"`).'
        ) from exc
    return plt


def _new_axes(ax: Axes | None) -> Axes:
    plt = _pyplot()
    if ax is not None:
        return ax
    _, new = plt.subplots(layout="constrained")
    return new  # type: ignore[no-any-return]


def _table(res: Any, name: str, what: str) -> pd.DataFrame:
    """Return the table ``res.<name>``, or raise when this kind of result has none."""
    table = getattr(res, name, None)
    if not isinstance(table, pd.DataFrame):
        raise SpecificationError(f"{what} needs a result with a {name} table.")
    return table


def _check_choice(name: str, value: str, choices: Any) -> None:
    allowed = get_args(choices)
    if value not in allowed:
        raise SpecificationError(f"Unknown {name}={value!r}; use one of {', '.join(allowed)}.")


def _legend(axes: Axes) -> None:
    handles, labels = axes.get_legend_handles_labels()
    if handles:
        axes.legend(handles, labels, fontsize="small", ncols=1 + (len(handles) - 1) // _LEGEND_ROWS)


def _missing(value: object) -> bool:
    """Whether a key of a table is missing (``None``, or NaN after grouping)."""
    return value is None or (isinstance(value, float) and bool(np.isnan(value)))


def _series(table: pd.DataFrame, keys: list[str]) -> list[tuple[str | None, pd.DataFrame]]:
    """Split a table into the labelled series given by its ``keys`` columns.

    A missing value (the group of an item shared across groups) is left out of the label.
    """
    if not keys:
        return [(None, table)]
    series = []
    for values, rows in table.groupby(keys, sort=False, dropna=False):
        parts = [
            f"{key} {value}" if key in ("step", "level") else str(value)
            for key, value in zip(keys, values, strict=True)
            if not _missing(value)
        ]
        series.append((", ".join(parts) or None, rows))
    return series


def _grouped(
    axes: Axes,
    table: pd.DataFrame,
    *,
    x: str,
    value: str,
    bars: bool,
) -> None:
    """Draw ``table[value]`` over the categories ``table[x]``, one series per other key column.

    A column ``sd`` is drawn as error bars of one standard deviation.
    """
    keys = [column for column in table.columns if column not in (x, value, "sd", "item")]
    categories = list(dict.fromkeys(table[x]))
    positions = np.arange(len(categories), dtype=float)
    series = _series(table, keys)
    width = _GROUP_WIDTH / len(series)
    for s, (label, rows) in enumerate(series):
        offset = (s - (len(series) - 1) / 2) * width
        at = positions[[categories.index(c) for c in rows[x]]] + offset
        heights = rows[value].to_numpy(dtype=float)
        errors = rows["sd"].to_numpy(dtype=float) if "sd" in rows else None
        if bars:
            axes.bar(at, heights, width, yerr=errors, label=label, capsize=2)
        else:
            axes.errorbar(at, heights, yerr=errors, label=label, fmt="o", capsize=3)
    rotation = 90 if len(categories) > 8 else 0
    axes.set_xticks(positions, [str(c) for c in categories], rotation=rotation)
    axes.set_xlabel(x)
    axes.set_ylabel(value)
    _legend(axes)


def _item_rows(table: pd.DataFrame, item: str) -> pd.DataFrame:
    rows = table[table["item"] == item]
    if rows.empty:
        raise SpecificationError(f"Unknown item: {item!r}.")
    return rows


def plot_item_probabilities(res: Any, item: str, *, ax: Axes | None = None) -> Axes:
    """Plot the success probability of an item for each of its reduced attribute patterns.

    The points are ``res.item_probabilities``. A variational Bayes result has error bars of one
    posterior standard deviation (its column ``sd``); a maximum likelihood result has no
    standard errors of these probabilities, so no bars. The steps of a sequential model and the
    groups of an item freed across groups are drawn side by side.

    Parameters
    ----------
    res : FitResult, VBFitResult or LongitudinalVBFitResult
        A result with an ``item_probabilities`` table.
    item : str
        Item name.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        If the item is unknown or the result has no such table.
    """
    table = _item_rows(_table(res, "item_probabilities", "plot_item_probabilities()"), item)
    axes = _new_axes(ax)
    _grouped(axes, table, x="pattern", value="probability", bars=False)
    axes.set_ylim(-0.02, 1.02)
    axes.set_title(item)
    return axes


def plot_classes(res: Any, *, ax: Axes | None = None) -> Axes:
    """Plot the proportions of the latent classes (``res.classes``) as bars.

    Groups, mixture components, time points and cluster classes are drawn side by side. A
    variational Bayes result has error bars of one posterior standard deviation.

    Parameters
    ----------
    res : result object
        A result with a ``classes`` table.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes
    """
    table = _table(res, "classes", "plot_classes()")
    axes = _new_axes(ax)
    _grouped(axes, table, x="pattern", value="proportion", bars=True)
    return axes


def plot_attributes(res: Any, *, ax: Axes | None = None) -> Axes:
    """Plot the attribute prevalences (``res.attributes``) as bars.

    Groups, time points and cluster classes are drawn side by side, and with polytomous
    attributes the levels of every attribute (their proportions).

    Parameters
    ----------
    res : result object
        A result with an ``attributes`` table.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes
    """
    table = _table(res, "attributes", "plot_attributes()")
    axes = _new_axes(ax)
    value = "prevalence" if "prevalence" in table else "proportion"
    _grouped(axes, table, x="attribute", value=value, bars=True)
    axes.set_ylim(0.0, 1.0)
    return axes


def plot_profile(
    res: Any,
    data: Any = None,
    *,
    persons: Any = None,
    group: Any = None,
    covariates: Any = None,
    item_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the posterior mastery probability of each attribute for some persons.

    The values are ``res.score(data, method="EAP")`` (the ``scores`` of a multilevel result
    when ``data`` is omitted). A longitudinal result has one line per person and time point; a
    model with polytomous attributes one line per person and level. The dashed line marks 0.5.

    Parameters
    ----------
    res : result object
        A result with a ``score`` method or a ``scores`` table.
    data : DataFrame or array-like, optional
        Responses of the persons, as for ``res.score``.
    persons : label or list of labels, optional
        Rows to draw, by the index of the score table (the index of ``data``; row numbers for
        an array). Default: the first row.
    group, covariates, item_names : optional
        Passed to ``res.score``.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        If ``data`` is missing for a result without ``scores``, a person is unknown, or as
        ``res.score``.
    """
    given = {"group": group, "covariates": covariates, "item_names": item_names}
    options = {name: value for name, value in given.items() if value is not None}
    if data is None:
        scores = _table(res, "scores", "plot_profile() without data")
    else:
        scores = res.score(data, **options)
    if persons is None:
        chosen = [scores.index[0]]
    else:
        chosen = list(persons) if isinstance(persons, list | pd.Index | np.ndarray) else [persons]
    unknown = [person for person in chosen if person not in scores.index]
    if unknown:
        raise SpecificationError(f"Unknown persons: {', '.join(map(str, unknown))}.")
    axes = _new_axes(ax)
    attributes = list(res.spec.attribute_names)
    positions = np.arange(len(attributes))
    columns = scores.columns
    # The other level of a column MultiIndex: the time point or the attribute level.
    extra = next((str(name) for name in columns.names if name not in (None, "attribute")), None)
    values = [None] if extra is None else list(dict.fromkeys(columns.get_level_values(extra)))
    for person in chosen:
        row = scores.loc[person]
        for value in values:
            profile = row if value is None else row.xs(value, level=extra)
            label = str(person) if value is None else f"{person}, {extra} {value}"
            heights = profile.reindex(attributes).to_numpy(dtype=float)
            axes.plot(positions, heights, marker="o", label=label)
    axes.axhline(0.5, color="0.5", linestyle="--", linewidth=0.8)
    axes.set_xticks(positions, attributes)
    axes.set_ylim(-0.02, 1.02)
    axes.set_xlabel("attribute")
    axes.set_ylabel("probability")
    _legend(axes)
    return axes


def plot_item_pair_fit(
    res: Any,
    data: Any,
    *,
    statistic: PairStatistic = "log_odds_ratio",
    item_names: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot the residual :math:`z` of every item pair as a heat map.

    The cells are ``z_correlation`` or ``z_log_odds_ratio`` of
    :meth:`~flexpydcm.FitResult.item_pair_fit`: positive (red) where the pair is more
    associated in the data than the model implies. The diagonal is blank.

    Parameters
    ----------
    res : FitResult
        A result with an ``item_pair_fit`` method.
    data : DataFrame or array-like
        The responses the model was fitted to.
    statistic : {"log_odds_ratio", "correlation"}
        Which residual to draw.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes
    """
    _check_choice("statistic", statistic, PairStatistic)
    if not hasattr(res, "item_pair_fit"):
        raise SpecificationError("plot_item_pair_fit() needs a result with item_pair_fit().")
    table = res.item_pair_fit(data, item_names=item_names)
    names = list(res.spec.response_items)
    position = {name: j for j, name in enumerate(names)}
    z = np.full((len(names), len(names)), np.nan)
    first = [position[name] for name in table["item_1"]]
    second = [position[name] for name in table["item_2"]]
    z[first, second] = z[second, first] = table[f"z_{statistic}"].to_numpy(dtype=float)
    finite = np.abs(z[np.isfinite(z)])
    limit = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    axes = _new_axes(ax)
    image = axes.imshow(z, cmap="RdBu_r", vmin=-limit, vmax=limit)
    axes.figure.colorbar(image, ax=axes, label=f"z of the {statistic.replace('_', ' ')}")
    ticks = np.arange(len(names))
    axes.set_xticks(ticks, names, rotation=90, fontsize="small")
    axes.set_yticks(ticks, names, fontsize="small")
    return axes


def plot_dif(
    res: Any,
    item: str,
    *,
    kind: DIFKind = "probability",
    reference: str | None = None,
    dif: pd.DataFrame | None = None,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot an item's success probabilities in each group, or their differences.

    ``res`` is a multiple-group fit in which the item is free across groups
    (:meth:`~flexpydcm.Model.free_across_groups`); the probabilities are those of
    ``res.item_probabilities``. ``kind="difference"`` draws, for every other group :math:`g`,
    :math:`P_{jg}(\alpha) - P_{j,\mathrm{ref}}(\alpha)`.

    Parameters
    ----------
    res : FitResult or VBFitResult
        Multiple-group fit with the item free across groups.
    item : str
        Item name.
    kind : {"probability", "difference"}
        What to draw.
    reference : str, optional
        Reference group of the differences (default: the first group).
    dif : DataFrame, optional
        The table of :meth:`~flexpydcm.FitResult.dif`; the item's statistic and adjusted
        p-value are written in the title.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        If the item is unknown or not free across groups, or ``kind`` or ``reference`` is
        unknown.
    """
    _check_choice("kind", kind, DIFKind)
    table = _item_rows(_table(res, "item_probabilities", "plot_dif()"), item)
    if "group" not in table or table["group"].isna().any():
        raise SpecificationError(
            f"plot_dif() needs a multiple-group fit with {item!r} free across groups; fit "
            "Model.with_groups(...).free_across_groups(items=[...])."
        )
    title = item
    if dif is not None:
        row = _item_rows(dif, item).iloc[0]
        title = f"{item}: x2 = {row['x2']:.2f}, df = {row['df']}, adj. p = {row['adj_p']:.3g}"
    if kind == "difference":
        groups = list(res.groups)
        base = groups[0] if reference is None else reference
        if base not in groups:
            raise SpecificationError(f"Unknown reference group: {base!r}.")
        keys = [column for column in ("step", "pattern") if column in table]
        anchor = table[table["group"] == base].set_index(keys)["probability"]
        others = table[table["group"] != base]
        index = pd.MultiIndex.from_frame(others[keys]) if len(keys) > 1 else others[keys[0]]
        table = others[["item", *keys[:-1], "group", "pattern"]].assign(
            difference=others["probability"].to_numpy() - anchor.loc[index].to_numpy()
        )
    elif reference is not None:
        raise SpecificationError("reference= is only used with kind='difference'.")
    axes = _new_axes(ax)
    if kind == "difference":
        _grouped(axes, table, x="pattern", value="difference", bars=True)
        axes.axhline(0.0, color="0.3", linewidth=0.8)
        axes.set_ylabel(f"probability - {base}")
    else:
        _grouped(
            axes, table.drop(columns="sd", errors="ignore"), x="pattern", value="probability",
            bars=False,
        )  # fmt: skip
        axes.set_ylim(-0.02, 1.02)
    axes.set_title(title)
    return axes


def plot_dif_effects(
    result: FitResult | DIFScreenResult,
    items: Sequence[str] | None = None,
    *,
    level: DIFLevel = "item",
    focal: str | Sequence[str] | None = None,
    weights: EffectWeights = "focal",
    ax: Axes | None = None,
) -> Axes:
    r"""Plot the effect sizes of DIF, or of differential test functioning (DTF).

    The numbers are those of :func:`~flexpydcm.dif_effect_sizes`, in score points, focal minus
    reference (the first group). For every item and focal group the bar is the signed difference
    and the diamond the unsigned difference. The two have the same size when the difference has
    the same sign in every latent class; a diamond far above a short bar means that differences
    of opposite signs cancel. ``level="test"`` draws the same two of the test score.

    Parameters
    ----------
    result : FitResult or DIFScreenResult
        A multiple-group fit; for a :class:`~flexpydcm.DIFScreenResult`, its ``fit``.
    items : sequence of str, optional
        Items to draw or, with ``level="test"``, to sum over. Default: for the items, those that
        are free across groups (an item shared across groups has differences of 0); for the
        test, every item.
    level : {"item", "test"}
        Item differences, or the difference of the test score.
    focal : str or sequence of str, optional
        Focal groups (default: every group but the first).
    weights : {"focal", "reference"}
        Group whose class proportions weight the differences.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        As :func:`~flexpydcm.dif_effect_sizes`, for an unknown ``level``, or when no item is
        free across groups and ``items`` is not given.
    """
    from flexpydcm.dif import DIFScreenResult, dif_effect_sizes

    _check_choice("level", level, DIFLevel)
    table = dif_effect_sizes(result, focal=focal, items=items, weights=weights)
    table = table[table["level"] == level]
    fitted = result.fit if isinstance(result, DIFScreenResult) else result
    if items is None and level == "item":
        table = table[table["item"].isin(fitted.spec.free_items)]
        if table.empty:
            raise SpecificationError(
                "Every item is shared across groups, so all differences are 0; free the items "
                "with Model.free_across_groups(items=[...]) or pass items= to draw some anyway."
            )
    axes = _new_axes(ax)
    names = list(dict.fromkeys(table["item"]))
    positions = np.arange(len(names), dtype=float)
    focal_groups = list(dict.fromkeys(table["group"]))
    width = _GROUP_WIDTH / len(focal_groups)
    signed: list[Any] = []
    unsigned: list[Any] = []
    for g, group in enumerate(focal_groups):
        rows = table[table["group"] == group]
        at = positions + (g - (len(focal_groups) - 1) / 2) * width
        bars = axes.bar(
            at,
            rows["signed_difference"].to_numpy(dtype=float),
            0.9 * width,
            label=f"{group}: signed",
        )
        signed.append(bars)
        unsigned += axes.plot(
            at,
            rows["unsigned_difference"].to_numpy(dtype=float),
            linestyle="none",
            marker="D",
            markersize=7,
            markerfacecolor="none",
            markeredgewidth=1.5,
            markeredgecolor=bars.patches[0].get_facecolor(),
            label=f"{group}: unsigned",
        )
    axes.axhline(0.0, color="0.3", linewidth=0.8)
    axes.set_xticks(positions, names, rotation=90 if len(names) > 8 else 0)
    axes.set_xlim(-0.6, len(names) - 0.4)
    axes.set_xlabel("item" if level == "item" else "")
    axes.set_ylabel(f"expected score, focal - {fitted.groups[0]}")
    # Above the axes, where it hides no mark: one row per focal group.
    axes.legend(
        handles=[*signed, *unsigned],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncols=2,
        fontsize="small",
        frameon=False,
    )
    return axes


def plot_q_validation(
    validation: Any,
    item: str,
    *,
    kind: MesaKind = "best",
    n_q_vectors: int = 10,
    pvaf_cutoff: float | None = 0.95,
    step: int | None = None,
    ax: Axes | None = None,
) -> Axes:
    r"""Mesa plot of an item: the PVAF of its candidate q-vectors.

    The values are ``validation.pvaf`` (:meth:`~flexpydcm.FitResult.validate_q_matrix`), in the
    layout of R GDINA's ``plot()`` of a ``Qval()`` result (de la Torre & Ma, 2016).
    ``kind="best"`` draws, for every number of attributes, the q-vector with the largest PVAF,
    starting from the empty q-vector (PVAF 0 by definition); ``kind="all"`` draws the
    ``n_q_vectors`` q-vectors with the largest PVAF in increasing order. The fitted q-vector is
    marked in red and the suggested one with a ring.

    Parameters
    ----------
    validation : QMatrixValidation
        Result of :meth:`~flexpydcm.FitResult.validate_q_matrix`.
    item : str
        Item name.
    kind : {"best", "all"}
        Which q-vectors are drawn.
    n_q_vectors : int
        Number of q-vectors of ``kind="all"``.
    pvaf_cutoff : float or None
        Height of the dashed line; give the cutoff of the validation. ``None``: no line.
    step : int, optional
        Step of the item, for a sequential model.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes
    """
    _check_choice("kind", kind, MesaKind)
    if n_q_vectors < 1:
        raise SpecificationError(f"n_q_vectors must be positive, got {n_q_vectors}.")
    table = _item_rows(_table(validation, "pvaf", "plot_q_validation()"), item)
    sequential = "step" in table
    if sequential != (step is not None):
        raise SpecificationError("step= is needed for, and only for, a sequential model.")
    if sequential:
        table = table[table["step"] == step]
        if table.empty:
            raise SpecificationError(f"Item {item!r} has no step {step}.")
    attributes = list(validation.q_matrix.columns)
    key = (item, step) if sequential else item
    suggested = validation.q_matrix.loc[[key]].iloc[0].astype(int)
    original = suggested.copy()
    changed = validation.changed[validation.changed["item"] == item]
    if sequential:
        changed = changed[changed["step"] == step]
    for attribute, value in zip(changed["attribute"], changed["original"], strict=True):
        original[attribute] = int(value)
    values = table[["pattern", "pvaf"]]
    if kind == "best":
        size = values["pattern"].str.count("1")
        best = values.loc[values.groupby(size)["pvaf"].idxmax()]
        empty = pd.DataFrame({"pattern": ["0" * len(attributes)], "pvaf": [0.0]})
        shown = pd.concat([empty, best], ignore_index=True)
    else:
        shown = values.sort_values("pvaf", kind="stable").tail(n_q_vectors)
    labels = list(shown["pattern"])
    pvaf = shown["pvaf"].to_numpy(dtype=float)
    axes = _new_axes(ax)
    positions = np.arange(len(labels))
    axes.plot(positions, pvaf, marker="o", color="C0", label="PVAF")
    fitted, proposed = ("".join(map(str, q)) for q in (original, suggested))
    if fitted in labels:
        at = labels.index(fitted)
        axes.scatter([at], [pvaf[at]], s=60, color="C3", label="fitted q-vector", zorder=3)
    if proposed in labels:
        at = labels.index(proposed)
        axes.scatter(
            [at],
            [pvaf[at]],
            s=160,
            facecolors="none",
            edgecolors="black",
            label="suggested q-vector",
            zorder=3,
        )
    if pvaf_cutoff is not None:
        axes.axhline(
            pvaf_cutoff, color="C3", linestyle="--", linewidth=0.8, label=f"cutoff {pvaf_cutoff:g}"
        )
    axes.set_xticks(positions, labels, rotation=45)
    axes.set_xlabel(f"q-vector ({', '.join(attributes)})")
    axes.set_ylabel("PVAF")
    axes.set_title(f"{item}, step {step}" if sequential else item)
    _legend(axes)
    return axes


def plot_transitions(
    res: Any,
    *,
    from_time: Any = None,
    attribute: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the transition matrix of a longitudinal model between two time points.

    The cells are ``res.transitions`` (between attribute patterns), or, with ``attribute``,
    ``res.attribute_transitions`` (not mastered / mastered for one attribute). Rows are the
    state at ``from_time``, columns the state at the next time point.

    Parameters
    ----------
    res : LongitudinalFitResult or LongitudinalVBFitResult
        A longitudinal result.
    from_time : label, optional
        First time point of the pair (default: the first).
    attribute : str, optional
        Draw the 2 x 2 matrix of this attribute.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes
    """
    name = "transitions" if attribute is None else "attribute_transitions"
    table = _table(res, name, "plot_transitions()")
    if attribute is not None:
        table = table[table["attribute"] == attribute]
        if table.empty:
            raise SpecificationError(f"Unknown attribute: {attribute!r}.")
    start = table["from_time"].iloc[0] if from_time is None else from_time
    table = table[table["from_time"] == start]
    if table.empty:
        raise SpecificationError(f"No transition from time {from_time!r}.")
    states = list(dict.fromkeys(table["from"]))
    matrix = table.pivot(index="from", columns="to", values="probability")
    probabilities = matrix.loc[states, states].to_numpy(dtype=float)
    axes = _new_axes(ax)
    image = axes.imshow(probabilities, cmap="Blues", vmin=0.0, vmax=1.0)
    axes.figure.colorbar(image, ax=axes, label="probability")
    ticks = np.arange(len(states))
    labels = [str(state) for state in states]
    axes.set_xticks(ticks, labels, rotation=90 if len(states) > _ANNOTATE_LIMIT else 0)
    axes.set_yticks(ticks, labels)
    if len(states) <= _ANNOTATE_LIMIT:
        for (row, column), value in np.ndenumerate(probabilities):
            color = "white" if value > 0.6 else "black"
            axes.text(column, row, f"{value:.2f}", ha="center", va="center", color=color)
    target = table["to_time"].iloc[0]
    axes.set_xlabel(f"state at {target}")
    axes.set_ylabel(f"state at {start}")
    if attribute is not None:
        axes.set_title(attribute)
    return axes


def plot_history(res: Any, *, ax: Axes | None = None) -> Axes:
    """Plot the log-likelihood (EM) or ELBO (VB) after every iteration.

    Parameters
    ----------
    res : result object or History
        A result fitted with ``EM(track=True)`` or ``VB(track=True)``, or its ``history``.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        If the result has no history.
    """
    history = res if isinstance(res, History) else getattr(res, "history", None)
    if history is None:
        raise SpecificationError(
            "plot_history() needs a history; fit with EM(track=True) or VB(track=True)."
        )
    trace = history.trace
    objective = "elbo" if "elbo" in trace else "loglik"
    axes = _new_axes(ax)
    axes.plot(trace["iter"].to_numpy(), trace[objective].to_numpy(), label=objective)
    axes.set_xlabel("iteration")
    axes.set_ylabel(objective)
    return axes


def plot_parameter_ellipses(
    res: Any,
    x: str = "intercept",
    y: str = "A1",
    *,
    items: str | Sequence[str] | None = None,
    radii: Sequence[float] = (1.0, 2.0),
    labels: bool = True,
    ax: Axes | None = None,
) -> Axes:
    r"""Plot each item's estimates of two parameters with their joint sampling ellipses.

    With the estimates :math:`\hat{\boldsymbol\xi}_j = (\hat x_j, \hat y_j)^\top` of
    ``res.free_parameters`` and their block :math:`\hat{\boldsymbol\Sigma}_j` of ``res.vcov``,
    the ellipse of radius :math:`r` is

    .. math::

        \{\boldsymbol\xi : (\boldsymbol\xi - \hat{\boldsymbol\xi}_j)^\top
        \hat{\boldsymbol\Sigma}_j^{-1} (\boldsymbol\xi - \hat{\boldsymbol\xi}_j) \le r^2\},

    with axes along the eigenvectors of :math:`\hat{\boldsymbol\Sigma}_j` and half-lengths
    :math:`r\sqrt{\lambda}`. Under asymptotic normality it covers the true value with
    probability :math:`1 - e^{-r^2/2}` (:math:`\chi^2_2`): 39% for :math:`r = 1` and 86% for
    :math:`r = 2`; ``radii=(2.4477,)`` gives a 95% region. The steps of a sequential model and
    the groups of items freed across groups are drawn in their own colours.

    Parameters
    ----------
    res : FitResult
        A result with a covariance matrix (``se`` not ``None``).
    x, y : str
        Parameter names, as in the column ``param`` of ``res.parameters``.
    items : str or sequence of str, optional
        Items to draw. Default: every item with both parameters free.
    radii : sequence of float
        Mahalanobis radii of the ellipses, each positive.
    labels : bool
        Write the item name beside each estimate.
    ax : matplotlib Axes, optional
        Axes to draw into (default: a new figure).

    Returns
    -------
    matplotlib Axes

    Raises
    ------
    MissingDependencyError
        If matplotlib is not installed.
    SpecificationError
        If the fit has no covariance matrix, ``radii`` is empty or not positive, ``x`` equals
        ``y``, or an item (or, by default, every item) lacks one of the parameters.
    """
    sizes = sorted(float(r) for r in radii)
    if not sizes or not all(np.isfinite(r) and r > 0 for r in sizes):
        raise SpecificationError(f"radii must be positive numbers, got {list(radii)!r}.")
    if x == y:
        raise SpecificationError("x and y must be different parameters.")
    vcov = getattr(res, "vcov", None)
    if vcov is None:
        raise SpecificationError(
            "plot_parameter_ellipses() needs a covariance matrix; fit by EM with se not None."
        )
    free = _table(res, "free_parameters", "plot_parameter_ellipses()").reset_index(drop=True)
    free = free[free["block"] == "item"]
    keys = [column for column in ("item", "step", "group") if column in free]
    pairs = []  # (item, series label, index of x, index of y)
    for values, rows in free.groupby(keys, sort=False, dropna=False):
        position = dict(zip(rows["param"], rows.index, strict=True))
        if x in position and y in position:
            extra = [
                f"step {value}" if key == "step" else str(value)
                for key, value in zip(keys[1:], values[1:], strict=True)
                if not _missing(value)
            ]
            pairs.append((values[0], ", ".join(extra) or None, position[x], position[y]))
    if items is not None:
        chosen = [items] if isinstance(items, str) else list(items)
        missing = [item for item in chosen if item not in {pair[0] for pair in pairs}]
        if missing:
            raise SpecificationError(
                f"No free parameters {x!r} and {y!r} for items: {', '.join(missing)}."
            )
        pairs = [pair for pair in pairs if pair[0] in chosen]
    if not pairs:
        raise SpecificationError(f"No item has free parameters {x!r} and {y!r}.")

    axes = _new_axes(ax)
    plt = _pyplot()
    from matplotlib.patches import Ellipse, Patch

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    alphas = [_INNER_FILL_ALPHA * _FILL_ALPHA_RATIO**k for k in range(len(sizes))]
    estimates = free["estimate"]
    series = list(dict.fromkeys(pair[1] for pair in pairs))
    for s, label in enumerate(series):
        color = colors[s % len(colors)]
        centers = []
        for item, _, i, k in (pair for pair in pairs if pair[1] == label):
            center = (float(estimates[i]), float(estimates[k]))
            centers.append(center)
            eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(vcov)[np.ix_([i, k], [i, k])])
            half = np.sqrt(np.clip(eigenvalues, 0.0, None))
            angle = float(np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])))
            for r, alpha in zip(reversed(sizes), reversed(alphas), strict=True):
                axes.add_patch(
                    Ellipse(
                        center,
                        2.0 * r * float(half[1]),
                        2.0 * r * float(half[0]),
                        angle=angle,
                        facecolor=color,
                        edgecolor=color,
                        alpha=alpha,
                    )
                )
            if labels:
                axes.annotate(
                    str(item), center, xytext=(5, 5), textcoords="offset points", fontsize="small"
                )
        points = np.array(centers)
        axes.scatter(points[:, 0], points[:, 1], color=color, s=14, zorder=3, label=label)
    axes.autoscale_view()
    axes.set_xlabel(x)
    axes.set_ylabel(y)
    handles, names = axes.get_legend_handles_labels()
    for r, alpha in zip(sizes, alphas, strict=True):
        handles.append(Patch(facecolor="0.4", edgecolor="0.4", alpha=alpha))
        names.append(f"r = {r:g} ({1.0 - np.exp(-0.5 * r * r):.0%})")
    axes.legend(handles, names, fontsize="small")
    return axes
