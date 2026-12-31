"""Total scores under a fitted model, and their equating."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pandas as pd

from flexpydcm._design import pattern_labels
from flexpydcm._equating import equipercentile, lord_wingersky
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.result import FitResult, VBFitResult

__all__ = ["EquatingResult", "equate_observed_scores", "score_distribution"]

EquatingMethod = Literal["equipercentile", "local"]
EquatingPopulation = Literal["new", "old", "synthetic"]


@dataclass(frozen=True, eq=False, repr=False)
class EquatingResult:
    """Result of :func:`flexpydcm.equate_observed_scores`."""

    table: pd.DataFrame
    """Conversion table: ``score`` (total score on the new form) and ``equated`` (its equivalent on
    the old form); for ``method="local"`` with a leading ``pattern`` column, one table per latent
    class."""
    method: EquatingMethod
    """Equating method."""
    new_items: tuple[str, ...]
    """Items of the new form."""
    old_items: tuple[str, ...]
    """Items of the old form."""
    synthetic_weight: float | None
    """Weight of the new form's population in the synthetic population (1 for ``"new"``, 0 for
    ``"old"``); ``None`` for ``method="local"``, which does not depend on a population."""
    new_distribution: pd.DataFrame
    """Distribution of the total score of the new form that was equated: columns of
    :func:`score_distribution`, with ``pattern`` for ``method="local"``."""
    old_distribution: pd.DataFrame
    """The same for the old form."""

    def __repr__(self) -> str:
        """Return a short summary."""
        weight = "" if self.synthetic_weight is None else f", weight of new {self.synthetic_weight}"
        return (
            f"EquatingResult({self.method}{weight}): {len(self.new_items)} items to "
            f"{len(self.old_items)} items"
        )


@dataclass(frozen=True)
class _Form:
    """Items of a fitted model that make up a total score, in one population."""

    result: FitResult | VBFitResult
    items: tuple[str, ...]
    score_probs: np.ndarray
    """Distribution of the total score in every class, shape (n_scores, n_classes)."""
    class_probs: np.ndarray
    """Class proportions of the population, shape (n_classes,)."""

    @property
    def scores(self) -> np.ndarray:
        """The scores 0, 1, ... up to the maximum."""
        return np.arange(len(self.score_probs))

    @property
    def permitted(self) -> np.ndarray:
        """Classes that the attribute hierarchy permits."""
        return np.asarray(self.result._design.class_mask, dtype=bool)

    @property
    def patterns(self) -> list[str]:
        """Attribute pattern of every class."""
        return list(pattern_labels(self.result._design.patterns))


def _form(
    result: FitResult | VBFitResult,
    items: Iterable[str] | None,
    group: str | None,
    *,
    caller: str,
    role: str = "",
) -> _Form:
    """Check the arguments and compute the score distributions; ``role`` is ``new`` or ``old``."""
    prefix = f"{role}_" if role else ""
    if not isinstance(result, FitResult | VBFitResult):
        raise SpecificationError(
            f"{caller}() needs a FitResult or VBFitResult, got {type(result).__name__}."
        )
    spec, design = result.spec, result._design
    for unsupported, what in (
        (spec.is_mc, f"{spec.polytomous_kind}: the options have no scores" if spec.is_mc else ""),
        (bool(spec.components), "mixture models yet"),
    ):
        if unsupported:
            raise SpecificationError(f"{caller}() is not available for {what}.")
    if spec.group_names and group not in spec.group_names:
        raise SpecificationError(
            f"The model has the groups {', '.join(spec.group_names)}; choose one with "
            f"{prefix}group."
        )
    if not spec.group_names and group is not None:
        raise SpecificationError(f"{prefix}group is given, but the model has no groups.")
    if isinstance(items, str):
        raise SpecificationError(f"{prefix}items must be a list of item names, got a str.")
    names = spec.response_items if items is None else tuple(items)
    unknown = [name for name in names if name not in spec.response_items]
    if unknown:
        raise SpecificationError(f"Unknown items in {prefix}items: {', '.join(map(str, unknown))}.")
    if not names or len(set(names)) < len(names):
        raise SpecificationError(f"{prefix}items must name at least one item, each once.")

    g = spec.group_names.index(group) if group is not None else 0
    in_group = (design.item_group < 0) | (design.item_group == g)
    category_probs = []
    for name in names:
        named = np.array([item == name for item, _ in design.item_rows])
        rows = np.flatnonzero(named & in_group)
        steps = result.item_class_probs[rows[np.argsort(design.item_step[rows])]]
        reach = np.vstack([np.ones(steps.shape[1]), np.cumprod(steps, axis=0)])
        category_probs.append(reach * np.vstack([1 - steps, np.ones(steps.shape[1])]))
    return _Form(
        result=result,
        items=names,
        score_probs=lord_wingersky(category_probs),
        class_probs=result.class_probs[g] if spec.group_names else result.class_probs,
    )


def score_distribution(
    result: FitResult | VBFitResult,
    *,
    items: Iterable[str] | None = None,
    group: str | None = None,
    by_class: bool = False,
) -> pd.DataFrame:
    r"""Distribution of the total score that a fitted model implies.

    The items are independent given the latent class :math:`c`, so the distribution
    :math:`f(s \mid c)` of the total score :math:`S = \sum_j X_j` in a class follows from the
    recursion of Lord and Wingersky (1984),

    .. math::

        f_j(s \mid c) = \sum_{h=0}^{H_j} f_{j-1}(s - h \mid c)\, P(X_j = h \mid c),

    and the distribution in the population mixes the classes by their proportions:

    .. math::

        f(s) = \sum_c \pi_c\, f(s \mid c).

    A binary item scores 0 or 1, an item of a sequential model the number of steps completed. The
    distribution is that of complete answers to ``items``, whatever was missing in the fitted data.
    For persons who took only some of the items, name these items.

    Parameters
    ----------
    result : FitResult or VBFitResult
        A fitted model. The estimates are used as if they were known (for :class:`VBFitResult` the
        posterior means); with covariates, the class proportions are the means over the persons.
    items : iterable of str, optional
        Items of the total score; default: all.
    group : str, optional
        Group whose class proportions and freed items are used; required for a multiple-group model.
    by_class : bool, default False
        Return :math:`f(s \mid c)` of every class that the attribute hierarchy permits.

    Returns
    -------
    DataFrame
        Columns ``score`` and ``probability``, with a leading ``pattern`` column (the attribute
        pattern) for ``by_class=True``.

    Raises
    ------
    SpecificationError
        For multiple-choice and mixture models, longitudinal and multilevel results, unknown or
        repeated items, or a missing or unknown group.

    References
    ----------
    Lord, F. M., & Wingersky, M. S. (1984). Comparison of IRT true-score and equipercentile
    observed-score "equatings". *Applied Psychological Measurement*, 8(4), 453-461.
    """
    form = _form(result, items, group, caller="score_distribution")
    return _by_class(form) if by_class else _mixed(form, form.class_probs)


def _mixed(form: _Form, class_probs: np.ndarray) -> pd.DataFrame:
    """Tabulate the distribution in a population with the class proportions ``class_probs``."""
    return pd.DataFrame({"score": form.scores, "probability": form.score_probs @ class_probs})


def _by_class(form: _Form) -> pd.DataFrame:
    """Tabulate the distribution in every permitted class."""
    return _per_class(form, "probability", form.score_probs[:, form.permitted])


def _per_class(form: _Form, column: str, values: np.ndarray) -> pd.DataFrame:
    """Long table of (n_scores, n_permitted) values."""
    patterns = np.array(form.patterns, dtype=object)[form.permitted]
    return pd.DataFrame(
        {
            "pattern": np.repeat(patterns, len(form.scores)),
            "score": np.tile(form.scores, len(patterns)),
            column: values.T.ravel(),
        }
    )


def equate_observed_scores(
    new: FitResult | VBFitResult,
    old: FitResult | VBFitResult,
    *,
    method: EquatingMethod = "equipercentile",
    new_items: Iterable[str] | None = None,
    old_items: Iterable[str] | None = None,
    new_group: str | None = None,
    old_group: str | None = None,
    population: EquatingPopulation = "new",
    synthetic_weight: float | None = None,
) -> EquatingResult:
    r"""Equate the total scores of a new form to those of an old form under fitted models.

    Both forms measure the same attributes. Their distributions of the total score in every latent
    class, :math:`f_X(x \mid c)` and :math:`f_Y(y \mid c)`, follow from the item parameters
    (:func:`score_distribution`), which do not depend on the population if the models are right.
    The forms therefore need neither common items nor equivalent groups, but the classes must have
    the same meaning in both.

    ``method="equipercentile"`` equates the distributions of both forms in one synthetic population
    with the class proportions :math:`w\pi^{(X)}_c + (1 - w)\pi^{(Y)}_c`, as in the observed-score
    equating of item response models (Kolen & Brennan, 2014, ch. 6):

    .. math::

        f_X(x) = \sum_c \bigl[w\pi^{(X)}_c + (1 - w)\pi^{(Y)}_c\bigr] f_X(x \mid c), \qquad
        e_Y(x) = Q^{-1}\bigl(P(x)\bigr),

    with :math:`f_Y` likewise and the percentile-rank functions :math:`P` and :math:`Q` of the two
    distributions, where every score is spread evenly over :math:`[x - \tfrac12, x + \tfrac12)`.

    ``method="local"`` equates within every latent class,

    .. math::

        e_Y(x \mid c) = Q_c^{-1}\bigl(P_c(x)\bigr),

    a family of transformations, one per attribute pattern. This is the local (conditional) equating
    that van der Linden (2000; 2002, Eq. 18) derived from Lord's criterion of equity, with the
    latent class in place of the ability. Xin and Zhang (2015, Eq. 7) defined the same family for
    the attribute patterns of diagnostic models. Within a class the equated scores have the
    distribution of the old form's scores up to their discreteness, which one transformation for
    everybody cannot achieve. Van der Linden assumes continuous distribution functions, and Xin and
    Zhang do not say how the discrete scores are made continuous; here every score is spread evenly,
    as above. The result is a table for all classes, since the class of a person is not known. Use
    the transformation of the estimated class (``score(method="MAP")``; van der Linden, 2002, Eq.
    19; Xin & Zhang, 2015, Eq. 8, who do not name the estimator), or average over the posterior
    class probabilities :math:`p(c \mid \mathbf{x}_i)` of the person (van der
    Linden, 2002, Eq. 20; not used by Xin and Zhang):

    .. math::

        e_Y(x_i; \mathbf{x}_i) = \sum_c p(c \mid \mathbf{x}_i)\, e_Y(x_i \mid c).

    Parameters
    ----------
    new, old : FitResult or VBFitResult
        Fits that contain the new and the old form; may be the same fit. The attributes must have
        the same names, order, levels and hierarchy. The estimates are used as if they were known.
    method : {"equipercentile", "local"}
        One transformation for a population, or one per latent class.
    new_items, old_items : iterable of str, optional
        Items of each form; default: all items of the fit.
    new_group, old_group : str, optional
        Group whose items and class proportions are used; required for a multiple-group fit.
    population : {"new", "old", "synthetic"}
        Population of ``"equipercentile"``: that of the new form (:math:`w = 1`), of the old form
        (:math:`w = 0`), or a mixture with :math:`w` = ``synthetic_weight``.
    synthetic_weight : float, optional
        Weight :math:`w` of the new form's population, in [0, 1]; for ``population="synthetic"``.

    Returns
    -------
    EquatingResult

    Warns
    -----
    FlexpydcmWarning
        For ``method="local"``, if the Q-matrices of the forms differ and one of them does not
        contain the reachability matrix of the attribute hierarchy (see Notes).

    Raises
    ------
    SpecificationError
        If the attributes of the fits differ, an option is invalid, or for a model that
        :func:`score_distribution` does not support.

    Notes
    -----
    The forms must measure the same construct. Xin and Zhang (2015) require the same attributes with
    the same hierarchy, and Q-matrices that are either equal, or both sufficient (they contain the
    reachability matrix of the hierarchy, without a hierarchy the identity matrix) and similar: in
    their study the same number of items for every number of required attributes. Forms with very
    different Q-matrices, such as tests for different grades, should not be equated even if they
    share the attributes and their hierarchy. A warning is given for ``method="local"`` if the
    Q-matrices differ and one of them is not sufficient. Whether they are similar is not checked.

    References
    ----------
    Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.).
    Springer.

    van der Linden, W. J. (2000). A test-theoretic approach to observed-score equating.
    *Psychometrika*, 65(4), 437-456.

    van der Linden, W. J. (2002). *Estimating equating error in observed-score equating* (Research
    Report). University of Twente. ERIC ED473530.

    Xin, T., & Zhang, J. (2015). Local equating of cognitively diagnostic modeled observed scores.
    *Applied Psychological Measurement*, 39(1), 44-61.
    """
    if method not in get_args(EquatingMethod):
        raise SpecificationError(f"Unknown method={method!r}; use 'equipercentile' or 'local'.")
    if population not in get_args(EquatingPopulation):
        raise SpecificationError(
            f"Unknown population={population!r}; use 'new', 'old' or 'synthetic'."
        )
    if method == "local" and (population != "new" or synthetic_weight is not None):
        raise SpecificationError(
            "population and synthetic_weight are only used with method='equipercentile'."
        )
    if (population == "synthetic") != (synthetic_weight is not None):
        raise SpecificationError(
            "synthetic_weight is needed with population='synthetic' and only used there."
        )
    if synthetic_weight is not None and not 0.0 <= synthetic_weight <= 1.0:
        raise SpecificationError(f"synthetic_weight must be in [0, 1], got {synthetic_weight}.")
    caller = "equate_observed_scores"
    x = _form(new, new_items, new_group, caller=caller, role="new")
    y = _form(old, old_items, old_group, caller=caller, role="old")
    if new.spec.attribute_names != old.spec.attribute_names or new.spec.levels != old.spec.levels:
        raise SpecificationError(
            "new and old must have the same attributes with the same levels, in the same order; "
            f"got {', '.join(new.spec.attribute_names)} and {', '.join(old.spec.attribute_names)}."
        )
    if not np.array_equal(x.permitted, y.permitted):
        raise SpecificationError("new and old must have the same attribute hierarchy.")

    if method == "local":
        _warn_insufficient_q_matrix(x, y)
        weight = None
        classes = np.flatnonzero(x.permitted)
        equated = [equipercentile(x.score_probs[:, c], y.score_probs[:, c]) for c in classes]
        table = _per_class(x, "equated", np.column_stack(equated))
        distributions = _by_class(x), _by_class(y)
    else:
        weight = {"new": 1.0, "old": 0.0}.get(population, synthetic_weight)
        assert weight is not None
        class_probs = weight * x.class_probs + (1 - weight) * y.class_probs
        distributions = _mixed(x, class_probs), _mixed(y, class_probs)
        f, g = (d["probability"].to_numpy() for d in distributions)
        table = pd.DataFrame({"score": x.scores, "equated": equipercentile(f, g)})
    return EquatingResult(
        table=table,
        method=method,
        new_items=x.items,
        old_items=y.items,
        synthetic_weight=weight,
        new_distribution=distributions[0],
        old_distribution=distributions[1],
    )


def _required_patterns(form: _Form) -> np.ndarray:
    """Smallest permitted pattern that has what each item (or step) requires, sorted rows.

    Under a hierarchy a row that names an attribute alone and one that also names its prerequisites
    are the same item.
    """
    spec = form.result.spec
    rows = spec.q_matrix[[name in form.items for name in spec.item_names]]
    closed = _smallest_patterns(form, rows)
    return np.asarray(closed[np.lexsort(closed.T)])


def _smallest_patterns(form: _Form, rows: np.ndarray) -> np.ndarray:
    patterns = form.result._design.patterns[form.permitted]
    return np.array([patterns[(patterns >= row).all(axis=1)].min(axis=0) for row in rows])


def _warn_insufficient_q_matrix(new: _Form, old: _Form) -> None:
    """Warn if the Q-matrices differ and one lacks a row of the reachability matrix.

    That matrix has one row per attribute: the attribute with all its prerequisites (Xin & Zhang,
    2015). A polytomous attribute has one row per level, as it is equivalent to one binary attribute
    per level in a linear hierarchy.
    """
    q = [_required_patterns(form) for form in (new, old)]
    if np.array_equal(q[0], q[1]):
        return
    spec = new.result.spec
    steps = [(k, level) for k, top in enumerate(spec.levels) for level in range(1, top)]
    single = np.zeros((len(steps), len(spec.levels)), dtype=int)
    for i, (k, level) in enumerate(steps):
        single[i, k] = level
    reachability = _smallest_patterns(new, single)
    lacking = []
    for role, rows in zip(("new", "old"), q, strict=True):
        missing = [
            spec.attribute_names[k] + (f">={level}" if spec.levels[k] > 2 else "")
            for (k, level), row in zip(steps, reachability, strict=True)
            if not (rows == row).all(axis=1).any()
        ]
        if missing:
            lacking.append(f"the {role} form for {', '.join(missing)}")
    if lacking:
        warnings.warn(
            "The forms have different Q-matrices, and there is no item that requires a single "
            f"attribute (with its prerequisites) in {' and in '.join(lacking)}. The classes may "
            "not mean the same in both forms; see the notes of equate_observed_scores().",
            FlexpydcmWarning,
            stacklevel=3,
        )
