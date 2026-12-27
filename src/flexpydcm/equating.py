"""Total scores under a fitted model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from flexpydcm._design import pattern_labels
from flexpydcm._equating import lord_wingersky
from flexpydcm.errors import SpecificationError
from flexpydcm.result import FitResult, VBFitResult

__all__ = ["score_distribution"]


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
    if not by_class:
        return pd.DataFrame(
            {"score": form.scores, "probability": form.score_probs @ form.class_probs}
        )
    classes = np.flatnonzero(form.permitted)
    return pd.DataFrame(
        {
            "pattern": np.repeat(np.array(form.patterns, dtype=object)[classes], len(form.scores)),
            "score": np.tile(form.scores, len(classes)),
            "probability": form.score_probs[:, classes].T.ravel(),
        }
    )
