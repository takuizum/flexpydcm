r"""DIF screening with purification of the anchors, and DIF effect sizes (Shell layer).

:func:`dif_screen` repeats the tests of :meth:`FitResult.dif` with the items flagged so far free
across groups, so that an item with DIF does not serve as an anchor. :func:`dif_effect_sizes`
measures how large the differences between the groups are.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from flexpydcm._dif import (
    DIFTests,
    check_dif_model,
    difference_summary,
    expected_item_scores,
    invalid_wald_message,
    select_items,
)
from flexpydcm._padjust import PAdjust, adjust_p, check_p_adjust
from flexpydcm._precision import check_x64
from flexpydcm._se import SEMethod
from flexpydcm.errors import ConvergenceWarning, FlexpydcmWarning, SpecificationError
from flexpydcm.fit import fit
from flexpydcm.method import EM
from flexpydcm.model import Model
from flexpydcm.result import LR_NOT_CHI_SQUARE, FitResult, ItemModelTest

__all__ = ["DIFScheme", "DIFScreenResult", "EffectWeights", "dif_effect_sizes", "dif_screen"]

DIFScheme = Literal["drop", "drop_sequential", "add_sequential"]
EffectWeights = Literal["focal", "reference"]


@dataclass(frozen=True, eq=False, repr=False)
class DIFScreenResult:
    """Result of :func:`dif_screen`."""

    table: pd.DataFrame
    """One row per tested item: ``item``, ``converged``, ``x2``, ``df``, ``p``, ``adj_p`` and
    ``flagged``. For ``"drop"`` the tests of the only round; for the sequential schemes the test
    of every item with the other items free or shared as in the final model. ``adj_p`` is adjusted
    over this table; ``flagged`` is the decision of the procedure."""
    flagged_items: list[str]
    """Items flagged for DIF, in model order."""
    anchor_items: list[str]
    """Items shared across groups in the final model, in model order."""
    history: pd.DataFrame
    """One row per round and tested item: ``round``, ``item``, ``retested`` (tested in that
    round; otherwise its latest test is carried over), ``converged``, ``x2``, ``df``, ``p``,
    ``adj_p`` (adjusted over the tested items) and ``flagged``."""
    fit: FitResult
    """The final model, with the flagged items free across groups."""
    scheme: str
    """The scheme."""
    test: str
    """``"wald"`` or ``"lr"``."""
    n_rounds: int
    """Number of rounds."""
    converged: bool
    """Whether a round repeated the flags of the round before (always for ``"drop"``)."""

    def __repr__(self) -> str:
        """Return the flagged items and the table."""
        flagged = ", ".join(self.flagged_items) or "none"
        return (
            f"DIF screening ({self.scheme}, {self.test}): {self.n_rounds} round(s)"
            f"{'' if self.converged else ', not converged'}\n"
            f"Flagged: {flagged}\n{self.table.to_string(index=False)}"
        )


def dif_screen(
    spec: Model,
    data: Any,
    *,
    group: Any,
    items: Sequence[str] | None = None,
    anchors: Sequence[str] | None = None,
    scheme: DIFScheme = "drop",
    test: ItemModelTest = "wald",
    p_adjust: PAdjust = "BH",
    alpha: float = 0.05,
    max_iter: int = 10,
    method: EM | None = None,
    se: SEMethod | None = "hessian",
    weights: Any = None,
    item_names: Sequence[str] | None = None,
) -> DIFScreenResult:
    r"""Test the items of a multiple-group model for DIF and purify the anchors.

    With :math:`F` the set of tested items that are free across groups, item :math:`j` is
    tested by the tests of :meth:`FitResult.dif`, comparing the models with
    :math:`F \cup \{j\}` and :math:`F \setminus \{j\}` free: by the likelihood ratio

    .. math::

        X^2 = 2\bigl(\ell_{F \cup \{j\}} - \ell_{F \setminus \{j\}}\bigr), \qquad
        df = k_{F \cup \{j\}} - k_{F \setminus \{j\}}

    (Thissen, Steinberg & Wainer, 1993), with :math:`k` the numbers of parameters, or by the
    Wald test of item :math:`j` in the model with :math:`F \cup \{j\}` free (Hou, de la Torre &
    Nandakumar, 2014). In every round the latest p-values of all tested items are adjusted and
    the items with :math:`\tilde p < \alpha` are flagged. The schemes, named after those of
    ``DIF()`` in R mirt, are

    - ``"drop"``: one round with :math:`F = \varnothing`, i.e. every item is tested with all
      others as anchors, as by :meth:`FitResult.dif`;
    - ``"drop_sequential"``: starts as ``"drop"``; then :math:`F` is the set of flagged items
      and the other items are tested again, until a round repeats the flags;
    - ``"add_sequential"``: starts with every tested item free, so that only the untested items
      are anchors; then :math:`F` is the set of flagged items and these are tested again, until
      a round repeats the flags.

    A flag of ``"drop_sequential"`` is never removed: an item without DIF that is flagged in the
    first round, because the anchors were still contaminated, stays flagged. Its test against
    the final anchors is in ``table`` (compare ``adj_p``). ``"add_sequential"`` can both remove
    and keep the flags it starts with, but does not flag again an item it has removed.

    The idea of removing the items with DIF from the anchors is from Candell & Drasgow (1988);
    Kopf, Zeileis & Strobl (2015) compare such strategies.
    The forward anchor item search of Ma, Terzi & de la Torre (2021), ``FS.args`` of ``dif()`` in R
    GDINA, is close to ``"add_sequential"`` without ``anchors`` and with ``p_adjust="none"``, but
    tests every item again in every round, so that it can also flag again an item it has removed.

    Parameters
    ----------
    spec : Model
        A multiple-group model (:meth:`Model.with_groups`). Items it already frees across
        groups (:meth:`Model.free_across_groups`) stay free and are not tested.
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses, as for :func:`~flexpydcm.fit`.
    group : array-like of shape (n_persons,)
        Group of every person.
    items : sequence of str, optional
        Items to test (default: every shared item that is not in ``anchors``). The others are
        shared across groups in every model.
    anchors : sequence of str, optional
        Items that are not tested and always shared across groups. ``"add_sequential"`` can
        also start without any, because the Q-matrix gives the attributes their meaning in every
        group; every group is then estimated by itself in the first round.
    scheme : {"drop", "drop_sequential", "add_sequential"}
        See above.
    test : {"wald", "lr"}
        Wald or likelihood ratio tests. The Wald test needs one fit per model, but is not valid
        for an item with a probability at the bound of the EM (NaN; the item is not flagged).
    p_adjust : {"BH", "holm", "none"}
        Adjustment of the p-values over the tested items. Unlike in :meth:`FitResult.dif` the
        default is ``"BH"``, as missing an item with DIF contaminates the anchors.
    alpha : float
        Level of the flags, in (0, 1).
    max_iter : int
        Largest number of rounds of the sequential schemes.
    method : EM, optional
        Settings of every fit (default ``EM()``). ``init`` is not used, as the fits free
        different items.
    se : {"hessian", "opg", "sandwich"} or None
        Standard errors of the final fit and of the Wald tests (which take ``"opg"`` for
        ``None``, or ``"sandwich"`` with ``weights``).
    weights : array-like of shape (n_persons,), optional
        Sampling weights of every fit, as for :func:`~flexpydcm.fit`. Use ``se="sandwich"``;
        ``test="lr"`` is not available with them.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.

    Returns
    -------
    DIFScreenResult

    Raises
    ------
    SpecificationError
        If the model has no groups, is an MC-DINA model or has polytomous attributes or fixed or
        equal parameters; if an item is unknown, already free across groups or both tested and
        an anchor; for ``test="lr"`` with ``weights``; or for an invalid option.

    Warns
    -----
    ConvergenceWarning
        If a sequential scheme has not repeated its flags after ``max_iter`` rounds.
    FlexpydcmWarning
        If a Wald statistic of ``table`` is not valid.

    References
    ----------
    Candell, G. L., & Drasgow, F. (1988). An iterative procedure for linking metrics and
    assessing item bias in item response theory. *Applied Psychological Measurement*, 12(3),
    253-260.

    Hou, L., de la Torre, J., & Nandakumar, R. (2014). Differential item functioning assessment
    in cognitive diagnostic modeling. *Journal of Educational Measurement*, 51(1), 98-125.

    Kopf, J., Zeileis, A., & Strobl, C. (2015). Anchor selection strategies for DIF analysis.
    *Educational and Psychological Measurement*, 75(1), 22-56.

    Ma, W., Terzi, R., & de la Torre, J. (2021). Detecting differential item functioning using
    multiple-group cognitive diagnosis models. *Applied Psychological Measurement*, 45(1), 37-53.

    Thissen, D., Steinberg, L., & Wainer, H. (1993). Detection of differential item functioning
    using the parameters of item response models. In P. W. Holland & H. Wainer (Eds.),
    *Differential item functioning* (pp. 67-113). Erlbaum.
    """
    check_x64()
    if not isinstance(spec, Model):
        raise SpecificationError(f"dif_screen() needs a Model, got {type(spec).__name__}.")
    check_dif_model(spec, "dif_screen()")
    check_p_adjust(p_adjust)
    if scheme not in get_args(DIFScheme):
        raise SpecificationError(
            f"Unknown scheme={scheme!r}; use 'drop', 'drop_sequential' or 'add_sequential'."
        )
    if test not in get_args(ItemModelTest):
        raise SpecificationError(f"Unknown test={test!r}; use 'wald' or 'lr'.")
    if weights is not None and test == "lr":
        raise SpecificationError(
            f"dif_screen(test='lr') is not available with sampling weights (weights=): "
            f"{LR_NOT_CHI_SQUARE}"
        )
    if not 0.0 < alpha < 1.0:
        raise SpecificationError(f"alpha must be in (0, 1), got {alpha}.")
    if max_iter < 1:
        raise SpecificationError(f"max_iter must be >= 1, got {max_iter}.")
    if method is not None and not isinstance(method, EM):
        raise SpecificationError("dif_screen() is only available for EM.")
    fixed = select_items(spec, anchors or [], "be anchors")
    shared = [name for name in spec.response_items if name not in spec.free_items]
    if items is None:
        tested = [name for name in shared if name not in fixed]
    else:
        chosen = select_items(spec, items, "be tested")
        both = [name for name in chosen if name in fixed]
        if both:
            raise SpecificationError(f"Items both tested and anchors: {', '.join(both)}.")
        tested = [name for name in shared if name in chosen]
    if not tested:
        raise SpecificationError("No item shared across groups to test.")

    settings = replace(method or EM(), track=False, init=None)  # every fit is another model

    def refit(model: Model, covariance: SEMethod | None) -> FitResult:
        with warnings.catch_warnings():  # recorded in the column ``converged``
            warnings.simplefilter("ignore", ConvergenceWarning)
            return fit(
                model,
                data,
                group=group,
                weights=weights,
                item_names=item_names,
                method=settings,
                se=covariance,
            )

    default_se: SEMethod = "opg" if weights is None else "sandwich"
    tests = DIFTests(spec, refit, test, (se or default_se) if test == "wald" else None)
    flags, history, converged = _rounds(tests, tested, scheme, p_adjust, alpha, max_iter)
    last = history[-1]
    if scheme == "drop":
        table = last.drop(columns=["round", "retested"])
    else:
        table = pd.DataFrame([tests.run(name, flags) for name in tested])
        table["adj_p"] = adjust_p(table["p"].to_numpy(dtype=float), p_adjust)
        table["flagged"] = table["item"].isin(flags)
    if not converged:
        warnings.warn(
            f"dif_screen(scheme={scheme!r}) did not repeat its flags within max_iter={max_iter} "
            "rounds; the result uses the flags of the last round.",
            ConvergenceWarning,
            stacklevel=2,
        )
    invalid = table.loc[table["x2"].isna(), "item"].tolist()
    if invalid:
        warnings.warn(invalid_wald_message(invalid), FlexpydcmWarning, stacklevel=2)
    return DIFScreenResult(
        table=table,
        flagged_items=[name for name in tested if name in flags],
        anchor_items=[name for name in shared if name not in flags],
        history=pd.concat(history, ignore_index=True),
        fit=tests.fit(flags, se),
        scheme=scheme,
        test=test,
        n_rounds=len(history),
        converged=converged,
    )


def _rounds(
    tests: DIFTests,
    tested: list[str],
    scheme: DIFScheme,
    p_adjust: PAdjust,
    alpha: float,
    max_iter: int,
) -> tuple[frozenset[str], list[pd.DataFrame], bool]:
    """Run the rounds: the final flags, the table of every round, whether the flags repeated."""
    flags: frozenset[str] = frozenset(tested) if scheme == "add_sequential" else frozenset()
    latest: dict[str, dict[str, Any]] = {}
    history: list[pd.DataFrame] = []
    for number in range(1, max_iter + 1):
        free = flags
        retested = [
            name for name in tested if number == 1 or (name in free) == (scheme == "add_sequential")
        ]
        latest |= {name: tests.run(name, free) for name in retested}
        table = pd.DataFrame([latest[name] for name in tested])
        table.insert(0, "round", number)
        table.insert(2, "retested", np.isin(tested, retested))
        table["adj_p"] = adjust_p(table["p"].to_numpy(dtype=float), p_adjust)
        table["flagged"] = table["adj_p"] < alpha
        history.append(table)
        flags = frozenset(table.loc[table["flagged"], "item"])
        if scheme == "drop" or flags == free:
            return flags, history, True
    return flags, history, False


def dif_effect_sizes(
    result: FitResult | DIFScreenResult,
    *,
    focal: str | Sequence[str] | None = None,
    items: Sequence[str] | None = None,
    weights: EffectWeights = "focal",
) -> pd.DataFrame:
    r"""Effect sizes of DIF and of differential test functioning (DTF).

    In a large sample a small difference between groups is significant too; these are the sizes
    of the differences, in score points. For the focal group :math:`f`, the reference group
    :math:`r` (the first group) and item :math:`j`, let
    :math:`D_{jc} = E^{(f)}_{jc} - E^{(r)}_{jc}` be the difference of the expected item scores
    in latent class :math:`c` (:math:`E^{(g)}_{jc} = P^{(g)}_{jc}` for a binary item,
    :math:`\sum_h P^{(g)}(X_j \ge h \mid c)` for a sequential one) and :math:`\pi_c` the class
    proportions of the focal group. Then

    .. math::

        \text{signed}_j = \sum_c \pi_c D_{jc}, \qquad
        \text{unsigned}_j = \sum_c \pi_c |D_{jc}|, \qquad
        \text{maximum}_j = D_{jc^*}, \quad c^* = \arg\max_{c:\, \pi_c > 0} |D_{jc}|.

    These are the SIDS, UIDS and D-max of Meade (2010) for item response models, with the sum
    over the latent classes in place of the mean over the trait estimates of the focal group.
    The test row takes the same three of :math:`\sum_j D_{jc}`, the difference of the expected
    test scores: the signed and unsigned DTF of Chalmers, Counsell & Flora (2016) with the
    integral over the trait replaced by the sum over the classes. In the unsigned DTF, items
    whose differences have opposite signs in a class cancel each other; between classes nothing
    cancels.

    Signs are focal minus reference: a positive value means that the focal group scores higher
    than the reference group at the same attribute pattern. Items shared across groups have
    differences of exactly 0, so the items with DIF must be free
    (:meth:`Model.free_across_groups`, or the final model of :func:`dif_screen`). As the
    estimates have sampling error, the unsigned and maximum differences of a freed item are
    above 0 even without DIF.

    Parameters
    ----------
    result : FitResult or DIFScreenResult
        A multiple-group fit; for a :class:`DIFScreenResult`, its ``fit``.
    focal : str or sequence of str, optional
        Focal groups (default: every group but the first).
    items : sequence of str, optional
        Items (default: every item). The test row sums over them.
    weights : {"focal", "reference"}
        Group whose class proportions weight the differences.

    Returns
    -------
    DataFrame
        One row per focal group and item (``level="item"``) and one per focal group for the
        test (``level="test"``, ``item="test"``): ``group`` (the focal group), ``level``,
        ``item``, ``signed_difference``, ``unsigned_difference``, ``maximum_difference``.

    Raises
    ------
    SpecificationError
        If ``result`` is not an EM fit of a multiple-group model, is an MC-DINA model, or for
        an unknown group, item or option.

    References
    ----------
    Chalmers, R. P., Counsell, A., & Flora, D. B. (2016). It might not make a big DIF: Improved
    differential test functioning statistics that account for sampling variability.
    *Educational and Psychological Measurement*, 76(1), 114-140.

    Meade, A. W. (2010). A taxonomy of effect size measures for the differential functioning of
    items and scales. *Journal of Applied Psychology*, 95(4), 728-743.
    """
    fitted = result.fit if isinstance(result, DIFScreenResult) else result
    if not isinstance(fitted, FitResult):
        raise SpecificationError(
            f"dif_effect_sizes() needs a FitResult or DIFScreenResult, got {type(result).__name__}."
        )
    if fitted.spec.is_mc:
        raise SpecificationError(
            f"dif_effect_sizes() is not available for {fitted.spec.polytomous_kind}: the options "
            "have no scores."
        )
    groups = fitted.groups
    if not groups:
        raise SpecificationError(
            "dif_effect_sizes() needs a multiple-group fit; use Model.with_groups()."
        )
    if weights not in get_args(EffectWeights):
        raise SpecificationError(f"Unknown weights={weights!r}; use 'focal' or 'reference'.")
    names = fitted.spec.response_items
    if isinstance(items, str):
        raise SpecificationError(f"Item names must be given as a list, got the str {items!r}.")
    chosen = list(names) if items is None else list(dict.fromkeys(str(name) for name in items))
    unknown = [name for name in chosen if name not in names]
    if unknown:
        raise SpecificationError(f"Unknown items: {', '.join(unknown)}.")
    if not chosen:
        raise SpecificationError("No item to compare.")
    asked = groups[1:] if focal is None else (focal,) if isinstance(focal, str) else focal
    focal_groups = list(dict.fromkeys(str(name) for name in asked))
    unknown = [name for name in focal_groups if name not in groups[1:]]
    if unknown or not focal_groups:
        raise SpecificationError(
            f"focal must name groups other than the reference {groups[0]!r} "
            f"({', '.join(groups[1:])}), got {', '.join(unknown) or 'none'}."
        )

    scores = expected_item_scores(fitted)[:, [names.index(name) for name in chosen]]
    rows: list[dict[str, Any]] = []
    for name in focal_groups:
        f = groups.index(name)
        difference = scores[f] - scores[0]
        proportions = fitted.class_probs[f if weights == "focal" else 0]
        rows += [
            {"group": name, "level": "item", "item": item, **difference_summary(d, proportions)}
            for item, d in zip(chosen, difference, strict=True)
        ]
        rows.append(
            {
                "group": name,
                "level": "test",
                "item": "test",
                **difference_summary(difference.sum(axis=0), proportions),
            }
        )
    return pd.DataFrame(rows)
