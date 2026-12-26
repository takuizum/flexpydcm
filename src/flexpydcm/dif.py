r"""DIF screening with purification of the anchors (Shell layer).

:func:`dif_screen` repeats the tests of :meth:`FitResult.dif` with the items flagged so far free
across groups, so that an item with DIF does not serve as an anchor.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from flexpydcm._dif import DIFTests, check_dif_model, invalid_wald_message, select_items
from flexpydcm._padjust import PAdjust, adjust_p, check_p_adjust
from flexpydcm._precision import check_x64
from flexpydcm._se import SEMethod
from flexpydcm.errors import ConvergenceWarning, FlexpydcmWarning, SpecificationError
from flexpydcm.fit import fit
from flexpydcm.method import EM
from flexpydcm.model import Model
from flexpydcm.result import FitResult, ItemModelTest

__all__ = ["DIFScheme", "DIFScreenResult", "dif_screen"]

DIFScheme = Literal["drop", "drop_sequential", "add_sequential"]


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
        ``None``).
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
        an anchor; or for an invalid option.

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
                model, data, group=group, item_names=item_names, method=settings, se=covariance
            )

    tests = DIFTests(spec, refit, test, (se or "opg") if test == "wald" else None)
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
