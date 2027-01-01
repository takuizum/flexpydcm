"""Nonparametric and parametric bootstrap of an EM fit."""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from flexpydcm import _core, _progress, _verbose
from flexpydcm._data import expand_responses, person_index, prepare_groups, prepare_responses
from flexpydcm._design import Design
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem, is_complete
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.fit import _item_pseudo_counts, _mastery_constraint, uses_squarem
from flexpydcm.result import FitResult

__all__ = ["BootstrapMethod", "BootstrapResult", "bootstrap"]

BootstrapMethod = Literal["nonparametric", "parametric"]
"""How the replicate data sets are drawn."""

UNIFORM_START_WEIGHT = 0.01
"""Weight of the uniform distribution in the starting class proportions of a replicate."""
MAX_BATCH_SIZE = 16
"""Most replicates estimated together: a batch iterates until its slowest replicate stops."""
MAX_BATCH_VALUES = 2e7
"""Persons x classes x replicates of a batch, about 160 MB per array of that shape."""


@dataclass(frozen=True, eq=False, repr=False)
class BootstrapResult:
    """Result of :meth:`FitResult.bootstrap`.

    The tables share the columns ``estimate`` (the original fit), ``boot_mean``, ``boot_se``
    (the standard deviation over the converged replicates), ``bias`` (``boot_mean - estimate``)
    and ``lower`` / ``upper``, the percentile interval at :attr:`level`.
    """

    method: BootstrapMethod
    """How the replicate data sets were drawn."""
    parameters: pd.DataFrame
    """Item parameters: the identifying columns of :attr:`FitResult.parameters`, ``estimate``,
    ``se`` (the standard error of the fit, NaN without one) and the bootstrap columns."""
    classes: pd.DataFrame
    """Class proportions: ``pattern`` (``group`` before it) and the bootstrap columns."""
    attributes: pd.DataFrame
    """Attribute prevalences: ``attribute`` (``group`` before it; ``level`` after it for
    polytomous attributes) and the bootstrap columns."""
    replicates: pd.DataFrame
    """Estimates of every replicate, one row each. The columns have two levels: the table
    (``"parameters"``, ``"classes"``, ``"attributes"``) and the label of its row (such as
    ``"item1.A1"``). Replicates that were not used are rows of NaN."""
    converged: np.ndarray
    """Whether every replicate converged (and could be estimated), shape (n_replicates,)."""
    level: float
    """Level of the percentile intervals in the tables."""

    @property
    def n_replicates(self) -> int:
        """Number of replicates drawn."""
        return len(self.converged)

    @property
    def n_converged(self) -> int:
        """Number of replicates that converged, the ones the tables use."""
        return int(self.converged.sum())

    def interval(self, level: float = 0.95) -> pd.DataFrame:
        r"""Return percentile intervals at another level.

        The :math:`\alpha/2` and :math:`1 - \alpha/2` quantiles of the converged replicates,
        :math:`\alpha = 1 - \text{level}` (Efron & Tibshirani, 1993, ch. 13).

        Parameters
        ----------
        level : float
            Level of the intervals, in (0, 1).

        Returns
        -------
        DataFrame
            Index as the columns of :attr:`replicates`; columns ``lower`` and ``upper``.
        """
        _check_level(level)
        lower, upper = _percentile_interval(self.replicates.to_numpy()[self.converged], level)
        return pd.DataFrame({"lower": lower, "upper": upper}, index=self.replicates.columns)

    def summary(self) -> str:
        """Return a readable plain-text summary."""
        lines = [
            f"Bootstrap ({self.method})",
            f"  replicates: {self.n_replicates}  converged: {self.n_converged}  "
            f"intervals: percentile, {self.level:g}",
        ]
        for title, table in (
            ("Item parameters", self.parameters),
            ("Class proportions", self.classes),
            ("Attribute prevalences", self.attributes),
        ):
            lines += ["", title, table.round(4).to_string(index=False)]
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()


def _check_level(level: Any) -> None:
    if isinstance(level, bool) or not isinstance(level, int | float) or not 0 < level < 1:
        raise SpecificationError(f"level must be in (0, 1), got {level!r}.")


def _check_key(key: Any) -> None:
    """Raise unless ``key`` is a single JAX PRNG key (typed, or raw as from ``PRNGKey``)."""
    if isinstance(key, Array):
        if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
            if key.ndim == 0:
                return
        elif key.dtype == jnp.uint32 and key.shape == (2,):
            return
    raise SpecificationError("bootstrap() needs a JAX PRNG key, e.g. key=jax.random.key(0).")


def _check_count(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SpecificationError(f"{name} must be an integer >= {minimum}, got {value!r}.")


def _exchangeable_attributes(result: FitResult) -> list[tuple[str, str]]:
    """Pairs of attributes whose labels the model does not determine.

    Swapping two attributes leaves the likelihood unchanged when every item requires both or
    neither to the same level and the permitted attribute patterns are symmetric in them, as
    with a Q-matrix of ones.
    """
    spec, design = result.spec, result._design
    q_matrix = np.asarray(spec.q_matrix)
    permitted = {tuple(p) for p in np.asarray(design.patterns)[np.asarray(design.class_mask)]}
    pairs = []
    n_attributes = q_matrix.shape[1]
    for k in range(n_attributes):
        for m in range(k + 1, n_attributes):
            order = list(range(n_attributes))
            order[k], order[m] = m, k
            if (
                np.array_equal(q_matrix[:, k], q_matrix[:, m])
                and spec.levels[k] == spec.levels[m]
                and {tuple(p[i] for i in order) for p in permitted} == permitted
            ):
                pairs.append((spec.attribute_names[k], spec.attribute_names[m]))
    return pairs


def _check_model(result: Any) -> None:
    """Raise for the results whose bootstrap is not defined or not implemented."""
    if not isinstance(result, FitResult):
        raise SpecificationError(
            f"bootstrap() needs the FitResult of an EM fit, got {type(result).__name__}."
        )
    result._unweighted("bootstrap()", "the replicates do not carry the weights.")
    spec = result.spec
    for unsupported, what in (
        (spec.has_covariates, "models with covariates"),
        (bool(spec.components), "mixture models"),
        (spec.is_mc, "MC-DINA models"),
    ):
        if unsupported:
            raise SpecificationError(f"bootstrap() is not available for {what} yet.")
    pairs = _exchangeable_attributes(result)
    if pairs:
        names = ", ".join(f"{a} and {b}" for a, b in pairs)
        raise SpecificationError(
            f"bootstrap() needs a confirmatory model, but the same items require {names}: "
            "their labels are interchangeable and could switch between replicates."
        )


def _percentile_interval(values: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    if len(values) == 0:
        nan = np.full(values.shape[1], np.nan)
        return nan, nan
    lower, upper = np.quantile(values, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return lower, upper


def _resampled_rows(keys: Array, group_index: np.ndarray) -> np.ndarray:
    """Draw persons with replacement within every group, shape (n_keys, n_persons)."""
    rows = np.empty((len(keys), len(group_index)), dtype=int)
    for g in np.unique(group_index):
        members = np.flatnonzero(group_index == g)
        size = len(members)
        draw = partial(jax.random.randint, shape=(size,), minval=0, maxval=size)
        rows[:, members] = members[
            np.asarray(jax.vmap(lambda key, g=g, draw=draw: draw(jax.random.fold_in(key, g)))(keys))
        ]
    return rows


def _simulated_responses(
    key: Array, design: Design, probs: np.ndarray, class_probs: np.ndarray, group_index: np.ndarray
) -> np.ndarray:
    """Draw classes and responses from the fitted model, shape (n_persons, n_items).

    The process of :func:`flexpydcm.simulate`: a class for every person, then the steps of
    every item up to the first failure.
    """
    class_key, response_key = jax.random.split(key)
    cumulative = np.cumsum(class_probs, axis=1)[group_index]
    draws = np.asarray(jax.random.uniform(class_key, (len(group_index), 1)))
    classes = (cumulative <= draws * cumulative[:, -1:]).sum(axis=1)
    n_items = int(design.item_source.max()) + 1
    uniform = np.asarray(jax.random.uniform(response_key, (len(group_index), probs.shape[0])))
    success = uniform < probs[:, classes].T
    responses = np.zeros((len(group_index), n_items))
    for g in np.unique(group_index):
        members = group_index == g
        for j in range(n_items):
            rows = np.flatnonzero(
                (design.item_source == j) & ((design.item_group < 0) | (design.item_group == g))
            )
            rows = rows[np.argsort(design.item_step[rows])]
            passed = np.cumprod(success[np.ix_(members, rows)], axis=1)
            responses[members, j] = passed.sum(axis=1)
    return responses


def _em_batch(
    problem: _core.Problem, X: Array, W: Array, delta0: Array, latent0: Array, **settings: Any
) -> tuple[Array, Array, Array, Array]:
    """Run EM on every data set of a batch (leading axis of ``X`` and ``W``)."""

    def run(X: Array, W: Array) -> tuple[Array, Array, Array, Array]:
        out = _core.em(problem._replace(X=X, W=W), delta0, latent0, **settings)
        return out.delta, jnp.exp(out.log_class_probs), out.converged, out.n_iter

    return jax.vmap(run)(X, W)


_jit_em_batch = jax.jit(
    _em_batch,
    static_argnames=("n_newton", "latent_kind", "complete", "constrained", "monotone", "squarem"),
)


def _starting_latent(result: FitResult) -> np.ndarray:
    r"""Latent parameters from which every replicate starts, one row per group.

    EM never moves a class proportion away from 0, so the saturated proportions start at
    :math:`(1 - w)\hat\pi_c + w / C` over the :math:`C` permitted classes.
    """
    design = result._design
    latent = np.atleast_2d(np.asarray(result._latent_params))
    if design.latent_kind != "saturated":
        return latent
    uniform = design.class_mask / design.class_mask.sum()
    with np.errstate(divide="ignore"):
        return np.asarray(
            np.log((1 - UNIFORM_START_WEIGHT) * np.exp(latent) + UNIFORM_START_WEIGHT * uniform)
        )


def _summary_table(
    identifiers: pd.DataFrame, columns: dict[str, np.ndarray], used: np.ndarray, level: float
) -> pd.DataFrame:
    """Add the bootstrap columns of the converged replicates ``used`` to a table."""
    nan = np.full(used.shape[1], np.nan)
    mean = used.mean(axis=0) if len(used) else nan
    lower, upper = _percentile_interval(used, level)
    return identifiers.assign(
        **columns,
        boot_mean=mean,
        boot_se=used.std(axis=0, ddof=1) if len(used) > 1 else nan,
        bias=mean - columns["estimate"],
        lower=lower,
        upper=upper,
    )


def _row_labels(identifiers: pd.DataFrame) -> list[str]:
    """Join the identifying columns of every row, leaving out ``None`` (a shared item)."""
    return [
        ".".join(str(value) for value in row if value is not None)
        for row in identifiers.astype(object).itertuples(index=False)
    ]


@_verbose.reports
def bootstrap(
    result: FitResult,
    data: Any,
    *,
    n_replicates: int = 200,
    method: BootstrapMethod = "nonparametric",
    key: Array,
    group: Any = None,
    item_names: Sequence[str] | None = None,
    level: float = 0.95,
    batch_size: int | None = None,
    progress: bool = False,
    verbose: bool | int = False,
) -> BootstrapResult:
    """Bootstrap an EM fit; see :meth:`FitResult.bootstrap`, which calls this function."""
    check_x64()
    _progress.check_progress(progress)
    _check_model(result)
    if method not in get_args(BootstrapMethod):
        raise SpecificationError(
            f"Unknown method={method!r}; use one of {list(get_args(BootstrapMethod))}."
        )
    _check_count("n_replicates", n_replicates, 2)
    if batch_size is not None:
        _check_count("batch_size", batch_size, 1)
    _check_key(key)
    _check_level(level)
    spec, design, em_method = result.spec, result._design, result._method
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    n_persons = len(responses)
    if n_persons != result.n_persons:
        raise SpecificationError(
            f"data has {n_persons} persons, but the model was fitted to {result.n_persons}; "
            "give the data of the fit."
        )
    group_index = prepare_groups(spec, group, n_persons, index=person_index(data))
    problem = build_problem(design, responses, observed, group_index)
    if batch_size is None:
        fitting = int(MAX_BATCH_VALUES // (n_persons * design.M.shape[1]))
        batch_size = min(MAX_BATCH_SIZE, max(1, fitting))
    batch_size = min(batch_size, n_replicates)
    # The steps of a simulated sequential item that were reached differ from those in the data.
    complete = is_complete(problem) and not design.sequential
    delta0, latent0 = jnp.asarray(result._delta), jnp.asarray(_starting_latent(result))
    class_prior = em_method.class_prior
    class_pseudo_count = None if class_prior is None else jnp.asarray(class_prior.concentration - 1)
    mastery = _mastery_constraint(spec, design, em_method)
    if mastery is not None:
        latent0 = _core.fix_mastery(latent0, *mastery)
    keys = jax.random.split(key, n_replicates)
    group_probs = np.atleast_2d(np.asarray(result.class_probs))

    def batches() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield the replicate numbers and the expanded data of every batch."""
        X, W = np.asarray(problem.X), np.asarray(problem.W)
        for first in range(0, n_replicates, batch_size):
            # The last batch is filled up with its last replicate, to keep one array shape.
            numbers = np.minimum(np.arange(first, first + batch_size), n_replicates - 1)
            if method == "nonparametric":
                rows = _resampled_rows(keys[numbers], group_index)
                yield numbers, X[rows], W[rows]
            else:
                drawn = [
                    expand_responses(
                        design,
                        _simulated_responses(
                            keys[b], design, result.item_class_probs, group_probs, group_index
                        )
                        * observed,
                        observed,
                        group_index,
                    )
                    for b in numbers
                ]
                yield numbers, np.stack([x for x, _ in drawn]), np.stack([w for _, w in drawn])

    begin = time.perf_counter()
    deltas = np.empty((n_replicates, *result._delta.shape))
    proportions = np.empty((n_replicates, *group_probs.shape))
    converged = np.zeros(n_replicates, dtype=bool)
    with _progress.progress_line("Bootstrap", enabled=progress) as line:
        line.update("starting", force=True)
        for numbers, X, W in batches():
            delta, class_probs, stopped, n_iter = (
                np.asarray(a)
                for a in _jit_em_batch(
                    problem,
                    jnp.asarray(X),
                    jnp.asarray(W),
                    delta0,
                    latent0,
                    tol=em_method.tol,
                    max_iter=em_method.max_iter,
                    bound=em_method.probability_bound,
                    n_newton=em_method.m_step_newton_steps,
                    latent_kind=design.latent_kind,
                    complete=complete,
                    constrained=design.has_constraints,
                    monotone=bool(design.monotone.any()),
                    squarem=uses_squarem(spec, em_method),
                    item_pseudo_counts=_item_pseudo_counts(spec, design, em_method),
                    class_pseudo_count=class_pseudo_count,
                    mastery=mastery,
                )
            )
            deltas[numbers], proportions[numbers] = delta, class_probs
            converged[numbers] = (
                stopped
                & np.isfinite(delta).all(axis=(1, 2))
                & np.isfinite(class_probs).all(axis=(1, 2))
                & (W.sum(axis=1) > 0).all(axis=1)  # every item (step) has responses
            )
            done = int(numbers[-1]) + 1
            line.update(f"{done}/{n_replicates} replicates")
            _verbose.debug(
                f"bootstrap: {done}/{n_replicates} replicates, up to {int(n_iter.max())} iterations"
            )
        summary = f"{n_replicates} replicates, {int(converged.sum())} converged"
        line.close(summary)
    _verbose.info(f"bootstrap ({method}): {summary}, {time.perf_counter() - begin:.2f} s")
    if not converged.all():
        warnings.warn(
            f"{int((~converged).sum())} of {n_replicates} bootstrap replicates did not converge "
            "or had an item (step) without responses; they are left out.",
            ConvergenceWarning,
            stacklevel=4,
        )

    if spec.has_polytomous_attributes:
        indicator = result._levels()[1]
    else:
        indicator = np.asarray(design.patterns, dtype=float).T
    estimates = {
        "parameters": result.parameters,
        "classes": result.classes.rename(columns={"proportion": "estimate"}),
        "attributes": result.attributes.rename(
            columns={"prevalence": "estimate", "proportion": "estimate"}
        ),
    }
    values = {
        "parameters": deltas[:, design.mask.astype(bool)],
        "classes": proportions.reshape(n_replicates, -1),
        "attributes": (proportions @ indicator.T).reshape(n_replicates, -1),
    }
    tables, labels = {}, []
    for name, frame in estimates.items():
        identifiers = frame.drop(columns=["estimate", "se"], errors="ignore")
        columns = {c: frame[c].to_numpy() for c in ("estimate", "se") if c in frame.columns}
        tables[name] = _summary_table(identifiers, columns, values[name][converged], level)
        labels += [(name, label) for label in _row_labels(identifiers)]
    replicates = np.hstack(list(values.values()))
    replicates[~converged] = np.nan
    return BootstrapResult(
        method=method,
        parameters=tables["parameters"],
        classes=tables["classes"],
        attributes=tables["attributes"],
        replicates=pd.DataFrame(
            replicates, columns=pd.MultiIndex.from_tuples(labels, names=["table", "row"])
        ),
        converged=converged,
        level=float(level),
    )
