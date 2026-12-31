"""polars DataFrames give the same results as pandas ones at every public entry."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pandas.testing import assert_frame_equal

import flexpydcm as fd
from flexpydcm._polars import frame_to_pandas
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

ITEMS = [f"q{j}" for j in range(1, 9)]
Q = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]],
    index=ITEMS,
    columns=["add", "sub"],
)
QUICK = fd.EM(max_iter=30)


def to_polars(frame: pd.DataFrame) -> pl.DataFrame:
    """Build the polars frame column by column (no pyarrow); NaN becomes null."""
    return pl.DataFrame(
        [
            pl.Series(str(name), column.to_numpy(), nan_to_null=True)
            for name, column in frame.items()
        ]
    )


def q_to_polars(q: pd.DataFrame, names: tuple[str, ...] = ("item",)) -> pl.DataFrame:
    index = [
        pl.Series(name, list(q.index.get_level_values(level))) for level, name in enumerate(names)
    ]
    return pl.DataFrame([*index, *to_polars(q).get_columns()])


RNG = np.random.default_rng(3)
RESPONSES = pd.DataFrame(RNG.integers(0, 2, size=(120, 8)).astype(float), columns=ITEMS)
RESPONSES.iloc[::17, 2] = np.nan
GROUP = np.where(np.arange(120) % 2 == 0, "a", "b")
COVARIATES = pd.DataFrame({"age": RNG.normal(size=120), "club": np.arange(120) % 3 == 0})


@pytest.fixture(autouse=True)
def _quiet() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        yield


def same(left: pd.DataFrame, right: pd.DataFrame) -> None:
    assert_frame_equal(left, right, check_exact=True)


def both(call: Callable[[Any], Any]) -> tuple[Any, Any]:
    return call(RESPONSES), call(to_polars(RESPONSES))


def spec() -> fd.Model:
    return fd.Model.uniform(fd.GDINA(), q_matrix=Q)


def test_nulls_and_nullable_booleans_are_missing_values() -> None:
    frame = pl.DataFrame({"i": [1, None, 0], "b": [True, None, False], "f": [0.5, None, 1.0]})
    values = frame_to_pandas(frame).to_numpy(dtype=float, na_value=np.nan)
    np.testing.assert_array_equal(values, [[1, 1, 0.5], [np.nan] * 3, [0, 0, 1.0]])


@pytest.mark.parametrize("method", [QUICK, fd.VB(max_iter=30)], ids=["em", "vb"])
def test_fit_and_score(method: Any) -> None:
    polars_spec = fd.Model.uniform(fd.GDINA(), q_matrix=q_to_polars(Q))
    assert polars_spec.item_names == spec().item_names
    assert polars_spec.attribute_names == spec().attribute_names
    left = fd.fit(spec(), RESPONSES, method=method)
    right = fd.fit(polars_spec, to_polars(RESPONSES), method=method)
    same(left.parameters, right.parameters)
    same(left.score(RESPONSES), right.score(to_polars(RESPONSES)))


@pytest.mark.slow
def test_diagnostics() -> None:
    left, right = both(lambda data: fd.fit(spec(), data, method=QUICK))
    polars = to_polars(RESPONSES)
    for name in ("item_fit", "item_pair_fit", "person_fit"):
        same(getattr(left, name)(RESPONSES), getattr(right, name)(polars))
    same(left.m2(RESPONSES), right.m2(polars))
    same(
        left.classification_accuracy(RESPONSES).classes,
        right.classification_accuracy(polars).classes,
    )
    same(left.validate_q_matrix(RESPONSES).q_matrix, right.validate_q_matrix(polars).q_matrix)
    same(left.item_model_tests(RESPONSES, test="lr"), right.item_model_tests(polars, test="lr"))
    same(left.reliability(RESPONSES), right.reliability(polars))


@pytest.mark.slow
def test_groups_and_clusters() -> None:
    groups = spec().with_groups(a=fd.Saturated(), b=fd.Saturated())
    left = fd.fit(groups, RESPONSES, group=GROUP, method=QUICK)
    right = fd.fit(groups, to_polars(RESPONSES), group=pl.Series(GROUP), method=QUICK)
    same(left.classes, right.classes)
    same(
        left.dif(RESPONSES, group=GROUP),
        right.dif(to_polars(RESPONSES), group=pl.Series(GROUP)),
    )
    cluster = np.arange(120) % 12
    clusters = spec().with_clusters(2)
    left = fd.fit(clusters, RESPONSES, cluster=cluster, method=QUICK)
    right = fd.fit(clusters, to_polars(RESPONSES), cluster=pl.Series(cluster), method=QUICK)
    same(left.scores, right.scores)


@pytest.mark.slow
def test_covariates() -> None:
    model = spec().with_covariates(["age", "club"])
    polars = to_polars(COVARIATES)
    left = fd.fit(model, RESPONSES, covariates=COVARIATES, method=QUICK)
    right = fd.fit(model, to_polars(RESPONSES), covariates=polars, method=QUICK)
    same(left.parameters, right.parameters)
    same(left.prior_class_probs(COVARIATES), right.prior_class_probs(polars))
    same(
        left.score(RESPONSES, covariates=COVARIATES),
        right.score(to_polars(RESPONSES), covariates=polars),
    )
    # polars has no row labels, so labelled pandas data are matched with it by position
    labelled = RESPONSES.set_axis(np.arange(120) + 500, axis=0)
    same(
        left.score(labelled, covariates=polars).reset_index(drop=True),
        left.score(RESPONSES, covariates=COVARIATES),
    )


@pytest.mark.slow
def test_longitudinal() -> None:
    model = spec().longitudinal(times=2)
    wide = pd.DataFrame(np.tile(RESPONSES.fillna(0).to_numpy(), 2), columns=model.response_items)
    left = fd.fit(model, wide, method=fd.EM(max_iter=10))
    right = fd.fit(model, to_polars(wide), method=fd.EM(max_iter=10))
    same(left.parameters, right.parameters)
    same(left.score(wide), right.score(to_polars(wide)))


def test_q_matrix_without_item_names_reads_like_an_array() -> None:
    bare = to_polars(Q)
    model = fd.Model.uniform(fd.DINA(), q_matrix=bare)
    assert model.item_names == fd.Model.uniform(fd.DINA(), q_matrix=Q.to_numpy()).item_names
    assert model.attribute_names == ("add", "sub")
    items = {name: fd.DINA() for name in ITEMS}
    assert fd.Model.from_items(items, q_matrix=bare).item_names == tuple(ITEMS)
    np.testing.assert_array_equal(fd.Model.from_items(items, q_matrix=bare).q_matrix, Q)


def test_from_items_matches_named_rows() -> None:
    items = {name: fd.DINA() for name in ITEMS}
    model = fd.Model.from_items(items, q_matrix=q_to_polars(Q.iloc[::-1]))
    np.testing.assert_array_equal(model.q_matrix, Q)


def test_two_level_q_matrices() -> None:
    steps = Q.iloc[:4].set_axis(
        pd.MultiIndex.from_tuples([("x", 1), ("x", 2), ("y", 1), ("y", 2)]), axis=0
    )
    left = fd.Model.sequential(fd.GDINA(), q_matrix=steps)
    right = fd.Model.sequential(fd.GDINA(), q_matrix=q_to_polars(steps, ("item", "step")))
    np.testing.assert_array_equal(left.q_matrix, right.q_matrix)
    assert (left.item_names, left.steps) == (right.item_names, right.steps)

    vectors = [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1], [1, 1]]
    index = pd.MultiIndex.from_product([["x", "y"], [1, 2, 3]])
    options = pd.DataFrame(vectors, index=index, columns=["add", "sub"])
    polars = q_to_polars(options, ("item", "option"))
    key_only = options.copy()
    key_only.loc[(slice(None), [1, 2]), :] = 0
    for build, q in ((fd.Model.mc_dina, options), (fd.Model.mc_rdina, key_only)):
        left, right = build(q_matrix=q), build(q_matrix=q_to_polars(q, ("item", "option")))
        np.testing.assert_array_equal(left.q_matrix, right.q_matrix)
        assert left.options == right.options

    chosen = pd.DataFrame(RNG.integers(1, 4, size=(60, 2)), columns=["x", "y"])
    same(
        fd.classify(chosen, q_matrix=options, method=fd.MCNPC(), seed=1).patterns,
        fd.classify(to_polars(chosen), q_matrix=polars, method=fd.MCNPC(), seed=1).patterns,
    )
    with pytest.raises(SpecificationError, match=r"indexed by \(item, option\)"):
        fd.Model.mc_dina(q_matrix=to_polars(options))


@pytest.mark.parametrize("q", [q_to_polars(Q), to_polars(Q)], ids=["named", "bare"])
def test_nonparametric(q: pl.DataFrame) -> None:
    left, right = both(lambda data: fd.classify(data, q_matrix=Q, method=fd.NPC(), seed=1))
    with_q = fd.classify(to_polars(RESPONSES), q_matrix=q, method=fd.NPC(), seed=1)
    same(left.patterns, right.patterns)
    same(left.patterns, with_q.patterns)
    same(
        fd.refine_q_matrix(RESPONSES, q_matrix=Q, method=fd.NPC(), seed=1).q_matrix,
        fd.refine_q_matrix(to_polars(RESPONSES), q_matrix=q, method=fd.NPC(), seed=1).q_matrix,
    )


def test_q_matrix_tools() -> None:
    for q in (q_to_polars(Q), to_polars(Q)):
        assert fd.check_identifiability(q) == fd.check_identifiability(Q)
        aligned, order = fd.align_q_matrix(q, Q[["sub", "add"]])
        np.testing.assert_array_equal(order, [1, 0])
        np.testing.assert_array_equal(aligned, Q[["sub", "add"]])
    # Rows of options coded 0 and 1, which could pass for an attribute.
    options = pl.DataFrame({"item": ["a", "a", "b", "b"], "option": [0, 1] * 2, "A": [0, 1] * 2})
    with pytest.raises(SpecificationError, match="one row per item"):
        fd.check_identifiability(options)


def test_dimensionality_and_q_estimation() -> None:
    left, right = both(lambda data: fd.parallel_analysis(data, seed=1, n_replications=5))
    same(left.eigenvalues, right.eigenvalues)
    left, right = both(
        lambda data: fd.compare_n_attributes(
            data, candidates=[1, 2], method=fd.EM(max_iter=10), validation=None
        )
    )
    same(left.table, right.table)
    method = fd.PenalizedEM(seed=1, penalty_weights=[0.05], max_iter=10)
    left = fd.estimate_q_matrix(RESPONSES, n_attributes=2, method=method, initial_q=Q)
    right = fd.estimate_q_matrix(
        to_polars(RESPONSES), n_attributes=2, method=method, initial_q=to_polars(Q)
    )
    same(left.q_matrix, right.q_matrix)


def test_mc_sdt() -> None:
    data = pd.DataFrame(RNG.integers(1, 4, size=(80, 4)), columns=list("abcd"))
    keys = dict.fromkeys("abcd", 1)
    method = fd.VB(max_iter=20)
    left = fd.fit_mc_sdt(data, keys=keys, method=method)
    right = fd.fit_mc_sdt(to_polars(data), keys=keys, method=method)
    same(left.parameters, right.parameters)
    same(left.abilities, right.abilities)


@pytest.mark.slow
def test_package_works_without_polars() -> None:
    code = """
import sys
sys.modules["polars"] = None  # makes "import polars" fail
import jax, numpy as np
jax.config.update("jax_enable_x64", True)
import flexpydcm as fd
q = np.array([[1, 0], [0, 1], [1, 1]] * 2)
fd.fit(fd.Model.uniform(fd.DINA(), q_matrix=q), np.eye(6), method=fd.EM(max_iter=2))
"""
    subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        check=True,
        env={**os.environ},
        capture_output=True,
    )


def test_parameter_table() -> None:
    """Rows are matched by their columns, so the names in the pandas index are not needed."""
    spec = fd.Model.uniform(fd.DINA(), q_matrix=Q)
    table = spec.parameter_table()
    table.loc["q1.intercept", ["value", "free"]] = [0.25, False]
    expected = fd.fit(spec, RESPONSES, table=table, method=QUICK, se=None)
    result = fd.fit(spec, RESPONSES, table=to_polars(table), method=QUICK, se=None)
    assert ("q1", "intercept", 0.25) in result.spec.fixed
    assert_frame_equal(result.parameters, expected.parameters)
